// src/inkling2/inkling2_state.cpp - the Inkling 2 engine's sequence start and the state the prompt cache keeps
// (inkling2_engine.hpp): a checkpoint's image, the cells to and from the cache's buffers, a parked copy's settle.
#include "inkling2_engine.hpp"
#include "lamina/core/device_memory.hpp"

#include <algorithm>
#include <utility>

namespace lamina::inkling2 {

void Engine::reset() {
    CK(cudaStreamSynchronize(st));
    cards_clear();
    CK(cudaMemsetAsync(conv_all, 0, conv_bytes(), st));
    if (sat) {
        const OnDevice dv(sat->dev);
        CK(cudaMemsetAsync(sat->conv_all, 0, conv_bytes(), sat->st));
    }
    n_pos = 0;
    logits_held = false;
    left_in_lot = nullptr;
    sp_vlo = sp_vhi = sp_whi = 0;
    frnn_n = 0;
}

bool Engine::live_cells(int64_t pos) {
    if (left_in_lot == nullptr) return true;
    const uint8_t* const from = std::exchange(left_in_lot, nullptr);
    const Parked* const r = parked_of(from);
    return r != nullptr && kv_copy(std::min(pos, r->held), r->held, const_cast<uint8_t*>(from), false);
}

bool Engine::state_io(uint8_t* host, bool out) {
    const bool held = out && imaged;   // (a staged run's image, the cards being past it: image_part)
    const auto io = [&](int part) {
        const bool there = part == 1;
        const cudaStream_t s = there ? sat->st : st;
        bool ok = true;
        for (const StatePiece& p : state_pieces(part)) {
            uint8_t* const d = held ? (there ? sat->snap : snap) + p.img : p.live;
            ok = ok && (p.n == 0 || soft(out ? cudaMemcpyAsync(host + p.at, d, p.n, cudaMemcpyDeviceToHost, s)
                                             : cudaMemcpyAsync(d, host + p.at, p.n, cudaMemcpyHostToDevice, s)));
        }
        return ok;
    };
    bool ok = io(0) && io(2);
    if (sat) {
        const OnDevice dv(sat->dev);
        ok = ok && io(1);
        ok = soft(cudaStreamSynchronize(sat->st)) && ok;
    }
    return soft(cudaStreamSynchronize(st)) && ok;
}

bool Engine::snap_state(uint8_t* host, bool pinned, bool end, int64_t pos) {
    const size_t V4 = (size_t) m->g.n_vocab * 4, body = ring_bytes + conv_bytes();
    snap_dst = nullptr;   // (the image's name once it holds this checkpoint)
    snap_pos = -1;
    const uint8_t* const named = host;
    if (!pinned) {
        if (snap_to != nullptr) snap_wait();   // (the one before is in its buffer first)
        snap_to = host;
        host = snap_via;
    }
    const int32_t held[2] = {end ? 1 : 0, 0};
    std::memcpy(host + body + V4, held, sizeof held);   // (past what the copies below write)
    // Each card's visits' rings and states into that card's image behind its queued work (`imaged`: a staged run took
    // them, the cards being past them), then to the buffer on that card's snapshot stream.
    bool ok = imaged || (soft(image_part(0)) && soft(image_part(2)) && (!sat || soft(image_part(1))));
    if (end)
        ok = ok && soft(cudaMemcpyAsync(snap + body, lg_rows->logits, V4, cudaMemcpyDeviceToDevice, st)) &&
             soft(cudaEventRecord(ev_snap, st));
    const auto land = [&](const uint8_t* image, size_t from, size_t at, size_t n, cudaStream_t s) {
        return n == 0 || soft(cudaMemcpyAsync(host + at, image + from, n, cudaMemcpyDeviceToHost, s));
    };
    ok = ok && soft(cudaStreamWaitEvent(st_snap, ev_snap, 0));
    for (const int part : {0, 2})
        for (const StatePiece& p : state_pieces(part)) ok = ok && land(snap, p.img, p.at, p.n, st_snap);
    ok = ok && (!end || land(snap, body, body, V4, st_snap)) && soft(cudaEventRecord(ev_landed, st_snap));
    if (sat) {
        const OnDevice dv(sat->dev);
        ok = ok && soft(cudaStreamWaitEvent(sat->st_snap, sat->ev_snap, 0));
        for (const StatePiece& p : state_pieces(1)) ok = ok && land(sat->snap, p.img, p.at, p.n, sat->st_snap);
        ok = ok && soft(cudaEventRecord(sat->ev_landed, sat->st_snap));
    }
    if (ok) {
        snap_dst = named;
        snap_pos = pos;
    }
    return ok;
}

void Engine::snap_wait() {
    if (snap == nullptr) return;
    (void) cudaStreamSynchronize(st_snap);
    if (sat && sat->st_snap != nullptr) {
        const OnDevice dv(sat->dev);
        (void) cudaStreamSynchronize(sat->st_snap);
    }
    (void) cudaGetLastError();
    if (snap_to != nullptr) std::memcpy(snap_to, snap_via, state_bytes());
    snap_to = nullptr;
}

bool Engine::state_copy(uint8_t* host, bool to_host) {
    if (!to_host) return logits_back(host, state_io(host, false));
    const bool ok = state_io(host, true);
    std::memset(host + ring_bytes + conv_bytes() + (size_t) m->g.n_vocab * 4, 0, 8);   // (no logits with it)
    return ok;
}

uint64_t Engine::kv_bytes(int64_t cells) const {
    return (uint64_t) m->g.n_full_visits() * 2 * (uint64_t) cells * (uint64_t) cell_bytes;
}

bool Engine::kv_copy(int64_t cells, int64_t held, uint8_t* host, bool to_host) {
    if (to_host) {
        parked_drop(host);
        // left where they are, in the lot the sequence wrote; the next one goes on in a free lot
        if (park_here && lots > 1 && !m->in_ram && cells == held && cells > 0) {
            homes_sync();
            int nl = lot_free();
            if (nl < 0) {   // (every lot holds a conversation: the one parked the longest to its buffer)
                size_t old = 0;
                for (size_t i = 1; i < parked.size(); ++i)
                    if (parked[i].stamp < parked[old].stamp) old = i;
                parked_all(parked[old]);
                parked_trim();
                nl = lot_free();
            }
            image_keep(lot, host);   // (its last checkpoint's image, for its return)
            parked.push_back({host, held, lot, lo, lo, held, std::max(mapped, held), unit_card, ++park_stamp, req_n,
                              lot_quick[lot]});
            lot_quick[nl] = false;
            unit_card.clear();
            lo = 0;
            mapped = 0;
            if (lot_mapped(nl) > 0) lot_release(nl, 0);   // (what a sequence no one kept left there)
            lot_use(nl);                                  // (its units stay on the cell
                                                          // cards, in its lot's ranges there)
            left_in_lot = host;
            lots_say("a conversation stays in its lot", held);
            return true;
        }
        left_in_lot = nullptr;   // (the sequence keeps its cells: a copy of them leaves)
        return kv_plain(cells, held, host, true);
    }
    left_in_lot = nullptr;   // (the sequence's cells come from a copy now)
    const bool take = taking == host;
    taking = nullptr;
    Parked* r = parked_of(host);
    if (r != nullptr && take && r->from == r->ncard) {
        // It leaves the park: the live sequence in its own lot again, with its units of the cell cards and their
        // account, as it would have gone on (cut at a checkpoint: cards_rewind brings back what the cut needs).
        homes_sync();
        if (lo > 0) cards_clear();
        const Parked q = std::move(*r);
        img_take = lot_img[q.lot].host == host && lot_img[q.lot].pos >= 0 ? q.lot : -1;
        parked.erase(parked.begin() + (r - parked.data()));
        lot_use(q.lot);   // (with its units' ranges on the cell cards)
        lot_quick[lot] = req_n - q.req <= kQuick;
        lo = q.ncard;
        mapped = q.top;
        unit_card = q.units;
        if (lo > 0) clocks.hold();
        bool ok = true;
        if (cells > q.upto) {   // (its newest cells had given way: from the buffer, as a sequence that grows)
            const int64_t was = n_pos;
            n_pos = q.upto;
            ok = ensure(cells) && lot_copy(lot, q.upto, cells - q.upto, host, held, true);
            n_pos = was;
        }
        if (ok && lo > 0 && cells - std::max(m->g.rel_extent, m->g.n_swa) < lo) ok = units_home(cells);
        if (!ok) {   // (no VRAM for them: through the buffer, the cells before the cut)
            if (!kv_plain(std::min({q.upto, held, cells}), held, host, true)) return false;
            return kv_plain(cells, held, host, false);
        }
        lots_say("a conversation is the live one in its lot again", cells);
        return true;
    }
    if (r != nullptr && !take) {
        // A start it lends: copied to the live lot - from its lot on the cards, from the cell cards' units, from
        // the buffer what had given way - where the layers' cards hold it (a lender's own newest cells may go
        // to its buffer for the room).
        homes_sync();
        if (lo > 0) cards_clear();
        if (cells_map(0, cells)) {
            r = parked_of(host);
            // (null: every cell of the lender reached its buffer for the room)
            const bool ok = r == nullptr ? lot_copy(lot, 0, cells, host, held, true) : start_copy(*r, cells, host);
            if (ok) mapped = std::max(mapped, cells);
            lots_say("a start copied from a parked conversation's lot", cells);
            return ok;
        }
        r = parked_of(host);
    }
    if (r != nullptr) {   // through the buffer, as a sequence that grows
        homes_sync();
        if (take) {
            parked_all(*r);
            parked_trim();
        } else {   // (a lender stays on the cards: its buffer gets a copy of what they hold of the start)
            units_copy(*r);
            if (!lot_copy(r->lot, r->from, std::min(cells, r->upto) - r->from, host, held, false)) parked_lost();
        }
    }
    lots_say("a conversation through its buffer", cells);
    return kv_plain(cells, held, host, false);
}

bool Engine::start_copy(const Parked& r, int64_t cells, uint8_t* host) {
    bool ok = true;
    const int64_t carded = std::min(cells, r.ncard);
    for (int64_t c0 = 0; ok && c0 < carded; c0 += unit) {
        const size_t u = (size_t) (c0 / unit), bytes = (size_t) std::min(unit, carded - c0) * cell_bytes;
        Card& c = cards[(size_t) r.units[u]];
        int64_t slot = 0;
        for (size_t i = 0; i < u; ++i) slot += r.units[i] == r.units[u];
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const Visit& V = visits[vi];
            if (V.cells.ring) continue;
            for (int side = 0; side < 2; ++side) {
                Card::Park& q = c.park[r.lot];
                card_copy(c, *(side ? q.v_vm : q.k_vm)[(size_t) full_of[vi]], slot * unit, stage_h[0], bytes, true);
                const OnDevice dv(home_dev(vi));
                ok = ok && soft(cudaMemcpyAsync((side ? V.cells.v : V.cells.k) + (size_t) c0 * cell_bytes, stage_h[0],
                                                bytes, cudaMemcpyHostToDevice, home_st(vi)));
                ok = soft(cudaStreamSynchronize(home_st(vi))) && ok;
            }
        }
    }
    const int64_t n0 = std::min(cells, r.from), a1 = std::min(cells, r.upto);
    ok = ok && lot_copy(lot, carded, n0 - carded, host, r.held, true);
    ok = ok && lot_copy(r.lot, n0, a1 - n0, nullptr, r.held, false, lot);
    return ok && lot_copy(lot, a1, cells - a1, host, r.held, true);
}

bool Engine::start_from(int from, int64_t cells) {
    const Session& s = session_of(from);
    homes_sync();
    if (lo > 0) cards_clear();
    const std::function<bool()> give = std::exchange(give_session, nullptr);   // (the lender's cells stay)
    const bool room = cells_map(0, cells);
    give_session = give;
    if (!room) return false;
    const Parked its{nullptr, s.n_pos, from, s.lo, s.lo, s.n_pos, s.mapped, s.unit_card, 0, 0, false};   // (all there)
    if (!start_copy(its, cells, nullptr)) return false;
    mapped = std::max(mapped, cells);
    // the tokens' record and the drafter's context with them (its rings are the lender's in shape)
    const size_t same =
        (size_t) (std::mismatch(seq.begin(), seq.end(), s.seq.begin(), s.seq.end()).first - seq.begin());
    sfx_ok = std::min({sfx_ok, same, (size_t) cells});
    seq.assign(s.seq.begin(), s.seq.begin() + cells);
    return sp == nullptr || spark_from(s, cells);
}

bool Engine::spark_from(const Session& s, int64_t cells) {
    bool ok = true;
    for (size_t l = 0; l < sp_ring.size(); ++l) {
        const ik::Cells &to = sp_ring[l].cells, &of = s.sp_ring[l].cells;
        const size_t n = (size_t) std::min<int64_t>(of.cap, s.sp_whi) * sp_cell;   // (the slots written so far)
        ok = ok && soft(cudaMemcpyAsync(to.k, of.k, n, cudaMemcpyDeviceToDevice, st)) &&
             soft(cudaMemcpyAsync(to.v, of.v, n, cudaMemcpyDeviceToDevice, st));
    }
    sp_vlo = std::min(s.sp_vlo, cells);
    sp_vhi = std::min(s.sp_vhi, cells);
    sp_whi = s.sp_whi;
    frnn_n = 0;   // (the rows of the session's last forward)
    return ok;
}

bool Engine::kv_range(int64_t from, int64_t to, int64_t held, uint8_t* host, bool to_host) {
    const size_t mine = (size_t) (held - from) * cell_bytes;
    auto place = [&](size_t vi, int side, int64_t c) {   // cell c of an array in the copy
        return host + ((size_t) full_of[vi] * 2 + (size_t) side) * mine + (size_t) (c - from) * cell_bytes;
    };
    auto xfers = [&](int64_t c0, int64_t c1, bool out) {   // the full visits' cells [c0, c1) on the layers' cards
        std::vector<Xfer> j;
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const Visit& V = visits[vi];
            if (V.cells.ring) continue;
            for (int side = 0; side < 2; ++side)
                j.push_back({home_dev(vi), home_st(vi), (side ? V.cells.v : V.cells.k) + (size_t) c0 * cell_bytes,
                             place(vi, side, c0), (size_t) (c1 - c0) * cell_bytes, out});
        }
        return j;
    };
    if (from >= to) return true;
    homes_sync();
    if (to_host) {
        for (size_t u = 0; u < unit_card.size(); ++u) {   // (the units before `lo`, on the cell cards)
            const int64_t u0 = (int64_t) u * unit, a = std::max(from, u0), b = std::min({to, u0 + unit, lo});
            if (a >= b) continue;
            Card& c = cards[(size_t) unit_card[u]];
            for (size_t vi = 0; vi < visits.size(); ++vi)
                if (!visits[vi].cells.ring)
                    for (int side = 0; side < 2; ++side)
                        card_copy(c, (size_t) full_of[vi], side, unit_slot(u) + (a - u0), place(vi, side, a),
                                  (size_t) (b - a) * cell_bytes, true);
        }
        const int64_t a = std::max(from, lo);
        return a >= to || host_xfer(xfers(a, to, true));
    }
    left_in_lot = nullptr;   // (the sequence's cells come from a copy now, as kv_copy's)
    if (cards.empty()) return ensure(to) && host_xfer(xfers(from, to, false));
    if (from == 0) cards_clear();
    bool ok = true;
    for (int64_t c0 = from; c0 < to && ok; c0 += unit) {   // (a unit at a time, as kv_plain's)
        const int64_t c1 = std::min(to, c0 + unit);
        n_pos = c0;
        ok = ensure(c1) && host_xfer(xfers(c0, c1, false));
    }
    n_pos = to;
    return ok;
}

void Engine::kv_pack(int64_t from, int64_t to, const uint8_t* copy, int64_t held, uint8_t* out) const {
    const size_t w = (size_t) (to - from) * cell_bytes, mine = (size_t) held * cell_bytes;
    for (size_t a = 0; a < (size_t) m->g.n_full_visits() * 2; ++a)
        std::memcpy(out + a * w, copy + a * mine + (size_t) from * cell_bytes, w);
}

void Engine::parked_settle(const uint8_t* host) {
    if (Parked* r = parked_of(host)) {
        homes_sync();
        parked_all(*r);
        parked_trim();
    }
}

uint64_t Engine::parked_in_ram(const uint8_t* host, uint64_t bytes) const {
    for (const Parked& r : parked)   // (its cells [ncard, from) and [upto, held) in the buffer)
        if (r.host == host) return kv_bytes((r.from - r.ncard) + (r.held - r.upto));
    return bytes;
}

bool Engine::kv_plain(int64_t cells, int64_t held, uint8_t* host, bool to_host) {
    const size_t mine = (size_t) held * cell_bytes;
    if (cards.empty()) {
        const size_t w = (size_t) cells * cell_bytes;
        if (!to_host && !ensure(cells)) return false;
        bool ok = true;
        for (Visit& V : visits) {
            if (V.cells.ring) continue;
            const bool there = on_sat((int) (&V - visits.data()));   // (a split: the visit's cells are its card's)
            const OnDevice dv(there ? sat->dev : -1);
            const cudaStream_t s_ = there ? sat->st : st;
            for (uint8_t* d : {V.cells.k, V.cells.v}) {
                if (w > 0)
                    ok = ok && soft(to_host ? cudaMemcpyAsync(host, d, w, cudaMemcpyDeviceToHost, s_)
                                            : cudaMemcpyAsync(d, host, w, cudaMemcpyHostToDevice, s_));
                host += mine;
            }
            if (there) ok = soft(cudaStreamSynchronize(s_)) && ok;
        }
        return soft(cudaStreamSynchronize(st)) && ok;
    }
    // with cell cards.  Out: each unit from the card that holds it, the rest from the layers' cards.  In: a unit at
    // a time through those as a sequence that grows (ensure moves what they have no room for to the cards again).
    auto array = [&](size_t vi, int side) {   // an array's place in the copy
        return host + ((size_t) full_of[vi] * 2 + (size_t) side) * mine;
    };
    auto span_jobs = [&](int64_t c0, int64_t n, bool out) {   // the full visits' cells [c0,
                                                              // c0 + n) and their places
        std::vector<Xfer> jobs;
        for (size_t vi = 0; vi < visits.size(); ++vi) {
            const Visit& V = visits[vi];
            if (V.cells.ring) continue;
            for (int side = 0; side < 2; ++side)
                jobs.push_back({home_dev(vi), home_st(vi), (side ? V.cells.v : V.cells.k) + (size_t) c0 * cell_bytes,
                                array(vi, side) + (size_t) c0 * cell_bytes, (size_t) n * cell_bytes, out});
        }
        return jobs;
    };
    homes_sync();
    if (to_host) {
        for (size_t u = 0; u < unit_card.size() && (int64_t) u * unit < cells; ++u) {
            Card& c = cards[(size_t) unit_card[u]];
            const int64_t slot = unit_slot(u);
            const size_t n = (size_t) std::min<int64_t>(unit, cells - (int64_t) u * unit) * cell_bytes;
            for (size_t vi = 0; vi < visits.size(); ++vi)
                if (!visits[vi].cells.ring)
                    for (int side = 0; side < 2; ++side)
                        card_copy(c, (size_t) full_of[vi], side, slot, array(vi, side) + (size_t) u * unit * cell_bytes,
                                  n, true);
        }
        return host_xfer(cells > lo ? span_jobs(lo, cells - lo, true) : std::vector<Xfer>{});
    }
    cards_clear();
    const int64_t was = n_pos;
    bool ok = true;
    for (int64_t c0 = 0; c0 < cells && ok; c0 += unit) {
        const int64_t n = std::min<int64_t>(unit, cells - c0);
        n_pos = c0;
        ok = ensure(c0 + n) && host_xfer(span_jobs(c0, n, false));
    }
    n_pos = ok ? cells : was;
    return ok;
}

void Engine::prof_print(const char* what) {
    if (!prof || prof_ms.empty()) return;
    double total = 0;
    for (const auto& [k, v] : prof_ms) total += v;
    std::fprintf(stderr, "lamina: %s, %.1f ms in the steps:\n", what, total);
    for (const auto& [k, v] : prof_ms)
        std::fprintf(stderr, "lamina:   %-32s %9.1f ms %5.1f%%\n", k.c_str(), v, 100.0 * v / total);
    prof_ms.clear();
}

std::string Engine::vram_free() const {
    size_t fr = 0, tot = 0;
    if (lamina::core::device_mem_info(&fr, &tot) != cudaSuccess) return "?";
    return std::to_string(fr >> 20);
}

}   // namespace lamina::inkling2
