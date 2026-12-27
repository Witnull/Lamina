// src/program/prompt_path.cpp - the batched prompt path on the start's GPUs, a part's chunk and buffers, and its lent
// slots given back (prompt_path.hpp).
#include "lamina/core/cuda_host.hpp"
#include "lamina/core/device_memory.hpp"
#include "lamina/kernels/qsa.hpp"
#include "lamina/kernels/qsa_select.hpp"
#include "lamina/platform/units.hpp"

#include "lamina/program/prompt_plan.hpp"
#include "prompt_path.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <new>

namespace lamina::program {
namespace {

using Clock = std::chrono::steady_clock;

}   // namespace

/// The experts a layer streams, in the order they are copied ahead: the profile's of it, then the others by id
static std::vector<int32_t> copy_order(const std::vector<std::pair<int32_t, int32_t>>& profile, int64_t n_layers,
                                       int64_t n_expert) {
    const size_t ne = (size_t) n_expert;
    std::vector<int32_t> order((size_t) n_layers * ne);
    std::vector<size_t> at((size_t) n_layers, 0);
    std::vector<uint8_t> seen(order.size(), 0);
    for (const auto& [l, x] : profile)
        if (!seen[(size_t) l * ne + (size_t) x]) {
            seen[(size_t) l * ne + (size_t) x] = 1;
            order[(size_t) l * ne + at[(size_t) l]++] = x;
        }
    for (size_t l = 0; l < (size_t) n_layers; ++l)
        for (size_t x = 0; x < ne; ++x)
            if (!seen[l * ne + x]) order[l * ne + at[l]++] = (int32_t) x;
    return order;
}

bool PromptPath::setup(const Options& o, const Resolved& rv, const Inputs& in, std::string& e) {
    o_ = &o;
    rv_ = &rv;
    src_ = in.src;
    adapt_[0] = in.main.adapt;
    adapt_[1] = in.tiers[0].adapt;
    adapt_[2] = in.tiers[1].adapt;
    const lamina::core::ModelGeometry& g = *in.g;
    const std::vector<int32_t>&host_res = *in.main.res, &host_res2 = *in.tiers[0].res;
    const bool off = rv.second_gpu >= 0 && !rv.no_prompt_offload;
    prefill.set_transfer(rv.transfer_for(rv.main_gpu));
    offload.set_transfer(rv.transfer_for(rv.second_gpu));
    buf.offload_mid.set_transfer(rv.transfer_for(rv.second_gpu));
    if (off && !offload.init(rv.second_gpu, rv.main_gpu, nullptr, src_, in.tiers[0].cache,
                             host_res2.empty() ? nullptr : host_res2.data(), g.n_expert, rv.prefill_chunk, true, e))
        return false;
    if (!prefill.init(*in.wt, *in.embed, g, *in.ss, src_, rv.expert_cache > 0 ? in.main.cache : nullptr,
                      host_res.empty() ? nullptr : host_res.data(), rv.prefill_chunk, in.stream,
                      off ? &offload : nullptr, e))
        return false;
    if (!in.profile->empty()) {
        std::vector<int32_t> order = copy_order(*in.profile, g.n_layers, g.n_expert);
        split.set_order(order);   // (kept for its stages, which init makes)
        prefill.set_order(std::move(order));
    }
    if (off) {   // --prompt-shift (without a profile the order is by id)
        prefill.set_shift(o.prompt_shift);
        offload.set_shift(o.prompt_shift);
    }
    buf.prefill = &prefill;
    buf.offload = off ? &offload : nullptr;
    if (off && rv.prompt_tiers >= 2 && in.n_tiers >= 2) start_helper(in);
    if (off && rv.prompt_split > 0)
        if (std::string why; !start_split(in, why))
            std::fprintf(stderr, "lamina: --prompt-split off: %s\n", why.c_str());
    buf.g = &g;
    buf.lay = in.lay;
    buf.ss = in.ss;
    const auto lends = [&](SlotLoan& loan, const Home& home, int device) {
        loan.cache = home.cache;
        loan.res = home.res;
        loan.device = device;
        loan.main_device = rv.main_gpu;
        loan.keep = (int64_t) home.pins->size();
    };
    if (in.d_res != nullptr) {
        lends(buf.loan, in.main, rv.main_gpu);
        buf.loan.d_res = in.d_res;
    }
    if (off) lends(buf.loan2, in.tiers[0], rv.second_gpu);
    if (buf.help || buf.mid) lends(buf.loan3, in.tiers[1], rv.tier_gpus[1]);
    if (buf.help) place_helper();
    return buf.init(rv.prefill_chunk, rv.prefill_borrow, e) && pins_fit(in, off, e);
}

void PromptPath::start_helper(const Inputs& in) {
    std::string he;
    if (buf.helper.init(rv_->tier_gpus[1], rv_->main_gpu, nullptr, src_, in.tiers[1].cache, in.tiers[1].res->data(),
                        in.g->n_expert, rv_->prefill_chunk, false, he)) {
        buf.help = true;
        prefill.set_helpers({&buf.helper});
    } else {
        std::fprintf(stderr, "lamina: --prompt-tiers: the %s GPU's share of prompts is off: %s\n", kTierName[1],
                     he.c_str());
        buf.helper = lamina::prefill::ExpertRunner();
    }
}

void PromptPath::place_helper() {
    size_t free_b = 0, total_b = 0;
    {
        const lamina::core::OnDevice on(rv_->tier_gpus[1]);
        lamina::core::device_mem_info(&free_b, &total_b);
    }
    constexpr uint64_t kReserve = 512ull << 20;
    const uint64_t need = buf.helper_bytes(rv_->prefill_chunk);
    buf.own3 = free_b >= need + kReserve;
    std::fprintf(stderr,
                 "lamina: --prompt-tiers: the %s GPU computes the experts it holds for the main GPU's layers of a "
                 "prompt%s, %.2f GiB of buffers %s\n",
                 kTierName[1], buf.mid ? " that runs unsplit" : "", (double) need / kGiB,
                 buf.own3 ? "of its own" : "in its cache's last slots");
}

bool PromptPath::stage_ready(const Inputs& in, int dev, std::string& why) {
    // the vision path: a later stage's rope kernels read the image positions from their GPU's copy of the table, set
    // before any graph there captures one
    if (!in.mrope->empty() && !in.mrope->on(dev) && !in.mrope->add(dev, *in.mrope_host)) {
        why = "no VRAM for the image position table on a stage's GPU";
        return false;
    }
    // its QSA layers select their cells on its GPU, whose shared memory may hold fewer than the main GPU's
    const lamina::core::OnDevice on(dev);
    if (!on.ok) {
        why = lamina::core::device_refused(dev);
        return false;
    }
    const int64_t cells = lamina::kernels::qsa_select_max_cells(lamina::kernels::qsa_shapes(*in.g));
    if (cells < rv_->max_context)
        why = "GPU " + std::to_string(dev) + "'s QSA selection takes " + std::to_string(cells) +
              " cells, fewer than --max-context's " + std::to_string(rv_->max_context);
    return why.empty();
}

bool PromptPath::start_split(const Inputs& in, std::string& why) {
    const auto began = Clock::now();
    // three stages with a later layer and a tier after the first: that tier's GPU runs the middle layers.  Without that
    // tier (a card left out at the start), two stages split halfway between the two layers: the middle stage's layers
    // go to its neighbours
    const int64_t first = rv_->prompt_split, second = o_->prompt_split2;
    const bool ordered = second > first, three = ordered && in.n_tiers >= 2;
    const int64_t split_at = ordered && !three ? (first + second) / 2 : first;
    if (second > 0 && !three)
        std::fprintf(stderr, "lamina: --prompt-split %lld,%lld: %s: two stages, split at %lld\n", (long long) first,
                     (long long) second,
                     ordered ? "no GPU tier after the first" : "the second layer is not after the first",
                     (long long) split_at);
    if ((three && !stage_ready(in, rv_->tier_gpus[1], why)) || !stage_ready(in, rv_->second_gpu, why)) return false;
    lamina::core::ExpertCache* const cache2 = in.tiers[0].cache;
    const int32_t* const res2 = in.tiers[0].res->empty() ? nullptr : in.tiers[0].res->data();
    std::vector<lamina::prefill::PromptSplit::Stage> stages;
    if (three) {
        // the middle stage's missing experts: a runner of the second GPU's, driven from that stage's thread
        if (!buf.offload_mid.init(rv_->second_gpu, rv_->tier_gpus[1], nullptr, src_, cache2, res2, in.g->n_expert,
                                  rv_->prefill_chunk, true, why))
            return false;
        stages.push_back({first, rv_->tier_gpus[1], in.tiers[1].cache, in.tiers[1].res->data(), &buf.offload_mid,
                          rv_->transfer_for(rv_->tier_gpus[1])});
    }
    stages.push_back(
        {three ? second : split_at, rv_->second_gpu, cache2, res2, nullptr, rv_->transfer_for(rv_->second_gpu)});
    if (!split.init(prefill, *in.wt, *in.g, *in.ss, rv_->mtp.empty() ? nullptr : in.mtp, stages, rv_->main_gpu, src_,
                    rv_->prefill_chunk, why))
        return false;
    buf.split = &split;
    buf.mid = three;
    const auto last = (long long) in.g->n_layers - 1;
    std::string runs;
    if (three)
        runs = std::string("the ") + kTierName[1] + " GPU runs layers " + std::to_string(split.at(0)) + "-" +
               std::to_string(split.at(1) - 1) + " of a prompt's chunks and the second GPU layers " +
               std::to_string(split.at(1)) + "-" + std::to_string(last);
    else
        runs = "the second GPU runs layers " + std::to_string(split.at()) + "-" + std::to_string(last) +
               " of a prompt's chunks";
    std::fprintf(
        stderr, "lamina: --prompt-split: %s, their %.0f MiB of weights copied from this GPU at each prompt (%.0f ms)\n",
        runs.c_str(), (double) split.weight_bytes / kMiB,
        std::chrono::duration<double, std::milli>(Clock::now() - began).count());
    return true;
}

bool PromptPath::pins_fit(const Inputs& in, bool off, std::string& e) const {
    const std::vector<std::pair<int32_t, int32_t>>&pin1 = *in.main.pins, &pins2 = *in.tiers[0].pins,
                                         &pins3 = *in.tiers[1].pins;
    if (pin1.empty() && pins2.empty() && pins3.empty()) return true;
    if (!pins2.empty() && !off) {   // the main GPU's share would stream them from RAM
        e = "the second GPU's vram-only experts need the prompt path's share there";
        return false;
    }
    if (!pins3.empty() && !buf.help) {   // the main GPU's stage would stream them to the second GPU
        e = std::string("the ") + kTierName[1] +
            " GPU's vram-only experts need its share of prompts "
            "(--prompt-tiers 2), which is off";
        return false;
    }
    // Fixed buffers must fit above pinned experts. Optional prefetch is clipped to the lendable slots.
    auto check = [&](bool lent, lamina::core::ExpertCache& cache, int64_t keep, uint64_t worst, const char* gpu,
                     const char* flag) {
        SlotLoan probe;
        probe.cache = &cache;
        probe.keep = keep;
        if (lent && probe.plan(worst)) return true;
        const double left = (double) (cache.bytes() - (int64_t) probe.offset(keep)) / kGiB;
        char text[400];
        std::snprintf(text, sizeof text,
                      "the prompt path needs %.2f GiB of the %s cache above its pinned experts, "
                      "which leave %.2f GiB: lower %s by %.2f",
                      (double) worst / kGiB, gpu, left, flag, (double) worst / kGiB - left + 0.05);
        e = text;
        return false;
    };
    if (rv_->prefill_borrow && !pin1.empty() &&
        !check(buf.lend, *in.main.cache, (int64_t) pin1.size(),
               lamina::prefill::Prefill::bytes_needed(*in.g, *in.lay, *in.ss, rv_->prefill_chunk, off), "main GPU's",
               "its vram-only"))
        return false;
    if (rv_->prefill_borrow && !pins2.empty() &&
        !check(buf.lend2, *in.tiers[0].cache, (int64_t) pins2.size(),
               lamina::prefill::ExpertRunner::bytes_needed(*in.lay, rv_->prefill_chunk, in.g->n_expert, true, true),
               "second GPU's", "its vram-only"))
        return false;
    return true;
}

bool PromptPath::take_for(int64_t part, int64_t end, std::string& err, int64_t most) {
    const Options& o = *o_;
    const Resolved& rv = *rv_;
    const bool stages = buf.split != nullptr && most == 0;
    halves = stages && o.prompt_split_from > 0 && part <= rv.prefill_chunk && part >= o.prompt_split_from;
    chunk = halves ? half_chunk(part) : prompt_chunk(part, rv.prefill_chunk, buf.offload != nullptr);
    if (most > 0) chunk = std::min(chunk, most);
    split_try = stages && (part > rv.prefill_chunk || halves);
    buf.use_helper(!(split_try && buf.mid));   // (that tier runs a stage of its own then)
    std::vector<uint64_t> split_need;
    for (int st = 0; split_try && st < split.stages(); ++st) split_need.push_back(split.bytes_for(st, chunk, end));
    if (!buf.take(chunk, err, split_need)) return false;
    if (halves && !split_on()) {   // one chunk then, as without the switch (the loans grow to its size)
        chunk = part;
        if (!buf.take(chunk, err)) return false;
    }
    return true;
}

bool PromptPath::give_back(std::string& err) {
    return through_tiers() ? buf.give_back_tiers(
                                 adapt_[0], adapt_[1], adapt_[2], &prefill.routed(), *src_,
                                 [this](int dev) { return rv_->transfer_for(dev).gbps; }, err)
                           : buf.give_back(*src_, err);
}

}   // namespace lamina::program
