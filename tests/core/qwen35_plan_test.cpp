// tests/core/qwen35_plan_test.cpp - what the Qwen3.6 path plans from plain numbers (CPU only): a layer split's stages,
// the prompt chunk of one GPU, the experts a GPU holds and the growing first chunks over a layer split (q36_plan.hpp),
// and where a prompt's read keeps checkpoints (q36_marks.hpp).
#include "../../src/qwen35/q36_marks.hpp"
#include "../../src/qwen35/q36_plan.hpp"
#include "../check.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {
using namespace lamina::qwen35;

template <class T> std::string list(const std::vector<T>& v) {
    std::string s;
    for (const T& x : v) s += (s.empty() ? "" : ", ") + std::to_string(x);
    return "{" + s + "}";
}
template <class T> void same(const std::vector<T>& got, const std::vector<T>& want, const std::string& what) {
    check(got == want, what + ": " + list(got) + (got == want ? "" : ", not " + list(want)));
}

// ------------------------------------------------------------------------------------------------ a split's stages
void stages() {
    std::printf("a layer split's stages\n");
    StageBytes b;
    b.layer.assign(10, 100);
    b.kv.assign(10, 0);
    b.kv[3] = b.kv[7] = b.last_kv = 1;
    b.embd = b.embd_copy = 50;
    b.last = 80;
    using Rooms = std::vector<uint64_t>;
    using Speeds = std::vector<double>;
    const auto ends = [&](const Rooms& room, const Speeds& speed, int64_t cells = 0) {
        return stages_at(b, room, speed, cells);
    };
    check(b.total(0, 1) == 1130 && b.total(0, 2) == 1180 && b.total(10, 1) == 1160, "what the model takes");
    same(ends({1130, 1130}, {1, 1}), {10}, "one GPU that holds the model takes it alone");
    same(ends({1130, 700}, {1, 1}, 1), {5, 10}, "a cell more: two of them");
    same(ends({700, 700}, {1, 1}), {5, 10}, "as fast as each other: as many layers");
    same(ends({700, 1000}, {1, 2}), {3, 10}, "the second twice as fast: twice the layers");
    same(ends({700, 700}, {1, 2}), {5, 10}, "... as far as its room goes");
    same(ends({700, 700}, {1, 0}), {6, 10}, "a speed unknown: the first filled");
    same(ends({700, 700, 700}, {1, 1, 1}), {5, 10}, "a third GPU is left out");
    same(ends({700, 700}, {1, 1}, 200), {}, "a context they do not hold");
    same(ends({140, 1100}, {1, 1}), {}, "a GPU that holds no layer");
}

// ------------------------------------------------------------------------------------------------ one GPU's chunk
void chunks() {
    constexpr double GiB = lamina::kGiB;
    const auto chunk = [](double free_gib, double experts_gib, auto... change) {
        ChunkRoom r;
        r.free = free_gib * GiB;
        r.experts = experts_gib * GiB;
        r.kv_cell = 22528;   // eleven layers of two heads' FP16 K / V
        r.ctx = 8192;
        (change(r), ...);
        return prompt_chunk(r);
    };
    std::printf("one GPU's prompt chunk\n");
    check(chunk(23, 15) == 4096, "every expert fits with room to spare: 4096");
    check(chunk(19, 15) == 2048 && chunk(18.1, 15) == 1024 && chunk(17, 15) == 512, "less room: smaller chunks");
    check(chunk(23, 15, [](ChunkRoom& r) { r.sessions = 4; }) == 1024, "several sessions: 1024 at most");
    check(chunk(20, 15, [](ChunkRoom& r) { r.ctx = 131072; }) < chunk(20, 15), "a longer context takes the room");
    check(chunk(20, 15, [](ChunkRoom& r) { r.loan = GiB; }) == 2048, "so does a loan");
    check(chunk(20, 15, [](ChunkRoom& r) { r.reserve = GiB; }) == 2048, "and a larger reserve");
    check(chunk(23, 25) == 2048, "experts in RAM: 2048");
    check(chunk(6, 25) == 1024 && chunk(5, 25) == 512, "on a small card less, for the experts' room");
    check(chunk(23, 15, [](ChunkRoom& r) { r.placed_by_slots = true; }) == 2048, "--expert-slots leaves some in RAM");
    check(chunk(23, 15, [](ChunkRoom& r) { r.expert_vram = 10 * GiB; }) == 2048, "--expert-vram under them too");
    check(chunk(23, 15, [](ChunkRoom& r) { r.expert_vram = 16 * GiB; }) == 512, "--expert-vram over them: 512");
}

// ------------------------------------------------------------------------------------------------ a split's first ones
void ramps() {
    std::printf("the first chunks over a layer split\n");
    same(ramp_rows({10, 20}, 2048), {256, 512, 1024}, "a second stage twice as slow");
    same(ramp_rows({20, 10}, 2048), {}, "the first stage the slowest: none");
    same(ramp_rows({10, 11}, 2048), {}, "about as fast: none");
    same(ramp_rows({10, 20}, 256), {}, "chunks no larger than the first: none");
    bool fine = true;
    for (int most = 512; most <= 4096; most *= 2)
        for (float slow = 11; slow < 60; slow += 1) {
            const std::vector<int> rows = ramp_rows({8, 10, slow}, most);
            const double g = (double) (slow / 10) + 0.125;   // (rounded to a quarter)
            for (size_t i = 0; i < rows.size(); ++i) {
                fine = fine && rows[i] % kRampTile == 0 && rows[i] >= kRampFirst && rows[i] < most;
                fine = fine && (i == 0 || (rows[i] > rows[i - 1] && rows[i] <= rows[i - 1] * g));
            }
        }
    check(fine, "whole tiles that grow, by the stages' ratio at most, under the chunk's rows");
}

// ------------------------------------------------------------------------------------------------ a GPU's experts
void experts() {
    std::printf("the experts a GPU holds\n");
    constexpr size_t MiB = (size_t) 1 << 20;
    const auto plan = [](size_t free_mib, auto... change) {   // 40 layers' 256 experts of 2 MiB: 20 GiB, and MTP's
        ExpertRoom r;
        r.main.assign(40, 2 * MiB);
        r.mtp = 2 * MiB;
        r.n = 256;
        r.free = free_mib * MiB;
        r.reserve = 768 * MiB;
        r.least_reserve = 256 * MiB;
        r.main_first = true;
        (change(r), ...);
        return plan_experts(r);
    };
    const auto held = [](const ExpertPlan& p) { return std::vector<int>{p.main, p.mtp}; };
    const auto no_mtp = [](ExpertRoom& r) { r.mtp = 0; };
    const auto even = [](ExpertRoom& r) { r.main_first = false; };
    const auto slots = [](ExpertRoom& r) { r.expert_slots = 100; };
    const auto vram = [](ExpertRoom& r) { r.expert_vram = 10; };
    const auto loan = [](ExpertRoom& r) { r.loan = 2048 * MiB; };

    ExpertPlan p = plan(22000);
    check(held(p) == std::vector<int>{256, 256} && p.ram == 0 && !p.less_reserve, "room for all: every expert");
    p = plan(21500);
    check(p.main == 256 && p.mtp < 256 && p.ram > 0 && !p.less_reserve,
          "the main layers' fit: the MTP block's divided");
    p = plan(20900);
    check(p.main == 256 && p.mtp < 256 && p.less_reserve, "... with the least reserve");
    p = plan(20900, no_mtp);
    check(p.main == 256 && p.ram == 0 && p.less_reserve, "a GPU without the MTP block: nothing in RAM then");
    same(held(plan(20900, even)), {245, 245}, "the main layers' not first: the same number of each layer's");
    same(held(plan(12000)), {136, 136}, "nor where they do not fit");
    same(held(plan(12000, loan)), {111, 111}, "what a loan keeps free");
    same(held(plan(22000, loan)), {256, 256}, "... never keeps experts out that fit");
    same(held(plan(22000, slots)), {100, 100}, "--expert-slots");
    same(held(plan(22000, vram)), {124, 124}, "--expert-vram");
    p = plan(4000, slots);
    check(p.vram > 4000 * MiB, "more slots than the GPU holds: said by what they take");
    same(held(plan(300)), {0, 0}, "a card with no room holds none");
}

// ------------------------------------------------------------------------------------------------ the checkpoints
enum Token { kStart = 1, kEnd, kNewline, kSystem, kUser, kModel, kEffort, kPad, kWords = 100 };
using Ids = std::vector<int32_t>;

Ids words(int n, int seed = 0) {
    Ids t;
    for (int i = 0; i < n; ++i) t.push_back(kWords + (i * 7 + seed) % 1000);
    return t;
}
Ids operator+(Ids a, const Ids& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}
Ids message(int role, const Ids& text) { return Ids{kStart, role, kNewline} + text + Ids{kEnd, kNewline}; }
const Ids kOpened{kStart, kModel, kNewline};   // the generation prompt

struct Marks {
    std::vector<int64_t> at;
    int64_t optional = 0;
};
/// The marks of a read of `ids` from `reuse` on after the request `before`
Marks marks(const Ids& before, const Ids& ids, int64_t reuse = 0, const Pictures& imgs = {}, bool cut_end = false) {
    lamina::ChatTokens tk;
    tk.im_start = kStart;
    tk.im_end = kEnd;
    tk.image_pad = kPad;
    LastPrompt last{before, {}};
    Marks m;
    m.at = checkpoint_marks(tk, kEffort, last, ids, reuse, imgs, cut_end, m.optional);
    check(last.ids == ids, "the prompt is the next one's last");
    return m;
}

void checkpoints() {
    std::printf("where a prompt's read keeps checkpoints\n");
    const Ids system = message(kSystem, words(300)), ask = message(kUser, words(400, 1));
    const Ids first = system + ask + kOpened;
    const auto turn = (int64_t) (system.size() + ask.size()), last = (int64_t) system.size();

    Marks m = marks({}, first);
    same(m.at, {last, turn}, "a first prompt: before its last message and at the turn");
    check(m.optional == last, "the first of them where a buffer is free");

    m = marks(system + message(kUser, words(200, 5)) + kOpened, first);
    same(m.at, {last, turn}, "another first message after one system prompt: at that message's start");
    check(m.optional == 0, "which is then not optional");

    const Ids grown = system + message(kUser, words(400, 1) + words(100, 9)) + kOpened;
    m = marks(first, grown);
    const auto end = (int64_t) (grown.size() - kOpened.size()) - 2;
    same(m.at, {last, last + 3 + 400, end - 4, end + 2}, "a message that grows: where it parted, and near its end");

    m = marks(first, first, turn);
    same(m.at, {}, "read up to the turn already: none");

    m = marks({}, system + ask + message(kEffort, words(5)) + kOpened);
    same(m.at, {last, turn}, "a trailing effort turn stays out of the checkpoint");

    Ids quoted = words(400, 1);
    quoted[350] = kStart;
    m = marks({}, system + message(kUser, quoted) + kOpened);
    same(m.at, {last, turn}, "a start token in a message's text starts none");

    const Ids pads(64, kPad);
    const Ids seen = system + message(kUser, words(200) + pads + words(80)) + kOpened;
    const Pictures picture{{last + 203, 64, 0x1234}};
    m = marks(system + message(kUser, words(200) + pads + words(20, 3)) + kOpened, seen, 0, picture);
    same(m.at, {last, last + 203, last + 203 + 64 + 1, (int64_t) (seen.size() - kOpened.size())},
         "a picture the last prompt did not have: before it and behind its end token");

    m = marks({}, first + words(200), 0, {}, true);
    same(m.at, {last, turn, turn + 201}, "the end's cut: two cells before it");
    check(m.optional == 0, "and none optional");
}

}   // namespace

int main() {
    stages();
    chunks();
    experts();
    ramps();
    checkpoints();
    return finish();
}
