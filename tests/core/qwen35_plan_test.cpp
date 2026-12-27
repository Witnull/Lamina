// tests/core/qwen35_plan_test.cpp - what the Qwen3.6 path plans from plain numbers (CPU only): the prompt chunk of one
// GPU (q36_plan.hpp), the growing first chunks over a layer split, and where a prompt's read keeps checkpoints
// (q36_marks.hpp).
#include "../../src/qwen35/q36_marks.hpp"
#include "../../src/qwen35/q36_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace lamina::qwen35;

int g_fail = 0;

void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}
template <class T> std::string list(const std::vector<T>& v) {
    std::string s;
    for (const T& x : v) s += (s.empty() ? "" : ", ") + std::to_string(x);
    return "{" + s + "}";
}
template <class T> void same(const std::vector<T>& got, const std::vector<T>& want, const std::string& what) {
    check(got == want, what + ": " + list(got) + (got == want ? "" : ", not " + list(want)));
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
    chunks();
    ramps();
    checkpoints();
    std::printf(g_fail == 0 ? "all ok\n" : "%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
