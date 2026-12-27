// program/gpu_cards.hpp: --gpu's cards (the name, then key=value settings) and the units of sizes and times, what each
// accepts and refuses, and the text a card reads back as; program/card_flags.hpp: the cards as the model paths' flags.
// CPU only.
#include "lamina/program/card_flags.hpp"
#include "lamina/program/gpu_cards.hpp"

#include <cstdio>
#include <string>

namespace {
int fails = 0;
void check(bool ok, const std::string& what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++fails;
    }
}

uint64_t size_of(const char* s) {
    uint64_t b = 0;
    std::string e;
    check(lamina::program::parse_size(s, b, e), std::string("size ") + s + ": " + e);
    return b;
}
bool size_refused(const char* s) {
    uint64_t b = 0;
    std::string e;
    return !lamina::program::parse_size(s, b, e) && !e.empty();
}
double seconds_of(const char* s) {
    double v = 0.0;
    std::string e;
    check(lamina::program::parse_seconds(s, v, e), std::string("time ") + s + ": " + e);
    return v;
}
bool time_refused(const char* s) {
    double v = 0.0;
    std::string e;
    return !lamina::program::parse_seconds(s, v, e) && !e.empty();
}
lamina::program::GpuCard card_of(const char* s) {
    lamina::program::GpuCard c;
    std::string e;
    check(lamina::program::parse_gpu_card(s, c, e), std::string("card ") + s + ": " + e);
    return c;
}
std::string card_refused(const char* s) {
    lamina::program::GpuCard c;
    std::string e;
    check(!lamina::program::parse_gpu_card(s, c, e), std::string("card ") + s + " accepted");
    return e;
}

/// The flags `make` gives GPUs 0, 1, ... for these cards, "--flag value ..." (refused: "!" and why)
template <class Make> std::string flags_of(Make make, const std::vector<const char*>& cards) {
    std::vector<lamina::program::CardGpu> gpus;
    for (const char* c : cards) gpus.push_back({(int) gpus.size(), card_of(c)});
    std::vector<lamina::program::PathFlag> flags;
    std::string err, out;
    if (!make(gpus, flags, err)) return "!" + err;
    for (const auto& f : flags) out += (out.empty() ? "" : " ") + f.flag + " " + f.value;
    return out;
}
/// The settings `none` says a path has no use for
template <class None> std::string left_of(None none, const std::vector<const char*>& cards) {
    std::vector<lamina::program::GpuCard> of;
    for (const char* c : cards) of.push_back(card_of(c));
    return none(of);
}
void same(const std::string& got, const std::string& want) { check(got == want, "'" + got + "', not '" + want + "'"); }

void path_flags() {
    using namespace lamina::program;
    // a layer split: more than one GPU named, a reserve or clocks where a card gives one ("-" and "0": none)
    same(flags_of(stage_flags, {"A"}), "");
    same(flags_of(stage_flags, {"A,reserve=1G"}), "--stage-reserve-mib 1024");
    same(flags_of(stage_flags, {"A", "B,reserve=4G", "C,clocks=1800-2100/9501"}),
         "--stage-gpus 0,1,2 --stage-reserve-mib -,4096,- --stage-clocks 0,0,1800-2100/9501");
    same(flags_of(stage_flags, {"A,clocks=0", "B"}), "--stage-gpus 0,1");
    same(flags_of(stage_flags_no_clocks, {"A", "B,clocks=1800-2100/9501"}), "--stage-gpus 0,1");
    same(left_of(stage_unused, {"A,reserve=1G,clocks=0", "B,cache=6G,reserve=1G"}), "B,cache=6G");
    same(left_of(stage_unused_no_clocks, {"A,reserve=1G", "B,clocks=0"}), "B,clocks=0");
    // expert tiers: the order alone
    same(flags_of(tier_flags, {"A"}), "");
    same(flags_of(tier_flags, {"A", "B", "C"}), "--tier-gpus 1,2");
    same(left_of(tier_unused, {"A,reserve=4G", "B", "C,sleep=55us"}), "A,reserve=4G; C,sleep=55us");
    // Inkling 2: the main card's settings, the split's card, the experts' and the cells'
    same(flags_of(inkling2_flags, {"A"}), "");
    same(flags_of(inkling2_flags, {"A,cache=6G,reserve=1G,clocks=1395-2100/9751", "B,layers=6-17,reserve=4G"}),
         "--expert-cache 6G --vram-reserve-mib 1024 --main-gpu-clocks 1395-2100/9751 --layer-split 1:6-17 "
         "--layer-split-reserve-mib 4096");
    same(flags_of(inkling2_flags, {"A", "B,reserve=4G", "C,cache=auto", "D,clocks=1800-2100/9501"}),
         "--expert-gpu 2 --cell-gpus 1,3 --cell-gpu-clocks 0,1800-2100/9501 --cell-gpu-reserve-mib 4096,-");
    check(flags_of(inkling2_flags, {"A", "B,layers=1-2", "C,layers=3-4"}).starts_with("!one card takes layers="),
          "two cards with layers=");
    check(flags_of(inkling2_flags, {"A", "B,cache=auto", "C,cache=auto"}).starts_with("!one card takes cache="),
          "two cards with cache=");
    same(left_of(inkling2_unused, {"A,cache=9000,layers=1-2", "B,cache=6G,reserve=1G", "C,layers=6-17,clocks=0",
                                   "D,reserve=4G,prefetch=0"}),
         "A,cache=9000,layers=1-2; B,reserve=1G; D,prefetch=0");
}
}   // namespace

int main() {
    using lamina::program::gpu_card_text;
    path_flags();
    // sizes: binary units, with or without i and B, any case, fractions; 0 alone
    check(size_of("8G") == 8ull << 30, "8G");
    check(size_of("8GiB") == 8ull << 30 && size_of("8gb") == 8ull << 30 && size_of(" 8 g ") == 8ull << 30,
          "8 GiB forms");
    check(size_of("700M") == 700ull << 20, "700M");
    check(size_of("1.5G") == 1536ull << 20, "1.5G");
    check(size_of("512K") == 512ull << 10 && size_of("2T") == 2ull << 40 && size_of("4096B") == 4096, "K, T, B");
    check(size_of("0") == 0, "0 alone");
    check(size_refused("8") && size_refused("700") && size_refused("-1G") && size_refused("8X") && size_refused("G") &&
              size_refused(""),
          "sizes without a unit, negative or malformed");
    check(lamina::program::size_text(8ull << 30) == "8G" && lamina::program::size_text(700ull << 20) == "700M" &&
              lamina::program::size_text(1536ull << 20) == "1536M" && lamina::program::size_text(4097) == "4097B" &&
              lamina::program::size_text(0) == "0",
          "size_text");
    // times
    check(seconds_of("55us") == 55e-6 && seconds_of("1.5ms") == 1.5e-3 && seconds_of("1s") == 1.0 &&
              seconds_of("0") == 0.0,
          "times");
    check(time_refused("1") && time_refused("55") && time_refused("1h") && time_refused("-1s"), "times refused");
    check(lamina::program::seconds_text(55e-6) == "55us" && lamina::program::seconds_text(1.0) == "1s" &&
              lamina::program::seconds_text(0.25) == "250ms",
          "seconds_text");
    // a card: the name alone, or with its settings
    {
        const auto c = card_of("RTX 5070 Ti");
        check(c.name == "RTX 5070 Ti" && !c.has_cache() && !c.reserve && !c.has_vram_only() && !c.clocks && !c.sleep,
              "a name alone");
    }
    {
        const auto c = card_of(" GPU-f26e9ba6 , clocks=1395-2100/9751, sleep=55us,vram-only=8G ,reserve=512M");
        check(c.name == "GPU-f26e9ba6" && c.clocks == "1395-2100/9751" && c.sleep && *c.sleep == 55e-6 &&
                  c.vram_only == 8ull << 30 && c.reserve == 512ull << 20,
              "a tier's settings");
        check(gpu_card_text(c) == "GPU-f26e9ba6,reserve=512M,vram-only=8G,clocks=1395-2100/9751,sleep=55us",
              "its text: " + gpu_card_text(c));
    }
    check(card_of("0,cache=auto").cache_auto && card_of("0,cache=9000").cache_slots == 9000 &&
              card_of("0,cache=16G").cache_bytes == 16ull << 30,
          "cache: auto, slots, a size");
    check(card_of("auto,vram-only=auto").vram_only_auto && card_of("10:00.0,prefetch=0").prefetch == 0ull,
          "auto names, vram-only=auto, prefetch=0, a bus id");
    check(card_of("RTX 3090,").name == "RTX 3090", "a trailing comma");
    // refused: no name, unknown, repeated or valueless keys, values without units
    check(!card_refused("").empty() && !card_refused(",cache=auto").empty() && !card_refused("cache=auto").empty(),
          "no name");
    check(card_refused("0,speed=fast").find("not a card's setting") != std::string::npos, "an unknown key");
    check(card_refused("0,reserve=1G,reserve=2G").find("twice") != std::string::npos, "a key twice");
    check(!card_refused("0,reserve").empty() && !card_refused("0,reserve=").empty(), "a key without its value");
    check(card_refused("0,reserve=700").find("unit") != std::string::npos, "a size without its unit");
    check(card_refused("0,sleep=55").find("unit") != std::string::npos, "a time without its unit");
    check(!card_refused("0,clocks=fast").empty() && !card_refused("0,vram-only=lots").empty(), "malformed values");
    // the family switch's lists: whole numbers, and MiB with "-" (or nothing) for a card's default
    {
        std::vector<int> v;
        std::string e;
        check(lamina::program::parse_number_list("0,1", v, e) && v == std::vector<int>{0, 1}, "0,1");
        check(lamina::program::parse_number_list(" 3 , 40 ", v, e) && v == std::vector<int>{3, 40}, "spaces");
        check(lamina::program::parse_number_list("", v, e) && v.empty(), "an empty list");
        for (const char* bad : {"1,x", "-1", "1,", "1.5", "1234567890"})
            check(!lamina::program::parse_number_list(bad, v, e) && !e.empty(), std::string("numbers ") + bad);
        std::vector<std::optional<uint64_t>> m;
        check(lamina::program::parse_mib_list("700,-,", m, e) && m.size() == 3 && m[0] == (700ull << 20) && !m[1] &&
                  !m[2],
              "700,-,");
        check(lamina::program::parse_mib_list("", m, e) && m.empty(), "no MiB");
        for (const char* bad : {"7G", "-5", "1,a", "1234567890123"})
            check(!lamina::program::parse_mib_list(bad, m, e) && !e.empty(), std::string("MiB ") + bad);
    }
    {   // --stage-clocks: a card's spec an item, "0", "-" or nothing none
        const std::vector<std::string> c = lamina::program::clocks_list("1800-2100/9501, 0,-,,2600-2900/14001");
        check(c == std::vector<std::string>{"1800-2100/9501", "", "", "", "2600-2900/14001"}, "clocks list");
        check(lamina::program::clocks_list("").empty(), "no clocks");
    }
    if (fails == 0) std::printf("gpu_cards_test: all passed\n");
    return fails == 0 ? 0 : 1;
}
