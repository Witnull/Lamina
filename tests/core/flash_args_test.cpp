// program/flash_args.hpp: Flash-Next's command line into its options: switches and their --no- forms, numbers with
// their "auto" and bounds, lists, what a later flag takes from an earlier one, and the lines refused.  No CUDA call.
#include "flash_args.hpp"
#include "lamina/program/engine.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

using lamina::program::Options;

int g_fail = 0;
void check(bool ok, const std::string& what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++g_fail;
}

/// The words after the program's name into `o`: the parser's code
int parse(std::vector<std::string> words, Options& o) {
    words.insert(words.begin(), "lamina-engine");
    std::vector<char*> argv;
    for (std::string& w : words) argv.push_back(w.data());
    bool help = false;
    return lamina::program::parse_options((int) argv.size(), argv.data(), o, help, false);
}

Options parsed(const std::vector<std::string>& words) {
    Options o;
    std::string line;
    for (const std::string& w : words) line += " " + w;
    check(parse(words, o) == 0, "taken:" + line);
    return o;
}

void refused(const std::vector<std::string>& words) {
    Options o;
    std::string line;
    for (const std::string& w : words) line += " " + w;
    check(parse(words, o) == 2, "refused:" + line);
}

void values() {
    Options o =
        parsed({"--serve", "--native", "m.gguf", "--max-context", "65536", "--spec", "3", "--temperature", "0.7",
                "--seed", "18446744073709551615", "--kv", "int8", "--prefill", "8192", "--adapt-decay", "0.5"});
    check(o.serve && o.native_preset == "m.gguf" && o.max_context == 65536 && !o.max_context_fit && o.spec == 3 &&
              o.temperature == 0.7 && o.seed == 18446744073709551615ull && o.kv == "int8" && o.prefill_chunk == 8192 &&
              o.adapt_decay == 0.5f,
          "each into its option");
    check(o.expert_profile == "builtin" && o.stop_eos, "--serve's own: the built-in profile, a stop at the end token");
    o = parsed({"--serve", "--max-context", "auto", "--expert-cache", "auto", "--prefill", "auto", "--pcie-frac",
                "auto", "--head-split", "auto", "--feed-max", "auto", "--vram-reserve-mib", "auto"});
    check(o.max_context == 262144 && o.max_context_fit && o.expert_cache == -1 && o.prefill_chunk == 16384 &&
              o.pcie_frac == -1.0 && o.head_split == -1.0 && o.feed_max == -1 && o.vram_reserve_mib == -1,
          "auto");
    o = parsed({"--serve", "--pcie-frac", "1.5", "--head-split", "-3", "--feed-max", "-2", "--spec-lookup", "-1",
                "--vram-reserve-mib", "-700"});
    check(o.pcie_frac == 1.0 && o.head_split == 0.0 && o.feed_max == 0 && o.spec_lookup == 0 &&
              o.vram_reserve_mib == -1,
          "a value past its bounds brought within them");
    o = parsed({"--serve", "--second-gpu-gib", "20, 0", "--prompt-split", "22,34", "--clocks-lead", "off",
                "--clocks-hold", "2s", "--tier-min", "3M", "--second-gpu-clocks", "2900-3090/0,0"});
    check(o.second_gpu_gib == std::vector<double>{20, 0} && o.prompt_split == 22 && o.prompt_split2 == 34 &&
              o.clocks_lead == -1.0 && o.clocks_hold == 2.0 && o.second_gpu_min_mb == 3.0 &&
              o.second_gpu_clocks == std::vector<std::string>{"2900-3090/0", "0"},
          "lists, times and sizes");
}

void switches() {
    Options o = parsed({"--serve", "--no-warmup", "--arena-place", "--no-prompt-offload", "--no-kv-grow", "--no-mtp"});
    check(o.no_warmup && o.arena_place && o.prompt_offload == Options::PromptOffload::Main && !o.kv_grow &&
              o.no_kv_grow && o.no_mtp,
          "a switch and its --no- form");
    o = parsed(
        {"--serve", "--no-warmup", "--warmup", "--arena-place", "--no-arena-place", "--no-kv-grow", "--kv-grow"});
    check(!o.no_warmup && !o.arena_place && o.kv_grow && !o.no_kv_grow, "the later one wins");
}

void cards() {
    Options o = parsed({"--serve", "--gpu", "0,cache=900,reserve=1G", "--gpu", "1,cache=20G", "--main-gpu", "2"});
    check(o.main_gpu_name == "2" && o.expert_cache == 900 && o.vram_reserve_mib == 1024 &&
              o.tier_names == std::vector<std::string>{"1"},
          "a later --main-gpu takes the first card's place, its settings stay");
    o = parsed({"--serve", "--main-gpu", "2", "--second-gpu", "3,-1", "--gpu", "0"});
    check(o.main_gpu_name == "0" && o.tier_names.empty(), "a later --gpu takes the older flags' place");
}

void refusals() {
    for (const char* flag : {"--max-context", "--spec", "--temperature", "--seed", "--prompt-split", "--second-gpu-gib",
                             "--tier-min", "--tokens", "--eos-ids"})
        refused({"--serve", flag, "4x"});
    refused({"--serve", "--top-k", "1.5"});
    refused({"--serve", "--spec", "3000000000"});
    refused({"--serve", "--top-k", "auto"});
    refused({"--serve", "--max-context"});
    refused({"--serve", "--max-contxt", "4096"});
    refused({"--serve", "--kv", "int4"});
    refused({"--serve", "--adapt-decay", "1"});
    refused({"--serve", "--lora", "a.gguf"});
    refused({"--serve", "--prompt-split", "1,2,3"});
    refused({"--tokens", "1,2", "--tokens", "3"});
    refused({"--native", "m.gguf"});   // generate mode without tokens
}

}   // namespace

int main() {
    values();
    switches();
    cards();
    refusals();
    check(std::string(lamina::program::option_default("--spec")) == "4", "an option's default as text");
    std::printf(g_fail ? "flash_args_test: FAILED: %d\n" : "flash_args_test: all passed\n", g_fail);
    return g_fail ? 1 : 0;
}
