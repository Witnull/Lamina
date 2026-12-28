// program/flag_tables.hpp: a path's switches, texts and numbers in tables, the values taken and the ones that end the
// run; core/flag_number.hpp's numbers and seeds.  No CUDA call.
#include "../check.hpp"
#include "lamina/program/flag_tables.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {
using lamina::program::FlagTables;
using lamina::program::NumberFlag;
using lamina::program::SwitchFlag;
using lamina::program::TextFlag;

struct Options {
    bool serve = false, graphs = true, no_warmup = false;
    std::string kv = "fp16";
    int prefill = 512, drafts = 3;
    int64_t context = 0;
    double gib = -1;
    float floor = 0.5f;
};
constexpr int kDefaultRows = 4096;
constexpr SwitchFlag<Options> kSwitches[] = {
    {"serve", &Options::serve}, {"graph", &Options::graphs}, {"warmup", &Options::no_warmup, true}};
constexpr TextFlag<Options> kTexts[] = {{"--kv", &Options::kv}};
const NumberFlag<Options> kNumbers[] = {{"--prefill", &Options::prefill, kDefaultRows, 0},
                                        {"--drafts", &Options::drafts, {}, 0, 7},
                                        {"--max-context", &Options::context},
                                        {"--expert-vram", &Options::gib},
                                        {"--spec-min-p", &Options::floor}};
const FlagTables<Options> kFlags{kSwitches, kTexts, kNumbers};

/// The words read into `o`: 0, 1 at a flag of none of the tables, else the code the run ends with
int read(const std::vector<std::string>& words, Options& o) {
    try {
        for (size_t i = 0; i < words.size(); ++i)
            if (!kFlags.take(words[i], [&] { return ++i < words.size() ? words[i] : std::string(); }, o)) return 1;
    } catch (const lamina::core::Fatal& end) {
        return end.code;
    }
    return 0;
}

Options taken(const std::vector<std::string>& words) {
    Options o;
    std::string line;
    for (const std::string& w : words) line += " " + w;
    check(read(words, o) == 0, "taken:" + line);
    return o;
}

void switches() {
    Options o = taken({"--serve", "--no-graph", "--no-warmup"});
    check(o.serve && !o.graphs && o.no_warmup, "a switch, its --no- form, a negative one");
    o = taken({"--serve", "--no-serve", "--no-graph", "--graph", "--no-warmup", "--warmup"});
    check(!o.serve && o.graphs && !o.no_warmup, "the later form wins");
    check(read({"--unknown"}, o) == 1 && read({"serve"}, o) == 1 && read({"-serve"}, o) == 1, "another flag is left");
}

void numbers() {
    Options o = taken({"--prefill", "2048", "--max-context", "5000000000", "--expert-vram", "7.5", "--spec-min-p",
                       "0.25", "--kv", "q8_0"});
    check(o.prefill == 2048 && o.context == 5000000000 && o.gib == 7.5 && o.floor == 0.25f && o.kv == "q8_0",
          "each into its option");
    check(taken({"--prefill", "auto"}).prefill == kDefaultRows, "auto is the table's value, not 0");
    check(taken({"--prefill", "-4"}).prefill == 0 && taken({"--drafts", "12"}).drafts == 7,
          "a value past its bounds brought within them");
    for (const char* bad : {"", "auto", "12k", "1.5", "3,4", "1e30", "nan"})
        check(read({"--max-context", bad}, o) == 2, std::string("no whole number: '") + bad + "'");
    check(read({"--expert-vram", "lots"}, o) == 2 && read({"--prefill", "5000000000"}, o) == 2,
          "no number, or past int");
}

void seeds() {
    check(lamina::core::flag_seed("--seed", "18446744073709551615") == 18446744073709551615ull, "all 64 bits");
    for (const char* bad : {"", "x", "18446744073709551616"}) {
        bool ended = false;
        try {
            (void) lamina::core::flag_seed("--seed", bad);
        } catch (const lamina::core::Fatal&) {
            ended = true;
        }
        check(ended, std::string("no seed: '") + bad + "'");
    }
}
}   // namespace

int main() {
    switches();
    numbers();
    seeds();
    return finish();
}
