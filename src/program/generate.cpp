// src/program/generate.cpp - the engine's run (`lamina-engine`): the family switch (another model family's file
// goes to its own path), Flash-Next's command line into its options, then the engine's start (flash_engine.hpp)
// and one of its two modes, the persistent loop of --serve (serve_loop.hpp) or the generate mode (generate_mode.hpp).

#include "family_switch.hpp"
#include "flash_args.hpp"
#include "flash_engine.hpp"
#include "flash_options.hpp"
#include "generate_mode.hpp"
#include "lamina/core/cuda_fault.hpp"
#include "lamina/core/peer_link.hpp"
#include "lamina/platform/env.hpp"
#include "lamina/program/engine.hpp"
#include "lamina/program/serve_io.hpp"
#include "serve_loop.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

/// --p2p taken out of the line (into `line`, argc and argv pointing at it) and read; with `start`, its rules (the last
/// --p2p's, "auto" where the line has none) given to core::PeerLinks: the GPUs' peer access, one setting per pair for
/// every path of this start, whatever an earlier line of the process set.  0, else 2 with the reason said.
int take_p2p(int& argc, char**& argv, std::vector<char*>& line, bool start) {
    line.assign(argv, argv + argc);
    std::string text = "auto";
    for (size_t i = 1; i < line.size();) {
        const std::string a = line[i];
        if (a == "--p2p") {
            if (i + 1 >= line.size()) {
                std::fprintf(stderr, "lamina: --p2p needs a value: auto, off or rules (CARD+CARD=MODE, ...)\n");
                return 2;
            }
            text = line[i + 1];
            std::vector<lamina::core::PeerRule> rules;
            if (std::string err; !lamina::core::parse_peer_rules(text, rules, err)) {
                std::fprintf(stderr, "lamina: --p2p %s\n", err.c_str());
                return 2;
            }
            line.erase(line.begin() + (std::ptrdiff_t) i, line.begin() + (std::ptrdiff_t) i + 2);
            continue;
        }
        ++i;
    }
    if (std::string err; start && !lamina::core::PeerLinks::get().configure(text, err)) {
        std::fprintf(stderr, "lamina: --p2p %s\n", err.c_str());
        return 2;
    }
    argc = (int) line.size();
    line.push_back(nullptr);
    argv = line.data();
    return 0;
}

}   // namespace

int lamina::program::check_args(int argc, char** argv) {
    std::vector<char*> line;
    if (const int rc = take_p2p(argc, argv, line, false); rc != 0) return rc;
    if (const int rc = family_check(argc, argv); rc != kOwnFile) return rc;
    Options o;
    bool help = false;
    return parse_options(argc, argv, o, help, false);
}

namespace lamina::program {
/// run()'s body: the family switch, then Qwen3.8-Flash-Next's engine
int run_paths(int argc, char** argv);
}   // namespace lamina::program

namespace {
bool g_fault_serving = false;   // the run is a --serve loop: a fault is a FAULT line too
/// A CUDA fault's hand-on, after the clock locks: said on stderr and to the serve loop's reader (lamina gives the
/// engine up: no new engine in its process); a standalone engine ends here, as destructors run on the lost context
/// could wait for ever
void hand_on_fault(const std::string& what) {
    std::fprintf(stderr, "lamina: a CUDA fault (%s): CUDA cannot be used again in this process\n", what.c_str());
    std::fflush(stderr);
    if (g_fault_serving) lamina::program::serve_print("FAULT %s\n", what.c_str());
    if (!lamina::program::serve_io().in_process) {
        std::fflush(nullptr);
        std::_Exit(lamina::core::kCudaFault);
    }
}
}   // namespace

int lamina::program::run(int argc, char** argv) {
    g_fault_serving = false;
    for (int i = 1; i < argc; ++i) g_fault_serving = g_fault_serving || std::strcmp(argv[i], "--serve") == 0;
    lamina::core::set_cuda_fault_hook(&hand_on_fault);
    int rc = 1;
    try {
        rc = run_paths(argc, argv);
    } catch (...) {   // (the caller says what it was; a lost context is reported first)
        (void) lamina::core::failed_call_code();
        throw;
    }
    if (rc != 0) (void) lamina::core::failed_call_code();
    return lamina::core::cuda_faulted() ? lamina::core::kCudaFault : rc;
}

int lamina::program::run_paths(int argc, char** argv) {
    // device ordinals in nvidia-smi's order, not CUDA's fastest-first guess (before the first CUDA call)
    lamina::platform::set_env("CUDA_DEVICE_ORDER", "PCI_BUS_ID", false);
    std::vector<char*> line;
    if (const int rc = take_p2p(argc, argv, line, true); rc != 0) return rc;
    if (const int rc = family_switch(argc, argv); rc != kOwnFile) return rc;   // another family's path
    Options o;
    bool help = false;
    if (const int rc = parse_options(argc, argv, o, help); rc != 0 || help) return rc;
    FlashEngine e(o);
    if (const int rc = e.start(); rc != 0) return rc;
    // --serve: the persistent engine, requests on stdin or lamina's channels (serve_loop.hpp)
    if (o.serve) {
        ServeLoop loop(e);
        return loop.run();
    }
    // the generate mode: --tokens through the prompt path, then --max-new tokens decoded (generate_mode.hpp)
    GenerateMode mode(e);
    return mode.run();
}
