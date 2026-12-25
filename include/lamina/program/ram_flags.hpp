// include/lamina/program/ram_flags.hpp - the flags of the paths whose experts lie partly in RAM (core/ram_experts.hpp):
// --ram-experts, --ram-moves, --ram-stream, --pool-workers.
#pragma once

#include "lamina/core/fatal.hpp"
#include "lamina/core/ram_experts.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>

namespace lamina::program {

inline lamina::core::RamRun ram_run(const std::string& v) {
    using lamina::core::RamRun;
    if (v == "auto") return RamRun::Auto;
    if (v == "cpu") return RamRun::Cpu;
    if (v == "gpu") return RamRun::Card;
    std::fprintf(stderr, "lamina: --ram-experts takes auto, cpu or gpu, not '%s'\n", v.c_str());
    throw lamina::core::Fatal{2};
}

/// Flag `a` read into `o` (its value by next()), or false for another
template <class Next> bool parse_ram_flag(lamina::core::RamOptions& o, const std::string& a, Next next) {
    const auto number = [&] { return std::atoi(std::string(next()).c_str()); };
    if (a == "--ram-experts") o.run = ram_run(next());
    else if (a == "--ram-moves") o.moves = number() != 0;
    else if (a == "--ram-stream") o.stream = number() != 0;
    else if (a == "--pool-workers") o.workers = std::max(0, number());
    else return false;
    return true;
}

}   // namespace lamina::program
