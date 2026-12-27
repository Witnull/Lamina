// src/program/flash_args.hpp - Flash-Next's command line.
#pragma once

#include "flash_options.hpp"

namespace lamina::program {

/// The command line into `o` (argv[0] the program's name): 0, else the exit code with the reason printed (and the
/// usage after it with `usage_on_error`); --help prints the usage and sets `help`.  No CUDA call: lamina checks
/// the options it is given with it (check_args) before anything loads.
int parse_options(int argc, char** argv, Options& o, bool& help, bool usage_on_error = true);

}   // namespace lamina::program
