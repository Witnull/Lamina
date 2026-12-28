// include/lamina/core/flag_number.hpp - the number a command-line flag takes: its whole text, as its option holds it.
#pragma once

#include "lamina/core/fatal.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <type_traits>

namespace lamina::core {

/// The number all of `text` is; none for another text
inline std::optional<double> number_of(const std::string& text) {
    char* end = nullptr;
    const double v = std::strtod(text.c_str(), &end);
    return text.empty() || *end != '\0' || std::isnan(v) ? std::nullopt : std::optional(v);
}

/// `v` as an option of type T holds it; none for a part of a whole number, or past its range
template <class T> std::optional<T> number_as(double v) {
    if constexpr (std::is_integral_v<T>) {
        constexpr double kEnd = -(double) std::numeric_limits<T>::min();   // 2^31, 2^63
        if (v != std::floor(v) || v < -kEnd || v >= kEnd) return std::nullopt;
    }
    return (T) v;
}

/// Ends the run on a flag whose value is not taken: "lamina: <flag> <why>"
[[noreturn]] inline void refuse_flag(const std::string& flag, const std::string& why) {
    std::fprintf(stderr, "lamina: %s %s\n", flag.c_str(), why.c_str());
    throw Fatal{2};
}

/// `flag`'s value `text` as a T, brought within [least, most]; a text that is no such number ends the run.  `or_auto`:
/// the flag also takes "auto", which the caller has read (for the message)
template <class T>
T flag_number(const std::string& flag, const std::string& text, double least = -HUGE_VAL, double most = HUGE_VAL,
              bool or_auto = false) {
    static_assert(std::is_same_v<T, bool> == false);
    const std::optional<double> v = number_of(text);
    const std::optional<T> fits = v ? number_as<T>(std::clamp(*v, least, most)) : std::nullopt;
    if (!fits)
        refuse_flag(flag, std::string("takes a ") + (std::is_integral_v<T> ? "whole number" : "number") +
                              (or_auto ? " or auto" : "") + ", not '" + text + "'");
    return *fits;
}

/// ... of a 64-bit seed
inline uint64_t flag_seed(const std::string& flag, const std::string& text) {
    char* end = nullptr;
    errno = 0;
    const unsigned long long v = std::strtoull(text.c_str(), &end, 10);
    if (text.empty() || *end != '\0' || errno == ERANGE) refuse_flag(flag, "takes a whole number, not '" + text + "'");
    return v;
}

}   // namespace lamina::core
