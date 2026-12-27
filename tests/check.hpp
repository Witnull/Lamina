// tests/check.hpp - the tests' checks: check() prints every result, expect() only what failed, both count failures in
// g_fail, and a test's main returns finish().
#pragma once

#include <cstdio>
#include <string>

inline int g_fail = 0;

inline void expect(bool ok, const std::string& what) {
    if (ok) return;
    std::printf("  FAIL %s\n", what.c_str());
    ++g_fail;
}

inline void check(bool ok, const std::string& what) {
    if (ok) std::printf("  ok   %s\n", what.c_str());
    expect(ok, what);
}

/// Prints the outcome; main's return value.
inline int finish() {
    if (g_fail == 0) std::printf("all ok\n");
    else std::printf("%d failed\n", g_fail);
    return g_fail == 0 ? 0 : 1;
}
