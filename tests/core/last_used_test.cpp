// tests/core/last_used_test.cpp - values of which the ones used last stay (core/last_used.hpp), CPU only.
#include "lamina/core/last_used.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int g_fail = 0;

void check(bool ok, const char* what) {
    std::printf("  %s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) ++g_fail;
}

}   // namespace

int main() {
    std::printf("last_used_test\n");
    lamina::core::LastUsed<std::string, int> held(2);
    std::vector<int> dropped;
    const auto of = [&](const char* key) -> int& { return held.of(key, [&](int& v) { dropped.push_back(v); }); };
    check(of("a") == 0, "a key's first use: a new value");
    of("a") = 1;
    of("b") = 2;
    check(of("a") == 1 && of("b") == 2 && dropped.empty(), "up to the count every value stays");
    (void) of("a");
    of("c") = 3;
    check(dropped == std::vector<int>{2}, "past it the one unused the longest goes, not the oldest");
    check(of("a") == 1 && of("c") == 3, "the others stay");
    check(of("b") == 0 && dropped == std::vector<int>({2, 1}), "one that went is new again");
    std::printf("last_used_test: %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
