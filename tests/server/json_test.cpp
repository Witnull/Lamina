// tests/server/json_test.cpp - the server's JSON and UTF-8 reading (json.hpp): py_loads gives the value and the error
// text of the library's parser, members in the text's order, a repeated key with its last value at its first place,
// and takes an object of many keys in one pass; decode_replace gives what the decoder gives a byte at a time, U+FFFD
// where CPython has it; int() of a request field (py_int) and the effort a thinking budget reads as. (CPU only.)
#include "check.hpp"
#include "frontend.hpp"
#include "json.hpp"

#include <chrono>
#include <random>
#include <string>

using lamina::json;

namespace {

/// py_loads against the library's parser: the same value, or the same error without its tag
void like_the_library(const std::string& text) {
    json want, got;
    std::string message, error;
    try {
        want = json::parse(text);
    } catch (const json::exception& e) {
        message = e.what();
        message.erase(0, message.find("] ") + 2);
    }
    const bool ok = lamina::py_loads(text, got, &error);
    CHECK(ok == message.empty() && error == message);
    if (ok) CHECK(got.dump() == want.dump() && got.type() == want.type());
}

void reads_objects() {
    for (const char* text : {"null",
                             "true",
                             "-3",
                             "18446744073709551615",
                             "1.5e3",
                             "\"a\\u00e9\\n\"",
                             "[]",
                             "{}",
                             "[1, [2, {}], \"x\"]",
                             R"({"b": 1, "a": {"d": [], "c": null}, "": false})",
                             R"({"a": 1, "b": 2, "a": {"c": 3}, "b": 4, "z": 5})",
                             R"([{"a": 1, "a": 2}, {"a": 1}])",
                             "",
                             "{",
                             "[1,]",
                             "{\"a\" 1}",
                             "{\"a\": 1} x",
                             "nul",
                             "1e999",
                             "\"\x01\"",
                             "\"\xff\""})
        like_the_library(text);
    json many = json::object();
    lamina::json::object_t& members = many.get_ref<json::object_t&>();
    constexpr int kKeys = 200000;
    for (int i = 0; i < kKeys; ++i) members.emplace_back(std::to_string(i), i);
    const std::string text = many.dump();
    json got;
    const auto start = std::chrono::steady_clock::now();
    CHECK(lamina::py_loads(text, got) && got.size() == (size_t) kKeys);
    // (far above one pass's time, far below that of a look through all members for each key)
    CHECK(std::chrono::steady_clock::now() - start < std::chrono::seconds(5));
}

/// what the decoder gives `bytes` a byte at a time
std::string by_bytes(const std::string& bytes) {
    lamina::Utf8Decoder d;
    std::string out;
    for (const char c : bytes) out += d.push(std::string_view(&c, 1));
    return out + d.push({}, true);
}

void decodes_utf8() {
    const std::string bad = "\xEF\xBF\xBD";
    CHECK(lamina::decode_replace("a\xC3\xA9\xF0\x9F\x98\x80") == "a\xC3\xA9\xF0\x9F\x98\x80");
    CHECK(lamina::decode_replace("\xF0\x9F\x98") == bad);               // cut short: one
    CHECK(lamina::decode_replace("\xE2\x82x") == bad + "x");            // broken off by the next character
    CHECK(lamina::decode_replace("\xED\xA0\x80") == bad + bad + bad);   // a surrogate: each byte
    CHECK(lamina::decode_replace("\xC0\xAF") == bad + bad);             // an overlong form
    std::mt19937 rng(1);
    const unsigned char bytes[] = {'a', 0x80, 0xBF, 0xC3, 0xE0, 0xA0, 0xED, 0xF0, 0x9F, 0xF4, 0x8F, 0xFF};
    for (int k = 0; k < 20000; ++k) {
        std::string s;
        for (size_t n = rng() % 9; n > 0; --n) s += (char) bytes[rng() % sizeof bytes];
        CHECK(by_bytes(s) == lamina::decode_replace(s));
    }
}

void reads_integers() {
    CHECK(lamina::py_int(true) == 1 && lamina::py_int(-7) == -7 && lamina::py_int(2.9) == 2);
    CHECK(lamina::py_int(" 1_000 ") == 1000 && lamina::py_int("-99999999999999999999") == INT64_MIN);
    CHECK(lamina::py_int(1e30) == INT64_MAX && lamina::py_int(18446744073709551615ull) == INT64_MAX);
    auto effort = [](const json& budget) { return lamina::jstr(lamina::budget_effort(budget), "reasoning_effort"); };
    CHECK(effort(1024) == "low" && effort("4096") == "medium" && effort(8192) == "high");
    CHECK(effort(1e30) == "high" && effort(18446744073709551615ull) == "high");
    CHECK(effort("many").empty() && effort(nullptr).empty() && effort(json::array()).empty());
}

}   // namespace

int main() {
    reads_objects();
    decodes_utf8();
    reads_integers();
    std::printf(fails == 0 ? "json_test: ok\n" : "json_test: %d failed\n", fails);
    return fails == 0 ? 0 : 1;
}
