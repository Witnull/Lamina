// tests/server/literal_tags_test.cpp - the literal tags in a conversation's texts (mark_think_literals): each becomes
// its mark, the longest that starts at a place, and unmark_think_literals gives the text back with the tags' places;
// what stays a tag (an assistant's leading thought and its tool tags, the tags around a tool's result) and a
// conversation without tags, left as it is. (CPU only.)
#include "check.hpp"
#include "frontend.hpp"

#include <string>
#include <vector>

using lamina::json;

namespace {

const std::vector<std::string> kControls = {"<|im_start|>", "<|im_end|>", "<s>", "</s>", "[INST]", "[INST]x"};
const lamina::LiteralTags kTags = lamina::literal_tags(kControls);

std::string marked(const std::string& role, const json& content) {
    const lamina::Marked m =
        lamina::mark_think_literals(json::array({{{"role", role}, {"content", content}}}), nullptr, kTags);
    const json& c = m.messages[0]["content"];
    return c.is_string() ? c.get<std::string>() : c.dump(-1, ' ', false);
}

/// the text itself comes back, its tags at `places`
void round_trip(const std::string& text, const std::vector<std::pair<size_t, size_t>>& places) {
    const std::string m = marked("user", text);
    for (const auto& [tag, mark] : kTags) CHECK(m.find(tag) == std::string::npos);
    const auto [back, spans] = lamina::unmark_think_literals(m, kTags);
    CHECK(back == text && spans == places);
}

}   // namespace

int main() {
    round_trip("a <think> b </think><|im_start|>", {{2, 9}, {12, 20}, {20, 32}});
    round_trip("[INST]xy [INST]", {{0, 7}, {9, 15}});   // (the longest at a place)
    round_trip("<<s></s>>", {{1, 4}, {4, 8}});
    round_trip("<thin [IN \xC3\xA9 <|im_", {});

    const json plain = json::array({{{"role", "user"}, {"content", "1 < 2 [x]"}}});
    const lamina::Marked same = lamina::mark_think_literals(plain, nullptr, kTags);
    CHECK(!same.changed && same.messages == plain);

    // an assistant's leading thought keeps its tags, one inside it and any later ones do not; its tool tags stay
    const std::string said = marked("assistant", "<think>a <s></think>b </think> <tool_call>");
    CHECK(said.compare(0, 7, "<think>") == 0 && said.find("</think>b ") != std::string::npos);
    CHECK(said.find("<s>") == std::string::npos && said.find("</think>", said.find("b ")) == std::string::npos);
    CHECK(said.find("<tool_call>") != std::string::npos);
    // the tags around a tool's result, not one inside
    const std::string result = marked("user", "<tool_response>x <tool_response> y</tool_response>");
    CHECK(result.rfind("<tool_response>") == 0 && result.size() > 16 &&
          result.compare(result.size() - 16, 16, "</tool_response>") == 0);
    // a call's arguments and the tools' descriptions, at any depth
    const json messages = json::array({{{"role", "assistant"},
                                        {"content", ""},
                                        {"tool_calls", {{{"function", {{"arguments", {{"text", "<s>"}}}}}}}}}});
    const json tools = json::array({{{"name", "f"}, {"description", "ends with </s>"}}});
    const lamina::Marked deep = lamina::mark_think_literals(messages, tools, kTags);
    CHECK(deep.changed && deep.messages.dump().find("<s>") == std::string::npos &&
          deep.tools.dump().find("</s>") == std::string::npos);

    std::printf(fails == 0 ? "literal_tags_test: ok\n" : "literal_tags_test: %d failed\n", fails);
    return fails == 0 ? 0 : 1;
}
