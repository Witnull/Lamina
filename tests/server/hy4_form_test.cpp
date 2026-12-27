// tests/server/hy4_form_test.cpp - Hy4's chat form: its tags by the template's own suffix (publishers name the same
// special tokens differently), a reply with a thought and calls through ChatForm::Pieces into the output parser, the
// server's Qwen-form text in Hy4's tags, a picture's pads, and the effort levels of templates with and without low and
// max.
// (CPU only.)
#include "check.hpp"
#include "dialect.hpp"
#include "frontend.hpp"

#include <cstdio>
#include <memory>
#include <string>
#include <vector>

using lamina::ChatForm;
using lamina::Event;
using lamina::EventKind;
using lamina::json;

namespace {

/// a Hy4 template as far as the form reads it: the suffix, the effort levels it takes, a turn's opening
std::string hy4_template(const std::string& suffix, const std::string& levels) {
    return "{%- set HYTK = '" + suffix +
           "' %}\n"
           "{%- if not reasoning_effort is defined %}{%- set reasoning_effort = 'high' %}\n"
           "{%- elif reasoning_effort not in [" +
           levels +
           "] %}{{- raise_exception('reasoning_effort error') }}{%- endif %}\n"
           "{%- for m in messages %}{{- '<｜hy_start{}｜>'.format(HYTK) + m.role + m.content }}{%- endfor %}\n"
           "{%- if add_generation_prompt %}{{- '<think{}>'.format(HYTK) }}{%- endif %}";
}
const char* const kEveryLevel = "'max', 'high', 'low', 'no_think'";
const char* const kHighAlone = "'no_think', 'high'";

const json kTools = json::parse(R"([{"name": "get_weather", "parameters": {"type": "object",
  "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}}}])");

/// a thought, a text and a call as a model with this suffix writes them, a token at a time
void reads_a_reply(const std::string& k) {
    const ChatForm form = ChatForm::of_template(hy4_template(k, kEveryLevel));
    CHECK(!form.qwen());
    ChatForm::Pieces pieces(form, "<think" + k + ">", true);
    const std::unique_ptr<lamina::OutputParser> p = lamina::make_output_parser(false, true, kTools, true, false);
    std::string reasoning, content;
    std::vector<std::pair<std::string, json>> calls;
    auto take = [&](const std::vector<Event>& evs) {
        for (const Event& e : evs) {
            if (e.kind == EventKind::kReasoning) reasoning += e.text;
            else if (e.kind == EventKind::kContent) content += e.text;
            else if (e.kind == EventKind::kToolCall) calls.emplace_back(e.call->name, e.call->arguments);
        }
    };
    for (const std::string& t :
         {std::string("look it up"), "</think" + k + ">",        std::string("One moment."), "<tool_calls" + k + ">",
          "<tool_call" + k + ">",    std::string("get_weather"), "<arg_key" + k + ">",       std::string("city"),
          "</arg_key" + k + ">",     "<arg_value" + k + ">",     std::string("Oslo"),        "</arg_value" + k + ">",
          "<arg_key" + k + ">",      std::string("days"),        "</arg_key" + k + ">",      "<arg_value" + k + ">",
          std::string("3"),          "</arg_value" + k + ">",    "</tool_call" + k + ">",    "</tool_calls" + k + ">"})
        take(p->feed(pieces.piece(t)));
    take(p->finish("stop"));
    CHECK(reasoning == "look it up");
    CHECK(content.find("One moment.") != std::string::npos && content.find('<') == std::string::npos);
    CHECK(calls.size() == 1 && calls[0].first == "get_weather" &&
          calls[0].second == json({{"city", "Oslo"}, {"days", 3}}));
    CHECK(form.to_model("</think>", false).find("</think" + k + ">") != std::string::npos);
    CHECK(form.media_tags().image_pad == "<｜hy_image▁pad" + k + "｜>");
}

/// a forced call of any tool: the prompt ends at its name, which the reply starts with; Qwen's tags in the model's
/// text are its text
void reads_a_forced_call(const std::string& k) {
    const ChatForm form = ChatForm::of_template(hy4_template(k, kEveryLevel));
    const std::string opening = "<tool_call>\n<function=", asked = form.to_model(opening, false);
    CHECK(asked == "<tool_calls" + k + "><tool_call" + k + ">" ||
          asked.find("<tool_call" + k + ">") != std::string::npos);
    ChatForm::Pieces pieces(form, asked, false);
    const std::unique_ptr<lamina::OutputParser> p = lamina::make_output_parser(false, false, kTools, true, false);
    const std::string ends = "x\n</parameter>\n</function>";
    std::vector<std::pair<std::string, json>> calls;
    auto take = [&](const std::vector<Event>& evs) {
        for (const Event& e : evs)
            if (e.kind == EventKind::kToolCall) calls.emplace_back(e.call->name, e.call->arguments);
    };
    take(p->feed(opening));
    for (const std::string& t :
         {std::string("get_"), std::string("weather"), "<arg_key" + k + ">", std::string("city"), "</arg_key" + k + ">",
          "<arg_value" + k + ">", ends, "</arg_value" + k + ">", "</tool_call" + k + ">", "</tool_calls" + k + ">"})
        take(p->feed(pieces.piece(t)));
    take(p->finish("stop"));
    CHECK(calls.size() == 1 && calls[0].first == "get_weather" && calls[0].second == json({{"city", ends}}));
}

}   // namespace

int main() {
    reads_a_reply(":6124c78e");
    reads_a_forced_call(":6124c78e");
    reads_a_reply(":opensource");

    const ChatForm every = ChatForm::of_template(hy4_template(":6124c78e", kEveryLevel));
    const ChatForm high = ChatForm::of_template(hy4_template(":opensource", kHighAlone));
    auto effort = [](const ChatForm& f, const char* level) {
        return f.kwargs({{"reasoning_effort", level}})["reasoning_effort"].get<std::string>();
    };
    CHECK(effort(every, "low") == "low");
    CHECK(effort(high, "low") == "high");   // (the template raises on low)
    CHECK(effort(every, "xhigh") == "max" && effort(high, "xhigh") == "high");
    for (const ChatForm* f : {&every, &high}) {
        CHECK(effort(*f, "medium") == "high" && effort(*f, "high") == "high");
        CHECK(f->kwargs({{"enable_thinking", false}}) == json({{"reasoning_effort", "no_think"}}));
        CHECK(f->kwargs(json::object()) == json::object());
    }

    std::printf(fails == 0 ? "hy4_form_test: ok\n" : "hy4_form_test: %d failed\n", fails);
    return fails == 0 ? 0 : 1;
}
