// The parameter values of a Qwen tool call (<parameter=P>VALUE</parameter>) against the tool's schema, whole and
// streamed. A value declared boolean or null also takes the Python spellings the model sometimes writes (True, False,
// None, any case), as vLLM's and llama.cpp's Qwen3-Coder parsers read them; a string stays the text; anything else
// is JSON or, failing that, the text. A parameter that admits a string among other types (a type list, a union, a
// reference, listed values) keeps the text unless its JSON has one of the others. Text before a call's first
// parameter is no part of it. (CPU only.)
#include "check.hpp"
#include "frontend.hpp"

#include <cstdio>
#include <string>

using lamina::json;

static const json kTool = json::parse(R"({"name": "Agent", "parameters": {"type": "object", "properties": {
    "prompt": {"type": "string"}, "run_in_background": {"type": "boolean"}, "count": {"type": "integer"},
    "either": {"type": ["boolean", "null"]}, "nothing": {"type": "null"}, "odd": {"type": "boolean"}}}})");

/// parameters that admit a string among other types, or by another way than "type": "string"
static const json kUnions = json::parse(R"({"name": "Union", "parameters": {"type": "object",
    "$defs": {"Path": {"type": "string"}, "Loop": {"$ref": "#/$defs/Loop"}},
    "properties": {
        "optional": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "none": {"type": ["string", "null"]},
        "mixed": {"oneOf": [{"type": "string"}, {"type": "integer"}]}, "path": {"$ref": "#/$defs/Path"},
        "unit": {"enum": ["1", "2"]}, "fixed": {"const": "true"}, "loop": {"$ref": "#/$defs/Loop"}}}})");
static const std::string kUnionBody =
    "<function=Union>\nIt reads:\n<parameter=optional>\n12\n</parameter>\n<parameter=none>\nnull\n</parameter>\n"
    "<parameter=mixed>\n12\n</parameter>\n<parameter=path>\n[1]\n</parameter>\n<parameter=unit>\n1\n</parameter>\n"
    "<parameter=fixed>\ntrue\n</parameter>\n<parameter=loop>\n7\n</parameter>\n</function>";
static const json kUnionArgs = {{"optional", "12"}, {"none", nullptr}, {"mixed", 12}, {"path", "[1]"},
                                {"unit", "1"},      {"fixed", "true"}, {"loop", 7}};

static const std::string kBody =
    "<function=Agent>\n<parameter=prompt>\nFalse\n</parameter>\n<parameter=run_in_background>\nFalse\n</parameter>\n"
    "<parameter=count>\n3\n</parameter>\n<parameter=either>\nTRUE\n</parameter>\n<parameter=nothing>\nNone\n"
    "</parameter>\n<parameter=odd>\nmaybe\n</parameter>\n</function>";

static void check_args(const json& a) {
    CHECK(a["prompt"] == "False");            // a string is the text
    CHECK(a["run_in_background"] == false);   // Python's False for a boolean
    CHECK(a["count"] == 3);                   // JSON as before
    CHECK(a["either"] == true);               // a type list that has boolean, any case
    CHECK(a["nothing"].is_null());            // Python's None for null
    CHECK(a["odd"] == "maybe");               // not a boolean spelling: the text, as before
}

struct Streamed {
    json deltas, call;   ///< the arguments: the deltas joined, and the final call's
};
/// `body`'s call through the parser, 7 characters at a time
static Streamed stream(const json& tool, const std::string& body) {
    lamina::QwenParser p(false, json::array({tool}), true);
    const std::string text = "<tool_call>\n" + body + "\n</tool_call>";
    std::string args;
    Streamed out;
    auto take = [&](const std::vector<lamina::Event>& evs) {
        for (const auto& e : evs) {
            if (e.kind == lamina::EventKind::kToolArgs) args += e.text;
            if (e.kind == lamina::EventKind::kToolCall && e.call) out.call = e.call->arguments;
        }
    };
    for (size_t i = 0; i < text.size(); i += 7) take(p.feed(std::string_view(text).substr(i, 7)));
    take(p.finish("stop"));
    try {
        out.deltas = json::parse(args);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL streamed arguments are not JSON: %s\n%s\n", e.what(), args.c_str());
        ++fails;
    }
    return out;
}

int main() {
    check_args(lamina::parse_tool_call(kBody, kTool).arguments);
    const Streamed s = stream(kTool, kBody);
    CHECK(!s.call.is_null() && !s.deltas.is_null());
    if (!s.call.is_null()) check_args(s.call);
    if (!s.deltas.is_null()) check_args(s.deltas);

    CHECK(lamina::parse_tool_call(kUnionBody, kUnions).arguments == kUnionArgs);
    const Streamed u = stream(kUnions, kUnionBody);
    CHECK(u.call == kUnionArgs && u.deltas == kUnionArgs);

    if (fails == 0) std::puts("tool_args_test: OK");
    return fails == 0 ? 0 : 1;
}
