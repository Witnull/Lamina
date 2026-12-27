// src/server/dialect.cpp - Hy4-flash's, Inkling 2's, Gemma 4's and Mistral's chat forms against Qwen's, ChatForm
// (dialect.hpp).
#include "dialect.hpp"
#include "frontend.hpp"
#include "lamina/gemma4/chat_tags.hpp"
#include "lamina/nemochonk/chat_tags.hpp"
#include "unicode.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <iterator>
#include <utility>

namespace lamina {

namespace {
// Qwen's form: a call's start (its tag, then the function's), a thinking block's end before the answer
const std::string kQwenCallOpen = std::string(kCallStart) + "\n" + std::string(kFuncStart);
const std::string kQwenThinkClose = std::string(kThinkEnd) + "\n\n";
const std::string kQwenParamClose = "\n" + std::string(kParamEnd) + "\n";
const std::string kQwenCallClose = std::string(kFuncEnd) + "\n" + std::string(kCallEnd);
// Qwen's effort levels, lowest first (effort_kwargs')
const char* const kQwenEfforts[] = {"low", "medium", "high", "xhigh"};
// Qwen's vision tags: a picture's start and its pad, a video group's pad, their end; a video group as its processor
// writes it
const std::string kQwenVisionStart = "<|vision_start|>", kQwenImagePad = "<|image_pad|>",
                  kQwenVideoPad = "<|video_pad|>", kQwenVisionEnd = "<|vision_end|>";
const std::string kQwenVideoGroup = kQwenVisionStart + kQwenVideoPad + kQwenVisionEnd;

/// a call's opening in the server's Qwen-form text: "<tool_call>\n<function=NAME>\n", or, the name the model's to
/// write, the text's end after "<tool_call>\n<function="
struct CallOpening {
    std::string name;   ///< "": the model's
    size_t end;         ///< where the opening ends
    /// `rest` after the name, nothing where the model writes both
    std::string then(std::string_view rest) const { return name.empty() ? std::string() : name + std::string(rest); }
};
/// the call's opening at `at` in `s`, or nullopt where none starts there
std::optional<CallOpening> call_opening_at(std::string_view s, size_t at) {
    if (s.compare(at, kQwenCallOpen.size(), kQwenCallOpen) != 0) return std::nullopt;
    const size_t name = at + kQwenCallOpen.size(), gt = s.find(">\n", name);
    if (name == s.size()) return CallOpening{"", name};
    if (gt != std::string_view::npos && s.find('<', name) > gt)
        return CallOpening{std::string(s.substr(name, gt - name)), gt + 2};
    return std::nullopt;
}

/// the line breaks Qwen's form has before its tags, which another form's text does not
void drop_trailing_newlines(std::string& out) {
    while (!out.empty() && out.back() == '\n') out.pop_back();
}

/// the server's Qwen-form text `s` in another form: a call's opening by `call(opening, out)`, a close of thinking by
/// `think_end(out)`, the line breaks around both dropped
template <class Call, class ThinkEnd> std::string rewrite(std::string_view s, Call call, ThinkEnd think_end) {
    std::string out;
    for (size_t i = 0; i < s.size();) {
        if (const std::optional<CallOpening> opening = call_opening_at(s, i)) {
            drop_trailing_newlines(out);
            call(*opening, out);
            i = opening->end;
        } else if (s.compare(i, kThinkEnd.size(), kThinkEnd) == 0) {
            drop_trailing_newlines(out);
            think_end(out);
            i += kThinkEnd.size();
            while (i < s.size() && s[i] == '\n') ++i;
        } else {
            out += s[i++];
        }
    }
    return out;
}

/// each of `tags` in `s` to `tag`, the characters between them to `ch`
template <class Tags, class Tag, class Ch> void scan_tags(std::string_view s, const Tags& tags, Tag tag, Ch ch) {
    for (size_t i = 0; i < s.size();) {
        const auto hit = std::find_if(std::begin(tags), std::end(tags),
                                      [&](std::string_view t) { return s.compare(i, t.size(), t) == 0; });
        if (hit == std::end(tags)) {
            ch(s[i++]);
            continue;
        }
        tag(*hit);
        i += hit->size();
    }
}

/// the model's text in Qwen's form: a '<' of it opens none of that form's tags (kPlainMark)
void plain(char c, std::string& out) {
    out += c;
    if (c == '<') out += kPlainMark;
}
void plain(std::string_view s, std::string& out) {
    for (const char c : s) plain(c, out);
}
/// the opening of a call the model wrote, `known`: but for what the parser has of it already
void write_call_opening(std::string_view name, bool known, std::string& out) {
    if (!known) out += kQwenCallOpen;
    plain(strip(name), out);
    out += ">\n";
}

/// whether a request's template kwargs turn thinking off (enable_thinking false)
bool thinking_off(const json& kwargs) {
    const json& et = jget(kwargs, "enable_thinking");
    return et.is_boolean() && !et.get<bool>();
}
}   // namespace

std::optional<Hy4Tags> Hy4Tags::from_template(std::string_view src) {
    // {%- set HYTK = ':6124c78e' %} ... '<｜hy_start{}｜>'.format(HYTK)
    const size_t at = src.find("set HYTK = ");
    if (at == std::string_view::npos || src.find("hy_start") == std::string_view::npos) return std::nullopt;
    const size_t q = src.find_first_of("'\"", at);
    if (q == std::string_view::npos) return std::nullopt;
    const size_t e = src.find(src[q], q + 1);
    if (e == std::string_view::npos || e - q > 64) return std::nullopt;
    const std::string k(src.substr(q + 1, e - q - 1));
    Hy4Tags t;
    t.think_open = "<think" + k + ">";
    t.think_close = "</think" + k + ">";
    t.calls_open = "<tool_calls" + k + ">";
    t.calls_close = "</tool_calls" + k + ">";
    t.call_open = "<tool_call" + k + ">";
    t.call_close = "</tool_call" + k + ">";
    t.key_open = "<arg_key" + k + ">";
    t.key_close = "</arg_key" + k + ">";
    t.val_open = "<arg_value" + k + ">";
    t.val_close = "</arg_value" + k + ">";
    t.image_start = "<｜hy_image▁start" + k + "｜>";
    t.image_pad = "<｜hy_image▁pad" + k + "｜>";
    t.image_end = "<｜hy_image▁end" + k + "｜>";
    t.video_start = "<｜hy_video▁start" + k + "｜>";
    t.video_pad = "<｜hy_video▁pad" + k + "｜>";
    t.video_end = "<｜hy_video▁end" + k + "｜>";
    return t;
}

std::optional<std::string> TagTranslator::tag(std::string_view s) {
    const auto close_name = [&] {
        const bool was = name_;
        name_ = false;
        return std::string(was ? ">\n" : "");
    };
    if (s == t_.think_open) return std::string(kThinkStart) + "\n";
    if (s == t_.think_close) return kQwenThinkClose;
    if (s == t_.calls_open || s == t_.calls_close) return std::string();
    if (s == t_.call_open) {
        name_ = true;
        return kQwenCallOpen;
    }
    if (s == t_.key_open) return close_name() + std::string(kParamStart);
    if (s == t_.key_close) return std::string(">\n");
    if (s == t_.val_open) return std::string();
    if (s == t_.val_close) return kQwenParamClose;
    if (s == t_.call_close) return close_name() + kQwenCallClose;
    return std::nullopt;
}

std::string TagTranslator::piece(std::string_view s) {
    if (s.size() > 4 && s.front() == '<' && s.back() == '>')
        if (std::optional<std::string> r = tag(s)) return *r;
    std::string out;
    plain(s, out);
    return out;
}

std::string TagTranslator::text(std::string_view s) {
    std::string out;
    size_t i = 0;
    while (i < s.size()) {
        const size_t lt = s.find('<', i);
        if (lt == std::string_view::npos) break;
        const size_t gt = s.find('>', lt);
        if (gt == std::string_view::npos) break;
        std::optional<std::string> r = tag(s.substr(lt, gt + 1 - lt));
        plain(s.substr(i, lt + (r ? 0 : 1) - i), out);
        if (r) out += *r;
        i = r ? gt + 1 : lt + 1;
    }
    plain(s.substr(i), out);
    return out;
}

std::string qwen_to_hy4(std::string_view s, const Hy4Tags& t) {
    std::string out(s);
    auto replace = [&](std::string_view from, const std::string& to) {
        for (size_t at = 0; (at = out.find(from, at)) != std::string::npos; at += to.size())
            out.replace(at, from.size(), to);
    };
    // a call's opening: Hy4's call opening and the name (none given, or a malformed one's: Hy4's opening alone)
    for (size_t at = 0; (at = out.find(kQwenCallOpen, at)) != std::string::npos;) {
        const std::optional<CallOpening> call = call_opening_at(out, at);
        const size_t end = call ? call->end : at + kQwenCallOpen.size();
        const std::string to = t.calls_open + t.call_open + (call ? call->name : std::string());
        out.replace(at, end - at, to);
        at += to.size();
    }
    replace(kQwenThinkClose, t.think_close);
    replace(std::string(kThinkEnd), t.think_close);
    return out;
}

json hy4_kwargs(const json& kwargs, bool takes_low, bool takes_max) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("enable_thinking");
    if (thinking_off(kwargs)) {
        out["reasoning_effort"] = "no_think";
        return out;
    }
    const json& e = jget(out, "reasoning_effort");
    if (e.is_string()) {
        const std::string v = e.get<std::string>();
        // (Qwen's levels: Hy4 has low, high and max, some conversions of its template high alone)
        if (v == "xhigh") out["reasoning_effort"] = takes_max ? "max" : "high";
        else if (v == "medium" || (v == "low" && !takes_low)) out["reasoning_effort"] = "high";
    }
    return out;
}

std::optional<BlockTags> BlockTags::from_template(std::string_view src) {
    BlockTags t;
    for (const std::string* tag : {&t.model, &t.think, &t.text, &t.end})
        if (src.find(*tag) == std::string_view::npos) return std::nullopt;
    // a picture's marker: the tag the template writes right after <|content_image|>
    if (const size_t at = src.find(t.image + "<|"); at != std::string_view::npos) {
        const size_t from = at + t.image.size(), to = src.find("|>", from);
        if (to != std::string_view::npos && to - from < 64) t.image_pad = std::string(src.substr(from, to + 2 - from));
    }
    return t;
}

std::string block_piece(std::string_view s, const BlockTags& t) {
    if (s == t.model) return std::string(1, kBlkModel);
    if (s == t.think) return std::string(1, kBlkThink);
    if (s == t.text) return std::string(1, kBlkText);
    if (s == t.call) return std::string(1, kBlkCall);
    if (s == t.end) return std::string(1, kBlkEnd);
    // a block of another kind (a tag the template writes for no reply, <|content_invoke_tool_text|>): its text is
    // the reply's
    if (s.size() > 12 && s.compare(0, 10, "<|content_") == 0 && s.compare(s.size() - 2, 2, "|>") == 0)
        return std::string(1, kBlkText);
    std::string out(s);
    out.erase(std::remove_if(out.begin(), out.end(), is_block_control), out.end());
    return out;
}

std::string blocks_control(std::string_view s, const BlockTags& t) {
    std::string out;
    const std::pair<const std::string*, char> tags[] = {
        {&t.model, kBlkModel}, {&t.think, kBlkThink}, {&t.text, kBlkText}, {&t.call, kBlkCall}, {&t.end, kBlkEnd}};
    for (size_t i = 0; i < s.size();) {
        bool hit = false;
        for (const auto& [tag, c] : tags)
            if (s.compare(i, tag->size(), *tag) == 0) {
                out.push_back(c);
                i += tag->size();
                hit = true;
                break;
            }
        if (hit) continue;
        if (!is_block_control(s[i])) out.push_back(s[i]);
        ++i;
    }
    return out;
}

std::string qwen_to_blocks(std::string_view s, const BlockTags& t, bool in_block) {
    const auto end_block = [&](std::string& out) {
        if (in_block) out += t.end;
        in_block = false;
    };
    std::string out = rewrite(
        s,
        [&](const CallOpening& call, std::string& o) {
            end_block(o);
            o += t.model + call.then(t.call);
            in_block = true;
        },
        end_block);
    if (!in_block) drop_trailing_newlines(out);   // text outside a block is no part of the form
    return out;
}

json block_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("enable_thinking");
    if (thinking_off(kwargs)) {
        out["reasoning_effort"] = "none";
        return out;
    }
    const json& e = jget(out, "reasoning_effort");
    if (e.is_string() && e.get_ref<const std::string&>() == "xhigh")
        out["reasoning_effort"] = "high";   // Qwen's top level
    return out;
}

// ---- Gemma 4's form
namespace {
namespace g4 = gemma4;
// the tags Gemma4Translator reads as whole tokens in a text
constexpr std::string_view kG4Tags[] = {g4::kChannelOpen, g4::kChannelClose, g4::kCallOpen,
                                        g4::kCallClose,   g4::kQuote,        g4::kTurnOpen,
                                        g4::kTurnClose,   g4::kResponseOpen, g4::kResponseClose};
// a call's opening up to its name: "<|tool_call>call:"
const std::string kG4CallHead = std::string(g4::kCallOpen) + std::string(g4::kCallName);

bool is_space(char c) { return c == ' ' || c == '\n' || c == '\t' || c == '\r'; }

/// a character of the model's inside a JSON string
void json_char(char c, std::string& out) {
    switch (c) {
        case '"': out += "\\\""; return;
        case '\\': out += "\\\\"; return;
        case '\n': out += "\\n"; return;
        case '\r': out += "\\r"; return;
        case '\t': out += "\\t"; return;
        default: break;
    }
    if ((unsigned char) c < 0x20) {
        char b[8];
        std::snprintf(b, sizeof b, "\\u%04x", (unsigned) c);
        out += b;
    } else {
        plain(c, out);
    }
}
}   // namespace

Gemma4Translator::Start Gemma4Translator::start_of(std::string_view end, bool thinking) {
    // a forced call's opening "<|tool_call>call:NAME{" ends the prompt: the reply starts at its first key
    if (const size_t call = end.rfind(g4::kCallOpen); call != std::string_view::npos && !end.empty() &&
                                                      end.back() == '{' &&
                                                      end.find(g4::kCallClose, call) == std::string_view::npos)
        return Start::kCallKey;
    if (ends_with(end, kG4CallHead)) return Start::kCallName;   // ... of any tool: at its name
    if (ends_with(end, std::string(g4::kChannelOpen) + std::string(g4::kThought) + "\n")) return Start::kThought;
    return thinking ? Start::kMayOpen : Start::kText;
}

Gemma4Translator::Gemma4Translator(Start start) : st_(St::kText) {
    switch (start) {
        case Start::kText: break;
        case Start::kMayOpen: st_ = St::kMayOpen; break;
        case Start::kThought: st_ = St::kThought; break;
        case Start::kCallKey: st_ = St::kKey; break;
        case Start::kCallName:
            st_ = St::kCallHead;
            opened_ = true;
            break;
    }
}

std::string Gemma4Translator::text(std::string_view s) {
    std::string out;
    scan_tags(s, kG4Tags, [&](std::string_view t) { tag(t, out); }, [&](char c) { ch(c, out); });
    return out;
}

void Gemma4Translator::end_call(std::string& out, bool in_param) {
    if (in_param) out += kQwenParamClose;
    out += kQwenCallClose;
    buf_.clear();
    stack_.clear();
    nkey_ = key_quote_ = key_quoted_ = nstr_ = false;
    st_ = St::kText;
}

void Gemma4Translator::open_call(std::string& out) {
    // its head "call:NAME", read up to the arguments' brace
    std::string_view name = strip(buf_);
    if (starts_with(name, g4::kCallName)) name.remove_prefix(g4::kCallName.size());
    write_call_opening(name, std::exchange(opened_, false), out);
    buf_.clear();
}

/// the reply's end: a call whose head no brace followed has no arguments
std::string Gemma4Translator::finish() {
    std::string out;
    if (st_ == St::kCallHead && !strip(buf_).empty()) {
        open_call(out);
        end_call(out, false);
    }
    return out;
}

/// no thought where one may open: the reasoning is empty
void Gemma4Translator::no_thought(std::string& out) {
    out += kQwenThinkClose;
    st_ = St::kText;
}

/// a channel's name follows; `first`: the reply's first channel, whose thought is the reasoning the parser reads
void Gemma4Translator::open_channel(bool first) {
    st_ = St::kChanHead;
    buf_.clear();
    swallow_ = first;
}

/// a channel no thought's: its tag dropped, its name so far read as it would be without it
void Gemma4Translator::channel_as_text(std::string& out) {
    const std::string held = std::exchange(buf_, {});
    st_ = std::exchange(swallow_, false) ? St::kMayOpen : St::kText;
    for (const char c : held) ch(c, out);
}

void Gemma4Translator::tag(std::string_view t, std::string& out) {
    switch (st_) {
        case St::kText: text_tag(t, out); return;
        case St::kMayOpen:
            if (t == g4::kChannelOpen) {
                open_channel(true);
                return;
            }
            no_thought(out);
            text_tag(t, out);
            return;
        case St::kChanHead: chan_head_tag(t, out); return;
        case St::kThought: thought_tag(t, out); return;
        case St::kDropChan:
            if (t == g4::kChannelClose) st_ = St::kText;
            return;
        case St::kNested: nested_tag(t, out); return;
        case St::kCallHead:
        case St::kKey:
        case St::kValue:
        case St::kStr:
        case St::kScalar:
        case St::kAfterValue:
        case St::kCallEnd: call_tag(t, out); return;
    }
}

/// a tag in the answer: a channel's or a call's opening; another tag (a turn's, a tool response's, a quote) its text,
/// a stray channel close dropped
void Gemma4Translator::text_tag(std::string_view t, std::string& out) {
    if (t == g4::kChannelOpen) {
        open_channel(false);
    } else if (t == g4::kCallOpen) {
        st_ = St::kCallHead;
        buf_.clear();
    } else if (t != g4::kChannelClose) {
        plain(t, out);
    }
}

/// a tag right after a channel's name: an empty thought, else the channel no thought's
void Gemma4Translator::chan_head_tag(std::string_view t, std::string& out) {
    if (buf_ == g4::kThought && t == g4::kChannelClose) {
        buf_.clear();
        if (std::exchange(swallow_, false)) out += kQwenThinkClose;
        st_ = St::kText;
        return;
    }
    channel_as_text(out);
    tag(t, out);
}

/// a tag inside a thought: its close or a call ends it; another tag its text, a channel's opening dropped
void Gemma4Translator::thought_tag(std::string_view t, std::string& out) {
    if (t == g4::kChannelClose || t == g4::kCallOpen) {
        out += kQwenThinkClose;
        st_ = St::kText;
        if (t == g4::kCallOpen) tag(t, out);
    } else if (t != g4::kChannelOpen) {
        plain(t, out);
    }
}

/// a tag in a call outside a nested value: a string's quotes, the call's close; inside a string its text, elsewhere
/// another tag dropped
void Gemma4Translator::call_tag(std::string_view t, std::string& out) {
    if (st_ == St::kKey && (t == g4::kQuote || key_quote_)) {   // a quoted key's quotes, a tag's text inside them
        if (t == g4::kQuote) key_quote_tag();
        else buf_ += t;
        return;
    }
    if (st_ == St::kStr) {
        if (t == g4::kQuote) st_ = St::kAfterValue;
        else plain(t, out);
    } else if (st_ == St::kValue && t == g4::kQuote) {
        st_ = St::kStr;
        out += kPlainMark;   // (a string, whatever it reads like)
    } else if (t == g4::kCallClose) {
        if (st_ == St::kCallHead) open_call(out);   // a head closed without its brace: a call without arguments
        end_call(out, st_ == St::kValue || st_ == St::kScalar || st_ == St::kAfterValue);
    }
}

/// a tag inside a nested value: a quote opens or closes a key or a string; inside them another tag is their text
void Gemma4Translator::nested_tag(std::string_view t, std::string& out) {
    if (t == g4::kQuote && nkey_) {
        key_quote_tag();
    } else if (nkey_ && key_quote_) {
        buf_ += t;
    } else if (t == g4::kQuote) {
        out += '"';
        nstr_ = !nstr_;
    } else if (nstr_) {
        for (const char c : t) json_char(c, out);
    } else if (t == g4::kCallClose) {
        end_call(out, true);
    }
}

void Gemma4Translator::chan_head(char c, std::string& out) {
    buf_ += c;
    const std::string_view th = g4::kThought;
    if (buf_.size() <= th.size() && th.compare(0, buf_.size(), buf_) == 0) return;   // "thought" so far
    if (buf_.size() == th.size() + 1 && starts_with(buf_, th) && is_space(c)) {
        // a thought: the reply's first is the reasoning the parser reads already; one after the answer began is
        // dropped
        buf_.clear();
        st_ = std::exchange(swallow_, false) ? St::kThought : St::kDropChan;
        return;
    }
    channel_as_text(out);
}

void Gemma4Translator::open_nested(char c, std::string& out) {
    stack_ += c;
    nkey_ = c == '{';   // a dict's key comes first
    out += c;
}

void Gemma4Translator::nested(char c, std::string& out) {
    const auto close = [&] {
        out += c;
        stack_.pop_back();
        nkey_ = key_quoted_ = false;
        if (stack_.empty()) st_ = St::kAfterValue;
    };
    if (nstr_) {
        json_char(c, out);
        return;
    }
    if (nkey_) {   // a dict's bare (or quoted) key, up to its colon
        if (key_quote_) {
            buf_ += c;
        } else if (is_space(c) && (buf_.empty() || key_quoted_)) {   // (around the key)
        } else if (buf_.empty() && !key_quoted_ && c == '}') {
            close();
        } else if (c != ':') {
            buf_ += c;
        } else {
            out += '"';
            for (const char k : key_quoted_ ? buf_ : strip(buf_)) json_char(k, out);
            out += "\":";
            buf_.clear();
            nkey_ = key_quoted_ = false;
        }
        return;
    }
    switch (c) {
        case '{':
        case '[': open_nested(c, out); return;
        case '}':
        case ']': close(); return;
        case ',':
            out += c;
            nkey_ = stack_.back() == '{';
            return;
        default:
            if (!is_space(c)) plain(c, out);   // a number, a boolean or null
    }
}

/// a top-level key's character, up to its colon (a quoted key's text as it is, a bare one's stripped); '}' before
/// one: the arguments end
void Gemma4Translator::key(char c, std::string& out) {
    if (key_quote_) {
        buf_ += c;
    } else if (buf_.empty() && !key_quoted_ && c == '}') {
        st_ = St::kCallEnd;
    } else if (is_space(c) && (buf_.empty() || key_quoted_)) {   // (around the key)
    } else if (c == ',' && buf_.empty() && !key_quoted_) {       // (the value's comma before it)
    } else if (c != ':') {
        buf_ += c;
    } else {
        out += kParamStart;
        plain(key_quoted_ ? std::string_view(buf_) : strip(buf_), out);
        out += ">\n";
        buf_.clear();
        key_quoted_ = false;
        st_ = St::kValue;
    }
}

/// a key's quote tag: it opens or closes the key's text
void Gemma4Translator::key_quote_tag() {
    key_quote_ = !key_quote_;
    key_quoted_ = true;
}

/// a top-level value's first character: a nested value's bracket, else a scalar's (a string opens with a quote tag)
void Gemma4Translator::value_start(char c, std::string& out) {
    if (is_space(c)) return;
    if (c == '{' || c == '[') {
        st_ = St::kNested;
        open_nested(c, out);
        return;
    }
    st_ = St::kScalar;
    scalar(c, out);
}

/// a number's, a boolean's or null's character, up to the value's end
void Gemma4Translator::scalar(char c, std::string& out) {
    if (!close_value(c, out) && !is_space(c)) plain(c, out);
}

/// whether `c` ends a top-level value, its parameter closed: ',' (a key follows) or '}' (the arguments end)
bool Gemma4Translator::close_value(char c, std::string& out) {
    if (c != ',' && c != '}') return false;
    out += kQwenParamClose;
    st_ = c == ',' ? St::kKey : St::kCallEnd;
    return true;
}

void Gemma4Translator::ch(char c, std::string& out) {
    switch (st_) {
        case St::kText:
        case St::kThought:
        case St::kStr: plain(c, out); return;
        case St::kMayOpen:
            no_thought(out);
            plain(c, out);
            return;
        case St::kChanHead: chan_head(c, out); return;
        case St::kDropChan:
        case St::kCallEnd: return;
        case St::kCallHead:
            if (c == '{') {
                open_call(out);
                st_ = St::kKey;
            } else {
                buf_ += c;
            }
            return;
        case St::kKey: key(c, out); return;
        case St::kValue: value_start(c, out); return;
        case St::kScalar: scalar(c, out); return;
        case St::kAfterValue: close_value(c, out); return;
        case St::kNested: nested(c, out); return;
    }
}

std::string qwen_to_gemma4(std::string_view s) {
    // (the close of thinking "\n<channel|>", as the template writes it)
    return rewrite(
        s, [](const CallOpening& call, std::string& out) { out += kG4CallHead + call.then("{"); },
        [](std::string& out) { out += "\n" + std::string(g4::kChannelClose); });
}

json gemma4_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    out.erase("reasoning_effort");
    out["enable_thinking"] = !thinking_off(kwargs);
    return out;
}

// ---- Mistral's form
namespace {
constexpr std::string_view kMsThink = nemochonk::kThink, kMsThinkEnd = nemochonk::kThinkEnd,
                           kMsCalls = nemochonk::kCalls, kMsArgs = nemochonk::kArgs, kMsBos = nemochonk::kBos,
                           kMsEos = nemochonk::kEos;
constexpr std::string_view kMsTags[] = {kMsThink, kMsThinkEnd, kMsCalls, kMsArgs};
// Mistral's effort levels by Qwen's (kQwenEfforts' order)
const char* const kMsEfforts[] = {"low", "high", "high", "max"};
constexpr const char* kMsOwnEfforts[] = {"low", "high", "max"};
constexpr int kHexDigits = 4;   // a \u escape's

/// a JSON escape's character (after the backslash) as its text; "": no escape of JSON's
std::string_view json_escape_text(char c) {
    switch (c) {
        case 'n': return "\n";
        case 't': return "\t";
        case 'r': return "\r";
        case 'b': return "\b";
        case 'f': return "\f";
        case '"': return "\"";
        case '\\': return "\\";
        case '/': return "/";
        default: return {};
    }
}
}   // namespace

MistralTranslator::Start MistralTranslator::start_of(std::string_view end, bool thinking) {
    if (ends_with(end, kMsArgs)) return Start::kArgs;    // a forced call's opening "[TOOL_CALLS]NAME[ARGS]"
    if (ends_with(end, kMsCalls)) return Start::kName;   // ... of any tool: at its name
    if (ends_with(end, kMsThink)) return Start::kThought;
    return thinking ? Start::kMayOpen : Start::kText;
}

MistralTranslator::MistralTranslator(Start start) : st_(St::kText) {
    switch (start) {
        case Start::kText: break;
        case Start::kMayOpen: st_ = St::kMayOpen; break;
        case Start::kThought: st_ = St::kThought; break;
        case Start::kArgs: st_ = St::kArgs; break;
        case Start::kName:
            st_ = St::kName;
            opened_ = true;
            break;
    }
}

std::string MistralTranslator::text(std::string_view s) {
    std::string out;
    scan_tags(s, kMsTags, [&](std::string_view t) { tag(t, out); }, [&](char c) { ch(c, out); });
    return out;
}

void MistralTranslator::open_call() {
    st_ = St::kName;
    buf_.clear();
}

/// the call's name is whole: its opening
void MistralTranslator::close_name(std::string& out) {
    write_call_opening(buf_, std::exchange(opened_, false), out);
    buf_.clear();
}

/// the reply's end: a name nothing followed is a call without arguments
std::string MistralTranslator::finish() {
    std::string out;
    if (st_ == St::kName && !strip(buf_).empty()) close_call(out);
    return out;
}

/// the call's end, whatever of it is open closed first (a call cut short by the next one)
void MistralTranslator::close_call(std::string& out) {
    if (st_ == St::kName) close_name(out);
    if (st_ == St::kValue || st_ == St::kStr || st_ == St::kRaw || st_ == St::kAfter) out += kQwenParamClose;
    out += kQwenCallClose;
    buf_.clear();
    in_key_ = esc_ = raw_str_ = false;
    hex_.clear();
    high_ = 0;
    depth_ = 0;
    st_ = St::kText;
}

void MistralTranslator::tag(std::string_view t, std::string& out) {
    const bool in_string = st_ == St::kStr || (st_ == St::kRaw && raw_str_) || (st_ == St::kColon && in_key_);
    if (in_string) {   // a tag's text inside a string is the string's
        for (const char c : t) ch(c, out);
        return;
    }
    switch (st_) {
        case St::kMayOpen:
            if (t == kMsThink) {   // the reply's thought: the reasoning the parser reads already
                st_ = St::kThought;
                return;
            }
            out += kQwenThinkClose;
            st_ = St::kText;
            tag(t, out);
            return;
        case St::kThought:
            if (t == kMsThinkEnd || t == kMsCalls) {
                out += kQwenThinkClose;
                st_ = St::kText;
                if (t == kMsCalls) open_call();
            }
            return;
        case St::kDropThought:
            if (t == kMsThinkEnd) st_ = St::kText;
            return;
        case St::kText:
            if (t == kMsCalls) open_call();
            else if (t == kMsThink) st_ = St::kDropThought;
            else if (t == kMsArgs) plain(t, out);
            return;
        case St::kName:
            if (t == kMsArgs) {
                close_name(out);
                st_ = St::kArgs;
            } else if (t == kMsCalls && !strip(buf_).empty()) {   // a call without arguments, the next one after it
                close_call(out);
                open_call();
            }
            return;
        default:   // inside a call's arguments: the next call ends it
            if (t == kMsCalls) {
                close_call(out);
                open_call();
            }
    }
}

/// the first half of a surrogate pair whose second does not come
void MistralTranslator::lone_half(std::string& to) {
    if (std::exchange(high_, 0) != 0) to += kReplacementUtf8;
}

/// a \u escape's code unit into `to`, a pair's halves as one character
void MistralTranslator::code_unit(uint32_t v, std::string& to) {
    const bool low = v >= 0xDC00 && v < 0xE000;
    if (low && high_ != 0) {
        utf8_append(to, 0x10000 + ((std::exchange(high_, 0) - 0xD800) << 10) + (v - 0xDC00));
        return;
    }
    lone_half(to);
    if (v >= 0xD800 && v < 0xDC00) high_ = v;
    else if (low) to += kReplacementUtf8;
    else utf8_append(to, v);
}

/// a JSON string's character, unescaped into `to`; true: its closing quote
bool MistralTranslator::string_char(char c, std::string& to) {
    if (!hex_.empty()) {   // "u" and the digits so far
        hex_ += c;
        if (hex_.size() < 1 + kHexDigits) return false;
        code_unit((uint32_t) std::strtoul(hex_.c_str() + 1, nullptr, 16), to);
        hex_.clear();
        return false;
    }
    if (esc_) {
        esc_ = false;
        if (c == 'u') {
            hex_ = "u";
            return false;
        }
        lone_half(to);
        const std::string_view text = json_escape_text(c);
        if (text.empty()) to += {'\\', c};   // no escape (a path's or a pattern's backslash): as written
        else to += text;
        return false;
    }
    if (c == '\\') {
        esc_ = true;
        return false;
    }
    lone_half(to);
    if (c == '"') return true;
    to += c;
    return false;
}

/// a nested value's character, its JSON as it is, up to its last bracket
void MistralTranslator::raw(char c, std::string& out) {
    plain(c, out);
    if (raw_str_) {
        if (esc_) esc_ = false;
        else if (c == '\\') esc_ = true;
        else if (c == '"') raw_str_ = false;
        return;
    }
    if (c == '"') raw_str_ = true;
    else if (c == '{' || c == '[') ++depth_;
    else if ((c == '}' || c == ']') && --depth_ == 0) st_ = St::kAfter;
}

/// after a value: ',' (a key follows) or '}' (the arguments end); a scalar's characters up to them
void MistralTranslator::after(char c, std::string& out) {
    if (c == ',' || c == '}') {
        out += kQwenParamClose;
        st_ = St::kKey;
        if (c == '}') close_call(out);
    } else if (!is_space(c)) {
        plain(c, out);   // a number, a boolean or null
    }
}

void MistralTranslator::ch(char c, std::string& out) {
    switch (st_) {
        case St::kText:
        case St::kThought: plain(c, out); return;
        case St::kMayOpen:
            out += kQwenThinkClose;
            st_ = St::kText;
            plain(c, out);
            return;
        case St::kDropThought: return;
        case St::kName:
            if (c == '{') {   // the arguments without their tag
                close_name(out);
                st_ = St::kKey;
            } else {
                buf_ += c;
            }
            return;
        case St::kArgs:   // up to the arguments' brace
            if (c == '{') st_ = St::kKey;
            return;
        case St::kKey:
            if (c == '"') {
                in_key_ = true;
                buf_.clear();
                st_ = St::kColon;   // (the key's text first: string_char while in_key_)
            } else if (c == '}') {
                close_call(out);
            }
            return;
        case St::kColon:
            if (in_key_) {
                if (string_char(c, buf_)) in_key_ = false;
                return;
            }
            if (c == ':') {
                out += kParamStart;
                plain(buf_, out);
                out += ">\n";
                buf_.clear();
                st_ = St::kValue;
            }
            return;
        case St::kValue:
            if (is_space(c)) return;
            if (c == '"') {
                st_ = St::kStr;
                out += kPlainMark;   // (a string, whatever it reads like)
            } else if (c == '{' || c == '[') {
                st_ = St::kRaw;
                depth_ = 0;
                raw(c, out);
            } else {
                st_ = St::kAfter;
                after(c, out);
            }
            return;
        case St::kStr: {
            std::string text;
            if (string_char(c, text)) st_ = St::kAfter;
            plain(text, out);
            return;
        }
        case St::kRaw: raw(c, out); return;
        case St::kAfter: after(c, out); return;
    }
}

std::string qwen_to_mistral(std::string_view s) {
    return rewrite(
        s, [](const CallOpening& call, std::string& out) { out += std::string(kMsCalls) + call.then(kMsArgs); },
        [](std::string& out) { out += kMsThinkEnd; });
}

json mistral_kwargs(const json& kwargs) {
    json out = kwargs.is_object() ? kwargs : json::object();
    const json& e = jget(kwargs, "reasoning_effort");
    const std::string level = e.is_string() ? e.get<std::string>() : "";
    const auto own = std::find(std::begin(kMsOwnEfforts), std::end(kMsOwnEfforts), level);
    const auto qwen = std::find(std::begin(kQwenEfforts), std::end(kQwenEfforts), level);
    if (thinking_off(kwargs)) out["reasoning_effort"] = kMsEfforts[0];
    else if (own == std::end(kMsOwnEfforts) && qwen != std::end(kQwenEfforts))
        out["reasoning_effort"] = kMsEfforts[qwen - std::begin(kQwenEfforts)];
    else if (own == std::end(kMsOwnEfforts)) out.erase("reasoning_effort");   // (the template's default)
    out.erase("enable_thinking");
    return out;
}

// ---- the template's form
namespace {
/// a Gemma 4 template: it writes a call's opening
bool is_gemma4_template(std::string_view source) { return source.find(kG4CallHead) != std::string_view::npos; }
/// a Mistral template: it writes a user's turn in its tags (AtomicChat's Mistral 5 Nano files' writes no calls)
bool is_mistral_template(std::string_view source) {
    return source.find(nemochonk::kInst) != std::string_view::npos &&
           source.find(nemochonk::kInstEnd) != std::string_view::npos;
}

/// Qwen's form's text in its compact flavor: the close of thinking "\n</think>\n\n" as "</think>" alone
std::string compact_think_close(std::string_view text) {
    std::string out(text);
    const std::string close = "\n" + kQwenThinkClose;
    for (size_t at = out.find(close); at != std::string::npos; at = out.find(close, at + kThinkEnd.size()))
        out.replace(at, close.size(), kThinkEnd);
    return out;
}

/// a request's template kwargs in Qwen's form: an effort level the template refuses (`refused_levels`) as the next one
/// up it takes, else the next one down
json qwen_kwargs(const json& kwargs, const std::vector<std::string>& refused_levels) {
    const json& e = jget(kwargs, "reasoning_effort");
    auto refused = [&](std::string_view level) {
        return std::find(refused_levels.begin(), refused_levels.end(), level) != refused_levels.end();
    };
    if (!e.is_string() || !refused(e.get_ref<const std::string&>())) return kwargs;
    const size_t n = std::size(kQwenEfforts);
    size_t at = 0;
    while (at < n && e.get_ref<const std::string&>() != kQwenEfforts[at]) ++at;
    std::optional<size_t> take;
    for (size_t k = at + 1; k < n && !take; ++k)
        if (!refused(kQwenEfforts[k])) take = k;
    for (size_t k = at; k-- > 0 && !take;)
        if (!refused(kQwenEfforts[k])) take = k;
    json out = kwargs;
    if (take) out["reasoning_effort"] = kQwenEfforts[*take];
    return out;
}
}   // namespace

ChatForm ChatForm::of_template(std::string_view source) {
    ChatForm f;
    if (std::optional<Hy4Tags> hy4_tags = Hy4Tags::from_template(source)) {
        f.kind_ = Kind::kHy4;
        f.hy4_ = std::move(*hy4_tags);
        const auto takes = [&](const char* level) {
            return probe_generation_prompt(source, {{"reasoning_effort", level}}).has_value();
        };
        const bool as_it_is = !takes("high");   // (its levels cannot be told)
        f.hy4_low_ = as_it_is || takes("low");
        f.hy4_max_ = as_it_is || takes("max");
    } else if (std::optional<BlockTags> block_tags = BlockTags::from_template(source)) {
        f.kind_ = Kind::kBlocks;
        f.blocks_ = std::move(*block_tags);
    } else if (is_gemma4_template(source)) {
        f.kind_ = Kind::kGemma4;
    } else if (is_mistral_template(source)) {
        f.kind_ = Kind::kMistral;
    } else {   // Qwen's: its flavor and the effort levels its template refuses, by renders of it
        const std::optional<std::string> off = probe_generation_prompt(source, {{"enable_thinking", false}});
        f.compact_ = off && ends_with(*off, std::string(kThinkStart) + std::string(kThinkEnd));
        for (const char* level : kQwenEfforts)
            if (!probe_generation_prompt(source, {{"reasoning_effort", level}})) f.refused_.emplace_back(level);
        if (f.refused_.size() == std::size(kQwenEfforts)) f.refused_.clear();   // it renders none: as it is
    }
    return f;
}

std::string ChatForm::to_model(std::string_view text, bool in_block) const {
    switch (kind_) {
        case Kind::kHy4: return qwen_to_hy4(text, hy4_);
        case Kind::kBlocks: return qwen_to_blocks(text, blocks_, in_block);
        case Kind::kGemma4: return qwen_to_gemma4(text);
        case Kind::kMistral: return qwen_to_mistral(text);
        case Kind::kQwen: break;
    }
    return compact_ ? compact_think_close(text) : std::string(text);
}

std::string ChatForm::to_parser(std::string_view text) const {
    // Hy4's, Gemma 4's and Mistral's replies reach the parser in Qwen's form already (Pieces)
    if (kind_ == Kind::kBlocks) return blocks_control(qwen_to_blocks(text, blocks_, false), blocks_);
    return std::string(text);
}

std::string ChatForm::qwen_text(std::string_view text) const {
    std::string out = Pieces(*this).text(text);
    std::erase(out, kPlainMark);
    return out;
}

json ChatForm::template_tokens() const {
    if (kind_ == Kind::kGemma4) return {{"bos_token", std::string(g4::kBos)}};
    if (kind_ == Kind::kMistral) return {{"bos_token", std::string(kMsBos)}, {"eos_token", std::string(kMsEos)}};
    return json::object();
}

std::vector<std::string_view> ChatForm::stop_texts() const {
    if (kind_ == Kind::kGemma4)
        return std::vector<std::string_view>(std::begin(g4::kReplyEnds), std::end(g4::kReplyEnds));
    if (kind_ == Kind::kMistral) return {};   // (its end of text the GGUF's eos)
    return {kImEnd, kEndOfText};
}

json ChatForm::kwargs(const json& kwargs) const {
    switch (kind_) {
        case Kind::kHy4: return hy4_kwargs(kwargs, hy4_low_, hy4_max_);
        case Kind::kBlocks: return block_kwargs(kwargs);
        case Kind::kGemma4: return gemma4_kwargs(kwargs);
        case Kind::kMistral: return mistral_kwargs(kwargs);
        case Kind::kQwen: break;
    }
    return qwen_kwargs(kwargs, refused_);
}

ChatForm::MediaTags ChatForm::media_tags() const {
    switch (kind_) {
        case Kind::kHy4: return {hy4_.image_start, hy4_.image_pad, hy4_.video_pad, ""};
        // a block form's picture block and the marker its template writes after the block's tag, no place for a video
        case Kind::kBlocks: return {blocks_.image, blocks_.image_pad, "", ""};
        case Kind::kGemma4:
            return {std::string(g4::kImageStart), std::string(g4::kImagePad), "", std::string(g4::kImageEnd)};
        // a picture's pads (its rows, the encoder's row breaks among them), then its end; no start, no video
        case Kind::kMistral: return {"", std::string(nemochonk::kImagePad), "", std::string(nemochonk::kImageEnd)};
        case Kind::kQwen: break;
    }
    return {kQwenVisionStart, kQwenImagePad, kQwenVideoPad, ""};
}

std::string ChatForm::video_marker() const {
    return kind_ == Kind::kHy4 ? hy4_.video_start + hy4_.video_pad + hy4_.video_end : kQwenVideoGroup;
}

std::string ChatForm::video_text(int groups, const std::vector<double>& times) const {
    // Qwen3VLProcessor's: "<1.5 seconds><|vision_start|>" pads "<|vision_end|>" a pair of frames; the HunYuan team's
    // HY4 processor's: "<1.5 seconds><｜hy_image▁start｜>" pads "<｜hy_image▁end｜>" a frame, inside the video's own
    // tags
    const bool is_hy4 = kind_ == Kind::kHy4;
    const std::string group = is_hy4 ? hy4_.image_start + hy4_.video_pad + hy4_.image_end : kQwenVideoGroup;
    std::string out = is_hy4 ? hy4_.video_start : std::string();
    for (int g = 0; g < groups; ++g) {
        char t[64];
        std::snprintf(t, sizeof t, "<%.1f seconds>", g < (int) times.size() ? times[(size_t) g] : 0.0);
        out += t;
        out += group;
    }
    if (is_hy4) out += hy4_.video_end;
    return out;
}

std::optional<bool> ChatForm::thinks_after(std::string_view last_piece) const {
    switch (kind_) {
        case Kind::kHy4: return last_piece == hy4_.think_open;   // its last tag says
        case Kind::kGemma4:
            if (last_piece == g4::kChannelClose || last_piece == g4::kResponseClose) return false;
            break;
        case Kind::kMistral: return last_piece != kMsThinkEnd;   // (every effort level thinks)
        case Kind::kBlocks:
        case Kind::kQwen: break;
    }
    return std::nullopt;
}

ChatForm::Pieces::Pieces(const ChatForm& form, std::string_view prompt_end, bool thinking)
    : kind_(form.kind_), blocks_(form.blocks()) {
    if (kind_ == Kind::kHy4) hy4_.emplace(form.hy4_, ends_with(prompt_end, form.hy4_.call_open));
    if (kind_ == Kind::kGemma4) gemma4_.emplace(Gemma4Translator::start_of(prompt_end, thinking));
    if (kind_ == Kind::kMistral) mistral_.emplace(MistralTranslator::start_of(prompt_end, thinking));
}

std::string ChatForm::Pieces::piece(std::string_view s) {
    switch (kind_) {
        case Kind::kHy4: return hy4_->piece(s);
        case Kind::kBlocks: return block_piece(s, *blocks_);
        case Kind::kGemma4: return gemma4_->text(s);
        case Kind::kMistral: return mistral_->text(s);
        case Kind::kQwen: break;
    }
    return std::string(s);
}

std::string ChatForm::Pieces::text(std::string_view s) {
    switch (kind_) {
        case Kind::kHy4: return hy4_->text(s);
        case Kind::kGemma4: return gemma4_->text(s);
        case Kind::kMistral: return mistral_->text(s);
        case Kind::kBlocks:
        case Kind::kQwen: break;
    }
    return std::string(s);
}

std::string ChatForm::Pieces::finish() {
    if (gemma4_) return gemma4_->finish();
    if (mistral_) return mistral_->finish();
    return {};
}

std::vector<int32_t> expand_media_pads(const std::vector<int32_t>& ids, const MediaTokens& media,
                                       const std::vector<int64_t>& rows) {
    const char* const mismatch = "the prompt and its images do not match";
    const bool wrapped = media.end >= 0;   // each pad before the end, after the start (Gemma 4's; Mistral's has none)
    std::vector<int32_t> out;
    size_t k = 0;
    for (size_t j = 0; j < ids.size(); ++j) {
        const int32_t t = ids[j];
        const bool pad = t == media.pad || t == media.video_pad;
        if (pad && (wrapped || (j > 0 && ids[j - 1] == media.start))) {
            if (k == rows.size()) throw RequestError(mismatch);
            if (wrapped && media.start >= 0) out.push_back(media.start);
            out.insert(out.end(), (size_t) rows[k++], t);
            if (wrapped) out.push_back(media.end);
        } else if (t == media.pad) {
            out.insert(out.end(), media.pad_text.begin(), media.pad_text.end());
        } else if (t == media.video_pad) {
            out.insert(out.end(), media.video_pad_text.begin(), media.video_pad_text.end());
        } else {
            out.push_back(t);
        }
    }
    if (k != rows.size()) throw RequestError(mismatch);
    return out;
}

}   // namespace lamina
