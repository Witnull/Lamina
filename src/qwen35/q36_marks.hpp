// src/qwen35/q36_marks.hpp - where a prompt's read keeps checkpoints on the Qwen3.6 path, by the shared rules
// (lamina/core/prompt_marks.hpp) over ChatML's messages and pictures.  CPU only (tests/core/qwen35_plan_test.cpp).
#pragma once

#include "lamina/artifact/chat_tokens.hpp"
#include "lamina/core/conversation_cache.hpp"
#include "lamina/core/prompt_marks.hpp"
#include "lamina/program/serve_io.hpp"

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace lamina::qwen35 {

using Pictures = std::vector<program::ImageCells::Picture>;

/// The pictures as the conversation cache compares them: a picture is its rows' hash and their count
inline std::vector<core::ImgKey> cache_keys(const Pictures& imgs) {
    std::vector<core::ImgKey> keys;
    for (const program::ImageCells::Picture& k : imgs) keys.push_back({k.cell, core::picture_key(k.key, k.n)});
    return keys;
}

/// The request before's prompt and its pictures: where the next one leaves it
struct LastPrompt {
    std::vector<int32_t> ids;
    std::vector<core::ImgKey> keys;
};

/// Where a prompt's read takes a checkpoint besides its chunks' ends, ascending, each in (reuse, n) with two cells
/// or more to its neighbours and the ends (a read of one token goes through the decode graph, past the MTP block's
/// K / V), none inside a picture.  The recurrent state cannot step back, so the places a later prompt may part from
/// this one are saved as the read passes them: before the prompt's last <|im_start|> (the next turn's prompt
/// re-renders what follows: the answer without its reasoning, or without the empty block a request with thinking
/// off ends its prompt with), where this prompt leaves the one before (agents send one long start again with
/// another tail; their pictures compared too), a few cells before the end of a last message that grows between
/// requests (the request before held 256 tokens or more of it), behind the prompt's last picture or video (its
/// <|vision_end|>: another question about it starts there).  And `optional`, before its last message 256 cells or
/// more past the reuse (a client that sends that message again after each new turn leaves the prompt there, a
/// sibling with another first message after one system prompt too), which the read drops where the cache has no
/// buffer for it, where another one would end the chunk (0: none); a place where this prompt leaves the one before
/// up to kNearStart cells into that message (the sibling's: its role, and the words the two share) is taken at the
/// message's start instead, which serves both.  A long prompt's checkpoints every --prompt-cache-every cells are
/// the read's own, at its chunks' ends, and the prompt's end is one with the engine's output (request): the same
/// prompt again reads nothing.  (`cut_end`: none of the end, and one two cells before it where the turn's is not
/// near.)  A message starts at an <|im_start|> right after the one before ends (its <|im_end|> and a
/// newline), or at the prompt's first token: that token inside a message's text (code that quotes a chat template,
/// which the server's tokenizer reads as the token) starts none.
inline std::vector<int64_t> checkpoint_marks(const ChatTokens& tk, int64_t tail_role, LastPrompt& before,
                                             const std::vector<int32_t>& ids, int64_t reuse, const Pictures& imgs,
                                             bool cut_end, int64_t& optional) {
    constexpr int64_t kEndNear = 64;   // a turn's checkpoint this near the prompt's end serves as its end's too
    const int64_t n = (int64_t) ids.size();
    const auto opens = [&](int64_t i) {
        return ids[(size_t) i] == tk.im_start && (i == 0 || (i >= 2 && ids[(size_t) i - 2] == tk.im_end));
    };
    // (a trailing effort turn stays out of the checkpoint)
    const int64_t q = core::turn_mark(ids, reuse, opens, tail_role);
    LastPrompt now{ids, cache_keys(imgs)};
    const int64_t d = core::shared_start(before.ids, before.keys, ids, now.keys, n - 1);
    before = std::move(now);
    int64_t fork = core::fork_mark(d, reuse, n, q);
    const core::LastMessage lm = core::last_message(
        q > 0 ? q : n - 1, reuse, [&](int64_t i) { return ids[(size_t) i] == tk.im_end; },
        [&](int64_t i) {
            int64_t start = i;   // the message's <|im_start|>; then its role and a newline
            while (start > 0 && !opens(start)) --start;
            return std::pair<int64_t, int64_t>(start, start + 3);
        });
    core::MessageMarks mm = core::message_marks(lm, d, reuse, fork, q > 0);
    core::near_start(fork, mm.last_msg);
    int64_t pic = 0;
    for (const program::ImageCells::Picture& k : imgs) pic = std::max(pic, k.cell + k.n + 1);
    std::vector<int64_t> want{q, fork, mm.msg_end, pic};
    if (cut_end && n - 2 - std::max(q, reuse) > kEndNear) want.push_back(n - 2);
    const auto fits = [&](int64_t p) {
        if (p < reuse + 2 || p > n - 2) return false;
        return std::none_of(imgs.begin(), imgs.end(), [&](const auto& k) { return k.cell < p && p < k.cell + k.n; });
    };
    std::vector<int64_t> marks = core::fit_marks(std::move(want), mm.last_msg, fits, optional);
    if (cut_end) optional = 0;   // (at a chunk's end, as the others)
    return marks;
}

}   // namespace lamina::qwen35
