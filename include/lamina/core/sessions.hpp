// include/lamina/core/sessions.hpp - an engine's sessions, for the paths whose batch slots decode in turns: what a
// conversation keeps, a set a session, the selected one's in the engine itself (its methods read it as their own), the
// others' in their slots.  With lamina/core/split_cards.hpp, whose cards each hold a part.
#pragma once

#include "lamina/core/flag_number.hpp"

#include <algorithm>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

namespace lamina::core {

/// The sessions a count flag's value asks for (--batch, the server's "parallel"), kMostSessions at most
inline constexpr int kMostSessions = 8;
inline int session_count(const std::string& n) { return std::clamp(std::atoi(n.c_str()), 1, kMostSessions); }
/// ... of the engine's flag `flag`; a value that is no number ends the run
inline int sessions_flag(const std::string& flag, const std::string& n) {
    return flag_number<int>(flag, n, 1, kMostSessions);
}

/// " in each of <n> sessions", for the start's context line ("": one session)
inline std::string sessions_note(int n) {
    return n > 1 ? " in each of " + std::to_string(n) + " sessions" : std::string();
}

/// The sessions of an engine `Self` that is its selected `Session` and whose current Card is a `CardSession` (what a
/// conversation keeps on a card)
template <class Self, class Session, class CardSession> struct Sessions {
    int session = 0;   ///< the selected one
    int n_sessions() const { return std::max<int>(1, (int) slots_.size()); }

    /// Room for `n` sessions, the first selected: init's, before a session's buffers are made (each selected for its
    /// own)
    void make_sessions(int n) {
        if (n < 2) return;
        slots_.resize((size_t) n);
        for (Slot& s : slots_) s.on.resize((size_t) self().n_cards());
    }
    /// `n` of them at most, the first selected: for an engine that finds room for fewer
    void limit_sessions(int n) {
        if (n < (int) slots_.size()) slots_.resize(n > 1 ? (size_t) n : 0);
    }
    /// Session `s` into the engine, the selected one's back in its slot (the last card current after).  An engine that
    /// keeps some of it elsewhere hides this with a select of its own.
    void select(int s) {
        if (s == session) return;
        exchange(session);
        exchange(s);
        session = s;
    }
    template <class F> void each_session(F f) {
        for (int s = 0; s < n_sessions(); ++s) {
            self().select(s);
            f(s);
        }
        self().select(0);
    }
    /// Session `s`'s part outside the cards, selected or not
    const Session& session_of(int s) const {
        return s == session ? static_cast<const Session&>(static_cast<const Self&>(*this)) : slots_[(size_t) s].kept;
    }

private:
    struct Slot {
        Session kept;
        std::vector<CardSession> on;   // a card each
    };
    std::vector<Slot> slots_;   // (the selected one's empty; one session: none)
    Self& self() { return static_cast<Self&>(*this); }
    void exchange(int s) {
        Slot& slot = slots_[(size_t) s];
        std::swap(static_cast<Session&>(self()), slot.kept);
        self().each_card([&](int c) { std::swap(static_cast<CardSession&>(self()), slot.on[(size_t) c]); });
    }
};

}   // namespace lamina::core
