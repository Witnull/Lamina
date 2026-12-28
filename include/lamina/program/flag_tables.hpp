// include/lamina/program/flag_tables.hpp - a path's command-line flags in tables with the option each sets: the
// switches and the flags of one text or number.  The flags that take more than that are the path's parser's.
#pragma once

#include "lamina/core/flag_number.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <variant>

namespace lamina::program {

/// A switch, also as --no-<name>; a negative one (--no-warmup) as --<name> too (--warmup): the later wins
template <class Options> struct SwitchFlag {
    std::string_view name;   // without its dashes
    bool Options::* field;
    bool negative = false;   // the field is the --no- form's
};

/// A flag of one text
template <class Options> struct TextFlag {
    std::string_view flag;
    std::string Options::* field;
};

/// A flag of one number: what "auto" stands for, where it may be given, and the bounds the value is brought within
template <class Options> struct NumberFlag {
    std::string_view flag;
    std::variant<int Options::*, int64_t Options::*, float Options::*, double Options::*> field;
    std::optional<double> automatic = {};
    double least = -HUGE_VAL, most = HUGE_VAL;
};

/// The number flag's value `text` into its option; one it does not take ends the run (core::refuse_flag)
template <class Options> void set_number(const NumberFlag<Options>& f, const std::string& text, Options& o) {
    std::visit(
        [&](const auto field) {
            using T = std::remove_reference_t<decltype(o.*field)>;
            o.*field = f.automatic && text == "auto"
                           ? (T) *f.automatic
                           : core::flag_number<T>(std::string(f.flag), text, f.least, f.most, f.automatic.has_value());
        },
        f.field);
}

/// A path's tables
template <class Options> struct FlagTables {
    std::span<const SwitchFlag<Options>> switches;
    std::span<const TextFlag<Options>> texts;
    std::span<const NumberFlag<Options>> numbers;

    /// Flag `a` into `o`, its value by next(): false for a flag of none of the tables
    template <class Next> bool take(const std::string& a, Next&& next, Options& o) const {
        const auto named = [&](const auto& f) { return f.flag == a; };
        if (take_switch(a, o)) return true;
        if (const auto t = std::find_if(texts.begin(), texts.end(), named); t != texts.end()) {
            o.*t->field = next();
            return true;
        }
        const auto n = std::find_if(numbers.begin(), numbers.end(), named);
        if (n == numbers.end()) return false;
        set_number(*n, next(), o);
        return true;
    }

private:
    bool take_switch(std::string_view a, Options& o) const {
        if (!a.starts_with("--")) return false;
        const bool no = a.starts_with("--no-");
        const std::string_view name = a.substr(no ? 5 : 2);
        const auto s = std::find_if(switches.begin(), switches.end(), [&](const auto& f) { return f.name == name; });
        if (s == switches.end()) return false;
        o.*s->field = no == s->negative;
        return true;
    }
};

/// --mtp N, a number: the earlier releases' --drafts-per-step, taken with a warning so that their configs still start
inline int earlier_draft_count(const std::string& n) {
    std::fprintf(stderr, "lamina: --mtp %s is --drafts-per-step %s on this path (--drafter names a drafter file)\n",
                 n.c_str(), n.c_str());
    return core::flag_number<int>("--mtp", n, 0);
}

}   // namespace lamina::program
