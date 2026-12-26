// include/lamina/core/last_used.hpp - values by key, no more than a count of them: the ones used last.  CPU only.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>

namespace lamina::core {

template <class Key, class Value> class LastUsed {
public:
    explicit LastUsed(size_t most) : most_(most) {}
    /// The value at `key`, a new one where there is none: past the count it takes the place of the one unused the
    /// longest, which drop(value) lets go
    template <class Drop> Value& of(const Key& key, Drop drop) {
        auto at = values_.find(key);
        if (at == values_.end()) {
            if (values_.size() >= most_) {
                const auto old = std::min_element(values_.begin(), values_.end(), [](const auto& a, const auto& b) {
                    return a.second.used < b.second.used;
                });
                drop(old->second.value);
                values_.erase(old);
            }
            at = values_.try_emplace(key).first;
        }
        at->second.used = ++uses_;
        return at->second.value;
    }
    Value& of(const Key& key) {
        return of(key, [](Value&) {});
    }

private:
    struct Held {
        Value value{};
        int64_t used = 0;
    };
    size_t most_;
    int64_t uses_ = 0;
    std::map<Key, Held> values_;
};

}   // namespace lamina::core
