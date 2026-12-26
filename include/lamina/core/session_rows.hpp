// include/lamina/core/session_rows.hpp - whose rows a shared pass holds.  CPU only.
#pragma once

#include <cstdint>

namespace lamina::core {

/// The rows of a shared pass which are one session's: `rows` of them from row `first` on, at its position `pos`
struct SessionRows {
    int session = 0, first = 0, rows = 0;
    int64_t pos = 0;
};

}   // namespace lamina::core
