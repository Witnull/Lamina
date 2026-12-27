// include/lamina/hy4/engram_table.hpp - the Engram table a Hy4-flash run reads: the model's, or another GGUF's
// (--ple-gguf).  FP8 E4M3 rows as AngelSlim's files store them, or any type the GPU's dequantizer takes in whole rows.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/hy4/geometry.hpp"
#include "lamina/kernels/iq_kernels.hpp"

#include <cstdint>
#include <string>

namespace lamina::hy4 {

/// The values iq_dequant_f32 makes at a time: a token's rows of a module are whole groups of them
inline constexpr int64_t kDequantGroup = 256;

struct EngramTable {
    std::string path;
    uint64_t offset = 0;   ///< row 0's place in the file
    int type = GgmlType::F8_E4M3;
    size_t row_bytes = 0;
};

/// The released models' row width: what tells their tables from another model's where the table is all a file holds
inline constexpr int64_t kReleasedRowValues = 96;

/// Whether the path reads rows of `values` values in `type`
inline bool engram_type_readable(uint32_t type, int64_t values) {
    int elems = 0, bytes = 0;
    return type == GgmlType::F8_E4M3 ||
           (lamina::kernels::iq_supported((int) type) && block_geometry(type, elems, bytes) && values % elems == 0);
}
/// The same of a table of `g`'s shape
inline bool engram_rows_readable(const Geometry& g, uint32_t type) {
    return engram_type_readable(type, g.eng_dim) &&
           (type == GgmlType::F8_E4M3 || g.eng_heads() * g.eng_dim % kDequantGroup == 0);
}

/// `f`'s table into `out` where it is `g`'s: "" or why it is not
inline std::string read_engram_table(const GgufFile& f, const Geometry& g, EngramTable& out) {
    const TensorInfo* t = f.find(kEngramTensor);
    if (t == nullptr) return f.path() + " holds no " + kEngramTensor;
    const auto at = [&](size_t d) { return d < t->shape.size() ? t->shape[d] : 1; };
    if (at(0) != (uint64_t) g.eng_dim || t->rows() != g.eng_rows)
        return std::string(kEngramTensor) + " of " + f.path() + " has " + std::to_string(t->rows()) + " rows of " +
               std::to_string(at(0)) + " values, the model reads " + std::to_string(g.eng_rows) + " of " +
               std::to_string(g.eng_dim);
    if (!engram_rows_readable(g, t->type))
        return std::string(kEngramTensor) + " is " + t->type_name() + " with rows of " + std::to_string(g.eng_dim) +
               " values, which the engine does not read";
    if (!f.in_bounds(*t)) return std::string(kEngramTensor) + " runs past the end of " + f.path();
    out = {f.path(), f.data_start() + t->offset, (int) t->type, (size_t) (tensor_payload_bytes(*t) / g.eng_rows)};
    return {};
}

/// The table of a run on `m`: `apart`'s (--ple-gguf) where one is named, else the model's
inline std::string find_engram_table(const GgufModel& m, const std::string& apart, const Geometry& g,
                                     EngramTable& out) {
    if (!apart.empty()) return read_engram_table(GgufFile(apart), g, out);
    size_t shard = 0;
    if (m.find(kEngramTensor, &shard) == nullptr) return std::string("missing ") + kEngramTensor;
    return read_engram_table(m.shard(shard), g, out);
}

}   // namespace lamina::hy4
