// include/lamina/kernels/ngram.hpp - the PLE n-gram hash and the per-layer token table.
//
// Two halves that share nothing but the row indices they exchange:
//
//   * `ngram_rows` - the HOST hash.  Sixteen row indices per token from the last three token ids, computed
//     with 64-bit multiply/xor and no tensor op at all.  `qwen4exp.cpp` L1092-1124, where the source says
//     outright that it is host-side because "ggml has no int64 and no xor".
//   * `PleTable`  - the row gather.  `per_layer_token_embd.weight` is IQ4_NL (Q8_0 in the unsloth UD-Q5_K_XL and
//     larger files; unsloth's engram tables, swapped in for a quant's own, also Q5_1 and BF16) and is not in the
//     pack: it is 51.2e9 elements (28.8 GB as IQ4_NL, 38.4 Q5_1, 54.4 Q8_0, 102.4 BF16) in a GGUF, and the engine
//     reads it from there.
//
// The hash's rules, where another reading would still give valid indices (tests/ngram/ngram_rows_test.cpp asserts
// each):
//
//   * XOR, not sum.
//   * `%` vocab_size, not a mask: the vocabularies' sizes (20000003, 20000023, ...) are not powers of two.
//   * an EOS at any position replaces that position and every older one.
//   * a missing predecessor is `LLAMA_TOKEN_NULL = -1`, tested as `t < 0`: token id 0 is a token.
//   * the token's own EOS does not cut its context: only the predecessors are examined.
#pragma once

#include "lamina/artifact/ggml_type.hpp"
#include "lamina/core/geometry.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace lamina {
class GgufFile;
}

namespace lamina::kernels {

// ---- geometry: Flash-Next's, the widest shape's (the bounds of the buffers below); the hash's n-gram and heads are
// both models' (the files' qwen4exp.ple.* keys).  A model's own row width is its table's (PleTable::head_dim: n_embd /
// 16) ----
inline constexpr int NG_N_EMBD = 2560;                                   // n_embd
inline constexpr int PLE_HEAD_DIM = 160;                                 // qwen4exp.embedding_length_per_layer_input
inline constexpr int NGRAM_SIZE = 3;                                     // qwen4exp.ple.ngram_size
inline constexpr int HEADS_PER_NGRAM = 8;                                // qwen4exp.ple.heads_per_ngram
inline constexpr int PLE_N_HEADS = (NGRAM_SIZE - 1) * HEADS_PER_NGRAM;   // 16
inline constexpr int PLE_CONV_KERNEL = 4;                                // qwen4exp.ple.conv_kernel
inline constexpr int NG_HC = 4;                                          // hyper_connection.count
inline constexpr int NG_HC_DIM = NG_HC * NG_N_EMBD;                      // 10240
inline constexpr int NG_HIST = (PLE_CONV_KERNEL - 1) * NGRAM_SIZE;       // 9
inline constexpr int32_t TOKEN_NULL = -1;                                // LLAMA_TOKEN_NULL
inline constexpr float NG_RMS_EPS = 1e-6f;
static_assert(NG_N_EMBD == lamina::core::kCompiledGeometry.n_embd && NG_HC == lamina::core::kCompiledGeometry.hc &&
                  NG_RMS_EPS == (float) lamina::core::kCompiledGeometry.rms_eps,
              "the n-gram path is compiled for core/geometry.hpp");

// The table: [160, 320001536] (Qwen4-35B-A3B's [128, 160003584]).  ne0 = 160 is the FAST axis, so one row is 160
// contiguous elements: 5 blocks of 32 (IQ4_NL 18 bytes a block, Q5_1 24, Q8_0 34) or 160 BF16 values.  The
// head-slowest flatten then makes 16 rows exactly n_embd = 2560.
inline constexpr int PLE_ROW_BYTES_IQ4_NL = (PLE_HEAD_DIM / 32) * 18;         // 90
inline constexpr int PLE_ROW_BYTES_Q5_1 = (PLE_HEAD_DIM / 32) * 24;           // 120
inline constexpr int PLE_ROW_BYTES_Q8_0 = (PLE_HEAD_DIM / 32) * kQ8_0Bytes;   // 170
inline constexpr int PLE_ROW_BYTES_BF16 = PLE_HEAD_DIM * 2;                   // 320
inline constexpr int PLE_ROW_BYTES_MAX = PLE_ROW_BYTES_BF16;

/// The bytes of one row of `head_dim` values (a multiple of 32) of a table of GGML type `type`: IQ4_NL, Q5_1, Q8_0 or
/// BF16; 0 for another.
inline constexpr int ple_row_bytes(int type, int head_dim = PLE_HEAD_DIM) {
    return type == GgmlType::IQ4_NL ? (head_dim / 32) * 18
           : type == GgmlType::Q5_1 ? (head_dim / 32) * 24
           : type == GgmlType::Q8_0 ? (head_dim / 32) * kQ8_0Bytes
           : type == GgmlType::BF16 ? head_dim * 2
                                    : 0;
}
static_assert(ple_row_bytes(GgmlType::IQ4_NL) == PLE_ROW_BYTES_IQ4_NL &&
                  ple_row_bytes(GgmlType::Q5_1) == PLE_ROW_BYTES_Q5_1 &&
                  ple_row_bytes(GgmlType::Q8_0) == PLE_ROW_BYTES_Q8_0 &&
                  ple_row_bytes(GgmlType::BF16) == PLE_ROW_BYTES_BF16,
              "a row's bytes by its width");

/// The artifact's own hash constants, transcribed from Flash-Next's qwen4exp.ple.* keys:
///
///     layer_multipliers = [23703573157769, 20109073645365, 8052911324071]
///     head_vocab_sizes  = [20000003, 20000023, ...]          16 entries, NOT an arithmetic sequence
///     head_offsets      = [0, 20000003, 40000026, ...]       the running sum of head_vocab_sizes
///
/// The vocab sizes are NOT `20000003 + 10*i` (20000003, 20000023, 20000033 - the differences are 20, 10, ...),
/// which is what a "synthetic but structurally real" copy may use.  A selftest is free to use whatever
/// constants it likes, but a PARITY test against the artifact must use these, and the difference is recorded
/// because it is exactly the kind of thing that gets copied from a reference into an engine.
struct PleConsts {
    uint64_t mult[NGRAM_SIZE];
    uint64_t vocab[PLE_N_HEADS];
    uint64_t offset[PLE_N_HEADS];
    int64_t eos;   ///< qwen4exp.ple.eos_token_id: the context before the prompt and past an end of text reads it
};
PleConsts ple_artifact_consts();
/// The hash constants of the model whose metadata shard is `meta`, its qwen4exp.ple.* keys (layer_multipliers,
/// head_vocab_sizes, head_offsets, eos_token_id; Qwen4-35B-A3B's heads are ~10M rows each, Flash-Next's ~20M): "" or
/// what is missing or does not fit the hash (ngram_size 3, heads_per_ngram 8).  A Flash-Next file without them (its
/// width's) keeps ple_artifact_consts'; another's must carry them.
std::string ple_consts_read(const lamina::GgufFile& meta, PleConsts& c);

/// The sixteen row indices per token.  `qwen4exp.cpp` L1092-1124.
///
///   tokens  (n_tokens,)      the ubatch's own tokens
///   prev    (n_tokens, 2)    predecessors OLDEST FIRST, `TOKEN_NULL` where there is none
///   out     (n_tokens, 16)   row indices into the PLE table
///
/// The window is built once per token and then only its PREFIXES are used, which is what makes the bigram
/// heads (0..7) and the trigram heads (8..15) agree about the recent history.
void ngram_rows(const int32_t* tokens, const int32_t* prev, int n_tokens, const PleConsts& c, uint32_t* out);

/// One row of `head_dim` values of a table of GGML type `type` (one `ple_row_bytes` takes) -> floats, the values ggml's
/// `to_float` gives (`lamina/artifact/dequant.hpp`'s blocks).
///
/// The nibble order of the 4- and 5-bit blocks is split-half, not interleaved.  `dequantize_row_iq4_nl` is
///     y[j]           = d * kvalues[qs[j] & 0xf];
///     y[j + QK4_NL/2] = d * kvalues[qs[j] >> 4];
/// so byte j carries elements j and j+16.
void ple_dequant_row(int type, const uint8_t* row, float* out, int head_dim = PLE_HEAD_DIM);

/// How the table's rows are read. `Direct` is the default: unbuffered 4 KiB reads from the SSD,
/// so the table never occupies RAM or the OS file cache. `Mmap` is the earlier memory-mapped path, kept as the
/// A/B arm; it returns the same bytes. `Ram`: Direct until `start_ram_load` has read the whole table into RAM
/// (unbuffered, so the file cache holds no second copy), then from RAM: a 16K-token prompt chunk's 262K random
/// row reads take ~0.6 s from the SSD.
///
/// Never keep the shard mapped while reading it direct: a live section on the same file serializes the unbuffered
/// reads (a token's five times as long). Direct mode drops its own mapping after the header parse; nothing else in
/// the process may hold one.
enum class PleIo { Direct, Mmap, Ram };

struct PleIoOptions {
    PleIo mode = PleIo::Direct;
    /// outstanding SSD reads: a window needs 16 a token, a prompt chunk 16 a token for all of its tokens (on an NVMe
    /// SSD 256 read a chunk's rows ~20% sooner than 64; 512 no sooner)
    uint32_t max_inflight = 256;
    uint64_t cache_rows = 1u << 20;   ///< bounded row cache: 1,048,576 rows (~95 MB
                                      ///< of IQ4_NL, ~335 MB of BF16); 0 disables
    bool io_thread = true;            ///< reads submitted by a worker thread, not the caller
};

/// The shard among `shards` that holds `per_layer_token_embd.weight`, or "" (headers only).
std::string ple_table_shard(const std::vector<std::string>& shards);

/// The PLE table.  Held by pointer-to-impl so this header does not drag `<windows.h>` into every
/// translation unit that wants the hash.
class PleTable {
public:
    PleTable();
    ~PleTable();
    PleTable(const PleTable&) = delete;
    PleTable& operator=(const PleTable&) = delete;

    /// Open with an explicit I/O mode. The two-argument `open` below is the default (Direct).
    bool open(const std::string& gguf_path, std::string& err, const PleIoOptions& io);

    /// The rows of `n_tokens` tokens (16 each, `rows` token-major) as stored into `raw` (16 x row_bytes() per token),
    /// as ONE reader request - page dedupe and sort across the whole batch, the reader's full queue depth.  The
    /// mapped mode gathers row by row.  A token's rows are flattened HEAD-SLOWEST: row h's values occupy
    /// `[h*head_dim, (h+1)*head_dim)` of its n_embd, which is what `ggml_get_rows` does (a head-fastest layout would
    /// need a real transpose, and a reshape of the same flat buffer would compare equal), so they are one run of the
    /// type's blocks (iq_dequant_f32: ple_dequant_row's values).
    bool gather_batch(const uint32_t* rows, size_t n_tokens, uint8_t* raw, std::string& err);

    /// Tokens read ahead, each in a slot of its own: `ahead` starts reading a token's 16 rows (a slot still holding
    /// other rows waits for them first; in Mmap mode it only prefetches, in Ram mode only records them),
    /// `ahead_holds` tells whether a slot holds exactly these rows, `ahead_collect` waits and gives the 16 x head_dim()
    /// floats.
    static constexpr int kAheadSlots = 8;
    void ahead(int slot, const uint32_t* rows16);
    bool ahead_holds(int slot, const uint32_t* rows16) const;
    bool ahead_collect(int slot, float* out, std::string& err);

    /// Fault injection (Direct mode): every row read completes no earlier than `us` after issue.
    void set_injected_delay_us(double us);

    /// Ram mode: reads the table into (pageable) RAM on a thread of its own; the rows come from the SSD until it is
    /// done.  Reports on stderr when done.
    bool start_ram_load(std::string& err);
    bool ram_ready() const;
    /// Ram mode: waits for start_ram_load's thread to finish (the table in RAM, or its failure reported); returns at
    /// once if no load is running.
    void wait_ram_load();

    /// Opens the GGUF that holds the table read-only, and checks that the tensor exactly fills its span, up to the next
    /// tensor or the end of the file (its offset is relative to the data section, behind the header).
    bool open(const std::string& gguf_path, std::string& err);
    void close();
    bool is_open() const;
    uint64_t rows() const;
    /// A row's values: the table's ne0 (160 for Flash-Next, 128 for Qwen4-35B-A3B); their GGML type and bytes
    int head_dim() const;
    int type() const;
    uint32_t row_bytes() const;

    /// One row -> head_dim() floats: ahead_collect's rows the reader does not read (mapped, or in RAM), and the tests'
    /// oracle comparison.
    void read_row(uint32_t row, float* out) const;

    /// One line of reader statistics (Direct mode), e.g. for --stats. Empty in Mmap mode.
    std::string io_report() const;
    PleIo mode() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;
};

}   // namespace lamina::kernels
