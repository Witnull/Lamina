// include/lamina/core/control_vector.hpp - control vectors (--control-vector, llama.cpp's GGUF format): a steered layer
// l's vectors [a, u] (2 x n_embd f32), applied to the residual after its FFN write.  On Flash-Next's path they are the
// layer weight `blk.<l>.cvec` (ControlVector; kernels/cvec.hpp), which a prompt split's second stage copies with the
// layer's other weights; on the qwen35 path a layer's Layer::cvec (qwen35/q36_load.cpp).
//
// The files are read as llama.cpp's common_control_vector_load reads them: every tensor `direction.<l>` (l >= 1, F32,
// one dimension of n_embd values) times its file's scale, summed per layer over the files; layer 0 has none, and a
// layer past the model's is ignored.  The layers steered are those of --control-vector-layer-range (inclusive; by
// default 1 .. the last) whose vector d_l is not zero:
//
//   add (llama.cpp's):  h <- h + d_l                                     a = d_l, u = 0
//   project (--cvec-mode project, the cvec-hooks fork's):
//                       h <- h - |d_l| (h . v) v,  v = d_l / |d_l|        a = 0, u = d_l / sqrt(|d_l|)
//
// on the residual h (each hyper-connection stream of Flash-Next's).  --cvec-dir single:L (project): layer L's d for
// every layer of the range.  So a unit direction at scale 1 removes its component from every stream; at 1.78 it inverts
// 78% of it.
#pragma once

#include "lamina/core/cuda_owners.hpp"
#include "lamina/core/geometry.hpp"
#include "lamina/core/weights.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace lamina {
class GgufFile;
}

namespace lamina::core {

/// Why the engine refuses the control vector whose GGUF is `f` for a model `n_embd` wide, from its header alone: its
/// tensors direction.<layer> from layer 1 on, each `n_embd` F32 values inside the file (its values are read as it
/// loads: control_vector_tables); "" where it takes it
std::string control_vector_problem(const GgufFile& f, int64_t n_embd);
/// The model that takes the control vector `f`, without one to check it for (lamina check): its name, by the
/// architecture the file names (controlvector.model_hint) and its first direction's width, or by the width alone where
/// it names none the engine steers.  Null with `why` where none takes it (control_vector_problem, at
/// Qwen3.8-Flash-Next's width for a width no model has)
const char* control_vector_model(const GgufFile& f, std::string& why);

struct ControlVectorSpec {
    struct File {
        std::string path;
        float scale = 1.0f;
    };
    std::vector<File> files;
    int first = -1, last = -1;   ///< --control-vector-layer-range; <= 0: the defaults, 1 and the last layer
    bool project = false;        ///< --cvec-mode project
    int single = -1;             ///< --cvec-dir single:L, -1: per-layer
};

/// --control-vector FILE[,FILE...] (scale 1) or, `scaled`, --control-vector-scaled FILE:SCALE[,...] (the scale after
/// the last colon, so a drive letter stays in the path), appended to `out`.  False with `err` on a malformed item.
bool parse_control_vectors(const std::string& list, bool scaled, std::vector<ControlVectorSpec::File>& out,
                           std::string& err);

/// Whether `a` is a flag of the control vectors' (--control-vector*, --cvec-*); then its values (`next()`: the command
/// line's next word) are in `spec`, or `err` says what is wrong with them.
bool parse_control_vector_flag(const std::string& a, const std::function<std::string()>& next, ControlVectorSpec& spec,
                               std::string& err);

/// The steered layers' vectors, built on the host.
struct ControlVectorTables {
    std::vector<int64_t> layers;         ///< ascending
    std::vector<float> rows;             ///< per steered layer [a, u], n_embd floats each
    int64_t first = 0, last = 0;         ///< the range as resolved
    std::vector<std::string> warnings;   ///< a file made for another model (controlvector.model_hint)
};
/// `arch`: the model's architecture, as a file's hint names it
bool control_vector_tables(const ControlVectorSpec& spec, const std::string& arch, int64_t n_layers, int64_t n_embd,
                           ControlVectorTables& out, std::string& err);
/// The start's lines about them, on stderr: the warnings, then the mode, the layers and the files
void print_control_vector(const ControlVectorSpec& spec, const ControlVectorTables& tables);

/// The tables on the current device, put into `table` as `blk.<l>.cvec`.
class ControlVector {
public:
    bool load(const ControlVectorSpec& spec, const ModelGeometry& g, WeightTable& table, std::string& err);
    const ControlVectorTables& tables() const { return t_; }

private:
    DeviceBuffer dev_;
    ControlVectorTables t_;
};

}   // namespace lamina::core
