// src/core/control_vector.cpp - see include/lamina/core/control_vector.hpp.
#include "lamina/core/control_vector.hpp"

#include "lamina/artifact/block_name.hpp"
#include "lamina/artifact/ggml_type.hpp"
#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/kernels/cvec.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string_view>

namespace lamina::core {

bool parse_control_vectors(const std::string& list, bool scaled, std::vector<ControlVectorSpec::File>& out,
                           std::string& err) {
    for (size_t at = 0;;) {
        const size_t comma = std::min(list.find(',', at), list.size());
        const std::string item = list.substr(at, comma - at);
        ControlVectorSpec::File f;
        f.path = item;
        if (scaled) {
            const size_t colon = item.rfind(':');
            const std::string num = colon == std::string::npos ? std::string() : item.substr(colon + 1);
            char* end = nullptr;
            errno = 0;
            const double s = num.empty() ? 0.0 : std::strtod(num.c_str(), &end);
            if (colon == std::string::npos || colon == 0 || num.empty() || *end != '\0' || errno != 0 ||
                !std::isfinite(s)) {
                err = "--control-vector-scaled: expected FILE:SCALE, got '" + item + "'";
                return false;
            }
            f.path = item.substr(0, colon);
            f.scale = (float) s;
        }
        if (f.path.empty()) {
            err = scaled ? "--control-vector-scaled: an empty file name" : "--control-vector: an empty file name";
            return false;
        }
        out.push_back(f);
        if (comma == list.size()) return true;
        at = comma + 1;
    }
}

bool parse_control_vector_flag(const std::string& a, const std::function<std::string()>& next, ControlVectorSpec& spec,
                               std::string& err) {
    if (a.rfind("--control-vector", 0) != 0 && a.rfind("--cvec-", 0) != 0) return false;
    if (a == "--control-vector" || a == "--control-vector-scaled") {
        parse_control_vectors(next(), a == "--control-vector-scaled", spec.files, err);
    } else if (a == "--control-vector-layer-range") {
        spec.first = std::atoi(next().c_str());
        spec.last = std::atoi(next().c_str());
    } else if (a == "--cvec-mode") {
        const std::string m = next();
        spec.project = m == "project";
        if (m != "add" && m != "project") err = "--cvec-mode: add or project, not '" + m + "'";
    } else if (a == "--cvec-dir") {
        constexpr std::string_view kSingle = "single:";
        const std::string d = next();
        char* end = nullptr;
        const char* const digits = d.c_str() + std::min(kSingle.size(), d.size());
        const long l = d.rfind(kSingle, 0) == 0 ? std::strtol(digits, &end, 10) : -1;
        const bool per_layer = d == "per-layer";
        spec.single = per_layer ? -1 : (int) l;
        if (!per_layer && (l < 1 || end == digits || *end != '\0'))
            err = "--cvec-dir: per-layer or single:L (L >= 1), not '" + d + "'";
    } else {
        err = "unknown argument: " + a;
    }
    return true;
}

namespace {
constexpr std::string_view kDirection = "direction.";
constexpr const char* kModelHint = "controlvector.model_hint";

/// The models whose engine paths take control vectors
struct SteeredModel {
    std::string_view arch;
    int64_t n_embd;
    const char* title;
};
constexpr SteeredModel kSteeredModels[] = {
    {"qwen4exp", kCompiledShapes[kShapeFlashNext].n_embd, kShapeTitles[kShapeFlashNext]},
    {"qwen4exp", kCompiledShapes[kShapeQwen4A3B].n_embd, kShapeTitles[kShapeQwen4A3B]},
    {"qwen35moe", 2048, "Qwen3.6-35B-A3B"},
    {"qwen35", 5120, "Qwen3.8-27B"},
};

std::string model_hint(const lamina::GgufFile& gguf) {
    const lamina::MetaValue* hint = gguf.get(kModelHint);
    return hint != nullptr && hint->type == lamina::MetaType::STRING ? hint->s : std::string();
}

// the layer a tensor named "direction.<l>" is for, -1 for another name (or a layer below 1)
long direction_layer(const std::string& name) {
    if (name.rfind(kDirection, 0) != 0 || name.size() == kDirection.size() ||
        !std::isdigit((unsigned char) name[kDirection.size()]))
        return -1;
    char* end = nullptr;
    const long l = std::strtol(name.c_str() + kDirection.size(), &end, 10);
    return *end == '\0' && l >= 1 ? l : -1;
}
}   // namespace

std::string control_vector_problem(const lamina::GgufFile& gguf, int64_t n_embd) {
    int found = 0;
    for (const lamina::TensorInfo& t : gguf.tensors()) {
        if (direction_layer(t.name) < 0) return t.name + " is not a direction.<layer> tensor of a layer from 1 on";
        if (t.type != GgmlType::F32 || t.n_dims() != 1 || t.shape[0] != (uint64_t) n_embd)
            return t.name + " must be " + std::to_string((long long) n_embd) + " F32 values (the model's n_embd)";
        if (!gguf.in_bounds(t)) return t.name + " lies past the end of the file";
        ++found;
    }
    if (found == 0) return "no direction.<layer> tensors (not a control vector)";
    return {};
}

const char* control_vector_model(const lamina::GgufFile& gguf, std::string& why) {
    const std::vector<lamina::TensorInfo>& ts = gguf.tensors();
    const int64_t width = ts.empty() || ts.front().n_dims() != 1 ? 0 : (int64_t) ts.front().shape[0];
    const std::string hint = model_hint(gguf);
    const SteeredModel* found = nullptr;
    for (const SteeredModel& m : kSteeredModels)
        if (m.n_embd == width && (found == nullptr || m.arch == hint)) found = &m;
    why = control_vector_problem(gguf, found != nullptr ? found->n_embd : kSteeredModels[0].n_embd);
    return why.empty() ? found->title : nullptr;
}

bool control_vector_tables(const ControlVectorSpec& spec, const std::string& arch, int64_t n_layers, int64_t n_embd,
                           ControlVectorTables& out, std::string& err) {
    out = ControlVectorTables{};
    if (spec.files.empty()) {
        err = "control vector: no file";
        return false;
    }
    // every file's directions times its scale, summed per layer (llama.cpp's common_control_vector_load)
    std::vector<double> sum((size_t) (n_layers * n_embd), 0.0);
    std::vector<bool> have((size_t) n_layers, false);
    for (const ControlVectorSpec::File& f : spec.files) {
        try {
            const lamina::GgufFile gguf(f.path);
            if (const std::string hint = model_hint(gguf); !hint.empty() && hint != arch)
                out.warnings.push_back(f.path + " was made for '" + hint + "', not " + arch);
            // its header (lamina check says the same of it), then its values
            if (std::string e = control_vector_problem(gguf, n_embd); !e.empty()) {
                err = f.path + ": " + e;
                return false;
            }
            for (const lamina::TensorInfo& t : gguf.tensors()) {
                const long l = direction_layer(t.name);   // (the check above held every name to it)
                const uint64_t bytes = (uint64_t) n_embd * 4;
                if (l >= n_layers) continue;   // past the model's layers: llama.cpp ignores it too
                std::vector<float> v((size_t) n_embd);
                std::memcpy(v.data(), gguf.tensor_data(t), bytes);
                for (int64_t j = 0; j < n_embd; ++j) {
                    if (!std::isfinite(v[(size_t) j])) {
                        err = f.path + ": " + t.name + " holds a value that is not finite";
                        return false;
                    }
                    sum[(size_t) (l * n_embd + j)] += (double) f.scale * v[(size_t) j];
                }
                have[(size_t) l] = true;
            }
        } catch (const std::exception& e) {
            err = f.path + ": " + e.what();
            return false;
        }
    }
    out.first = spec.first <= 0 ? 1 : spec.first;
    out.last = spec.last <= 0 || spec.last >= n_layers ? n_layers - 1 : spec.last;
    if (spec.single >= 0 && !spec.project) {
        err = "--cvec-dir single:L applies to --cvec-mode project";
        return false;
    }
    if (spec.single >= 0 && (spec.single >= n_layers || !have[(size_t) spec.single])) {
        err = "--cvec-dir single:" + std::to_string(spec.single) + ": the files have no direction for that layer";
        return false;
    }
    for (int64_t l = out.first; l <= out.last; ++l) {
        const int64_t src = spec.single >= 0 ? spec.single : l;
        if (!have[(size_t) src]) continue;
        const double* d = sum.data() + (size_t) (src * n_embd);
        double nrm = 0.0;
        for (int64_t j = 0; j < n_embd; ++j) nrm += d[j] * d[j];
        nrm = std::sqrt(nrm);
        if (nrm == 0.0) continue;
        const size_t at = out.rows.size();
        out.rows.resize(at + (size_t) (2 * n_embd), 0.0f);
        float* a = out.rows.data() + at;
        float* u = a + n_embd;
        const double k = 1.0 / std::sqrt(nrm);   // u = sqrt(s) v, s = |d|, v = d / |d|
        for (int64_t j = 0; j < n_embd; ++j) {
            if (spec.project) u[j] = (float) (d[j] * k);
            else a[j] = (float) d[j];
        }
        out.layers.push_back(l);
    }
    if (out.layers.empty()) {
        err = "control vector: no direction in layers " + std::to_string((long long) out.first) + ".." +
              std::to_string((long long) out.last);
        return false;
    }
    return true;
}

void print_control_vector(const ControlVectorSpec& spec, const ControlVectorTables& t) {
    for (const std::string& w : t.warnings) std::fprintf(stderr, "lamina: control vector: %s\n", w.c_str());
    std::string files;
    for (const ControlVectorSpec::File& f : spec.files)
        files += (files.empty() ? "" : ", ") + f.path + " x " + std::to_string(f.scale);
    std::fprintf(stderr, "lamina: control vector (%s%s), layers %lld..%lld (%zu steered): %s\n",
                 spec.project ? "project" : "add",
                 spec.single >= 0 ? (", the direction of layer " + std::to_string(spec.single)).c_str() : "",
                 (long long) t.first, (long long) t.last, t.layers.size(), files.c_str());
}

bool ControlVector::load(const ControlVectorSpec& spec, const ModelGeometry& g, WeightTable& table, std::string& err) {
    if (!lamina::kernels::cvec_supported(g.n_embd)) {
        err = "control vector: no kernel for n_embd " + std::to_string((long long) g.n_embd);
        return false;
    }
    if (!control_vector_tables(spec, "qwen4exp", g.n_layers, g.n_embd, t_, err)) return false;
    const size_t bytes = t_.rows.size() * sizeof(float);
    if (!dev_.alloc(bytes) || cudaMemcpy(dev_, t_.rows.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "control vector: cannot place its " + std::to_string(bytes) + " bytes on the GPU";
        return false;
    }
    for (size_t i = 0; i < t_.layers.size(); ++i) {
        WeightRef r;
        r.data = dev_.as<const float>() + i * (size_t) (2 * g.n_embd);
        r.bytes = (uint64_t) (2 * g.n_embd) * sizeof(float);
        r.ne0 = g.n_embd;
        r.ne1 = 2;
        r.kind = WeightKind::F32;
        table.put(block_name(t_.layers[i], "cvec"), r);
    }
    return true;
}

}   // namespace lamina::core
