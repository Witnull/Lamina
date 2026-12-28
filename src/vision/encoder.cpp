// src/vision/encoder.cpp - which encoder a picture's rows come from (include/lamina/vision/encoder.hpp).
#include "backends.hpp"
#include "lamina/platform/utf8_path.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "lamina/vision/projector.hpp"

#include <cstdint>
#include <cstdio>
#include <exception>

namespace lamina::vision {

bool Encoder::encode(const Rgb& picture, Rows& out, std::string& err) {
    try {
        return encode_planes(projector_planes(picture, projector()), out, err);
    } catch (const std::exception& e) {
        err = e.what();
        return false;
    }
}

bool write_rows(std::FILE* f, const Rows& rows) {
    const int32_t header[] = {program::proto::kRowsRecord, rows.n, rows.nx, rows.ny, rows.n_embd};
    const size_t floats = (size_t) rows.n * (size_t) rows.n_embd;
    return rows.data.size() >= floats && std::fwrite(header, sizeof header, 1, f) == 1 &&
           std::fwrite(rows.data.data(), sizeof(float), floats, f) == floats;
}

bool write_rows(const std::string& path, const Rows& rows) {
    std::FILE* f = platform::open_utf8(path, true);
    if (f == nullptr) return false;
    const bool ok = write_rows(f, rows);
    return std::fclose(f) == 0 && ok;
}

uint64_t encoder_gpu_bytes(const EncoderParams& params, std::string& err) { return cuda_encoder_bytes(params, err); }

std::unique_ptr<Encoder> open_encoder(const EncoderParams& params, std::string& err) {
    return params.gpu ? open_cuda_encoder(params, err) : open_ggml_encoder(params, err);
}

}   // namespace lamina::vision
