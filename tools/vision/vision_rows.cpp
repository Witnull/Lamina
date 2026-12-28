// tools/vision/vision_rows.cpp - the image encoder (include/lamina/vision/encoder.hpp) as a program over picture
// files, for comparing its rows: two encoders, two builds, a GPU's against the CPU's.  lamina runs the same
// encoder in its own process (src/server/vision.cpp); this is no part of a release.
//
//   vision_rows --mmproj <mmproj.gguf> [--gpu [--device N]] [--threads N] [--max-tokens N] [--min-tokens N]
//               [--flash-attn on|off] [--q8 mmq|fp16]
//   --gpu           the engine's kernels on CUDA device N (default 0, of those CUDA_VISIBLE_DEVICES leaves); without
//                   it the CPU's graph
//   --flash-attn    the CPU's attention: off computes it as two products in FP32, the reference a GPU's rows are
//                   measured against
//   --q8            a GPU, a Q8_0 projector: its products through MMQ (the default) or as FP16 products
//   --lent          a GPU: the encoder in memory this program allocates for it first (encoder_gpu_bytes), as the
//                   server lends it expert-cache slots: the same rows, and what a loan must hold
//   --model <file>  taken and not read (the encoder programs before this one named the text model)
//
// It prints "READY <n_embd>", then per stdin line
//   ENC <image path> <output path>   ->  "OK <n_tokens> <nx> <ny> <ms>"  or  "ERR <message>"
//   FRAMES <output path>\t<frame>[\t<frame>]   ->  the same for a video's group of frames (picture files already
//                                             at its plan's size: include/lamina/vision/video.hpp) through
//                                             encode_frames
//   PLAN <frames> <fps> <width> <height> [<start> <end>]   ->  "OK {json}": the video plan of a stream of that many
//                                             frames, rate and displayed size (first, frames, width, height,
//                                             per_group, group_tokens, times); its part from start to end seconds
//                                             (either one -1: the video's own)
//   QUIT
// The output file is  int32 {0x31455653 'SVE1', n_tokens, nx, ny, n_embd}  then float32 [n_tokens][n_embd],
// row i at grid position (x = i % nx, y = i / nx): the record the engine reads a picture from.
#include "lamina/vision/encoder.hpp"
#include "lamina/vision/projector.hpp"
#include "lamina/vision/video.hpp"

#include <cuda_runtime.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

namespace {

using lamina::vision::Encoder;
using lamina::vision::EncoderParams;
using lamina::vision::FlashAttention;
using lamina::vision::Rows;

// "ENC <image> <out>": the image path ends at the last " " before the output path
bool parse_enc(const std::string& line, std::string& img, std::string& out) {
    if (line.rfind("ENC ", 0) != 0) return false;
    const std::string rest = line.substr(4);
    const size_t sp = rest.rfind(' ');
    if (sp == std::string::npos || sp == 0) return false;
    img = rest.substr(0, sp);
    out = rest.substr(sp + 1);
    return !img.empty() && !out.empty();
}

// "FRAMES <out>\t<first>[\t<second>]"
bool parse_frames(const std::string& line, std::string& out, std::vector<std::string>& frames) {
    if (line.rfind("FRAMES ", 0) != 0) return false;
    std::vector<std::string> f;
    size_t at = 7;
    for (size_t tab; (tab = line.find('\t', at)) != std::string::npos; at = tab + 1)
        f.push_back(line.substr(at, tab - at));
    f.push_back(line.substr(at));
    if (f.size() < 2 || f.size() > 3) return false;
    out = f[0];
    frames.assign(f.begin() + 1, f.end());
    return !out.empty();
}

/// An answer line, seen at once by the program at the other end of the pipe
void say(const std::string& line) {
    std::printf("%s\n", line.c_str());
    std::fflush(stdout);
}

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Args {
    EncoderParams params;
    bool lent = false;   // --lent: the encoder on memory allocated here, as the engine lends it
};

/// The command line into `o`: 0, else the exit code with the reason on stderr
int parse_args(int argc, char** argv, Args& o) {
    EncoderParams& p = o.params;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "%s needs a value\n", a.c_str());
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--mmproj") p.mmproj = next();
        else if (a == "--model") (void) next();   // not read
        else if (a == "--gpu") p.gpu = true;
        else if (a == "--device") p.device = std::atoi(next().c_str());
        else if (a == "--threads") p.threads = std::atoi(next().c_str());
        else if (a == "--max-tokens") p.max_tokens = std::atoi(next().c_str());
        else if (a == "--min-tokens") p.min_tokens = std::atoi(next().c_str());
        else if (a == "--q8") p.q8_fp16 = next() == "fp16";
        else if (a == "--lent") o.lent = true;
        else if (a == "--flash-attn") p.flash_attention = next() == "off" ? FlashAttention::off : FlashAttention::on;
        else {
            std::fprintf(stderr, "unknown argument %s\n", a.c_str());
            return 2;
        }
    }
    if (!p.mmproj.empty()) return 0;
    std::fprintf(stderr,
                 "usage: vision_rows --mmproj <mmproj.gguf> [--gpu [--device N]] [--threads N] [--max-tokens N] "
                 "[--min-tokens N] [--flash-attn on|off] [--q8 mmq|fp16]\n");
    return 2;
}

/// The encoder's memory allocated here and lent to it; false with the reason answered
bool lend_memory(EncoderParams& params) {
    std::string err;
    params.gpu_arena_bytes = lamina::vision::encoder_gpu_bytes(params, err);
    if (params.gpu_arena_bytes == 0 || cudaSetDevice(params.device) != cudaSuccess ||
        cudaMalloc(&params.gpu_arena, params.gpu_arena_bytes) != cudaSuccess) {
        say("ERR no memory to lend the encoder (" + err + ")");
        return false;
    }
    std::fprintf(stderr, "vision_rows: %.0f MiB lent to the encoder\n", (double) params.gpu_arena_bytes / 1048576.0);
    return true;
}

/// A picture at the projector's limit, as the server's start encodes one, so the first picture's time is a picture's
/// and not the kernels' first launch
void warm_up(Encoder& enc) {
    const auto t0 = std::chrono::steady_clock::now();
    lamina::vision::Rgb grey;
    grey.w = grey.h = 2048;
    grey.px.assign((size_t) grey.w * grey.h * 3, 128);
    Rows rows;
    std::string why;
    if (!enc.encode(grey, rows, why)) rows.n = 0;
    std::fprintf(stderr, "vision_rows: warmed up at %d image tokens in %.1f s%s%s\n", rows.n, seconds_since(t0),
                 why.empty() ? "" : ": ", why.c_str());
}

/// `values` joined by commas, each as `text` writes it
template <class T, class Text> std::string joined(const std::vector<T>& values, Text&& text) {
    std::string out;
    for (const T& v : values) out += (out.empty() ? "" : ",") + text(v);
    return out;
}

/// "PLAN <frames> <fps> <width> <height> [<start> <end>]": the answer, the plan as JSON
std::string plan_answer(const std::string& line, const EncoderParams& params) {
    lamina::vision::VideoStream vs;
    lamina::vision::VideoRange range;
    long long frames = 0;
    const int got = std::sscanf(line.c_str(), "PLAN %lld %lf %d %d %lf %lf", &frames, &vs.fps, &vs.width, &vs.height,
                                &range.start, &range.end);
    if (got != 4 && got != 6) return "ERR expected: PLAN <frames> <fps> <width> <height> [<start> <end>]";
    vs.frames = frames;
    lamina::vision::Projector header;
    lamina::vision::VideoPlan plan;
    std::string why;
    try {
        header.open(params);
    } catch (const std::exception& e) {
        return std::string("ERR ") + e.what();
    }
    if (!lamina::vision::plan_video(header, vs, params.max_tokens, plan, why, range)) return "ERR " + why;
    return "OK {\"first\": " + std::to_string(plan.first) + ", \"frames\": [" +
           joined(plan.frames, [](int64_t f) { return std::to_string(f); }) +
           "], \"width\": " + std::to_string(plan.width) + ", \"height\": " + std::to_string(plan.height) +
           ", \"per_group\": " + std::to_string(plan.per_group) +
           ", \"group_tokens\": " + std::to_string(plan.group_tokens) + ", \"times\": [" +
           joined(plan.times, [](double t) { return "\"" + lamina::vision::video_time_text(t) + "\""; }) + "]}";
}

/// The rows of a picture, or of a video's group of frames, written to a file: the answer, their count and the time
std::string encode_answer(const std::string& line, Encoder& enc) {
    std::string img, out;
    std::vector<std::string> files;
    const bool video = parse_frames(line, out, files);
    if (!video && !parse_enc(line, img, out))
        return "ERR expected: ENC <image> <output>, or FRAMES <output>\t<frame>[\t<frame>]";
    if (!video) files = {img};
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<lamina::vision::Rgb> pictures(files.size());
    std::string err;
    for (size_t f = 0; f < files.size(); ++f)
        if (!lamina::vision::decode_file(files[f], pictures[f], err))
            return "ERR cannot read the image " + files[f] + " (" + err + ")";
    Rows rows;
    const bool ok = video ? enc.encode_frames(pictures[0], pictures.size() > 1 ? &pictures[1] : nullptr, rows, err)
                          : enc.encode(pictures[0], rows, err);
    if (!ok) return "ERR " + (err.empty() ? "the image encoder failed" : err);
    if (!lamina::vision::write_rows(out, rows)) return "ERR cannot write " + out;
    char text[96];
    std::snprintf(text, sizeof text, "OK %d %d %d %.0f", rows.n, rows.nx, rows.ny, seconds_since(t0) * 1e3);
    return text;
}

}   // namespace

int main(int argc, char** argv) {
    Args args;
    if (const int rc = parse_args(argc, argv, args); rc != 0) return rc;
    if (args.lent && args.params.gpu && !lend_memory(args.params)) return 1;
    const auto load_t0 = std::chrono::steady_clock::now();
    std::string err;
    const std::unique_ptr<Encoder> enc = lamina::vision::open_encoder(args.params, err);
    if (!enc) {
        say("ERR cannot load the image encoder " + args.params.mmproj + " (" + err + ")");
        return 1;
    }
    std::fprintf(stderr, "vision_rows: the projector loaded in %.1f s\n", seconds_since(load_t0));
    if (args.params.gpu) warm_up(*enc);
    say("READY " + std::to_string(enc->n_embd()));
    for (std::string line; std::getline(std::cin, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line == "QUIT") break;
        say(line.rfind("PLAN ", 0) == 0 ? plan_answer(line, args.params) : encode_answer(line, *enc));
    }
    return 0;
}
