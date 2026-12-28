// The server's image encoder (src/server/vision.hpp) over a small projector made here, on the CPU: what requests are
// planned by is known before the encoder is loaded and after it is unloaded, and answered while it encodes; a client
// that leaves ends its video's encoding between two groups, and no half written file stays; a request's pictures are
// all read before the first is encoded.
#include "check.hpp"
#include "engine.hpp"
#include "process.hpp"
#include "projector_file.hpp"
#include "vision.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;
using namespace lamina;

namespace {

/// a tower as Qwen's (it takes videos), `kWidth` wide in two heads, of `blocks` blocks
projector_file::File qwen_tower(int blocks) {
    constexpr uint32_t kWidth = 16, kPatch = 16, kRows = 32, kSide = 8;
    projector_file::File f;
    f.strs = {{"general.architecture", "clip"}, {"clip.projector_type", "qwen3vl_merger"}};
    f.bools = {{"clip.has_vision_encoder", true}, {"clip.use_gelu", true}};
    f.u32s = {{"clip.vision.embedding_length", kWidth},        {"clip.vision.attention.head_count", 2},
              {"clip.vision.block_count", (uint32_t) blocks},  {"clip.vision.projection_dim", kRows},
              {"clip.vision.feed_forward_length", 2 * kWidth}, {"clip.vision.patch_size", kPatch},
              {"clip.vision.image_size", kSide * kPatch},      {"clip.vision.spatial_merge_size", 2}};
    f.f32s = {{"clip.vision.attention.layer_norm_epsilon", 1e-6f}};
    f.f32_arrays = {{"clip.vision.image_mean", {0.5f, 0.5f, 0.5f}}, {"clip.vision.image_std", {0.5f, 0.5f, 0.5f}}};
    const auto add = [&](const std::string& name, std::vector<int64_t> ne) {
        size_t n = 1;
        for (const int64_t d : ne) n *= (size_t) d;
        f.tensors.push_back({name, std::move(ne), std::vector<float>(n, 0.01f)});
    };
    add("v.patch_embd.weight", {kPatch, kPatch, 3, kWidth});
    add("v.patch_embd.weight.1", {kPatch, kPatch, 3, kWidth});
    add("v.patch_embd.bias", {kWidth});
    add("v.position_embd.weight", {kWidth, kSide * kSide});
    for (int il = 0; il < blocks; ++il) {
        const std::string b = "v.blk." + std::to_string(il) + ".";
        const auto layer = [&](const char* name, int64_t in, int64_t out) {
            add(b + name + ".weight", {in, out});
            add(b + name + ".bias", {out});
        };
        layer("attn_qkv", kWidth, 3 * kWidth);
        layer("attn_out", kWidth, kWidth);
        layer("ffn_up", kWidth, 2 * kWidth);
        layer("ffn_down", 2 * kWidth, kWidth);
        for (const char* norm : {"ln1", "ln2"})
            for (const char* part : {".weight", ".bias"}) add(b + norm + part, {kWidth});
    }
    for (const char* part : {".weight", ".bias"}) add(std::string("v.post_ln") + part, {kWidth});
    add("mm.0.weight", {4 * kWidth, 4 * kWidth});
    add("mm.0.bias", {4 * kWidth});
    add("mm.2.weight", {4 * kWidth, kRows});
    add("mm.2.bias", {kRows});
    return f;
}

/// a video of `groups` pairs of 256x256 frames, planned and read
Medium video(const std::string& key, int groups) {
    constexpr int kSide = 256;
    auto job = std::make_shared<VideoJob>();
    job->key = key;
    job->width = job->height = kSide;
    job->per_group = 2;
    for (int i = 0; i < 2 * groups; ++i) {
        job->frames.push_back(i);
        job->pixels.emplace_back((size_t) kSide * kSide * 3, (uint8_t) i);
    }
    Medium m;
    m.video = std::move(job);
    return m;
}

/// a square picture of one grey as a BMP file's bytes, a request's Medium
Medium picture(uint8_t grey, int side) {
    const auto le = [](uint32_t v, int bytes) {
        std::string s;
        for (int i = 0; i < bytes; ++i) s += (char) (v >> (8 * i) & 0xff);
        return s;
    };
    constexpr uint32_t kHeaders = 14 + 40;
    const uint32_t row = ((uint32_t) side * 3 + 3) / 4 * 4, pixels = row * (uint32_t) side;
    Medium m;
    m.source = "BM" + le(kHeaders + pixels, 4) + le(0, 4) + le(kHeaders, 4) + le(40, 4) + le((uint32_t) side, 4) +
               le((uint32_t) side, 4) + le(1, 2) + le(24, 2) + le(0, 4) + le(pixels, 4) + std::string(16, '\0') +
               std::string(pixels, (char) grey);
    m.is_bytes = true;
    return m;
}

/// the rows' files in `dir`
int rows_files(const std::string& dir) {
    int n = 0;
    for (const auto& e : fs::directory_iterator(u8_path(dir))) n += e.path().extension() == ".sve";
    return n;
}

bool says(const std::string& why, const char* part) { return why.find(part) != std::string::npos; }

}   // namespace

int main() {
    const fs::path dir = fs::temp_directory_path() / ("lamina-vision-test-" + std::to_string(std::rand()));
    fs::create_directories(dir);
    qwen_tower(24).write(dir / "mmproj.gguf");
    // (no ffmpeg by that name: the refusal is the projector's word that it takes videos)
    const json cfg = {{"mmproj", u8_str(dir / "mmproj.gguf")}, {"threads", 1}, {"ffmpeg", u8_str(dir / "no-ffmpeg")}};
    {
        Vision v(cfg, true);
        CHECK(says(v.video_refusal(), "is not a file"));
        v.restart();
        CHECK(v.alive() && says(v.video_refusal(), "is not a file"));

        const fs::path rows = u8_path(v.dir) / "left-video.sve";
        Cancel cancel;
        std::atomic<bool> over{false};
        std::string outcome;
        std::thread encoding([&] {
            try {
                v.encode_all({video("left", 400)}, &cancel);
                outcome = "encoded";
            } catch (const ClientGone&) {
                outcome = "left";
            } catch (const std::exception& e) {
                outcome = e.what();
            }
            over = true;
        });
        while (!fs::exists(rows) && !over) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        CHECK(says(v.video_refusal(), "is not a file"));   // (GET /health's)
        bool held = true;
        try {
            v.earlier_upload("lamina-media:0123456789abcdef0123456789abcdef");
        } catch (const MediaNotHeld&) {
            held = false;
        }
        CHECK(!held && !over);
        cancel.set();
        encoding.join();
        if (outcome != "left") std::fprintf(stderr, "  %s\n", outcome.c_str());
        CHECK(outcome == "left" && !fs::exists(rows));

        // the encoder is whole after it; the rows are found again
        const std::vector<EncodedMedium> a = v.encode_all({video("whole", 3)}, nullptr);
        CHECK(a.size() == 1 && a[0].rows == std::vector<int64_t>(3, 64) && a[0].keys.size() == 3);
        CHECK(fs::file_size(u8_path(a[0].file)) == 3 * (5 * 4 + 64 * 32 * 4));
        CHECK(v.encode_all({video("whole", 3)}, nullptr)[0].file == a[0].file);

        // a request's pictures are read first: one that cannot be ends it with none encoded
        const int before = rows_files(v.dir);
        Medium broken;
        broken.source = "BM, no picture";
        broken.is_bytes = true;
        std::string refused;
        try {
            v.encode_all({picture(40, 64), broken}, nullptr);
        } catch (const std::invalid_argument& e) {
            refused = e.what();
        }
        CHECK(!refused.empty() && rows_files(v.dir) == before);
        // each once, in order, beside one encoded for an earlier request
        const std::string alone = v.encode(picture(80, 128).source, true).first;
        const std::vector<EncodedMedium> all =
            v.encode_all({picture(40, 64), picture(80, 128), picture(40, 64), picture(120, 96)}, nullptr);
        CHECK(all.size() == 4 && all[0].file == all[2].file && all[1].file == alone && all[3].file != all[0].file);
        CHECK(rows_files(v.dir) == before + 3);
        CHECK(all[0].rows == std::vector<int64_t>{9} && all[1].rows == std::vector<int64_t>{16});   // (8 tokens at
                                                                                                    // least)

        v.unload();
        CHECK(!v.alive() && says(v.video_refusal(), "is not a file"));
    }
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (fails) std::fprintf(stderr, "vision_test: %d failed\n", fails);
    else std::fprintf(stderr, "vision_test: ok\n");
    return fails ? 1 : 0;
}
