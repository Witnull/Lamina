// src/server/vision.cpp - the resident image encoder (vision.hpp).
#include "vision.hpp"

#include "base64.hpp"
#include "http_client.hpp"
#include "log.hpp"
#include "pictures.hpp"
#include "process.hpp"
#include "service.hpp"
#include "sha256.hpp"

#include "lamina/artifact/gguf_reader.hpp"
#include "lamina/platform/memory.hpp"   // total_ram, parse_size, size_text: the media settings, encoder or not
#include "lamina/platform/whole_file.hpp"
#include "lamina/program/gpu_cards.hpp"
#include "lamina/program/serve_protocol.hpp"
#include "lamina/vision/image.hpp"
#if LAMINA_VISION
#include "lamina/core/gpu_select.hpp"
#include "lamina/platform/notice.hpp"
#include "lamina/platform/spill.hpp"
#include "lamina/vision/encoder.hpp"
#include "lamina/vision/projector.hpp"
#include "lamina/vision/video.hpp"
#endif

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <thread>

namespace lamina {
namespace fs = std::filesystem;
namespace {
/// the entry of `list` (the least recently used first) that `is` holds for, made the most recently used; null for none
template <class T, class Is> T* touched(std::vector<T>& list, Is is) {
    const auto it = std::find_if(list.begin(), list.end(), is);
    if (it == list.end()) return nullptr;
    std::rotate(it, it + 1, list.end());
    return &list.back();
}

/// a file being made: removed unless it is `done`
struct Unfinished {
    fs::path path;
    bool done = false;
    ~Unfinished() {
        std::error_code ec;
        if (!done) fs::remove(path, ec);
    }
};

/// the warm-up's picture: a grey square well above any limit (the encoder scales it down: a picture at its limit)
vision::Rgb warmup_picture() {
    constexpr int kSide = 2048;
    constexpr uint8_t kGrey = 128;
    vision::Rgb grey;
    grey.w = grey.h = kSide;
    grey.px.assign((size_t) grey.w * grey.h * 3, kGrey);
    return grey;
}

/// a directory for the pictures' rows whose path has no space (the engine's GENI line splits at spaces), this
/// process's own under `lamina-vision` (lamina/platform/spill.hpp: it holds a lock there for its life, and a start
/// removes the folders of the servers that ended without removing theirs, killed or crashed: each kept the rows of
/// its pictures and videos, up to gigabytes): in the system temp directory while that path has none, then in the
/// working directory, then at the system drive's root; in the temp directory as the last resort
std::string work_dir(lamina::platform::SpillDir& own) {
    std::vector<fs::path> parents = {u8_path(temp_dir())};
    std::error_code ec;
    parents.push_back(fs::current_path(ec));
#ifdef _WIN32
    const char* drive = std::getenv("SystemDrive");
    parents.push_back(u8_path(std::string(drive != nullptr ? drive : "C:") + "\\"));
#endif
    parents.push_back(u8_path(temp_dir()));
    std::string err;
    for (size_t i = 0; i < parents.size(); ++i) {
        const std::string root = u8_str(parents[i] / "lamina-vision");
        if (root.find(' ') != std::string::npos && i + 1 < parents.size()) continue;
        int cleaned = 0;
        if (!own.open(root, err, &cleaned)) continue;
        if (cleaned > 0)
            std::fprintf(stderr, LAMINA_VISION_LOG "%s: the image encoder's folders of ended servers removed (%d)\n",
                         root.c_str(), cleaned);
        return own.path();
    }
    throw std::runtime_error("no directory for the image encoder's files could be made: " + err);
}

}   // namespace

std::string media_list_path(const std::string& vision_dir) {
    return u8_str(u8_path(vision_dir) / ("req-" + random_hex(12) + ".svl"));
}

void write_media_list(const std::string& path, const std::vector<std::string>& parts) {
    std::string text(program::proto::kRowsList);
    for (const std::string& p : parts) text += p + "\n";
    std::ofstream f(u8_path(path), std::ios::binary | std::ios::trunc);
    if (f) f.write(text.data(), (std::streamsize) text.size());
    if (!f) throw std::runtime_error("the image embeddings could not be written: " + path);
}

std::optional<double> timeout_env(const char* name, double dflt) {
    double v = dflt;
    if (const char* s = std::getenv(name)) {
        try {
            v = std::stod(s);
        } catch (const std::exception&) {
            v = dflt;
        }
    }
    if (v <= 0) return std::nullopt;
    return v;
}

bool device_path(const std::string& path) {
    const std::string p = replace_all(path, "/", "\\");
    if (starts_with(p, "\\??\\")) return true;
    const size_t n = p.find_first_not_of('\\');   // \\.\ and \\?\, after any number of separators
    if (n == std::string::npos || n < 2) return false;
    const std::string_view rest = std::string_view(p).substr(n);
    return rest == "." || rest == "?" || starts_with(rest, ".\\") || starts_with(rest, "?\\");
}

bool share_path(const std::string& path) {
    const size_t n = replace_all(path, "/", "\\").find_first_not_of('\\');
    return n != std::string::npos && n >= 2 && !device_path(path);
}

std::string projector_type(const std::string& mmproj) {
    try {
        const lamina::GgufFile g(mmproj);
        for (const char* key : vision::kProjectorTypeKeys) {
            const lamina::MetaValue* v = g.get(key);
            if (v != nullptr && v->type == lamina::MetaType::STRING && !v->s.empty()) return v->s;
        }
    } catch (const std::exception&) {   // not a GGUF it reads: the encoder says so
    }
    return "";
}

std::string projector_refusal(const std::string& mmproj) {
#if LAMINA_VISION
    try {
        vision::EncoderParams p;
        p.mmproj = mmproj;
        vision::Projector header;
        header.open(p);
    } catch (const std::exception& e) {
        return e.what();
    }
#else
    (void) mmproj;
#endif
    return {};
}

bool vision_built() {
#if LAMINA_VISION
    return true;
#else
    return false;
#endif
}

const char* vision_not_built() { return "this lamina was built without the image encoder (LAMINA_BUILD_VISION=OFF)"; }

#if LAMINA_VISION
struct Vision::Loaded {
    std::unique_ptr<vision::Encoder> encoder;
    int device = -1;                // a resident GPU encoder's CUDA device, kept from the engine's resets
    std::function<void()> unlend;   // a lease in the engine's memory: given back after the encoder
    std::string where;              // a lease: what it runs in
    double waited = 0;              // a lease: how long the engine took to lend (it waits for a prompt it reads)
    std::chrono::steady_clock::time_point since = std::chrono::steady_clock::now();
    int pictures = 0;
    ~Loaded() {
        encoder.reset();
        if (unlend) unlend();
        if (device >= 0) core::gpu_keep(device, false);
    }
};
struct Vision::Plan {
    vision::EncoderParams params;
    std::string where = "on the CPU";   // "on GPU 1, NVIDIA GeForce RTX 3090"
    uint64_t need = 0;                  // borrowing: what the encoder takes of its GPU
    bool said_free = false, said_cpu = false;
};
struct Vision::Inputs {
    vision::ProjectorParams proj;
    int max_tokens = 0;   // the section's limit a picture (0: the projector's own)
    FfmpegTools ff;
};
namespace {
/// a whole number of the vision section's (0: none given)
int whole_number(const json& cfg, const char* key) {
    const json& v = jget(cfg, key);
    return v.is_number() ? (int) v.get<double>() : 0;
}
/// the encoder's parameters as the vision section `cfg` names them, but for its GPU
vision::EncoderParams encoder_params(const json& cfg) {
    vision::EncoderParams p;
    p.mmproj = jstr(cfg, "mmproj");
    p.gpu = truthy(jget(cfg, "gpu"));
    p.threads = whole_number(cfg, "threads");
    p.max_tokens = whole_number(cfg, "max_tokens");
    p.min_tokens = whole_number(cfg, "min_tokens");
    p.q8_fp16 = lower(jstr(cfg, "q8")) == "fp16";
    return p;
}
double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}
/// a projector whose encoder takes videos (Qwen's and Hy4-flash's; ffmpeg's programs read them)
bool takes_video(const vision::ProjectorParams& proj) { return proj.video() && proj.patch_size > 0; }
}   // namespace
#else
struct Vision::Loaded {};
struct Vision::Plan {};
struct Vision::Inputs {
    FfmpegTools ff;
};
#endif

struct Vision::ReadPicture {
    std::string key;
    Medium held;   // (its `cached` and `pin`)
#if LAMINA_VISION
    vision::Planes planes;
    size_t bytes() const { return planes.px.size() * sizeof(float); }
#else
    size_t bytes() const { return 0; }
#endif
};

Vision::Vision(const json& cfg, bool lazy) : cfg_(cfg) {
    media_path_ = jstr(cfg, "media_path");
    local_files_ = jget(cfg, "media_local_files") != false;
    private_urls_ = truthy(jget(cfg, "media_allow_private_urls"));
    if (std::error_code ec;
        !media_path_.empty() && !media_path_any(media_path_) && !fs::is_directory(u8_path(media_path_), ec))
        throw std::runtime_error("the \"media_path\" (--media-path) is not a folder: " + media_path_);
    if (const json& v = jget(cfg, "video_max"); !v.is_null()) {
        uint64_t bytes = 0;
        std::string err = "a size with its unit, as 4G or 700M";
        if (!v.is_string() || !program::parse_size(v.get_ref<const std::string&>(), bytes, err) || bytes == 0)
            throw std::runtime_error("the vision \"video_max\" (--vision-video-max) is not a size: " + err);
        video_max_ = bytes;
    }
    if (const std::string d = jstr(cfg, "temp_dir"); !d.empty()) {
        // the downloads streamed (and the other temporary files) into a folder of this process's, under lamina-temp
        // (one a server that ended left there removed, as the encoder's folders are)
        std::string err;
        int cleaned = 0;
        if (!temp_own_.open(u8_str(u8_path(d) / "lamina-temp"), err, &cleaned))
            throw std::runtime_error("the vision \"temp_dir\" (--vision-temp-dir) cannot be used: " + err);
        if (cleaned > 0)
            std::fprintf(stderr, LAMINA_VISION_LOG "%s: the temporary files of ended servers removed (%d)\n", d.c_str(),
                         cleaned);
        temp_dir_ = temp_own_.path();
    } else if (uint64_t ram = 0; platform::total_ram(ram) && ram > 0 && video_max_ > ram / 2) {
        char gib[32];
        std::snprintf(gib, sizeof gib, "%.1f GiB", (double) ram / (1u << 30));
        throw std::runtime_error(
            "the vision \"video_max\" (--vision-video-max) is " + program::size_text(video_max_) +
            ", over half of this computer's RAM (" + gib +
            "): a video URL's download is held in RAM until it is whole. Name a folder to stream downloads into "
            "instead, the vision \"temp_dir\" (--vision-temp-dir), or set a smaller limit");
    }
    uint64_t cache_max = kMediaCacheBytesDefault;
    if (const json& v = jget(cfg, "cache_dir_max_size"); !v.is_null()) {
        std::string err = "a size with its unit, as 1G or 500M";
        if (!v.is_string() || !program::parse_size(v.get_ref<const std::string&>(), cache_max, err) || cache_max == 0)
            throw std::runtime_error("the vision \"cache_dir_max_size\" (--vision-cache-dir-max-size) is not a size: " +
                                     err);
    }
    if (const std::string c = jstr(cfg, "cache_dir"); !c.empty()) {
        try {
            media_cache_ =
                std::make_unique<MediaCache>(c, cache_max, [this](const std::string& f) { return in_use(f); });
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("the vision \"cache_dir\" (--vision-cache-dir) cannot be used: ") +
                                     e.what());
        }
        media_cache_->prune();   // (to a smaller size than the last start's)
        const MediaCache::Usage u = media_cache_->usage();
        std::fprintf(stderr, LAMINA_VISION_LOG "pictures and videos kept in %s: %zu files, %.0f of %.0f MiB\n",
                     media_cache_->dir().c_str(), u.files, (double) u.bytes / (1u << 20),
                     (double) cache_max / (1u << 20));
    } else if (!jget(cfg, "cache_dir_max_size").is_null()) {
        std::fprintf(stderr, LAMINA_VISION_LOG "the vision \"cache_dir_max_size\" (--vision-cache-dir-max-size) is "
                                               "taken and not used: there is no \"cache_dir\" (--vision-cache-dir)\n");
    }
    dir = work_dir(own_dir_);
    if (!vision_built())
        throw std::runtime_error(std::string("the config has a \"vision\" section, and ") + vision_not_built());
    settle();
    if (!lazy) start();
}

Vision::~Vision() {
    close();
    own_dir_.close();    // (the folder, with what it holds)
    temp_own_.close();   // (a temporary folder's, where one was named)
}

void Vision::set_lender(Lend lend, std::function<void()> unlend) {
    const std::lock_guard<std::mutex> lk(mu_);
    lender_ = std::move(lend);
    unlender_ = std::move(unlend);
}

void Vision::settle() {
#if LAMINA_VISION
    const vision::EncoderParams p = encoder_params(cfg_);
    auto in = std::make_shared<Inputs>();
    try {
        vision::Projector header;
        header.open(p);
        in->proj = header;
    } catch (const std::exception&) {}   // (a file the encoder does not read: its start says why)
    in->max_tokens = p.max_tokens;
    in->ff = find_ffmpeg(jstr(cfg_, "ffmpeg"), jstr(cfg_, "ffprobe"));
    const std::shared_ptr<const Inputs> before = inputs();
    if (!in->ff.ok() && takes_video(in->proj) && (before == nullptr || before->ff.why != in->ff.why))
        platform::notice("videos are off: " + in->ff.why);
    const std::lock_guard<std::mutex> lk(inputs_mu_);
    inputs_ = std::move(in);
#endif
}

std::shared_ptr<const Vision::Inputs> Vision::inputs() {
    const std::lock_guard<std::mutex> lk(inputs_mu_);
    return inputs_;
}

void Vision::start() {
#if LAMINA_VISION
    using Clock = std::chrono::steady_clock;
    const json& cfg = cfg_;
    auto plan = std::make_unique<Plan>();
    vision::EncoderParams& p = plan->params;
    p = encoder_params(cfg);
    const bool lend = p.gpu && truthy(jget(cfg, "lend"));
    auto loaded = std::make_unique<Loaded>();
    if (p.gpu) {
        // its card among this process's CUDA devices: a UUID or its start, a PCI bus id, a name, or a number, which
        // counts the cards in the PCI buses' order as nvidia-smi does
        const std::vector<core::GpuInfo> gpus = core::list_gpus(true);
        const json& dev = jget(cfg, "cuda_device");
        const std::string spec = dev.is_null()     ? ""
                                 : dev.is_string() ? std::string(strip(dev.get<std::string>()))
                                                   : py_dumps(dev);
        std::string why;
        if (spec.empty()) {
            p.device = gpus.empty() ? -1 : 0;
            why = "no CUDA device is visible";
        } else if (const std::optional<int> k = core::card_number(spec)) {   // nvidia-smi's number: by bus id
            std::vector<const core::GpuInfo*> by_bus;
            for (const core::GpuInfo& g : gpus) by_bus.push_back(&g);
            std::stable_sort(by_bus.begin(), by_bus.end(),
                             [](const core::GpuInfo* a, const core::GpuInfo* b) { return a->bus_id < b->bus_id; });
            p.device = (size_t) *k < by_bus.size() ? by_bus[(size_t) *k]->ordinal : -1;
            why = "no GPU " + spec + " (CUDA sees " + std::to_string(gpus.size()) + ")";
        } else {
            p.device = core::find_gpu(gpus, spec, why);
        }
        if (p.device < 0)
            throw std::runtime_error("the vision encoder did not start: its GPU" +
                                     (spec.empty() ? std::string() : " " + spec) + " is not there (" + why +
                                     "): name a card that is there in the config's vision "
                                     "\"cuda_device\" (nvidia-smi -L lists them), or set \"gpu\" to false");
        plan->where = "on GPU " + std::to_string(p.device) + ", " + gpus[(size_t) p.device].name;
        // the encoder's kernels are the engine's: a card they do not run on (older than an RTX 30, or one this build
        // has no kernels for) is said before anything is loaded
        if (const std::string no = core::gpu_unusable(p.device); !no.empty())
            throw std::runtime_error("the vision encoder did not start " + plan->where + ": " + no +
                                     "; name another card in "
                                     "the config's vision \"cuda_device\", or set \"gpu\" to false (the CPU)");
    }
    std::string err;
    if (lend) {
        // nothing is loaded: the file is read for what a loan must hold, and that it is a projector the encoder reads
        plan->need = vision::encoder_gpu_bytes(p, err);
        if (plan->need == 0)
            throw std::runtime_error("the vision encoder did not start: " + p.mmproj + " (" + err + ")");
        std::fprintf(stderr, LAMINA_VISION_LOG "the image encoder %s borrows %llu MiB of VRAM for a picture: %s\n",
                     plan->where.c_str(), (unsigned long long) (plan->need >> 20), p.mmproj.c_str());
        // said before the engine loads: one without a cache to lend from then sizes itself so that it has the bytes
        core::gpu_loan_ask(p.device, plan->need);
        const std::lock_guard<std::mutex> lk(mu_);
        plan_ = std::move(plan);
        lend_ = true;
        alive_ = true;
        return;
    }
    if (p.gpu) {
        core::gpu_keep(p.device, true);
        loaded->device = p.device;
    }
    const auto t0 = Clock::now();
    loaded->encoder = vision::open_encoder(p, err);
    if (!loaded->encoder) throw std::runtime_error("the vision encoder did not start: " + p.mmproj + " (" + err + ")");
    const uint64_t vram = loaded->encoder->gpu_bytes();
    std::fprintf(stderr, LAMINA_VISION_LOG "the image encoder %s: %s loaded in %.1f s%s\n", plan->where.c_str(),
                 p.mmproj.c_str(), seconds_since(t0),
                 vram == 0 ? ""
                           : (", " + std::to_string(vram >> 20) + " MiB of VRAM for its weights and buffers").c_str());
    if (p.gpu) {
        // A picture at the projector's limit now: what a picture takes of the GPU (the buffers, the kernels' images)
        // is taken before the engine sizes its caches from what is left, and the first picture's time is a
        // picture's.  (A square well above any limit; the encoder scales it down.)
        const auto w0 = Clock::now();
        const vision::Rgb grey = warmup_picture();
        vision::Rows rows;
        if (!loaded->encoder->encode(grey, rows, err))
            throw std::runtime_error("the vision encoder did not start: a picture at its limit failed (" + err + ")");
        std::fprintf(stderr, LAMINA_VISION_LOG "the image encoder warmed up at %d image tokens in %.1f s\n", rows.n,
                     seconds_since(w0));
    }
    const std::lock_guard<std::mutex> lk(mu_);
    plan_ = std::move(plan);
    lend_ = false;
    loaded_ = std::move(loaded);
    alive_ = true;
#endif
}

void* Vision::encoder_now(std::string& err) {
#if LAMINA_VISION
    if (loaded_ != nullptr) return loaded_->encoder.get();
    if (!lend_ || plan_ == nullptr) {
        err = "the vision encoder is unloaded";
        return nullptr;
    }
    // a lease for this request's pictures: the engine's loan, else the card's free VRAM, else the CPU
    auto lease = std::make_unique<Loaded>();
    vision::EncoderParams p = plan_->params;
    std::string why = "no engine lends";
    // (LAMINA_VISION_NO_LOAN=1: no loan is asked for, for testing what follows a refusal)
    const bool ask = lender_ != nullptr && std::getenv("LAMINA_VISION_NO_LOAN") == nullptr;
    if (!ask && lender_ != nullptr) why = "LAMINA_VISION_NO_LOAN";
    if (ask) {
        const auto asked = std::chrono::steady_clock::now();
        if (void* at = lender_(p.device, plan_->need, why)) {
            lease->unlend = unlender_;
            lease->where = why;   // what the engine lent
            lease->waited = seconds_since(asked);
            p.gpu_arena = at;
            p.gpu_arena_bytes = plan_->need;
            lease->encoder = vision::open_encoder(p, err);
            if (!lease->encoder) {   // (the loan goes back with the lease)
                why = err;
                lease = std::make_unique<Loaded>();
            }
        }
    }
    if (!lease->encoder) {
        // only where the card has the room: an allocation past its free memory does not fail under WDDM, it pages
        const uint64_t free_now = vision::gpu_free_bytes(p.device), room = plan_->need + ((uint64_t) 64 << 20);
        p.gpu_arena = nullptr;
        p.gpu_arena_bytes = 0;
        lease->where = "the card's free VRAM";
        if (free_now >= room) lease->encoder = vision::open_encoder(p, err);
        else err = std::to_string(free_now >> 20) + " MiB free, " + std::to_string(room >> 20) + " needed";
        if (lease->encoder && !plan_->said_free) {
            plan_->said_free = true;
            std::fprintf(stderr, LAMINA_VISION_LOG "the image encoder %s found no loan (%s): in the card's free VRAM\n",
                         plan_->where.c_str(), why.c_str());
        }
    }
    if (!lease->encoder) {
        if (cpu_ == nullptr) {
            auto cpu = std::make_unique<Loaded>();
            p.gpu = false;
            std::string cpu_err;
            cpu->encoder = vision::open_encoder(p, cpu_err);
            if (!cpu->encoder) {
                err = cpu_err;
                return nullptr;
            }
            cpu_ = std::move(cpu);
        }
        if (!plan_->said_cpu) {
            plan_->said_cpu = true;
            std::fprintf(stderr,
                         LAMINA_VISION_LOG
                         "the image encoder %s found no VRAM for a picture (no loan: %s; the card's free "
                         "VRAM: %s): the CPU encodes\n",
                         plan_->where.c_str(), why.c_str(), err.c_str());
        }
        err.clear();
        return cpu_->encoder.get();
    }
    loaded_ = std::move(lease);
    return loaded_->encoder.get();
#else
    err = vision_not_built();
    return nullptr;
#endif
}

void Vision::lease_end() {
#if LAMINA_VISION
    if (!lend_ || loaded_ == nullptr) return;
    const std::string where = loaded_->where;
    const int pictures = loaded_->pictures;
    const auto since = loaded_->since;
    const double used = seconds_since(since), waited = loaded_->waited;
    loaded_.reset();   // the encoder, then the loan (the engine's slots refilled)
    // (an engine with batch slots lends once the prompt a request is reading is read: said when it took a while)
    char wait[96] = "";
    if (waited >= 1.0) std::snprintf(wait, sizeof wait, " (%.2f s of them waiting for the engine to lend)", waited);
    std::fprintf(stderr,
                 LAMINA_VISION_LOG
                 "the image encoder borrowed %s for %d picture%s: %.2f s%s, and %.2f s to give it back\n",
                 where.c_str(), pictures, pictures == 1 ? "" : "s", used, wait, seconds_since(since) - used);
#endif
}

void Vision::warm_up() {
#if LAMINA_VISION
    const std::lock_guard<std::mutex> lk(mu_);
    if (!lend_ || plan_ == nullptr) return;
    std::string err;
    auto* enc = (vision::Encoder*) encoder_now(err);
    if (enc == nullptr) {
        std::fprintf(stderr, LAMINA_VISION_LOG "the image encoder's warm-up found no encoder (%s)\n", err.c_str());
        return;
    }
    if (loaded_ == nullptr) return;   // (the CPU: nothing to warm)
    const vision::Rgb grey = warmup_picture();
    vision::Rows rows;
    if (!enc->encode(grey, rows, err))
        std::fprintf(stderr, LAMINA_VISION_LOG "the image encoder's warm-up picture failed (%s)\n", err.c_str());
    loaded_->pictures = 1;
    lease_end();
#endif
}

bool Vision::alive() { return alive_; }

void Vision::unload() { close(); }

void Vision::restart() {
    close();
    settle();
    start();
}

void Vision::close() {
    const std::lock_guard<std::mutex> lk(mu_);
    alive_ = false;
    loaded_.reset();
    cpu_.reset();
#if LAMINA_VISION
    if (lend_ && plan_ != nullptr) core::gpu_loan_ask(plan_->params.device, 0);   // (the next start says it again)
#endif
}

std::string Vision::load(const std::string& source) {
    if (starts_with(source, "data:")) {
        const size_t comma = source.find(',');
        try {
            if (comma == std::string::npos) throw std::invalid_argument("list index out of range");
            return b64decode(std::string_view(source).substr(comma + 1));
        } catch (const std::invalid_argument& e) {
            throw std::invalid_argument(std::string("the image's data: URL could not be read (") + e.what() + ")");
        }
    }
    const std::string path = media_file_path(source, "an image");
    std::error_code ec;
    if (!path.empty() && fs::is_regular_file(u8_path(path), ec)) {
        if (const uintmax_t size = fs::file_size(u8_path(path), ec); !ec && size > kImageBytesMax)
            throw std::invalid_argument("the image file " + path + " is over " + std::to_string(kImageBytesMax >> 20) +
                                        " MiB");
        std::string bytes;
        if (!lamina::platform::read_whole_file(u8_path(path), bytes))
            throw std::invalid_argument("the image could not be read from " + path);
        return bytes;
    }
    throw std::invalid_argument(path.empty() ? "an image must be a data: URL, an http(s) URL or a file's path"
                                             : "the image file " + path + " is not there or cannot be read");
}

std::string media_file_path(const std::string& source, const char* what) {
    const auto local = after_prefix(source, "file://");
    const bool file_url = local.has_value();
    std::string path(local.value_or(source));
    // file://host/share/x.png is \\host\share\x.png ("file://C:/x.png", a drive, is a client's spelling of
    // file:///C:/x.png)
    std::string host;
    if (file_url) host = path.substr(0, path.find_first_of("/\\"));
    const bool drive = host.size() == 2 && std::isalpha((unsigned char) host[0]) && host[1] == ':';
    if (file_url) {   // the path as urllib.request.url2pathname reads it: no localhost, %XX decoded, /C:/ a drive's
        if (lower(host) == "localhost") path.erase(0, host.size());
        path = unquote_to_bytes(path);
        if (!host.empty() && !drive && lower(host) != "localhost") path = "//" + path;
#ifdef _WIN32
        if (path.size() >= 3 && (path[0] == '/' || path[0] == '\\') && std::isalpha((unsigned char) path[1]) &&
            path[2] == ':')
            path.erase(0, 1);
#endif
    }
    // checked on the decoded path: file:///%2F%2F.%2Fpipe%2Fx is ///./pipe/x
    if (device_path(path))
        throw std::invalid_argument(std::string(what) +
                                    "'s path names a device (\\\\.\\, \\\\?\\, \\??\\), not a file");
    if (share_path(path)) {
#ifdef _WIN32
        // \\host\share\x.png (///host/share/x.png too), read through Windows' sign-in to that host
        const std::string p = replace_all(path, "/", "\\");
        path = "\\\\" + p.substr(p.find_first_not_of('\\'));
#else
        throw std::invalid_argument(std::string(what) +
                                    " on a network share (\\\\host\\share, //host/share, file://host/...) is read on "
                                    "Windows only: mount the share here and name the file by its path in it");
#endif
    }
    return path;
}

bool media_path_any(const std::string& media_path) { return media_path == "/" || media_path == "\\"; }

namespace {

/// whether `file` lies in the folder `dir` (both absolute, lexically normal), by their paths' elements; without case
/// on Windows
bool path_inside(fs::path file, fs::path dir) {
    if (!dir.has_filename() && dir.has_relative_path()) dir = dir.parent_path();   // ("/srv/media/": its folder)
#ifdef _WIN32
    const auto fold = [](const fs::path& p) {
        std::wstring w = p.native();
        for (wchar_t& c : w) c = (wchar_t) std::towlower(c);
        return fs::path(w);
    };
    file = fold(file);
    dir = fold(dir);
#endif
    const fs::path rel = file.lexically_relative(dir);
    return !rel.empty() && rel != "." && *rel.begin() != "..";
}

}   // namespace

std::string media_path_file(const std::string& source, const std::string& media_path, const char* what) {
    const std::string path = media_file_path(source, what);
    if (path.empty())
        throw std::invalid_argument(std::string(what) + " must be a data: URL, an http(s) URL, an upload or a file");
    if (media_path.empty() || media_path_any(media_path)) return path;
    const fs::path dir = u8_path(media_path).lexically_normal();
    fs::path p = u8_path(path);
    if (p.is_relative()) p = dir / p;   // from the folder
    p = p.lexically_normal();
    if (!path_inside(p, dir))
        throw std::invalid_argument(path + " is outside the folder this server reads local files from (" + media_path +
                                    ": --media-path, the config's \"media_path\")");
    return u8_str(p);
}

namespace {

/// a reply's header as one value: its fields joined by commas, as HTTP reads a repeated one
std::string joined_header(const HttpReply& r, std::string_view name) {
    std::string out;
    for (const auto& [k, v] : r.headers)
        if (k == name) out += (out.empty() ? "" : ", ") + v;
    return out;
}

/// `seconds` from now
std::chrono::steady_clock::time_point steady_in(double seconds) {
    return std::chrono::steady_clock::now() + std::chrono::duration_cast<std::chrono::steady_clock::duration>(
                                                  std::chrono::duration<double>(std::clamp(seconds, 0.0, 1.0e9)));
}

/// how long from now a URL's download is fresh: its stored Cache-Control and Expires, the reply's Date and Age
double fresh_for(const std::string& cache_control, const std::string& expires, const HttpReply& r) {
    HttpHeaders h;
    if (!cache_control.empty()) h.emplace_back("cache-control", cache_control);
    if (!expires.empty()) h.emplace_back("expires", expires);
    for (const char* k : {"date", "age"})
        if (const std::string v = r.header(k); !v.empty()) h.emplace_back(k, v);
    return std::min(http_fresh_seconds(h, now_s()), 1.0e9);
}

/// a URL's download as the cache folder records it
MediaCache::UrlRecord url_record(const std::string& key, const std::string& etag, const std::string& modified,
                                 const std::string& cache_control, const std::string& expires, double fresh) {
    return {key, etag, modified, cache_control, expires, now_s() + std::max(fresh, 0.0)};
}

}   // namespace

Vision::UrlCheck Vision::url_file(const std::string& url) {
    const std::lock_guard<std::mutex> lk(media_mu_);
    const UrlFile* u = nullptr;
    for (const UrlFile& x : url_files_)
        if (x.url == url) u = &x;
    if (u == nullptr && media_cache_ != nullptr) {   // downloaded before this start, or by another server of the folder
        if (const auto r = media_cache_->url(url)) {
            UrlFile x{url, r->key, r->etag, r->modified, r->cache_control, r->expires};
            x.fresh_until = steady_in(r->fresh_until - now_s());
            url_files_.push_back(std::move(x));
            if (url_files_.size() > kUrlFilesMax) url_files_.erase(url_files_.begin());
            u = &url_files_.back();
        }
    }
    UrlCheck c;
    if (u == nullptr) return c;
    c.key = u->key;
    if (!u->etag.empty()) c.validators.emplace_back("If-None-Match", u->etag);
    if (!u->modified.empty()) c.validators.emplace_back("If-Modified-Since", u->modified);
    c.fresh = std::chrono::steady_clock::now() < u->fresh_until;
    return c;
}

void Vision::remember_url(const std::string& url, const std::string& key, const HttpReply& reply) {
    const std::lock_guard<std::mutex> lk(media_mu_);
    url_files_.erase(
        std::remove_if(url_files_.begin(), url_files_.end(), [&](const UrlFile& u) { return u.url == url; }),
        url_files_.end());
    UrlFile u{url,
              key,
              reply.header("etag"),
              reply.header("last-modified"),
              joined_header(reply, "cache-control"),
              reply.header("expires")};
    const double fresh = fresh_for(u.cache_control, u.expires, reply);
    u.fresh_until = steady_in(fresh);
    if (media_cache_ != nullptr)
        media_cache_->put_url(url, url_record(u.key, u.etag, u.modified, u.cache_control, u.expires, fresh));
    url_files_.push_back(std::move(u));
    if (url_files_.size() > kUrlFilesMax) url_files_.erase(url_files_.begin());
}

void Vision::refresh_url(const std::string& url, const HttpReply& reply) {
    const std::lock_guard<std::mutex> lk(media_mu_);
    for (UrlFile& u : url_files_)
        if (u.url == url) {   // (RFC 9111: a 304's headers update the stored reply's)
            if (const std::string v = reply.header("etag"); !v.empty()) u.etag = v;
            if (const std::string v = reply.header("last-modified"); !v.empty()) u.modified = v;
            if (const std::string v = joined_header(reply, "cache-control"); !v.empty()) u.cache_control = v;
            if (const std::string v = reply.header("expires"); !v.empty()) u.expires = v;
            const double fresh = fresh_for(u.cache_control, u.expires, reply);
            u.fresh_until = steady_in(fresh);
            if (media_cache_ != nullptr)
                media_cache_->put_url(url, url_record(u.key, u.etag, u.modified, u.cache_control, u.expires, fresh));
        }
}

bool Vision::held_picture(const std::string& key, Medium& m) {
    const std::lock_guard<std::mutex> lk(cache_mu_);
    const Picture* hit = touched(cache_, [&](const Picture& p) { return p.key == key; });
    if (hit == nullptr) return false;
    m.cached = hit->enc;
    m.pin = pinned(hit->enc.first);
    return true;
}

std::shared_ptr<void> Vision::pinned(const std::string& file) {
    hold({file});
    return std::shared_ptr<void>(static_cast<void*>(this), [this, file](void*) { release({file}); });
}

std::string Vision::kept_picture(const std::string& key) {
    const std::string path = media_cache_ != nullptr ? media_cache_->find(key) : std::string();
    std::error_code ec;
    if (path.empty() || fs::file_size(u8_path(path), ec) > kImageBytesMax || ec) return {};
    std::string bytes;
    if (!lamina::platform::read_whole_file(u8_path(path), bytes)) return {};   // (pruned meanwhile by another server)
    return bytes;
}

void Vision::keep_download(const std::string& key, std::string_view bytes) {
    std::string err;
    if (media_cache_ != nullptr && media_cache_->put(key, bytes, err).empty())
        std::fprintf(stderr, LAMINA_VISION_LOG "a download not kept in %s (%s)\n", media_cache_->dir().c_str(),
                     err.c_str());
}

void Vision::keep_download(VideoFile& f) {
    if (media_cache_ == nullptr || !f.temporary) return;
    std::string err;
    const std::string path = media_cache_->adopt(f.key, f.path, err);
    if (path.empty()) {
        std::fprintf(stderr, LAMINA_VISION_LOG "a video's download not kept in %s (%s)\n", media_cache_->dir().c_str(),
                     err.c_str());
        return;
    }
    f.path = path;
    f.temporary = false;
    f.pin = pinned(path);
}

Medium Vision::earlier_upload(const std::string& ref) {
    Medium m;
    m.source = ref;
    const auto id = after_prefix(ref, kMediaScheme);
    if (!id || held_picture(std::string(*id), m) || media_bytes(std::string(*id))) return m;
    throw MediaNotHeld("this server no longer has its upload (it was restarted, or later uploads took its room)");
}

Medium Vision::fetch_picture(const std::string& url, bool earlier, Cancel* cancel) {
    // downloaded before and its rows still cached: those rows held for the request, the server asked whether it
    // changed (a chat app names the URL every turn); its rows gone and its bytes in the cache folder: those bytes
    Medium m;
    auto [known, validators, fresh] = url_file(url);
    std::string kept;
    if (!known.empty() && !held_picture(known, m)) kept = kept_picture(known);
    else if (!known.empty() && media_cache_ != nullptr)
        media_cache_->find(known);   // (its bytes there made the most recently used)
    const bool have = m.cached || !kept.empty();
    const auto from_kept = [&] {
        if (!m.cached) {
            m.source = std::move(kept);
            m.is_bytes = true;
        }
        return m;
    };
    // an earlier turn's, taken as unchanged; or its server said it may be used so long without asking
    if (have && (earlier || fresh)) return from_kept();
    if (earlier) throw MediaNotHeld("this server no longer holds it, and an earlier turn's URLs are not fetched again");
    if (!have) validators.clear();
    UrlFetch ask;
    ask.what = "image";
    ask.timeout_s = kImageFetchTimeoutS;
    ask.max_bytes = kImageBytesMax;
    ask.over = std::to_string(kImageBytesMax >> 20) + " MiB";
    ask.validators = validators;
    ask.public_only = !private_urls_;
    ask.cancel = cancel;
    HttpReply r = fetch_url(url, ask);
    if (r.status == 304) {
        refresh_url(url, r);
        return from_kept();
    }
    m.cached.reset();
    m.pin.reset();
    const std::string key = sha256_hex(r.body).substr(0, 32);   // (the hash encode() looks it up by first)
    remember_url(url, key, r);
    keep_download(key, r.body);
    m.source = std::move(r.body);
    m.is_bytes = true;
    return m;
}

std::string Vision::video_refusal() {
#if LAMINA_VISION
    const auto in = inputs();
    return takes_video(in->proj) ? in->ff.why : "this model's projector takes no video";
#else
    return vision_not_built();
#endif
}

std::shared_ptr<VideoJob> Vision::plan_video(const std::string& source, double start, double end, bool earlier,
                                             Cancel* cancel) {
#if LAMINA_VISION
    if (const std::string no = video_refusal(); !no.empty())
        throw std::invalid_argument("the video could not be read: " + no);
    const auto in = inputs();
    const vision::VideoRange range{start, end};
    auto job = std::make_shared<VideoJob>();
    const auto key_of = [&](const std::string& file_key) {   // a part's rows are its own
        return range.any()
                   ? sha256_hex(file_key + "@" + std::to_string(start) + "-" + std::to_string(end)).substr(0, 32)
                   : file_key;
    };
    if (starts_with(source, "http://") || starts_with(source, "https://")) {
        // a URL downloaded before whose rows are cached: asked for with its server's validators, and one it says is
        // unchanged (304) is not downloaded again (a chat app names it every turn)
        auto [known, validators, fresh] = url_file(source);
        bool rows = false;   // (only where its rows are still cached does an unchanged URL need nothing more)
        if (!known.empty()) {
            const std::lock_guard<std::mutex> lk(cache_mu_);
            for (const auto& [k, e] : video_cache_) rows = rows || k == key_of(known);
        }
        // else its bytes, where the cache folder has them: read from there while it is unchanged
        const std::string kept = known.empty() || media_cache_ == nullptr ? std::string() : media_cache_->find(known);
        const auto from_rows = [&] {
            job->file = std::make_shared<VideoFile>();   // (no file: the rows are the cache's)
            job->file->key = known;
            if (cached_video(*job, key_of(known))) return true;
            job->file.reset();
            return false;
        };
        const auto from_kept = [&] {
            if (media_cache_ == nullptr || media_cache_->find(known).empty()) return false;   // (pruned meanwhile)
            std::error_code ec;
            const uintmax_t kept_bytes = fs::file_size(u8_path(kept), ec);
            if (ec) return false;
            job->file = std::make_shared<VideoFile>();
            job->file->path = kept;
            job->file->key = known;
            job->file->bytes = kept_bytes;
            job->file->pin = pinned(kept);
            return true;
        };
        // an earlier turn's, taken as unchanged; or fresh by its server
        if ((earlier || fresh) && ((rows && from_rows()) || (!kept.empty() && from_kept()))) {
            if (job->cached) return job;
        } else {
            if (earlier)
                throw MediaNotHeld("this server no longer holds it, and an earlier turn's URLs are not fetched again");
            if (!rows && kept.empty()) validators.clear();
            const auto download = [&](const HttpHeaders& conditions) {
                return download_video(source, conditions, video_max_, temp_files(), temp_dir_, !private_urls_, cancel);
            };
            VideoDownload d = download(validators);
            if (d.reply.status == 304 && !validators.empty()) {
                refresh_url(source, d.reply);
                if (rows && from_rows()) return job;
                if (kept.empty() || !from_kept())   // (its rows or bytes left the caches meanwhile)
                    d = download({});
            }
            if (job->file == nullptr) {
                if (d.file == nullptr) throw std::invalid_argument("the video URL could not be read: no file came");
                remember_url(source, d.file->key, d.reply);
                keep_download(*d.file);
                job->file = d.file;
            }
        }
    } else {
        // an upload's key is its id, its bytes' hash: the same as those bytes sent in a data: URL.  Its rows are found
        // by it before its file is looked for, and an earlier turn's this server no longer has is left out
        const std::optional<std::string_view> id = after_prefix(source, kMediaScheme);
        if (id) {
            job->file = std::make_shared<VideoFile>();   // (no file: the rows are the cache's)
            job->file->key = std::string(*id);
            // (the upload, where it is kept, made the most recently used: its rows found count as a use)
            const std::optional<uintmax_t> kept = media_bytes(job->file->key);
            job->file->bytes = kept.value_or(0);
            if (cached_video(*job, key_of(job->file->key))) return job;
            if (earlier && !kept)
                throw MediaNotHeld("this server no longer has its upload (it was restarted, or later uploads took its "
                                   "room)");
        }
        job->file = open_video(readable(source, "a video"), false, temp_files());
        if (id) {
            job->file->key = std::string(*id);
            job->file->pin = pinned(job->file->path);   // (no later upload's room takes it before it is read)
        }
    }
    job->key = key_of(job->file->key);
    if (cached_video(*job, job->key)) return job;
    job->info = probed(*job->file, cancel);
    // an animation by time (its frames' own times), a video by its frames' positions at its average rate
    const bool animation = !job->info.starts.empty();
    const vision::VideoStream s =
        animation ? vision::animation_stream(job->info.duration, job->info.shown_w, job->info.shown_h)
                  : vision::VideoStream{job->info.frames, job->info.fps, job->info.shown_w, job->info.shown_h};
    vision::VideoPlan plan;
    std::string err;
    if (!vision::plan_video(in->proj, s, in->max_tokens, plan, err, range))
        throw std::invalid_argument("the video could not be read (" + err + ")");
    if (animation) vision::animation_frames(job->info.starts, plan);
    job->first = plan.first;
    job->frames = plan.frames;
    job->width = plan.width;
    job->height = plan.height;
    job->per_group = plan.per_group;
    job->group_tokens = plan.group_tokens;
    job->times = plan.times;
    return job;
#else
    (void) source;
    (void) start;
    (void) end;
    (void) earlier;
    (void) cancel;
    throw std::invalid_argument(std::string("the video could not be read: ") + vision_not_built());
#endif
}

VideoInfo Vision::probed(const VideoFile& file, Cancel* cancel) {
    {
        const std::lock_guard<std::mutex> lk(cache_mu_);
        for (const auto& [k, info] : probes_)
            if (k == file.key) return info;
    }
    VideoInfo info = probe_video(inputs()->ff, file.path, cancel);   // (unlocked: it may count a film's packets)
    const std::lock_guard<std::mutex> lk(cache_mu_);
    probes_.emplace_back(file.key, info);
    if (probes_.size() > kProbesMax) probes_.pop_front();
    return info;
}

bool Vision::cached_video(VideoJob& job, const std::string& key) {
    const std::lock_guard<std::mutex> lk(cache_mu_);
    for (const auto& [k, e] : video_cache_)
        if (k == key) {
            const std::shared_ptr<VideoFile> file = job.file;
            job = e.plan;
            job.file = file;
            job.key = key;
            job.cached = true;
            job.pin = pinned(e.enc.file);   // held: no eviction takes it before this request encodes
            return true;
        }
    return false;
}

void Vision::read_video(VideoJob& job, Cancel* cancel) {
#if LAMINA_VISION
    if (job.cached || !job.pixels.empty() || job.frames.empty()) return;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<int64_t> distinct = job.frames;
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    // ffmpeg's frames at their stored size into a short queue, resized to the plan's by the workers as they come: two
    // waiting for each worker, fewer where they are large (an 8K frame is 100 MB)
    std::vector<std::vector<uint8_t>> resized(distinct.size());
    std::mutex qm;
    std::condition_variable qcv;
    std::deque<std::pair<size_t, std::vector<uint8_t>>> queue;
    size_t held = 0;   // the frames in the queue and at the workers
    bool done = false;
    std::string failed;
    const unsigned n_workers = std::max(1u, std::min(8u, std::thread::hardware_concurrency() / 2));
    const VideoInfo info = job.info;
    constexpr size_t kHeldBytes = (size_t) 1 << 30;
    const size_t frame_bytes = std::max<size_t>(1, (size_t) info.stored_w * (size_t) info.stored_h * 3);
    const size_t held_max = std::clamp<size_t>(kHeldBytes / frame_bytes, 1, 3 * (size_t) n_workers);
    const int w = job.width, h = job.height;
    std::vector<std::thread> workers;
    for (unsigned i = 0; i < n_workers; ++i)
        workers.emplace_back([&] {
            for (;;) {
                std::pair<size_t, std::vector<uint8_t>> item;
                {
                    std::unique_lock<std::mutex> lk(qm);
                    qcv.wait(lk, [&] { return done || !queue.empty(); });
                    if (queue.empty()) return;
                    item = std::move(queue.front());
                    queue.pop_front();
                }
                try {
                    vision::Rgb src;
                    src.w = info.stored_w;
                    src.h = info.stored_h;
                    src.px = std::move(item.second);
                    resized[item.first] = vision::resample(src, w, h, vision::Filter::bicubic).px;
                } catch (const std::exception& e) {
                    const std::lock_guard<std::mutex> lk(qm);
                    if (failed.empty()) failed = e.what();
                }
                {
                    const std::lock_guard<std::mutex> lk(qm);
                    --held;
                }
                qcv.notify_all();
            }
        });
    struct Join {   // the workers end however the reading ends
        std::vector<std::thread>& ws;
        std::mutex& m;
        std::condition_variable& cv;
        bool& done;
        ~Join() {
            {
                const std::lock_guard<std::mutex> lk(m);
                done = true;
            }
            cv.notify_all();
            for (std::thread& t : ws) t.join();
        }
    } join{workers, qm, qcv, done};
    const size_t got = read_video_frames(
        inputs()->ff, job.file->path, info, job.first, distinct,
        [&](size_t k, std::vector<uint8_t>&& px) {
            std::unique_lock<std::mutex> lk(qm);
            qcv.wait(lk, [&] { return held < held_max; });
            ++held;
            queue.emplace_back(k, std::move(px));
            lk.unlock();
            qcv.notify_all();
        },
        cancel);
    {
        const std::lock_guard<std::mutex> lk(qm);
        done = true;
    }
    qcv.notify_all();
    for (std::thread& t : workers) t.join();
    workers.clear();
    if (!failed.empty()) throw std::invalid_argument("the video's frames could not be resized (" + failed + ")");
    for (size_t k = got; k < distinct.size(); ++k) resized[k] = resized[got - 1];   // past the stream's end: its last
    job.pixels.resize(job.frames.size());
    for (size_t i = 0; i < job.frames.size(); ++i) {
        const size_t k =
            (size_t) (std::lower_bound(distinct.begin(), distinct.end(), job.frames[i]) - distinct.begin());
        job.pixels[i] = resized[k];
    }
    std::fprintf(stderr, LAMINA_VISION_LOG "a video's %zu frames (%zu read, %dx%d to %dx%d) in %.1f s\n",
                 job.frames.size(), got, info.stored_w, info.stored_h, w, h, seconds_since(t0));
#else
    (void) job;
    (void) cancel;
#endif
}

std::vector<EncodedMedium> Vision::encode_all(const std::vector<Medium>& media, Cancel* cancel) {
    constexpr size_t kReadMax = (size_t) 256 << 20;   // the pictures' planes in RAM before the first is encoded
    std::vector<std::optional<ReadPicture>> read(media.size());
    std::vector<std::string> keys;
    size_t bytes = 0;
    for (size_t i = 0; i < media.size() && bytes < kReadMax; ++i) {
        if (cancel != nullptr && cancel->is_set()) throw ClientGone();
        if (media[i].video != nullptr || media[i].cached) continue;
        read[i] = read_picture(media[i].source, media[i].is_bytes, keys);
        keys.push_back(read[i]->key);
        bytes += read[i]->bytes();
    }
    // a borrowing encoder's lease holds for all of the request's new pictures and videos
    struct Hold {
        Vision& v;
        explicit Hold(Vision& vision) : v(vision) {
            const std::lock_guard<std::mutex> lk(v.mu_);
            ++v.holds_;
        }
        ~Hold() {
            const std::lock_guard<std::mutex> lk(v.mu_);
            if (--v.holds_ == 0) v.lease_end();
        }
    } hold(*this);
    std::vector<EncodedMedium> out;
    for (size_t i = 0; i < media.size(); ++i) {
        const Medium& m = media[i];
        if (cancel != nullptr && cancel->is_set()) throw ClientGone();
        std::vector<std::string> keep;
        for (const EncodedMedium& e : out) keep.push_back(e.file);
        if (m.video != nullptr) {
            out.push_back(encode_video(*m.video, keep, cancel));
            continue;
        }
        if (m.cached) {   // (its URL unchanged: the rows held for this request)
            const auto& [file, n] = *m.cached;
            out.push_back({file, {n}, {fs::path(u8_path(file)).stem().string().substr(0, 16)}});
            continue;
        }
        const auto [file, n] = encode(read[i] ? *read[i] : read_picture(m.source, m.is_bytes), keep);
        read[i].reset();
        out.push_back({file, {n}, {fs::path(u8_path(file)).stem().string().substr(0, 16)}});
    }
    return out;
}

EncodedMedium Vision::encode_video(VideoJob& job, const std::vector<std::string>& keep, Cancel* cancel) {
#if LAMINA_VISION
    constexpr uintmax_t kVideoCacheBytes = (uintmax_t) 4 << 30;   // the videos' rows kept on the drive at most
    constexpr size_t kVideoCacheItems = 32;
    const std::lock_guard<std::mutex> lk(mu_);
    {
        const std::lock_guard<std::mutex> cache_lk(cache_mu_);
        if (const auto* hit = touched(video_cache_, [&](const auto& v) { return v.first == job.key; }))
            return hit->second.enc;
    }
    const auto t0 = std::chrono::steady_clock::now();
    struct LeaseEnd {   // a video encoded outside encode_all: its lease ends with it
        Vision& v;
        ~LeaseEnd() {
            if (v.holds_ == 0) v.lease_end();
        }
    } lease_end_{*this};
    std::string err;
    auto* encoder = (vision::Encoder*) encoder_now(err);
    if (encoder == nullptr) throw std::invalid_argument("the video could not be read: " + err);
    const fs::path out = u8_path(dir) / (job.key + "-video.sve");
    Unfinished file{out};
    std::FILE* f = platform::open_utf8(u8_str(out), true);
    if (f == nullptr) throw std::invalid_argument("the video's embeddings could not be written to " + u8_str(out));
    struct Close {
        std::FILE*& f;
        ~Close() {
            if (f != nullptr) std::fclose(f);
        }
    } close{f};
    EncodedMedium enc;
    enc.file = u8_str(out);
    const int groups = job.groups();
    if (groups <= 0 || job.pixels.size() != job.frames.size())
        throw std::invalid_argument("the video could not be read: its frames were not read");
    for (int g = 0; g < groups; ++g) {
        if (cancel != nullptr && cancel->is_set()) throw ClientGone();
        vision::Rgb a;
        a.w = job.width;
        a.h = job.height;
        a.px = std::move(job.pixels[(size_t) g * (size_t) job.per_group]);
        vision::Rgb b;
        if (job.per_group == 2) {
            b.w = job.width;
            b.h = job.height;
            b.px = std::move(job.pixels[(size_t) g * 2 + 1]);
        }
        vision::Rows rows;
        if (!encoder->encode_frames(a, job.per_group == 2 ? &b : nullptr, rows, err))
            throw std::invalid_argument("the video could not be read: " + err);
        if (!vision::write_rows(f, rows))
            throw std::invalid_argument("the video's embeddings could not be written to " + u8_str(out));
        enc.rows.push_back(rows.n);
        enc.keys.push_back(sha256_hex(job.key + "/" + std::to_string(g)).substr(0, 16));
    }
    if (std::fclose(f) != 0) {
        f = nullptr;
        throw std::invalid_argument("the video's embeddings could not be written to " + u8_str(out));
    }
    f = nullptr;
    file.done = true;
    if (lend_ && loaded_ != nullptr) loaded_->pictures += groups;
    job.pixels.clear();
    job.pixels.shrink_to_fit();
    int64_t tokens = 0;
    for (const int64_t n : enc.rows) tokens += n;
    std::fprintf(stderr, LAMINA_VISION_LOG "a video's %d groups (%lld image tokens) encoded in %.1f s\n", groups,
                 (long long) tokens, seconds_since(t0));
    VideoEntry e;
    e.enc = enc;
    e.plan = job;
    e.plan.file.reset();
    e.plan.cached = false;
    std::error_code ec;
    e.bytes = fs::file_size(out, ec);
    const std::lock_guard<std::mutex> cache_lk(cache_mu_);
    video_cache_.emplace_back(job.key, std::move(e));
    // oldest first, never one this request uses
    uintmax_t total = 0;
    for (const auto& [k, x] : video_cache_) total += x.bytes;
    for (auto it = video_cache_.begin();
         it != video_cache_.end() && (total > kVideoCacheBytes || video_cache_.size() > kVideoCacheItems);) {
        if (it->first != job.key && std::find(keep.begin(), keep.end(), it->second.enc.file) == keep.end() &&
            !in_use(it->second.enc.file)) {
            total -= it->second.bytes;
            fs::remove(u8_path(it->second.enc.file), ec);
            it = video_cache_.erase(it);
        } else {
            ++it;
        }
    }
    return enc;
#else
    (void) job;
    (void) keep;
    (void) cancel;
    throw std::invalid_argument(std::string("the video could not be read: ") + vision_not_built());
#endif
}

Vision::Upload* Vision::touch_media(const std::string& id) {
    return touched(media_, [&](const Upload& u) { return u.id == id; });
}

std::string Vision::media_file(const std::string& id) {
    if (const Upload* u = touch_media(id)) return u->path;
    return media_cache_ != nullptr ? media_cache_->find(id) : std::string();
}

std::string Vision::put_media(const std::string& bytes) {
    if (bytes.empty()) throw std::invalid_argument("the upload is empty: send the picture's or video's bytes");
    const std::string id = sha256_hex(bytes).substr(0, 32);
    const std::lock_guard<std::mutex> lk(media_mu_);
    if (!media_file(id).empty()) return id;   // (its file kept as it was: a video's key is its path, size and time)
    if (media_cache_ != nullptr) {
        std::string err;
        if (!media_cache_->put(id, bytes, err).empty()) return id;
        std::fprintf(stderr, LAMINA_VISION_LOG "an upload not kept in %s (%s): kept until this server ends\n",
                     media_cache_->dir().c_str(), err.c_str());
    }
    const fs::path p = u8_path(temp_files()) / ("upload-" + id);
    Unfinished file{p};
    write_file(p, bytes);
    file.done = true;
    media_.push_back({id, u8_str(p), bytes.size()});
    uintmax_t total = 0;
    for (const Upload& u : media_) total += u.bytes;
    for (auto it = media_.begin(); total > kMediaBytesMax && std::next(it) != media_.end();) {
        if (in_use(it->path)) {   // (a video of a request not yet read)
            ++it;
            continue;
        }
        std::error_code ec;
        fs::remove(u8_path(it->path), ec);
        total -= it->bytes;
        it = media_.erase(it);
    }
    return id;
}

std::optional<uintmax_t> Vision::media_bytes(const std::string& id) {
    const std::lock_guard<std::mutex> lk(media_mu_);
    if (const Upload* u = touch_media(id)) return u->bytes;
    if (const std::string path = media_cache_ != nullptr ? media_cache_->find(id) : std::string(); !path.empty()) {
        std::error_code ec;
        if (const uintmax_t size = fs::file_size(u8_path(path), ec); !ec) return size;
    }
    return std::nullopt;
}

std::string Vision::resolve_media(const std::string& source) {
    const auto id = after_prefix(source, kMediaScheme);
    if (!id) return source;
    {
        const std::lock_guard<std::mutex> lk(media_mu_);
        if (std::string path = media_file(std::string(*id)); !path.empty()) return path;
    }
    throw std::invalid_argument("the upload " + source +
                                " is not on this server (it was restarted, or later uploads took its room): upload it "
                                "again (POST /v1/media)");
}

std::string Vision::readable(const std::string& source, const char* what) {
    if (starts_with(source, "data:")) return source;
    try {
        if (starts_with(source, kMediaScheme)) return resolve_media(source);
        if (!local_files_)
            throw std::invalid_argument(std::string("this server listens beyond this computer, and reads no local file "
                                                    "a request names without --media-path (the config's "
                                                    "\"media_path\") naming the folder it may read them from (/: "
                                                    "any): send ") +
                                        what + " as a data: URL, an http(s) URL or an upload (POST /v1/media)");
        return media_path_file(source, media_path_, what);
    } catch (const std::invalid_argument& e) {
        throw MediaUnreadable(e.what());
    }
}

void Vision::hold(const std::vector<std::string>& files) {
    const std::lock_guard<std::mutex> lk(use_mu_);
    for (const std::string& f : files) ++in_use_[f];
}

void Vision::release(const std::vector<std::string>& files) {
    const std::lock_guard<std::mutex> lk(use_mu_);
    for (const std::string& f : files)
        if (const auto it = in_use_.find(f); it != in_use_.end() && --it->second == 0) in_use_.erase(it);
}

bool Vision::in_use(const std::string& file) {
    const std::lock_guard<std::mutex> lk(use_mu_);
    return in_use_.count(file) > 0;
}

Vision::ReadPicture Vision::read_picture(const std::string& source, bool is_bytes,
                                         const std::vector<std::string>& read) {
    ReadPicture p;
    // an upload's id is its bytes' hash: its file is not read (nor needed) while its rows are cached
    if (const auto id = after_prefix(source, kMediaScheme); id && !is_bytes) {
        {
            const std::lock_guard<std::mutex> lk(media_mu_);
            media_file(std::string(*id));   // (the upload, where it is kept, made the most recently used)
        }
        if (held_picture(std::string(*id), p.held)) return p;
    }
    std::string loaded;
    const std::string& bytes = is_bytes ? source : (loaded = load(readable(source, "an image")));
    p.key = sha256_hex(bytes).substr(0, 32);
    if (held_picture(p.key, p.held) || std::find(read.begin(), read.end(), p.key) != read.end()) return p;
#if LAMINA_VISION
    const auto in = inputs();
    const vision::Rgb picture = decode_picture(bytes, in->ff, temp_files());
    try {
        p.planes = vision::projector_planes(picture, in->proj);
    } catch (const std::exception& e) {
        throw std::invalid_argument(std::string("the image could not be read: ") + e.what());
    }
#endif
    return p;
}

std::pair<std::string, int64_t> Vision::encode(const std::string& source, bool is_bytes,
                                               const std::vector<std::string>& keep) {
    return encode(read_picture(source, is_bytes), keep);
}

std::pair<std::string, int64_t> Vision::encode(const ReadPicture& picture, const std::vector<std::string>& keep) {
    if (picture.held.cached) return *picture.held.cached;
#if LAMINA_VISION
    const std::string& key = picture.key;
    const std::lock_guard<std::mutex> lk(mu_);
    if (Medium m; held_picture(key, m)) return *m.cached;   // (encoded meanwhile, for this request or another)
    const fs::path out = u8_path(dir) / (key + ".sve");
    vision::Rows rows;
    std::string err;
    struct LeaseEnd {   // a picture encoded outside encode_all: its lease ends with it
        Vision& v;
        ~LeaseEnd() {
            if (v.holds_ == 0) v.lease_end();
        }
    } lease_end_{*this};
    auto* encoder = (vision::Encoder*) encoder_now(err);
    if (encoder == nullptr) throw std::invalid_argument("the image could not be read: " + err);
    if (!encoder->encode_planes(picture.planes, rows, err))
        throw std::invalid_argument("the image could not be read: " + err);
    if (lend_ && loaded_ != nullptr) ++loaded_->pictures;
    Unfinished file{out};
    if (!vision::write_rows(u8_str(out), rows))
        throw std::invalid_argument("the image could not be read: its embeddings could not be written to " +
                                    u8_str(out));
    file.done = true;
    const std::pair<std::string, int64_t> result{u8_str(out), rows.n};
    const std::lock_guard<std::mutex> cache_lk(cache_mu_);
    cache_.push_back({key, result});
    std::vector<std::string> held = keep;
    held.push_back(u8_str(out));
    for (auto it = cache_.begin(); it != cache_.end() && cache_.size() > 64;) {   // oldest first, never one in use
        if (std::find(held.begin(), held.end(), it->enc.first) == held.end() && !in_use(it->enc.first)) {
            std::error_code ec;
            fs::remove(u8_path(it->enc.first), ec);
            it = cache_.erase(it);
        } else {
            ++it;
        }
    }
    return result;
#else
    (void) keep;
    throw std::invalid_argument(std::string("the image could not be read: ") + vision_not_built());
#endif
}

}   // namespace lamina
