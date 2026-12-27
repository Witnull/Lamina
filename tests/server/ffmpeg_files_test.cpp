// The files ffprobe and ffmpeg open for the server (src/server/video.hpp): a request's bytes that name other files (a
// DASH manifest, an HLS playlist, a concat list) are refused by the probe, by the frames' reader and as a picture, so
// that a request reads the file it sent alone, and every container and picture format is read, whatever the file's
// name; a picture by the server's own order of decoders too (pictures.hpp).  The files are made here by the ffmpeg on
// the PATH; one it has no encoder for is passed over.  Without ffmpeg and ffprobe: skipped (77).  (CPU only.)
#include "check.hpp"
#include "pictures.hpp"
#include "process.hpp"
#include "video.hpp"

#include "lamina/platform/whole_file.hpp"

#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace lamina;

namespace {

constexpr int kW = 80, kH = 48;
constexpr const char* kSource = "testsrc=size=80x48:rate=5";

struct Tools {
    FfmpegTools ff;
    fs::path dir;

    /// ffmpeg run on `args`; whether it did what they ask
    bool run(const std::vector<std::string>& args) const {
        SpawnOptions o;
        o.args = {ff.ffmpeg, "-nostdin", "-v", "error", "-y"};
        o.args.insert(o.args.end(), args.begin(), args.end());
        o.in = o.out = SpawnOptions::null;
        o.err = SpawnOptions::pipe;
        o.no_window = true;
        return Process(o).wait() == 0;
    }
    /// a file `name` of the folder with `text` in it, its path
    std::string text(const char* name, const std::string& text) const {
        write_file(dir / name, text);
        return u8_str(dir / name);
    }
};

std::string bytes_of(const fs::path& p) {
    std::string bytes;
    CHECK(platform::read_whole_file(p, bytes));
    return bytes;
}

/// what `read` throws ("": nothing)
template <class F> std::string refusal(F read) {
    try {
        read();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}

/// every way the server opens a file refuses `path` by its format
void refused(const Tools& t, const char* what, const std::string& path) {
    VideoInfo info;   // (as if its probe had passed)
    info.frames = 1;
    info.fps = 5;
    info.stored_w = info.shown_w = kW;
    info.stored_h = info.shown_h = kH;
    const std::string probe = refusal([&] { probe_video(t.ff, path); });
    const std::string frames =
        refusal([&] { read_video_frames(t.ff, path, info, 0, {0}, [](size_t, std::vector<uint8_t>&&) {}, nullptr); });
    const std::string picture = refusal([&] { read_picture(t.ff, path, 1 << 20); });
    for (const std::string& why : {probe, frames, picture})
        if (why.find("names other files") == std::string::npos) {
            std::fprintf(stderr, "  %s: \"%s\"\n", what, why.c_str());
            CHECK(!"a file that names others was opened");
        }
}

/// a video in container `ext` made with `codec`, named without its extension: probed and its first frame read
void video_read(const Tools& t, const char* ext, const std::vector<std::string>& codec) {
    const fs::path made = t.dir / (std::string("v.") + ext), sent = t.dir / "sent.bin";
    std::vector<std::string> args = {"-f", "lavfi", "-i", kSource, "-frames:v", "5"};
    args.insert(args.end(), codec.begin(), codec.end());
    args.push_back(u8_str(made));
    if (!t.run(args)) {
        std::fprintf(stderr, "  %s: this ffmpeg writes none\n", ext);
        return;
    }
    fs::copy_file(made, sent, fs::copy_options::overwrite_existing);
    for (const fs::path& p : {sent, made}) {
        size_t bytes = 0;
        const std::string why = refusal([&] {
            const VideoInfo info = probe_video(t.ff, u8_str(p));
            read_video_frames(
                t.ff, u8_str(p), info, 0, {0}, [&](size_t, std::vector<uint8_t>&& px) { bytes += px.size(); }, nullptr);
        });
        if (!why.empty()) std::fprintf(stderr, "  %s: %s\n", u8_str(p.filename()).c_str(), why.c_str());
        CHECK(bytes > 0);
    }
}

/// a picture in format `ext`, named without its extension: decoded at its size, by ffmpeg and by the server's order
void picture_read(const Tools& t, const char* ext, const std::vector<std::string>& codec) {
    const fs::path made = t.dir / (std::string("p.") + ext), sent = t.dir / "sent.bin";
    std::vector<std::string> args = {"-f", "lavfi", "-i", kSource, "-frames:v", "1"};
    args.insert(args.end(), codec.begin(), codec.end());
    args.push_back(u8_str(made));
    if (!t.run(args)) {
        std::fprintf(stderr, "  %s: this ffmpeg writes none\n", ext);
        return;
    }
    fs::copy_file(made, sent, fs::copy_options::overwrite_existing);
    FfmpegPicture p;
    const std::string why = refusal([&] { p = read_picture(t.ff, u8_str(sent), 1 << 20); });
    if (!why.empty()) std::fprintf(stderr, "  %s: %s\n", ext, why.c_str());
    CHECK(p.w == kW && p.h == kH);
    vision::Rgb shown;
    const std::string no = refusal([&] { shown = decode_picture(bytes_of(made), t.ff, u8_str(t.dir)); });
    if (!no.empty()) std::fprintf(stderr, "  %s: %s\n", ext, no.c_str());
    CHECK(shown.w == kW && shown.h == kH);
}

/// a JPEG stored on its side in a coding the encoder's decoder does not know (lossless), decoded by the next: turned
/// upright once
void turned_jpeg_read(const Tools& t) {
    const fs::path made = t.dir / "lossless.jpg";
    if (!t.run({"-f", "lavfi", "-i", kSource, "-frames:v", "1", "-c:v", "ljpeg", "-pix_fmt", "yuvj420p", "-update", "1",
                u8_str(made)})) {
        std::fprintf(stderr, "  ljpeg: this ffmpeg writes none\n");
        return;
    }
    std::string d = bytes_of(made);
    // EXIF of one tag: Orientation 6 (the picture's top at the right)
    d.insert(2, std::string("\xff\xe1\0\x22"
                            "Exif\0\0II\x2a\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0",
                            36));
    CHECK(exif_orientation(d) == 6);
    vision::Rgb p;
    const std::string why = refusal([&] { p = decode_picture(d, t.ff, u8_str(t.dir)); });
    if (!why.empty()) std::fprintf(stderr, "  ljpeg: %s\n", why.c_str());
    CHECK(p.w == kH && p.h == kW);
}

/// a GIF of a few KB whose header names a canvas of 15,000 x 15,000 pixels: refused before a frame is decoded
void huge_canvas_refused(const Tools& t) {
    const fs::path made = t.dir / "canvas.gif";
    CHECK(t.run({"-f", "lavfi", "-i", kSource, "-frames:v", "5", u8_str(made)}));
    std::string d = bytes_of(made);
    write_file(made, d.replace(6, 4, "\x98\x3a\x98\x3a"));
    const std::string why = refusal([&] { probe_video(t.ff, u8_str(made)); });
    if (why.find("225000000 pixels) exceeds limit") == std::string::npos) {
        std::fprintf(stderr, "  canvas: \"%s\"\n", why.c_str());
        CHECK(!"a video's frame past the limit was taken");
    }
}

}   // namespace

int main() {
    Tools t{find_ffmpeg("", ""),
            fs::temp_directory_path() / ("lamina-ffmpeg-files-test-" + std::to_string(std::rand()))};
    if (!t.ff.ok()) {
        std::fprintf(stderr, "ffmpeg_files_test: skipped (%s)\n", t.ff.why.c_str());
        return 77;
    }
    fs::create_directories(t.dir);

    {   // a file the server was not asked for, named by the bytes it was sent
        const fs::path other = t.dir / "other.mp4";
        CHECK(t.run({"-f", "lavfi", "-i", kSource, "-frames:v", "5", "-c:v", "mpeg4", u8_str(other)}));
        const std::string name = other.generic_string();
        refused(
            t, "DASH",
            t.text("dash.bin", "<?xml version=\"1.0\"?>\n<MPD xmlns=\"urn:mpeg:dash:schema:mpd:2011\" type=\"static\" "
                               "mediaPresentationDuration=\"PT1S\" minBufferTime=\"PT1S\" "
                               "profiles=\"urn:mpeg:dash:profile:isoff-on-demand:2011\">\n<Period>"
                               "<AdaptationSet mimeType=\"video/mp4\" contentType=\"video\">"
                               "<Representation id=\"0\" bandwidth=\"1000\" width=\"80\" height=\"48\" "
                               "codecs=\"mp4v.20.1\"><BaseURL>" +
                                   name + "</BaseURL></Representation></AdaptationSet></Period></MPD>\n"));
        // (an HLS list by a name its reader takes, as a local file's or another ffmpeg's rule would let it)
        refused(t, "HLS",
                t.text("list.m3u8", "#EXTM3U\n#EXT-X-VERSION:3\n#EXT-X-TARGETDURATION:1\n#EXTINF:1.0,\n" + name +
                                        "\n#EXT-X-ENDLIST\n"));
        refused(t, "concat", t.text("concat.bin", "ffconcat version 1.0\nfile 'other.mp4'\n"));
    }

    const std::vector<std::string> mpeg4 = {"-c:v", "mpeg4"}, mpeg2 = {"-c:v", "mpeg2video", "-r", "25"},
                                   h264 = {"-c:v", "libx264", "-pix_fmt", "yuv420p"};
    for (const char* ext : {"mp4", "mov", "mkv", "avi", "nut", "3gp", "m4v"}) video_read(t, ext, mpeg4);
    for (const char* ext : {"ts", "m2ts", "mpg", "vob", "mxf", "wtv"}) video_read(t, ext, mpeg2);
    video_read(t, "webm", {"-c:v", "libvpx"});
    video_read(t, "ogv", {"-c:v", "libtheora"});
    video_read(t, "wmv", {"-c:v", "wmv2"});
    video_read(t, "flv", {"-c:v", "flv1"});
    video_read(t, "rm", {"-c:v", "rv10", "-s", "176x144"});
    video_read(t, "swf", {"-c:v", "flv1"});
    video_read(t, "ivf", {"-c:v", "libvpx"});
    for (const char* still : {"png", "jpg"}) video_read(t, still, {"-frames:v", "1"});   // (a video of one frame)
    video_read(t, "gif", {});
    video_read(t, "apng", {});
    video_read(t, "webp", {"-c:v", "libwebp_anim"});
    video_read(t, "y4m", {"-pix_fmt", "yuv420p"});
    video_read(t, "mjpeg", {});
    video_read(t, "h264", h264);
    video_read(t, "hevc", {"-c:v", "libx265", "-x265-params", "log-level=none"});
    video_read(t, "dv", {"-c:v", "dvvideo", "-s", "720x576", "-r", "25", "-pix_fmt", "yuv420p"});
    video_read(t, "gxf", {"-c:v", "mpeg2video", "-s", "720x576", "-r", "25", "-f", "gxf"});

    for (const char* ext : {"tiff", "jp2", "j2k", "dpx", "exr", "sgi", "pcx", "ppm", "pgm", "qoi", "hdr", "jls", "jxl",
                            "ras", "xwd", "xbm", "ico", "pfm", "phm"})
        picture_read(t, ext, {});
    picture_read(t, "avif", {"-c:v", "libaom-av1", "-cpu-used", "8"});
    turned_jpeg_read(t);
    huge_canvas_refused(t);

    std::error_code ec;
    fs::remove_all(t.dir, ec);
    if (fails) std::fprintf(stderr, "ffmpeg_files_test: %d failed\n", fails);
    else std::fprintf(stderr, "ffmpeg_files_test: ok\n");
    return fails ? 1 : 0;
}
