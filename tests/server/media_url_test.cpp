// A picture's or video's URL downloaded for a request (src/server/video.hpp: fetch_url, download_video) from a server
// of the test's own: the bytes, their hash and size in RAM and streamed to a folder alike, the messages of a reply that
// is too large, missing or unchanged without having been asked so, a private address, and a client that leaves in the
// middle of it.  (CPU only.)
#include "check.hpp"
#include "engine.hpp"
#include "process.hpp"
#include "sha256.hpp"
#include "video.hpp"

#include <httplib.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <thread>

namespace fs = std::filesystem;
using namespace lamina;

namespace {

/// what `f` throws as a refusal ("": nothing)
template <class F> std::string refusal(F f) {
    try {
        f();
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}
bool files_in(const fs::path& dir) { return fs::directory_iterator(dir) != fs::directory_iterator(); }

}   // namespace

int main() {
    const std::string film(300000, 'f');
    std::atomic<int> parts{0};
    httplib::Server server;
    server.Get("/film", [&](const httplib::Request& req, httplib::Response& res) {
        if (req.get_header_value("If-None-Match") == "\"1\"") {
            res.status = 304;
            return;
        }
        res.set_header("ETag", "\"1\"");
        res.set_content(film, "video/mp4");
    });
    server.Get("/unasked", [](const httplib::Request&, httplib::Response& res) { res.status = 304; });
    server.Get("/slow", [&](const httplib::Request&, httplib::Response& res) {   // (30 s of a part each 20 ms)
        res.set_chunked_content_provider("video/mp4", [&](size_t, httplib::DataSink& sink) {
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (++parts > 1500) sink.done();
            else sink.write("part", 4);
            return true;
        });
    });
    const int port = server.bind_to_any_port("127.0.0.1");
    std::thread serving([&] { server.listen_after_bind(); });
    server.wait_until_ready();
    const std::string at = "http://127.0.0.1:" + std::to_string(port);
    const fs::path dir = fs::temp_directory_path() / ("lamina-media-url-test-" + std::to_string(std::rand()));
    fs::create_directories(dir);
    const std::string folder = u8_str(dir);
    constexpr uint64_t kLimit = 1 << 20;

    for (const std::string& stream_dir : {std::string(), folder}) {
        const VideoDownload d = download_video(at + "/film", {}, kLimit, folder, stream_dir, false);
        CHECK(d.reply.status == 200 && d.reply.header("etag") == "\"1\"" && d.file != nullptr);
        CHECK(d.file->bytes == film.size() && d.file->key == sha256_hex(film).substr(0, 32));
        CHECK(fs::file_size(u8_path(d.file->path)) == film.size());

        const VideoDownload same =
            download_video(at + "/film", {{"If-None-Match", "\"1\""}}, kLimit, folder, stream_dir, false);
        CHECK(same.reply.status == 304 && same.file == nullptr);

        const auto why = [&](const char* path, uint64_t limit, bool public_only) {
            return refusal([&] { download_video(at + path, {}, limit, folder, stream_dir, public_only); });
        };
        CHECK(why("/film", 1 << 10, false) ==
              "the video URL's file is over 1K (the vision \"video_max\", --vision-video-max, raises the limit)");
        CHECK(why("/none", kLimit, false) == "the video URL could not be read: HTTP Error 404: Not Found");
        CHECK(why("/unasked", kLimit, false) == "the video URL could not be read: HTTP Error 304: Not Modified");
        CHECK(why("/film", kLimit, true).starts_with("the video URL is not fetched: 127.0.0.1 is a private"));

        Cancel cancel;
        parts = 0;
        std::thread leaves([&] {
            while (parts < 5) std::this_thread::sleep_for(std::chrono::milliseconds(5));
            cancel.set();
        });
        bool left = false;
        try {
            download_video(at + "/slow", {}, kLimit, folder, stream_dir, false, &cancel);
        } catch (const ClientGone&) {
            left = true;
        }
        leaves.join();
        CHECK(left && parts < 1000);
    }
    CHECK(!files_in(dir));   // (each download's file goes with it)

    UrlFetch picture;
    picture.what = "image";
    picture.timeout_s = 10;
    picture.max_bytes = 1 << 10;
    picture.over = "1 KiB";
    picture.public_only = false;
    CHECK(refusal([&] { fetch_url(at + "/film", picture); }) == "the image URL's file is over 1 KiB");
    picture.max_bytes = kLimit;
    CHECK(fetch_url(at + "/film", picture).body == film);

    server.stop();
    serving.join();
    std::error_code ec;
    fs::remove_all(dir, ec);
    if (fails) std::fprintf(stderr, "media_url_test: %d failed\n", fails);
    else std::fprintf(stderr, "media_url_test: ok\n");
    return fails ? 1 : 0;
}
