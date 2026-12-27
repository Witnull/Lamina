// src/server/pictures.cpp - a request's picture decoded (pictures.hpp).
#include "pictures.hpp"

#include "json.hpp"
#include "process.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <optional>
#include <stdexcept>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <wincodec.h>
#endif

namespace lamina {
namespace fs = std::filesystem;
namespace {

/// `n` bytes (2 or 4) of `d` at `at` as a number; 0 past its end
uint32_t number_at(std::string_view d, size_t at, size_t n, bool little_endian) {
    if (at > d.size() || n > d.size() - at) return 0;
    uint32_t v = 0;
    for (size_t i = 0; i < n; ++i) v |= (uint32_t) (unsigned char) d[at + (little_endian ? i : n - 1 - i)] << (8 * i);
    return v;
}

/// the SHORT tag `tag` holds in the first directory of `d`, a TIFF file or a JPEG's EXIF data (a TIFF's structure);
/// none where it holds none, or `d` ends before it
std::optional<uint32_t> tiff_tag(std::string_view d, uint32_t tag) {
    constexpr size_t kEntry = 12;   // a directory entry's bytes: its tag, its type, its count, its value
    const bool le = d.starts_with('I');
    const size_t first = (size_t) number_at(d, 4, 4, le) + 2;
    const uint32_t count = number_at(d, first - 2, 2, le);
    for (size_t e = first; e < first + kEntry * count && e + kEntry <= d.size(); e += kEntry)
        if (number_at(d, e, 2, le) == tag) return number_at(d, e + 8, 2, le);
    return std::nullopt;
}

/// RGBA pixels as RGB on white
vision::Rgb on_white(const uint8_t* rgba, int w, int h) {
    vision::Rgb p;
    p.w = w;
    p.h = h;
    p.px.resize((size_t) w * (size_t) h * 3);
    vision::on_white(rgba, (size_t) w * (size_t) h, p.px.data());
    return p;
}

/// `data` through ffmpeg; none with `why`: the decoders' before it where there is no ffmpeg, else its own
std::optional<vision::Rgb> ffmpeg_decode(const FfmpegTools& ff, const std::string& dir, const std::string& data,
                                         std::string& why) {
    if (const int c = tiff_compression(data); c == 6 || c == 7) {
        why =
            "a TIFF compressed as JPEG, which ffmpeg (8.1 too) decodes into wrong colours: send it as a PNG or a JPEG";
        return std::nullopt;
    }
    if (!ff.ok()) {
        why += "; other formats (TIFF, AVIF, HEIF, ...) are read through ffmpeg: " + ff.why;
        return std::nullopt;
    }
    VideoFile file;
    file.path = u8_str(u8_path(dir) / ("picture-" + random_hex(12) + ".bin"));
    file.temporary = true;   // (removed with it, also when the write fails)
    try {
        write_file(u8_path(file.path), data);
        const FfmpegPicture pic = read_picture(ff, file.path, kImagePixelsMax);
        return on_white(pic.rgba.data(), pic.w, pic.h);
    } catch (const std::exception& e) {
        why = e.what();
        return std::nullopt;
    }
}

#ifdef _WIN32
/// `data` through Windows' own codecs; none with `why`
std::optional<vision::Rgb> wic_decode(const std::string& data, std::string& why) {
    const HRESULT init = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    struct Uninit {
        bool on;
        ~Uninit() {
            if (on) CoUninitialize();
        }
    } uninit{SUCCEEDED(init)};
    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICBitmapSource* rgba = nullptr;
    auto release = [&] {
        for (IUnknown* u : std::initializer_list<IUnknown*>{rgba, frame, decoder, stream, factory})
            if (u != nullptr) u->Release();
    };
    std::optional<vision::Rgb> out;
    UINT w = 0, h = 0;
    if (SUCCEEDED(CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&factory))) &&
        SUCCEEDED(factory->CreateStream(&stream)) &&
        SUCCEEDED(stream->InitializeFromMemory((BYTE*) data.data(), (DWORD) data.size())) &&
        SUCCEEDED(factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder)) &&
        SUCCEEDED(decoder->GetFrame(0, &frame)) && SUCCEEDED(frame->GetSize(&w, &h)) && w > 0 && h > 0 &&
        (uint64_t) w * h <= kImagePixelsMax &&
        SUCCEEDED(WICConvertBitmapSource(GUID_WICPixelFormat32bppRGBA, frame, &rgba)) &&
        SUCCEEDED(rgba->GetSize(&w, &h)) && w > 0 && h > 0) {
        std::vector<unsigned char> px((size_t) w * h * 4);
        if (SUCCEEDED(rgba->CopyPixels(nullptr, w * 4, (UINT) px.size(), px.data())))
            out = on_white(px.data(), (int) w, (int) h);
    }
    if (!out)
        why = (uint64_t) w * h > kImagePixelsMax ? too_many_pixels(w, h)
                                                 : "not a format this computer's image codecs read";
    release();
    return out;
}
#endif

}   // namespace

int tiff_compression(std::string_view data) {
    constexpr uint32_t kCompression = 259;
    if (!data.starts_with(std::string_view("II\x2a\0", 4)) && !data.starts_with(std::string_view("MM\0\x2a", 4)))
        return 0;
    return (int) tiff_tag(data, kCompression).value_or(0);
}

int exif_orientation(std::string_view jpeg) {
    constexpr unsigned char kApp1 = 0xe1, kScan = 0xda, kEnd = 0xd9;
    constexpr uint32_t kOrientation = 0x0112;
    constexpr std::string_view kExif("Exif\0\0", 6);
    for (size_t at = 2; at + 4 <= jpeg.size() && (unsigned char) jpeg[at] == 0xff;) {
        const auto marker = (unsigned char) jpeg[at + 1];
        const uint32_t len = number_at(jpeg, at + 2, 2, false);
        if (marker == kEnd || marker == kScan || len < 2) break;   // (the image's data: no segment behind it)
        const std::string_view segment = jpeg.substr(at + 4);
        if (marker == kApp1 && segment.starts_with(kExif)) {
            const uint32_t o = tiff_tag(segment.substr(kExif.size()), kOrientation).value_or(1);
            return o >= 1 && o <= 8 ? (int) o : 1;
        }
        at += 2 + len;
    }
    return 1;
}

vision::Rgb upright(vision::Rgb s, int orientation) {
    if (orientation < 2 || orientation > 8) return s;
    const bool swap = orientation >= 5;
    vision::Rgb o;
    o.w = swap ? s.h : s.w;
    o.h = swap ? s.w : s.h;
    o.px.resize(s.px.size());
    for (int y = 0; y < o.h; ++y)
        for (int x = 0; x < o.w; ++x) {
            int sx = x, sy = y;
            switch (orientation) {
                case 2: sx = s.w - 1 - x; break;
                case 3:
                    sx = s.w - 1 - x;
                    sy = s.h - 1 - y;
                    break;
                case 4: sy = s.h - 1 - y; break;
                case 5:
                    sx = y;
                    sy = x;
                    break;
                case 6:
                    sx = y;
                    sy = s.h - 1 - x;
                    break;
                case 7:
                    sx = s.w - 1 - y;
                    sy = s.h - 1 - x;
                    break;
                case 8:
                    sx = s.w - 1 - y;
                    sy = x;
                    break;
                default: break;
            }
            std::memcpy(&o.px[3 * ((size_t) y * o.w + x)], &s.px[3 * ((size_t) sy * s.w + sx)], 3);
        }
    return o;
}

vision::Rgb decode_picture(const std::string& data, const FfmpegTools& ff, const std::string& dir) {
    const auto refusal = [](const std::string& why) {
        return std::invalid_argument("the image could not be read (" + why + ")");
    };
    const auto* bytes = (const uint8_t*) data.data();
    int w = 0, h = 0;
    const bool known = vision::picture_size(bytes, data.size(), w, h);
    // (refused by its header, before a decoder holds its pixels)
    if (known && (uint64_t) w * (uint64_t) h > kImagePixelsMax)
        throw refusal(too_many_pixels((uint64_t) w, (uint64_t) h));
    const int orientation = data.starts_with("\xff\xd8\xff") ? exif_orientation(data) : 1;
    vision::Rgb p;
    std::string why;
    if (vision::decode_memory(bytes, data.size(), p, why)) return upright(std::move(p), orientation);
    if (known) throw refusal(why);   // a damaged file: another decoder may give the part of it that is whole
#ifdef _WIN32
    if (auto wic = wic_decode(data, why)) return upright(std::move(*wic), orientation);
#endif
    if (auto pic = ffmpeg_decode(ff, dir, data, why)) return std::move(*pic);   // (upright: ffmpeg turns it)
    throw refusal(why);
}

}   // namespace lamina
