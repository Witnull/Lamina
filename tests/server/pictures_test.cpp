// A request's picture decoded (src/server/pictures.hpp): the eight EXIF orientations as Pillow's exif_transpose shows
// them, a JPEG's Orientation and a TIFF's compression in either byte order and in headers cut short anywhere, a
// picture past the pixel limit refused by its header, a damaged file refused as it is, and one the encoder's decoder
// does not know given to the next.  No program is run.  (CPU only.)
#include "check.hpp"
#include "pictures.hpp"

#include <cstdio>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

using namespace lamina;

namespace {

// clang-format off
/// 24x16 pixels: six squares of a colour each (Pillow's, made for this test)
const unsigned char k_jpeg[] = {
    0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
    0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x1b, 0x12, 0x14, 0x17, 0x14, 0x11, 0x1b,
    0x17, 0x16, 0x17, 0x1e, 0x1c, 0x1b, 0x20, 0x28, 0x42, 0x2b, 0x28, 0x25, 0x25, 0x28, 0x51, 0x3a,
    0x3d, 0x30, 0x42, 0x60, 0x55, 0x65, 0x64, 0x5f, 0x55, 0x5d, 0x5b, 0x6a, 0x78, 0x99, 0x81, 0x6a,
    0x71, 0x90, 0x73, 0x5b, 0x5d, 0x85, 0xb5, 0x86, 0x90, 0x9e, 0xa3, 0xab, 0xad, 0xab, 0x67, 0x80,
    0xbc, 0xc9, 0xba, 0xa6, 0xc7, 0x99, 0xa8, 0xab, 0xa4, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x1c, 0x1e,
    0x1e, 0x28, 0x23, 0x28, 0x4e, 0x2b, 0x2b, 0x4e, 0xa4, 0x6e, 0x5d, 0x6e, 0xa4, 0xa4, 0xa4, 0xa4,
    0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4,
    0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4,
    0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xa4, 0xff, 0xc0,
    0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x18, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
    0x01, 0xff, 0xc4, 0x00, 0x16, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x05, 0x06, 0xff, 0xc4, 0x00, 0x14, 0x10, 0x01, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff,
    0xc4, 0x00, 0x17, 0x01, 0x01, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x05, 0x07, 0xff, 0xc4, 0x00, 0x14, 0x11, 0x01, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0xda,
    0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11, 0x00, 0x3f, 0x00, 0x05, 0x21, 0x11, 0xaa,
    0x30, 0x04, 0xe9, 0xcb, 0x5d, 0x68, 0xe7, 0x8a, 0xc1, 0x96, 0x0c, 0x95, 0xab, 0x3c, 0x7f, 0xff,
    0xd9};
// clang-format on

std::string jpeg() { return {(const char*) k_jpeg, sizeof k_jpeg}; }

/// `n` bytes of `v` in the byte order asked for
std::string number(uint32_t v, size_t n, bool little_endian) {
    std::string out;
    for (size_t i = 0; i < n; ++i) out += (char) (v >> (8 * (little_endian ? i : n - 1 - i)));
    return out;
}

/// a TIFF structure of one directory: an entry before it, then `tag` with the SHORT `value`
std::string tiff(uint32_t tag, uint32_t value, bool le) {
    const auto entry = [&](uint32_t t, uint32_t v) {
        return number(t, 2, le) + number(3, 2, le) + number(1, 4, le) + number(v, 2, le) + number(0, 2, le);
    };
    return (le ? "II" : "MM") + number(42, 2, le) + number(8, 4, le) + number(2, 2, le) + entry(0x100, 7) +
           entry(tag, value) + number(0, 4, le);
}

/// the test's JPEG with an EXIF Orientation
std::string turned(uint32_t orientation, bool le) {
    const std::string exif = std::string("Exif\0\0", 6) + tiff(0x0112, orientation, le);
    std::string d = jpeg();
    return d.insert(2, "\xff\xe1" + number((uint32_t) exif.size() + 2, 2, false) + exif);
}

/// decode_picture's refusal of `data` ("": decoded); no ffmpeg here, and says so where it would be asked
std::string refusal(const std::string& data) {
    FfmpegTools none;
    none.why = "(no ffmpeg)";
    try {
        decode_picture(data, none, ".");
    } catch (const std::invalid_argument& e) {
        return e.what();
    }
    return {};
}
bool says(const std::string& why, const char* part) { return why.find(part) != std::string::npos; }

}   // namespace

int main() {
    {   // a 3x2 picture whose pixels are 0 to 5, by each orientation
        vision::Rgb p;
        p.w = 3;
        p.h = 2;
        for (uint8_t i = 0; i < 6; ++i) p.px.insert(p.px.end(), {i, (uint8_t) (i + 10), (uint8_t) (i + 20)});
        const std::vector<std::vector<int>> shown = {
            {0, 1, 2, 3, 4, 5}, {0, 1, 2, 3, 4, 5}, {2, 1, 0, 5, 4, 3}, {5, 4, 3, 2, 1, 0}, {3, 4, 5, 0, 1, 2},
            {0, 3, 1, 4, 2, 5}, {3, 0, 4, 1, 5, 2}, {5, 2, 4, 1, 3, 0}, {2, 5, 1, 4, 0, 3}, {0, 1, 2, 3, 4, 5}};
        for (int o = 0; o < (int) shown.size(); ++o) {
            const vision::Rgb q = upright(p, o);
            const bool on_side = o >= 5 && o <= 8;
            CHECK(q.w == (on_side ? 2 : 3) && q.h == (on_side ? 3 : 2));
            for (size_t i = 0; i < 6; ++i) {
                const int v = shown[(size_t) o][i];
                CHECK(q.px[3 * i] == v && q.px[3 * i + 1] == v + 10 && q.px[3 * i + 2] == v + 20);
            }
        }
    }
    for (const bool le : {true, false}) {
        for (uint32_t o = 0; o <= 9; ++o) CHECK(exif_orientation(turned(o, le)) == (int) (o >= 1 && o <= 8 ? o : 1));
        CHECK(tiff_compression(tiff(259, 7, le)) == 7);
        CHECK(tiff_compression(tiff(258, 7, le)) == 0);
        // cut short anywhere: none named, or the whole one's
        const std::string d = turned(6, le), t = tiff(259, 5, le);
        for (size_t n = 0; n <= d.size(); ++n) {
            const int o = exif_orientation(std::string_view(d).substr(0, n));
            CHECK(o == 1 || o == 6);
        }
        for (size_t n = 0; n <= t.size(); ++n) {
            const int c = tiff_compression(std::string_view(t).substr(0, n));
            CHECK(c == 0 || c == 5);
        }
        // a directory past the end, one of more entries than there are bytes
        CHECK(tiff_compression((le ? "II" : "MM") + number(42, 2, le) + number(0xfffffff0, 4, le)) == 0);
        CHECK(tiff_compression((le ? "II" : "MM") + number(42, 2, le) + number(8, 4, le) + number(0xffff, 2, le)) == 0);
    }
    CHECK(exif_orientation(jpeg()) == 1);

    {   // a turned JPEG decoded upright
        const vision::Rgb plain = decode_picture(jpeg(), {}, "."), p = decode_picture(turned(6, true), {}, ".");
        CHECK(plain.w == 24 && plain.h == 16 && p.w == 16 && p.h == 24);
        CHECK(p.px == upright(plain, 6).px && p.px != plain.px);
    }
    {   // a PNG of 16,000 x 12,000 pixels by its header; one of 24 x 16 whose pixels are damaged
        const auto png = [](uint32_t w, uint32_t h) {
            return std::string("\x89PNG\r\n\x1a\n\0\0\0\rIHDR", 16) + number(w, 4, false) + number(h, 4, false) +
                   std::string("\x08\x02\0\0\0\0\0\0\0\0\0\0\x04"
                               "IDAT12345678",
                               25);
        };
        CHECK(says(refusal(png(16000, 12000)), "192000000 pixels) exceeds limit"));
        const std::string damaged = refusal(png(24, 16));
        CHECK(says(damaged, "not a picture this decoder reads") && !says(damaged, "(no ffmpeg)"));
    }
    // what the encoder's decoder does not know is asked of the next ones
    CHECK(says(refusal("no picture"), "(no ffmpeg)"));
    CHECK(says(refusal(tiff(259, 7, true)), "a TIFF compressed as JPEG"));
    if (fails) std::fprintf(stderr, "pictures_test: %d failed\n", fails);
    else std::fprintf(stderr, "pictures_test: ok\n");
    return fails ? 1 : 0;
}
