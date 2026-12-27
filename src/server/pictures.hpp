// src/server/pictures.hpp - a picture as a request sent it, from its file's bytes to the pixels the image encoder
// takes: read by the encoder's decoder (lamina/vision/image.hpp: PNG, JPEG, BMP, GIF, WebP, ...), else by Windows'
// codecs, else by ffmpeg (TIFF, AVIF, HEIF, ...); a JPEG stored turned (its EXIF Orientation) turned upright.
#pragma once

#include "video.hpp"

#include "lamina/vision/image.hpp"

#include <string>
#include <string_view>

namespace lamina {

/// The first frame of the picture `data`, upright, its transparent parts on white.  `ff` with a temporary file of the
/// folder `dir` where ffmpeg reads it.  std::invalid_argument when it cannot be read, or has over kImagePixelsMax
/// pixels.
vision::Rgb decode_picture(const std::string& data, const FfmpegTools& ff, const std::string& dir);

/// a JPEG's EXIF Orientation (1 to 8; 1 where it has none, whatever number the tag holds otherwise)
int exif_orientation(std::string_view jpeg);
/// `p` as shown by EXIF orientation 2 to 8 (Pillow's exif_transpose); any other: as it is
vision::Rgb upright(vision::Rgb p, int orientation);
/// a TIFF's first directory's compression (its tag 259: 1 none, 5 LZW, 6 and 7 JPEG, ...; 0 for no TIFF, a BigTIFF or
/// none named)
int tiff_compression(std::string_view data);

}   // namespace lamina
