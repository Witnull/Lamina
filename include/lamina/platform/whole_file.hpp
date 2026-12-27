// include/lamina/platform/whole_file.hpp - a file's bytes read whole, at the size it has: a read that fails is a
// failure, not the file's end.  And a file replaced whole.  Header-only.
#pragma once

#include <filesystem>
#include <fstream>
#include <ios>
#include <string_view>
#include <system_error>

namespace lamina::platform {

/// The bytes of the file at `path` into `out`, a std::string or a std::vector of bytes; false where it cannot be
/// opened, sized or read to its end.  A narrow string's path is UTF-8 (the programs' code page under Windows too).  Not
/// for a file whose size reads 0 while it has bytes (/proc's).
template <class Bytes> bool read_whole_file(const std::filesystem::path& path, Bytes& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) return false;
    const std::streamoff n = f.tellg();
    if (n < 0 || !f.seekg(0)) return false;
    out.resize((size_t) n);
    return n == 0 || static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), (std::streamsize) n));
}

/// The file at `path` replaced by `bytes`, written beside it (.tmp) and renamed over it: whoever reads it, and an end
/// of the process at any point, finds the old file or the whole new one.  False where it cannot be: the old one stays.
inline bool replace_whole_file(const std::filesystem::path& path, std::string_view bytes) {
    std::filesystem::path tmp = path;
    tmp += ".tmp";
    std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(bytes.data(), (std::streamsize) bytes.size());
    f.close();
    std::error_code ec;
    if (f) std::filesystem::rename(tmp, path, ec);
    if (f && !ec) return true;
    std::filesystem::remove(tmp, ec);
    return false;
}

}   // namespace lamina::platform
