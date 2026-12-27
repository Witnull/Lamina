// lamina/platform/utf8_path.hpp - paths and texts in UTF-8 for the system's calls: the Windows API's UTF-16 and back,
// and a file opened by its path.  (No CUDA.)
#pragma once

#include <cstdio>
#include <string>
#include <string_view>

namespace lamina::platform {

#ifdef _WIN32
std::wstring widen(std::string_view s);    ///< UTF-8 -> the Windows API's UTF-16
std::string narrow(std::wstring_view w);   ///< the Windows API's UTF-16 -> UTF-8
#endif
/// The file at `path`, for reading or (made anew) for writing, in binary; nullptr and errno where it cannot be opened,
/// a folder too.
std::FILE* open_utf8(const std::string& path, bool write = false);

}   // namespace lamina::platform
