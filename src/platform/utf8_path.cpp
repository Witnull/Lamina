// src/platform/utf8_path.cpp - see lamina/platform/utf8_path.hpp.
#include "lamina/platform/utf8_path.hpp"

#include <cerrno>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/stat.h>
#endif

namespace lamina::platform {

#ifdef _WIN32
std::wstring widen(std::string_view s) {
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), nullptr, 0);
    std::wstring w((size_t) n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), (int) s.size(), w.data(), n);
    return w;
}

std::string narrow(std::wstring_view w) {
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), nullptr, 0, nullptr, nullptr);
    std::string s((size_t) n, '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), (int) w.size(), s.data(), n, nullptr, nullptr);
    return s;
}

std::FILE* open_utf8(const std::string& path, bool write) {
    return _wfopen(widen(path).c_str(), write ? L"wb" : L"rb");
}
#else
std::FILE* open_utf8(const std::string& path, bool write) {
    std::FILE* f = std::fopen(path.c_str(), write ? "wb" : "rb");
    struct stat st;
    if (f != nullptr && fstat(fileno(f), &st) == 0 && S_ISDIR(st.st_mode)) {   // (one opens for reading here)
        std::fclose(f);
        errno = EISDIR;
        return nullptr;
    }
    return f;
}
#endif

}   // namespace lamina::platform
