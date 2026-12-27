// tests/server/projector_file.hpp - a projector's GGUF file made by a test: its keys, its F32 tensors.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace projector_file {

namespace fs = std::filesystem;

constexpr uint32_t kGgufF32 = 0;
constexpr uint64_t kAlign = 32;   // GGUF's default alignment of the tensors' data

struct Tensor {
    std::string name;
    std::vector<int64_t> ne;
    std::vector<float> v;
};

/// a GGUF v3 file: string, bool, uint32, float and float-array keys, then F32 tensors
struct File {
    std::vector<std::pair<std::string, std::string>> strs;
    std::vector<std::pair<std::string, bool>> bools;
    std::vector<std::pair<std::string, uint32_t>> u32s;
    std::vector<std::pair<std::string, float>> f32s;
    std::vector<std::pair<std::string, std::vector<float>>> f32_arrays;
    std::vector<Tensor> tensors;

    void write(const fs::path& path) const {
        std::string b = "GGUF";
        auto u32 = [&](uint32_t v) { b.append((const char*) &v, 4); };
        auto u64 = [&](uint64_t v) { b.append((const char*) &v, 8); };
        auto str = [&](const std::string& s) {
            u64(s.size());
            b += s;
        };
        auto padded = [](uint64_t n) { return (n + kAlign - 1) / kAlign * kAlign; };
        u32(3);
        u64(tensors.size());
        u64(strs.size() + bools.size() + u32s.size() + f32s.size() + f32_arrays.size());
        for (const auto& [k, v] : strs) {
            str(k);
            u32(8);
            str(v);
        }
        for (const auto& [k, v] : bools) {
            str(k);
            u32(7);
            b += (char) (v ? 1 : 0);
        }
        for (const auto& [k, v] : u32s) {
            str(k);
            u32(4);
            u32(v);
        }
        for (const auto& [k, v] : f32s) {
            str(k);
            u32(6);
            b.append((const char*) &v, 4);
        }
        for (const auto& [k, v] : f32_arrays) {
            str(k);
            u32(9);
            u32(6);
            u64(v.size());
            b.append((const char*) v.data(), v.size() * 4);
        }
        uint64_t off = 0;
        for (const Tensor& t : tensors) {
            str(t.name);
            u32((uint32_t) t.ne.size());
            for (const int64_t n : t.ne) u64((uint64_t) n);
            u32(kGgufF32);
            u64(off);
            off += padded(t.v.size() * 4);
        }
        b.resize(padded(b.size()), '\0');
        for (const Tensor& t : tensors) {
            const size_t at = b.size();
            b.append((const char*) t.v.data(), t.v.size() * 4);
            b.resize(at + padded(t.v.size() * 4), '\0');
        }
        std::ofstream(path, std::ios::binary) << b;
    }
};

}   // namespace projector_file
