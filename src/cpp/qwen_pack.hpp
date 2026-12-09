// =============================================================================
// qwen_pack.hpp —— 量化器与运行时共享的基础设施
//
// 抽取自 qwen_cpu.cpp 的公共部分，作为单一真相源：
//   1. require / bf16_to_f32
//   2. 极简 JSON 解析器（读 config.json / safetensors header）
//   3. SafeTensors 读取（mmap + 按名取 BF16 指针）
//   4. to_quant_native：BF16 → INT4/INT8 NATIVE 32×32 打包 + per-row scale
//
// 包格式（PackHeader / PackDesc / PackReader）在 qwen_pack_format.hpp，
// 那边只依赖标准库，运行时可以单独 include 而不带入 JSON/SafeTensors。
// =============================================================================
#pragma once

#include "qwen_pack_format.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

// ----------------------------------------------------------------------------
// 基础工具
// ----------------------------------------------------------------------------
static void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error(msg);
}

// BF16（高位截断的 FP32）→ FP32
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ----------------------------------------------------------------------------
// 1. 极简 JSON 解析器
// ----------------------------------------------------------------------------
struct J {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<J> arr;
    std::vector<std::pair<std::string, J>> obj;

    const J &at(const std::string &k) const {
        for (const auto &kv : obj)
            if (kv.first == k) return kv.second;
        throw std::runtime_error("json key not found: " + k);
    }
    long as_int() const { return long(num); }
    double as_double() const { return num; }
    const std::string &as_str() const { return str; }
};

class JsonParser {
    const std::string &s_;
    size_t i_ = 0;

    void ws() {
        while (i_ < s_.size() &&
               (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) ++i_;
    }
    char peek() { ws(); return i_ < s_.size() ? s_[i_] : '\0'; }
    char get() { ws(); return i_ < s_.size() ? s_[i_++] : '\0'; }

    static void utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }

    std::string parse_string() {
        require(get() == '"', "json: expect string");
        std::string out;
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }
            char e = s_[i_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = 0;
                    for (int k = 0; k < 4; ++k) {
                        char h = s_[i_++];
                        cp <<= 4;
                        if (h >= '0' && h <= '9') cp |= uint32_t(h - '0');
                        else if (h >= 'a' && h <= 'f') cp |= uint32_t(h - 'a' + 10);
                        else if (h >= 'A' && h <= 'F') cp |= uint32_t(h - 'A' + 10);
                    }
                    if (cp >= 0xD800 && cp <= 0xDBFF && i_ + 5 < s_.size() &&
                        s_[i_] == '\\' && s_[i_ + 1] == 'u') {
                        i_ += 2;
                        uint32_t lo = 0;
                        for (int k = 0; k < 4; ++k) {
                            char h = s_[i_++];
                            lo <<= 4;
                            if (h >= '0' && h <= '9') lo |= uint32_t(h - '0');
                            else if (h >= 'a' && h <= 'f') lo |= uint32_t(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') lo |= uint32_t(h - 'A' + 10);
                        }
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    utf8(out, cp);
                    break;
                }
                default: out += e; break;
            }
        }
        throw std::runtime_error("json: unterminated string");
    }

    J parse_value() {
        J v;
        char c = peek();
        if (c == '{') {
            get();
            v.kind = J::OBJ;
            if (peek() == '}') { get(); return v; }
            while (true) {
                std::string k = parse_string();
                require(get() == ':', "json: expect ':'");
                v.obj.emplace_back(std::move(k), parse_value());
                char d = get();
                if (d == '}') break;
                require(d == ',', "json: expect ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            get();
            v.kind = J::ARR;
            if (peek() == ']') { get(); return v; }
            while (true) {
                v.arr.push_back(parse_value());
                char d = get();
                if (d == ']') break;
                require(d == ',', "json: expect ',' or ']'");
            }
            return v;
        }
        if (c == '"') {
            v.kind = J::STR;
            v.str = parse_string();
            return v;
        }
        if (c == 't' || c == 'f') {
            v.kind = J::BOOL;
            v.b = (c == 't');
            i_ += v.b ? 4 : 5;
            return v;
        }
        if (c == 'n') {
            v.kind = J::NUL;
            i_ += 4;
            return v;
        }
        v.kind = J::NUM;
        char buf[64];
        size_t n = 0;
        while (i_ < s_.size() && n + 1 < sizeof(buf)) {
            char d = s_[i_];
            if ((d >= '0' && d <= '9') || d == '-' || d == '+' || d == '.' || d == 'e' || d == 'E') {
                buf[n++] = d;
                ++i_;
            } else {
                break;
            }
        }
        buf[n] = '\0';
        v.num = std::strtod(buf, nullptr);
        return v;
    }

public:
    explicit JsonParser(const std::string &s) : s_(s) {}
    J parse() { return parse_value(); }
};

static J load_json(const fs::path &path) {
    std::ifstream f(path, std::ios::binary);
    require(bool(f), "cannot open " + path.string());
    std::string s((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return JsonParser(s).parse();
}

// ----------------------------------------------------------------------------
// 2. SafeTensors 读取
// ----------------------------------------------------------------------------
struct TensorView {
    std::vector<long> shape;
    long begin = 0, end = 0;
    long count() const {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }
};

class SafeTensors {
    int fd_ = -1;
    void *base_ = nullptr;
    size_t size_ = 0;
    size_t data_start_ = 0;
    std::map<std::string, TensorView> tensors_;

public:
    explicit SafeTensors(const fs::path &path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        require(fd_ >= 0, "cannot open " + path.string());
        struct stat st{};
        require(::fstat(fd_, &st) == 0, "fstat failed");
        size_ = size_t(st.st_size);
        base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        require(base_ != MAP_FAILED, "mmap failed");
        const uint8_t *p = static_cast<const uint8_t *>(base_);
        uint64_t hlen = 0;
        std::memcpy(&hlen, p, sizeof(hlen));
        require(hlen + 8 <= size_, "bad safetensors header length");
        std::string header(reinterpret_cast<const char *>(p + 8), size_t(hlen));
        data_start_ = size_t(hlen) + 8;
        J root = JsonParser(header).parse();
        for (const auto &kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            TensorView tv;
            for (const J &d : kv.second.at("shape").arr) tv.shape.push_back(d.as_int());
            tv.begin = kv.second.at("data_offsets").arr[0].as_int();
            tv.end = kv.second.at("data_offsets").arr[1].as_int();
            require(kv.second.at("dtype").as_str() == "BF16",
                    "expected BF16 weights, got " + kv.second.at("dtype").as_str());
            tensors_.emplace(kv.first, std::move(tv));
        }
        ::madvise(base_, size_, MADV_SEQUENTIAL);
    }
    ~SafeTensors() {
        if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
        if (fd_ >= 0) ::close(fd_);
    }
    SafeTensors(const SafeTensors &) = delete;
    SafeTensors &operator=(const SafeTensors &) = delete;

    bool has(const std::string &name) const { return tensors_.count(name) != 0; }

    const uint16_t *bf16(const std::string &name) const {
        auto it = tensors_.find(name);
        require(it != tensors_.end(), "tensor not found: " + name);
        require(size_t(it->second.end) <= size_ - data_start_, "tensor out of range: " + name);
        return reinterpret_cast<const uint16_t *>(
            static_cast<const uint8_t *>(base_) + data_start_ + it->second.begin);
    }
    std::vector<long> shape(const std::string &name) const {
        auto it = tensors_.find(name);
        require(it != tensors_.end(), "tensor not found: " + name);
        return it->second.shape;
    }
};

// ----------------------------------------------------------------------------
// 3. 权重量化：BF16 行优先 [n,k] → INT4/INT8 NATIVE 32×32 打包 + per-row scale
//
//   NATIVE 布局（RK3576 的 B 缓冲）：按 [N/32][K/32][32][32] 分块，块内行优先。
//   INT4 每字节压两列：低半字节 = 偶列，高半字节 = 奇列（与 rkllm 打包同构）。
//   对称量化：s = max|x| / limit（INT8: 127，INT4: 7），q = clamp(round(x/s))。
// ----------------------------------------------------------------------------
static std::vector<uint8_t> to_quant_native(const uint16_t *w, int n, int k,
                                            int col0, int col_step,
                                            std::vector<float> &scales, int bits) {
    const int limit = bits == 4 ? 7 : 127;
    scales.assign(size_t(n), 1.f);
    std::vector<uint8_t> out(size_t(n) * k * bits / 8, 0);
    size_t p = 0;
    for (int nb = 0; nb < n; nb += 32)
        for (int kb = 0; kb < k; kb += 32) {
            int rows = std::min(32, n - nb), cols = std::min(32, k - kb);
            for (int r = 0; r < rows; ++r) {
                const uint16_t *row = w + size_t(nb + r) * col_step + col0;
                if (kb == 0) {
                    float peak = 0.f;
                    for (int c = 0; c < k; ++c) peak = std::max(peak, std::fabs(bf16_to_f32(row[c])));
                    scales[nb + r] = peak == 0.f ? 1.f : peak / float(limit);
                }
                float s = scales[nb + r];
                auto quant = [&](int c) {
                    float f = bf16_to_f32(row[kb + c]);
                    int q = int(std::nearbyint(f / s));
                    return std::max(-limit, std::min(limit, q));
                };
                if (bits == 4) {
                    for (int c = 0; c < cols; c += 2) {
                        uint8_t lo = uint8_t(quant(c) & 15);
                        uint8_t hi = uint8_t(quant(c + 1) & 15);
                        out[p++] = uint8_t(lo | (hi << 4));
                    }
                } else {
                    for (int c = 0; c < cols; ++c) out[p++] = uint8_t(quant(c) & 0xFF);
                }
            }
        }
    return out;
}
