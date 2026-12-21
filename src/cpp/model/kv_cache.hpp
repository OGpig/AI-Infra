#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <unordered_set>
#include <vector>

#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace kv {

enum class Type { F32, F16, I8 };

// One block table per request. Each layer has two K heads and two V heads.
// A logical page maps to an independently allocated slab, shared by all layers
// at the same sequence positions. Different pages need not be adjacent.
struct Cache {
    static constexpr int page_size = 16;
    static constexpr int heads = 2;
    static constexpr int dim = 64;

    Cache(int layers, int capacity, Type type, bool head_first, bool paged)
        : layers_(layers), capacity_(capacity), type_(type),
          head_first_(head_first), paged_(paged), span_(paged ? page_size : capacity) {
        if (layers <= 0 || capacity <= 0)
            throw std::invalid_argument("KV cache requires positive layers and capacity");
        pages_.reserve(paged ? 1 + (capacity - 1) / page_size : 1);
        if (!paged) ensure(capacity);
    }

    Cache(const Cache&) = delete;
    Cache& operator=(const Cache&) = delete;

    // The scheduler checks token identity/model identity and waits for ALL layers
    // to finish before publishing. Only whole, immutable pages can be reused.
    void share_prefix(Cache& source, int length) {
        if (!paged_ || !source.paged_ || this == &source || !pages_.empty() ||
            type_ != source.type_ || head_first_ != source.head_first_ || layers_ != source.layers_ ||
            length <= 0 || length % page_size || length > capacity_ || length > source.capacity_ ||
            size_t(length / page_size) > source.pages_.size())
            throw std::invalid_argument("incompatible KV prefix");
        const int count = length / page_size;
        pages_.assign(source.pages_.begin(), source.pages_.begin() + count);
        frozen_ = length;
        source.frozen_ = std::max(source.frozen_, length);
    }

    // Count shared payload only once, including any cache kept alive by a prefix index.
    static size_t unique_bytes(const std::vector<const Cache*>& tables) {
        std::unordered_set<const void*> seen;
        size_t total = 0;
        for (const Cache* table : tables) {
            if (!table || table->pages_.empty()) continue;
            const size_t slab = table->bytes() / table->pages_.size();
            for (const auto& page : table->pages_)
                if (seen.insert(page.get()).second) total += slab;
        }
        return total;
    }

    bool writable(int layers, int start, int count) const {
        return layers == layers_ && start >= frozen_ && count > 0 && start <= capacity_ - count;
    }

    // Call once before parallel writes. A chunk crossing a page boundary can
    // allocate multiple pages. Later calls with a shorter length keep the pool.
    void ensure(int length) {
        if (length < 0 || length > capacity_)
            throw std::out_of_range("KV cache length exceeds capacity");
        const size_t need = length ? 1 + (length - 1) / span_ : 0;
        while (pages_.size() < need)
            pages_.emplace_back(std::make_shared<Page>(type_, vectors_per_page()));
    }

    // Includes unused positions of allocated tail pages and all INT8 scales.
    // Excludes host allocator and page-table bookkeeping.
    size_t bytes() const {
        const size_t stride = type_ == Type::F32 ? dim * sizeof(float)
                            : type_ == Type::F16 ? dim * sizeof(uint16_t)
                            : dim * sizeof(int8_t) + sizeof(float);
        return pages_.size() * vectors_per_page() * stride;
    }

    // No shared scratch or page-table mutations. Writers own distinct (l,pos).
    void write(int l, int pos, const float* k, const float* v) {
        if (pos < frozen_) throw std::logic_error("immutable KV prefix");
        auto& page = *pages_[paged_ ? pos / page_size : 0];
        for (int h = 0; h < heads; ++h) {
            store(page, index(l, pos, h, false), k + h * dim);
            store(page, index(l, pos, h, true), v + h * dim);
        }
    }

    // Caller provides 64 floats of private scratch for each live decoded vector.
    // The FP32 path returns a direct pointer into the storage.
    const float* read(int l, int pos, int h, bool value, float* scratch) const {
        const auto& page = *pages_[paged_ ? pos / page_size : 0];
        const size_t i = index(l, pos, h, value);
        if (type_ == Type::F32) return page.f32.data() + i * dim;
        if (type_ == Type::F16) {
            const uint16_t* p = page.f16.data() + i * dim;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (int d = 0; d < dim; d += 4)
                vst1q_f32(scratch + d, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p + d))));
#else
            for (int d = 0; d < dim; ++d) scratch[d] = from_half(p[d]);
#endif
        } else {
            const int8_t* p = page.i8.data() + i * dim;
            const float scale = page.scales[i];
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (int d = 0; d < dim; d += 8) {
                const int16x8_t x = vmovl_s8(vld1_s8(p + d));
                const auto lo = vcvtq_f32_s32(vmovl_s16(vget_low_s16(x)));
                const auto hi = vcvtq_f32_s32(vmovl_s16(vget_high_s16(x)));
                vst1q_f32(scratch + d, vmulq_n_f32(lo, scale));
                vst1q_f32(scratch + d + 4, vmulq_n_f32(hi, scale));
            }
#else
            for (int d = 0; d < dim; ++d) scratch[d] = float(p[d]) * scale;
#endif
        }
        return scratch;
    }

private:
    struct Page {
        std::vector<float> f32, scales;
        std::vector<uint16_t> f16;
        std::vector<int8_t> i8;

        Page(Type type, size_t count) {
            if (type == Type::F32) f32.resize(count * dim);
            else if (type == Type::F16) f16.resize(count * dim);
            else {
                i8.resize(count * dim);
                scales.resize(count);
            }
        }
    };
    int layers_, capacity_;
    Type type_;
    bool head_first_, paged_;
    int span_;
    int frozen_ = 0;
    std::vector<std::shared_ptr<Page>> pages_;

    size_t vectors_per_page() const {
        return size_t(layers_) * 2 * heads * span_;
    }

    size_t index(int l, int pos, int h, bool value) const {
        const int t = paged_ ? pos % page_size : pos;
        const size_t base = (size_t(l) * 2 + value) * heads * span_;
        // [layer][K/V][head][position] or [layer][K/V][position][head]
        return base + (head_first_ ? h * span_ + t : t * heads + h);
    }

    void store(Page& page, size_t i, const float* x) {
        if (type_ == Type::F32) {
            std::memcpy(page.f32.data() + i * dim, x, dim * sizeof(float));
        } else if (type_ == Type::F16) {
            uint16_t* p = page.f16.data() + i * dim;
#if defined(__aarch64__) && defined(__ARM_NEON)
            for (int d = 0; d < dim; d += 4)
                vst1_u16(p + d, vreinterpret_u16_f16(vcvt_f16_f32(vld1q_f32(x + d))));
#else
            for (int d = 0; d < dim; ++d) p[d] = to_half(x[d]);
#endif
        } else {
            // One symmetric scale per layer, position, K/V and head.
            int8_t* p = page.i8.data() + i * dim;
            float peak = 0.f;
            for (int d = 0; d < dim; ++d) peak = std::max(peak, std::fabs(x[d]));
            const float s = peak / 127.f;
            const float scale = page.scales[i] = s > 0.f ? s : 1.f;
            for (int d = 0; d < dim; ++d) {
                const float q = std::nearbyint(x[d] / scale);
                p[d] = int8_t(std::clamp(q, -127.f, 127.f));
            }
        }
    }

#if !defined(__aarch64__) || !defined(__ARM_NEON)
    // Host reference for IEEE binary16, including subnormals and ties-to-even.
    static uint16_t to_half(float x) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof(bits));
        const unsigned sign = (bits >> 16) & 0x8000;
        const int exponent = int((bits >> 23) & 255) - 127;
        const unsigned frac = bits & 0x7fffff;
        if (exponent > 15) return uint16_t(sign | ((exponent == 128 && frac) ? 0x7e00 : 0x7c00));
        if (exponent < -25) return uint16_t(sign);
        const bool subnormal = exponent < -14;
        const unsigned shift = subnormal ? unsigned(-1 - exponent) : 13;
        const unsigned n = subnormal ? frac | 0x800000 : frac;
        const unsigned rounded = (n + (1u << (shift - 1)) - 1 + ((n >> shift) & 1)) >> shift;
        const unsigned exp = subnormal ? 0u : unsigned(exponent + 15) << 10;
        return uint16_t(sign | (exp + rounded));
    }

    static float from_half(uint16_t h) {
        const unsigned exponent = (h >> 10) & 31, frac = h & 1023;
        if (!exponent) return std::ldexp((h & 0x8000) ? -float(frac) : float(frac), -24);
        const uint32_t bits = (uint32_t(h & 0x8000) << 16)
                            | ((exponent == 31 ? 255u : exponent + 112) << 23)
                            | (frac << 13);
        float out;
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }
#endif
};

} // namespace kv
