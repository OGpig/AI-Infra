#pragma once

#include "kv_cache.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace kv {
namespace attention_detail {

// Qwen2.5-0.5B 每头 64 维。G=1 逐查询头计算，G=7 让一组查询共享一次 K/V 读取。
// score[t * G + h] 保存位置 t 对组内第 h 个查询头的分数。
template<int G, bool Neon>
inline void dots(const float* q, const float* key, float* score) {
#if defined(__aarch64__)
    if constexpr (Neon) {
        // 两条累加链降低 FMA 之间的依赖。每个 K 向量在所有查询头间复用。
        float32x4_t lo[G], hi[G];
        for (int h = 0; h < G; ++h) lo[h] = hi[h] = vdupq_n_f32(0.f);
        for (int d = 0; d < 64; d += 8) {
            const auto ka = vld1q_f32(key + d);
            const auto kb = vld1q_f32(key + d + 4);
            for (int h = 0; h < G; ++h) {
                const float* x = q + h * 64 + d;
                lo[h] = vfmaq_f32(lo[h], vld1q_f32(x), ka);
                hi[h] = vfmaq_f32(hi[h], vld1q_f32(x + 4), kb);
            }
        }
        for (int h = 0; h < G; ++h)
            score[h] = vaddvq_f32(vaddq_f32(lo[h], hi[h])) * 0.125f;
        return;
    }
#endif
    float acc[G] = {};
    for (int d = 0; d < 64; ++d) {
        const float k = key[d];
        for (int h = 0; h < G; ++h) acc[h] += q[h * 64 + d] * k;
    }
    for (int h = 0; h < G; ++h) score[h] = acc[h] * 0.125f;
}

template<int G, bool Neon>
inline void accumulate(const float* weight, const float* value, float* out) {
#if defined(__aarch64__)
    if constexpr (Neon) {
        for (int d = 0; d < 64; d += 4) {
            const auto v = vld1q_f32(value + d);
            for (int h = 0; h < G; ++h) {
                float* y = out + h * 64 + d;
                vst1q_f32(y, vfmaq_n_f32(vld1q_f32(y), v, weight[h]));
            }
        }
        return;
    }
#endif
    for (int h = 0; h < G; ++h) {
        float* y = out + h * 64;
        for (int d = 0; d < 64; ++d) y[d] += weight[h] * value[d];
    }
}

// Allow a read-only KV view in the memory locality benchmark. Normal dispatch
// continues to instantiate this kernel directly with kv::Cache.
template<int G, bool Neon, bool Online, class KVSource>
inline void run(const KVSource& cache, int layer, int last_pos, int kv_head,
                const float* query, float* out, float* scratch) {
    const int length = last_pos + 1;  // 因果边界，不能读入同一批中未来位置的 KV
    const int tile = Online ? 32 : length;
    alignas(16) float decoded[64];
    float peak[G], total[G] = {};
    std::fill_n(peak, G, -std::numeric_limits<float>::infinity());
    std::fill_n(out, G * 64, 0.f);

    for (int first = 0; first < length; first += tile) {
        const int n = std::min(tile, length - first);
        float old_peak[G];
        if constexpr (Online) std::copy_n(peak, G, old_peak);
        for (int t = 0; t < n; ++t) {
            const float* k = cache.read(layer, first + t, kv_head, false, decoded);
            float* s = scratch + t * G;
            dots<G, Neon>(query, k, s);
            for (int h = 0; h < G; ++h) peak[h] = std::max(peak[h], s[h]);
        }
        if constexpr (Online) {
            // 若新块抬高峰值，把旧分母和未归一化的旧分子同步换到新基准。
            for (int h = 0; h < G; ++h) {
                if (first && peak[h] > old_peak[h]) {
                    const float factor = std::exp(old_peak[h] - peak[h]);
                    total[h] *= factor;
                    for (int d = 0; d < 64; ++d) out[h * 64 + d] *= factor;
                }
            }
        }
        for (int t = 0; t < n; ++t) {
            float* s = scratch + t * G;
            for (int h = 0; h < G; ++h) {
                s[h] = std::exp(s[h] - peak[h]);
                total[h] += s[h];
            }
        }
        for (int t = 0; t < n; ++t) {
            float* s = scratch + t * G;
            if constexpr (!Online) {
                // 与原全长算法保持相同的乘加和除法次序。
                for (int h = 0; h < G; ++h) s[h] /= total[h];
            }
            const float* v = cache.read(layer, first + t, kv_head, true, decoded);
            accumulate<G, Neon>(s, v, out);
        }
    }
    if constexpr (Online) {
        for (int h = 0; h < G; ++h)
            for (int d = 0; d < 64; ++d) out[h * 64 + d] /= total[h];
    }
}

template<int G>
inline void dispatch(const Cache& cache, int layer, int last_pos, int kv_head,
                     const float* query, float* out, bool neon, bool online, float* scratch) {
    if (neon) {
        if (online) run<G, true, true>(cache, layer, last_pos, kv_head, query, out, scratch);
        else run<G, true, false>(cache, layer, last_pos, kv_head, query, out, scratch);
    } else {
        if (online) run<G, false, true>(cache, layer, last_pos, kv_head, query, out, scratch);
        else run<G, false, false>(cache, layer, last_pos, kv_head, query, out, scratch);
    }
}
} // namespace attention_detail

// 调用者独占 out 和 scratch。scratch 至少为 count * (online ? 32 : last_pos+1) 个 float。
// 仅 AArch64 使用显式 NEON，其他架构回退到保序的普通点积。
inline void attend(const Cache& cache, int layer, int last_pos, int kv_head, const float* query,
                   float* out, int count, bool neon, bool online, float* scratch) {
    assert((count == 1 || count == 7) && last_pos >= 0);
    if (count == 7)
        attention_detail::dispatch<7>(cache, layer, last_pos, kv_head, query, out, neon, online, scratch);
    else
        attention_detail::dispatch<1>(cache, layer, last_pos, kv_head, query, out, neon, online, scratch);
}
} // namespace kv
