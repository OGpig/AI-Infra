// =============================================================================
// base/quant.hpp —— 权重量化：BF16 → INT4/INT8 NATIVE 打包（量化器与运行时共用）
// =============================================================================
#pragma once

#include "common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// BF16 行优先 [n,k_full] 的第 col0 起 k 列 → INT4/INT8 NATIVE 布局，同时算 per-row scale。
//   对称量化：每行 s = max|x| / limit（INT8: limit=127，INT4: limit=7），
//             q = clamp(round(x/s), -limit, limit)，INT4 取低 4 位补码。
//   NATIVE 布局：按 [K/32][N/32][32][32] 分块，块内行优先（NPU MAC 阵列 tile）。
//   INT4 每字节压两列：低半字节 = 偶列，高半字节 = 奇列（与 rkllm 的打包同构）。
//   col_step: 原始矩阵每行的跨度（整块时 = k，K 切块时 = 原始 K=4864）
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
                if (kb == 0) {   // per-row scale 只在该行首个 32 列块算一次
                    float peak = 0.f;
                    for (int c = 0; c < k; ++c) {
                        uint32_t u = uint32_t(row[c]) << 16;
                        float f; std::memcpy(&f, &u, 4);
                        peak = std::max(peak, std::fabs(f));
                    }
                    scales[nb + r] = peak == 0.f ? 1.f : peak / float(limit);
                }
                float s = scales[nb + r];
                auto quant = [&](int c) {
                    uint32_t u = uint32_t(row[kb + c]) << 16;
                    float f; std::memcpy(&f, &u, 4);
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
