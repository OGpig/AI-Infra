// =============================================================================
// base/common.hpp —— 最基础的工具：require / BF16 互转 / 文件系统别名
// =============================================================================
#pragma once

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>

namespace fs = std::filesystem;

// RKNN 返回值检查：失败直接打印位置并 abort（推理框架里没有可恢复路径）
#define CHECK(rc) do { int _r = (rc); if (_r != 0) { \
    std::fprintf(stderr, "rknn error %d at %s:%d\n", _r, __FILE__, __LINE__); \
    std::abort(); } } while(0)

// ----------------------------------------------------------------------------
// 0. 基础工具
// ----------------------------------------------------------------------------
static void require(bool ok, const std::string &msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}





// BF16 → FP32：BF16 就是 FP32 的高 16 位，低位补 0 即得精确值。
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// FP32 → BF16：四舍五入到偶数（本程序只读权重，此函数备用）。
static inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    uint32_t lsb = (u >> 16) & 1;
    uint32_t rounding = 0x7fff + lsb;
    u += rounding;
    return uint16_t(u >> 16);
}
