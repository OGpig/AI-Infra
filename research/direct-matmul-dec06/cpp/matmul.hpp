#pragma once
#include "model.hpp"
#include <map>
#include <memory>
#include <tuple>

namespace qwen {
// bits = 4: RKNN_INT8_MM_INT4_TO_INT32（权重 4bit + 激活 8bit）
// bits = 8: RKNN_INT8_MM_INT8_TO_INT32（权重 8bit + 激活 8bit，用于词表头）
class Backend {
    struct Context;
    std::map<std::tuple<int, int, int>, std::unique_ptr<Context>> shapes;

  public:
    Backend();
    ~Backend();
    size_t calls = 0;
    void multiply(const Tile &t, const void *w, size_t wbytes, int bits, const int8_t *x,
                  int32_t *result);
};
class Linear {
    struct Block {
        Tile tile;
        std::vector<uint8_t> bytes;
    };
    int n, k;
    std::vector<Block> blocks;
    Vec scales, bias;

  public:
    Linear(const fs::path &dir, const std::string &key, const Projection &p);
    std::vector<int32_t> integer(Backend &backend, const std::vector<int8_t> &x) const;
    Vec forward(Backend &backend, const Vec &x) const;
};

// 词表头：把 BF16 词表按输出行量化成 INT8，走 NPU 做 GEMV（替代 CPU 上逐元素的 1.36 亿次乘加）。
// 每 rows_per_tile 行一个 tile，行内一个 scale（与 Linear 的 per-row scale 口径一致）。
class Head {
    static constexpr int rows_per_tile = 4096;
    struct Block {
        Tile tile;
        std::vector<int8_t> codes;
        Vec scales;
    };
    int n, k;
    std::vector<Block> blocks;

  public:
    Head(const std::vector<uint16_t> &table, int vocab_size, int hidden);
    Vec forward(Backend &backend, const Vec &x) const;
    size_t bytes() const;
};
} // namespace qwen
