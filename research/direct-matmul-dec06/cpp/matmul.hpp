#pragma once
#include "model.hpp"
#include <map>
#include <memory>

namespace qwen {
class Backend {
    struct Context;
    std::map<std::pair<int, int>, std::unique_ptr<Context>> shapes;

  public:
    Backend();
    ~Backend();
    size_t calls = 0;
    void multiply(const Tile &t, const std::vector<uint8_t> &w, const int8_t *x, int32_t *result);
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
} // namespace qwen
