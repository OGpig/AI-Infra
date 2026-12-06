#pragma once
#include "matmul.hpp"

namespace qwen {
struct CachedTensor {
    Vec fp, scales;
    std::vector<int8_t> codes;
    CachedTensor(Vec x, bool int8);
    float at(int i) const;
    size_t bytes() const;
};
struct Layer {
    Vec attention_norm, mlp_norm;
    std::vector<Linear> linear;
    std::vector<std::pair<CachedTensor, CachedTensor>> cache;
};
class Decoder {
    Backend backend;
    bool kv8;
    std::vector<Layer> blocks;
    std::vector<uint16_t> embed;
    Vec final_norm;
    float epsilon, theta;
    int limit;
    Vec norm(const Vec &x, const Vec &w) const;

  public:
    Decoder(const fs::path &dir, bool int8);
    Vec step(int id);
    Vec logits(const Vec &x) const;
    size_t calls() const { return backend.calls; }
    size_t positions() const { return blocks.front().cache.size(); }
    size_t cache_bytes() const;
};
Json check_projections(const fs::path &dir);
} // namespace qwen
