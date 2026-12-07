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
    std::unique_ptr<Fused> qkv;      // q|k|v 一次调用（N=1152，单 tile）
    std::vector<Linear> linear;      // [0]=o_proj [1]=gate [2]=up [3]=down
    std::vector<std::pair<CachedTensor, CachedTensor>> cache;
};
class Decoder {
    Backend backend;
    bool kv8;
    int head_bits;   // 0 = CPU BF16 点积；4/8 = NPU 词表头位宽
    std::unique_ptr<Head> head;
    std::vector<Layer> blocks;
    Mapped embed_map;
    const uint16_t *embed = nullptr;
    Vec final_norm, last_state;
    float epsilon, theta;
    int limit;
    Vec norm(const Vec &x, const Vec &w) const;

  public:
    Decoder(const fs::path &dir, bool int8, int head_bits = 8, int rows = kBatch);
    Vec step(int id);
    void prefill(const std::vector<int> &ids);   // 批量 prefill（M=kBatch）
    Vec logits(const Vec &x);
    int greedy(const Vec &x, bool tiled, Vec *dump);
    size_t calls() const { return backend.calls; }
    size_t positions() const { return blocks.front().cache.size(); }
    size_t cache_bytes() const;
    size_t head_bytes() const { return head ? head->bytes() : 0; }
    const Vec &final_state() const { return last_state; }
};
Json check_projections(const fs::path &dir);
} // namespace qwen
