#pragma once
#include "model.hpp"
#include <map>
#include <memory>
#include <tuple>
#include <atomic>

namespace qwen {
constexpr int kBatch = 64;  // prefill 批大小（A 的 scale 由 CPU 按行回乘，不再受 per-layer 限制）
// bits = 4: RKNN_INT8_MM_INT4_TO_INT32（权重 4bit + 激活 8bit）
// bits = 8: RKNN_INT8_MM_INT8_TO_INT32（权重 8bit + 激活 8bit，用于词表头）
class Backend {
    friend class Linear;
    struct Context;
    struct Reclaimer;
    std::unique_ptr<Reclaimer> reclaim;
    // 每块权重一个自增 id：只建一次 context、只上传一次（P2 权重常驻）。
    // 不能用指针做键——Linear 在 check 里会被销毁重建，堆地址会复用。
    std::map<std::pair<uint32_t, int>, std::unique_ptr<Context>> resident;   // (block id, M)

  public:
    explicit Backend(int rows = kBatch);
    const int batch_rows;
    std::string lanes;
    int copy_threads;
    size_t page_size;
    bool decode_pair;
    void pin(uint32_t id, int m, int core);
    ~Backend();
    std::atomic<size_t> calls{0};
    size_t uploaded = 0;   // 累计上传到设备的权重字节（P2 后应只有首轮）
    void upload(uint32_t id, const Tile &t, const void *w, size_t wbytes, int bits, int m = 1,
                bool f16a = false);
    // FP16 激活（type 7 F16×INT4→F32）：批处理用，避免"A 只能 per-layer 量化"带来的整批共 scale
    void multiply_f16(uint32_t id, const Tile &t, const __fp16 *x, float *result, int m, int n_total,
                      int k_total);
    // x: [m,k] int8, y: [m,n] int32（tile.row 为列偏移）；m>1 时用于 prefill 批处理
    void multiply(uint32_t id, const Tile &t, const void *w, size_t wbytes, int bits,
                  const int8_t *x, int32_t *result, int m = 1, int n_total = 0, int k_total = 0,
                  bool staged = false);
    int8_t *input_buffer(uint32_t id, int m) const;
    void drop_batches();   // 释放 m>1 的 context（prefill 用完立刻还内存）
    void begin_last_chunk();
};
// 融合线性层：把输入相同、K 相同的若干权重沿 N 拼接，一次 NPU 调用算完。
// 不重导包——各张量的载荷本来就是 [nb][kb] 的 32 行块序，沿 nb 直接首尾相接即可。
class Fused {
    struct Block {
        Tile tile;
        uint32_t id;
        std::vector<uint8_t> bytes;
    };
    int n, k;
    std::vector<Block> blocks;
    std::vector<int> widths;   // 各子张量输出宽度
    Vec scales;                // 拼接后的逐行 scale
    Vec bias;                  // 拼接后的 bias（无 bias 的段填 0）
    mutable std::vector<int32_t> acc;

  public:
    Fused(const fs::path &dir, const std::vector<std::pair<std::string, Projection>> &parts,
          Backend &backend);
    void forward(Backend &backend, const float *x, int m, std::vector<float> &out) const;
    int width() const { return n; }
};

class Linear {
    struct Block {
        Tile tile;
        uint32_t id;
        std::vector<uint8_t> bytes;
    };
    int n, k;
    std::vector<Block> blocks;
    Vec scales, bias;

  public:
    struct Input { Vec scales; std::vector<int8_t> codes; };
    void pin_batch(Backend &backend, int core) const;
    void paired(Backend &backend, const Linear &other, const float *x, int m, float *g, float *u,
                bool decode=false) const;
    Input prepare(const float *x, int m, int padded=kBatch) const;
    int8_t *single_tile_input(Backend &backend) const;
    void run_batch(Backend &backend, const Input &input, int m, float *out, bool staged = false) const;
    Linear(const fs::path &dir, const std::string &key, const Projection &p, Backend &backend);
    std::vector<int32_t> integer(Backend &backend, const std::vector<int8_t> &x) const;
    Vec forward(Backend &backend, const Vec &x) const;
    // 批处理：x 为 [m,k]，out 为 [m,n]；整批共享一个激活 scale
    void forward_batch(Backend &backend, const float *x, int m, float *out) const;
};

// 词表头：把 BF16 词表按输出行量化成 INT8，走 NPU 做 GEMV（替代 CPU 上逐元素的 1.36 亿次乘加）。
// 每 rows_per_tile 行一个 tile，行内一个 scale（与 Linear 的 per-row scale 口径一致）。
class Head {
    static constexpr int rows_per_tile = 4096;
    struct Block {
        Tile tile;
        uint32_t id;
        std::vector<uint8_t> codes;   // bits=4 时是打包半字节，bits=8 时是 int8
        Vec scales;
    };
    int n, k, bits;
    std::vector<Block> blocks;

  public:
    // bits: 8 = INT8 权重（每 token 读 136 MB），4 = INT4（68 MB，质量略降）
    Head(const uint16_t *table, int vocab_size, int hidden, int bits, Backend &backend);
    Head(const fs::path &dir, int vocab_size, int hidden, int bits, Backend &backend);  // 预量化包
    Vec forward(Backend &backend, const Vec &x) const;
    int greedy_tiles(Backend &backend, const Vec &x, Vec *dump) const;
    size_t bytes() const;
};
} // namespace qwen
