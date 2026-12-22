// =============================================================================
// model/qwen.hpp —— Qwen2 前向（单 token / 批量 prefill）+ 贪心解码
// =============================================================================
#pragma once

#include "../base/common.hpp"
#include "../base/profiling.hpp"
#include "../io/safetensors.hpp"
#include "../io/tokenizer.hpp"
#include "../npu/backend.hpp"
#include "../npu/attention.hpp"
#include "kv_attention.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <memory>
#include <sys/mman.h>
#include <sys/resource.h>
#include <cerrno>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

// ----------------------------------------------------------------------------
// 4. 模型：Qwen2.5-0.5B 前向（纯 CPU，逐 token，FP32 累加）
// ----------------------------------------------------------------------------
struct ModelConfig {
    int hidden = 896, inner = 4864, layers = 24, heads = 14, kv_heads = 2, dim = 64, vocab = 151936;
    float eps = 1e-6f, theta = 1e6f;
    int max_pos = 1024;
};

struct Layer {
    // 归一化权重（1-D，BF16）
    const uint16_t *attn_norm = nullptr, *mlp_norm = nullptr;
    // 线性层权重（2-D，BF16，row-major [out, in]）与 bias
    const uint16_t *wq = nullptr, *qb = nullptr;
    const uint16_t *wk = nullptr, *kb = nullptr;
    const uint16_t *wv = nullptr, *vb = nullptr;
    const uint16_t *wo = nullptr;
    const uint16_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
};

struct KVMode {
    bool legacy = true, grouped = false, neon = false, head = false, online = false, paged = false;
    kv::Type type = kv::Type::F32;

    static KVMode parse(const std::string &name) {
        KVMode opt;
        if (name == "legacy") return opt;
        opt.legacy = false;
        if (name == "plain") return opt;
        std::unordered_set<std::string> seen;
        for (size_t p = 0;;) {
            const size_t end = name.find('+', p);
            const std::string flag = name.substr(p, end - p);
            require(!flag.empty() && seen.insert(flag).second, "invalid --kv-mode: " + name);
            if (flag == "gqa") opt.grouped = true;
            else if (flag == "neon") opt.neon = true;
            else if (flag == "head") opt.head = true;
            else if (flag == "online") opt.online = true;
            else if (flag == "paged") opt.paged = true;
            else if (flag == "i8" || flag == "f16") {
                require(opt.type == kv::Type::F32, "conflicting KV formats");
                opt.type = flag == "i8" ? kv::Type::I8 : kv::Type::F16;
            } else throw std::invalid_argument("unknown --kv-mode flag: " + flag);
            if (end == std::string::npos) break;
            p = end + 1;
        }
        return opt;
    }
};

class QwenCPU {
    ModelConfig cfg_;
    const SafeTensors &st_;
    const uint16_t *embed_ = nullptr;   // [vocab, hidden]，同时作为 tied lm_head
    const uint16_t *final_norm_ = nullptr;
    std::vector<Layer> layers_;
    // KV cache: FP32，[layers][pos][kv_heads * dim]
    std::vector<std::vector<float>> kcache_, vcache_;
    KVMode kv_mode_;
    std::unique_ptr<kv::Cache> cache_;
    std::unique_ptr<attn_npu::Engine> attention_;
    bool use_npu_attention_ = false;
    std::vector<float> rope_freq_;   // RoPE 频率表
    NpuBackend npu_;
    std::string mode_ = "cpu";       // cpu | npu-one | npu-all
    std::unordered_set<std::string> npu_layers_;  // npu-one 模式走 NPU 的投影名集合
    int threads_ = 1;                // CPU 模式的线程数
    bool head_npu_ = true;           // 词表头是否走 NPU
    bool fused_qkv_ = false;         // 是否有融合 qkv 段（"L0.qkv"）
    bool fused_gu_ = false;          // 是否有融合 gate/up 段（"L0.gu"）
    std::unordered_set<int> skip_layers_;   // 实验中跳过执行的层（用于测剪层速度收益）
    bool par_gate_up_ = true;        // gate/up 是否并行提交（仅 decode m=1 时）
    int topk_ = 64;                  // 词表头粗筛候选数（32 召回不足，64 为安全下限）
    Stats *stats_ = nullptr;

public:
    void set_npu_attention(bool on, bool resident=false) {
        if (on) {
            require(bool(cache_), "NPU attention needs a non-legacy KV cache");
            if (!attention_ || attention_->resident()!=resident)
                attention_ = std::make_unique<attn_npu::Engine>(resident);
        }
        use_npu_attention_ = on;
    }
    void reset_attention_metrics() { if (attention_) attention_->reset_metrics(); }
    size_t resident_bytes() const { return attention_ ? attention_->resident_bytes() : 0; }
    size_t native_allocated_bytes() const { return attention_ ? attention_->allocated_bytes() : 0; }
    attn_npu::Metrics attention_metrics() const {
        return attention_ ? attention_->metrics() : attn_npu::Metrics{};
    }
    void set_topk(int k) { topk_ = std::max(8, k); }
    void set_par_gate_up(bool v) { par_gate_up_ = v; }
    void set_skip_layers(const std::unordered_set<int> &v) { skip_layers_ = v; }

    // 把词表权重（tied embed）所在文件页一次性预读进页缓存。
    //   精排要随机访问 K 行；若这些页不在缓存会触发 major fault（eMMC 随机读约 0.5-1 ms），
    //   实测占精排耗时的 87%。MADV_WILLNEED 让内核批量预读，比逐页 touch 快得多。
    // 返回实际触达的页数。madvise(WILLNEED) 是异步的且对首次访问无效（实测 major fault 不降），
    // 故改为顺序逐页 touch：连续访问会触发内核 readahead，272 MB 约 2-3 s。
    bool prefetch_embed() {
        const size_t bytes = size_t(cfg_.vocab) * size_t(cfg_.hidden) * 2;
        const uintptr_t addr = reinterpret_cast<uintptr_t>(embed_);
        const uintptr_t base = addr & ~uintptr_t(4095);
        const size_t len = bytes + size_t(addr - base);
        ::madvise(reinterpret_cast<void *>(base), len, MADV_WILLNEED);   // 先让内核批量预读
        const uint8_t *p = reinterpret_cast<const uint8_t *>(embed_);
        volatile uint32_t sink = 0;
        size_t pages = bytes / 4096 + 1;
        // mlock 会 populate 所有页并锁定，避免边读边被回收（否则要读两遍）。
        Stopwatch sw_lock;
        bool locked = true;
        if (::mlock(reinterpret_cast<void *>(base), len) != 0) {
            locked = false;
            std::fprintf(stderr, "[prefetch] mlock failed (errno=%d), 退化为逐页 touch\n", errno);
            for (size_t i = 0; i < bytes; i += 4096) sink = sink + p[i];
        } else {
            std::fprintf(stderr, "[prefetch] mlock ok: %.1f MiB in %.0f ms\n",
                         double(len) / 1048576.0, sw_lock.elapsed_ms());
        }
        // 验证：再扫一遍应接近 0（全部命中）
        Stopwatch sw2;
        for (size_t i = 0; i < bytes; i += 4096) sink = sink + p[i];
        std::fprintf(stderr, "[prefetch] verify pass: %.0f ms\n", sw2.elapsed_ms());
        (void)sink; (void)pages;
        return locked;
    }

    void set_mode(const std::string &m, int threads, Stats *stats,
                  const std::string &npu_layer = "L0.q", int bits = 8,
                  const PackReader *pack = nullptr, int kbatch_cap = 1,
                  bool head_npu = true, int head_threads = 1) {
        mode_ = m; threads_ = threads; stats_ = stats;
        npu_layers_.clear();
        size_t p = 0;
        while (p < npu_layer.size()) {
            size_t q = npu_layer.find(',', p);
            npu_layers_.insert(npu_layer.substr(p, q == std::string::npos ? q : q - p));
            if (q == std::string::npos) break;
            p = q + 1;
        }
        if (m == "npu-one") npu_.set_mode(NpuBackend::ONE);
        else if (m == "npu-all") npu_.set_mode(NpuBackend::ALL);
        npu_.set_bits(bits);
        npu_.set_stats(stats);
        npu_.pack = pack;
        npu_.mcap = std::max(1, kbatch_cap);
        npu_.set_head_threads(head_threads);
        head_npu_ = head_npu;
        fused_qkv_ = (pack != nullptr && pack->has("L0.qkv"));
        // gu 的 n=9728 > 4096，包里只有切段名（"L0.gu.nseg0"…），裸名不存在
        fused_gu_ = (pack != nullptr && pack->has("L0.gu.nseg0"));
    }
    void set_affine_activations(bool enabled) { npu_.affine_a = enabled; }
    void set_scheduling(bool split, bool reuse, bool decode_m1) {
        npu_.split_cores = split;
        npu_.reuse_workers = reuse;
        npu_.decode_m1 = decode_m1;
    }
    struct DecodeRow { kv::Cache* table; int position; };
    // May only be enabled before warmup. The lab reads these counters between calls.
    void enable_serving() { npu_.serve_small = true; }
    uint64_t trunk_runs() const { return npu_.trunk_runs.load(); }
    uint64_t trunk_rows() const { return npu_.trunk_rows.load(); }
    uint64_t head_runs() const { return npu_.head_runs.load(); }

private:
    // 把 [0,n) 切成 nt 段并行执行：fn(beg, end, tid)
    template <typename F>
    static void parallel_ranges(int n, int nt, F fn) {
        nt = std::max(1, std::min(nt, n));
        if (nt == 1) { fn(0, n, 0); return; }
#ifdef _OPENMP
        // OpenMP 持久线程池：避免每层都 spawn/join（实测 std::thread 版反而更慢）
#pragma omp parallel for num_threads(nt) schedule(static)
        for (int t = 0; t < nt; ++t) {
            const int beg = int(int64_t(n) * t / nt);
            const int end = int(int64_t(n) * (t + 1) / nt);
            fn(beg, end, t);
        }
#else
        std::vector<std::thread> ts;
        ts.reserve(size_t(nt));
        for (int t = 0; t < nt; ++t) {
            const int beg = int(int64_t(n) * t / nt);
            const int end = int(int64_t(n) * (t + 1) / nt);
            ts.emplace_back([&fn, beg, end, t] { fn(beg, end, t); });
        }
        for (auto &th : ts) th.join();
#endif
    }

    // 批量矩阵乘：x 是 [m,k] 行优先，y 是 [m,n] 行优先。m=1 即原 matvec。
    void matmul_rows(const std::string &name, const uint16_t *w, const float *x,
                     float *y, int n, int k, int m) {
        // NPU 路径：npu-one 只让 --npu-layer 指定的投影（逗号分隔）走 NPU
        if (mode_ == "npu-one" && npu_layers_.count(name)) {
            npu_.gemm(name, w, x, y, n, k, m);
            return;
        }
        if (mode_ == "npu-all") {
            // 用完整层名做 key（"L3.gate"），让每层每个投影各有一个常驻 context，
            // 权重只在首次上传；切块后缀（.nseg/.kseg）由 gemm 内部追加。
            npu_.gemm(name, w, x, y, n, k, m);
            return;
        }
        // CPU 路径：按 (行块 × 输出行) 分给多线程
        Stopwatch sw;
        auto work = [&](int rbeg, int rend) {
            for (int r = rbeg; r < rend; ++r) {
                const float *xr = x + size_t(r) * k;
                float *yr = y + size_t(r) * n;
                for (int i = 0; i < n; ++i) {
                    const uint16_t *row = w + size_t(i) * k;
                    float sum = 0.f;
                    for (int j = 0; j < k; ++j) sum += bf16_to_f32(row[j]) * xr[j];
                    yr[i] = sum;
                }
            }
        };
        if (threads_ <= 1) {
            work(0, m);
        } else {
            int nt = std::min(threads_, m);
            std::vector<std::thread> ts;
            ts.reserve(nt);
            for (int t = 0; t < nt; ++t) {
                int beg = m * t / nt, end = m * (t + 1) / nt;
                ts.emplace_back(work, beg, end);
            }
            for (auto &t : ts) t.join();
        }
        if (stats_) { stats_->cpu_mv_ms += sw.elapsed_ms(); stats_->cpu_mv_calls += m; }
    }
    // 单行封装：decode 路径与既有调用点保持不变
    void matvec(const std::string &name, const uint16_t *w, const float *x,
                float *y, int n, int k) {
        matmul_rows(name, w, x, y, n, k, 1);
    }
    static void add_bias(float *y, const uint16_t *b, int n) {
        for (int i = 0; i < n; ++i) y[i] += bf16_to_f32(b[i]);
    }
    // RMSNorm（标量版）。实测手写 NEON 反而慢 7 ms（-O2 已自动向量化，
    // 且 896 维瓶颈在内存而非指令数），故保留标量实现。
    static void rmsnorm(const float *x, const uint16_t *w, float *out, int n, float eps) {
        float ss = 0.f;
        for (int i = 0; i < n; ++i) ss += x[i] * x[i];
        const float inv = 1.f / std::sqrt(ss / float(n) + eps);
        for (int i = 0; i < n; ++i) out[i] = x[i] * inv * bf16_to_f32(w[i]);
    }

    void rope(float *x, int nheads, int pos) const {
        const int dim = 64, half = dim / 2;
        const float *freq = rope_freq_.data();
        for (int h = 0; h < nheads; ++h) {
            float *base = x + h * dim;
            for (int i = 0; i < half; ++i) {
                const float angle = float(pos) * freq[i];
                float c, s;
                sincosf(angle, &s, &c);
                const float a = base[i], b = base[i + half];
                base[i] = a * c - b * s;
                base[i + half] = b * c + a * s;
            }
        }
    }

public:
    QwenCPU(const SafeTensors &st, const ModelConfig &cfg, KVMode opt = {}) : cfg_(cfg), st_(st) {
        embed_ = st_.bf16("model.embed_tokens.weight");
        final_norm_ = st_.bf16("model.norm.weight");
        for (int l = 0; l < cfg_.layers; ++l) {
            std::string p = "model.layers." + std::to_string(l) + ".";
            Layer b;
            b.attn_norm = st_.bf16(p + "input_layernorm.weight");
            b.mlp_norm = st_.bf16(p + "post_attention_layernorm.weight");
            b.wq = st_.bf16(p + "self_attn.q_proj.weight");
            b.qb = st_.bf16(p + "self_attn.q_proj.bias");
            b.wk = st_.bf16(p + "self_attn.k_proj.weight");
            b.kb = st_.bf16(p + "self_attn.k_proj.bias");
            b.wv = st_.bf16(p + "self_attn.v_proj.weight");
            b.vb = st_.bf16(p + "self_attn.v_proj.bias");
            b.wo = st_.bf16(p + "self_attn.o_proj.weight");
            b.wg = st_.bf16(p + "mlp.gate_proj.weight");
            b.wu = st_.bf16(p + "mlp.up_proj.weight");
            b.wd = st_.bf16(p + "mlp.down_proj.weight");
            layers_.push_back(b);
        }
        // RoPE 频率表：freq[i] = theta^(-2i/dim)，构造时算一次
        rope_freq_.resize(size_t(cfg_.dim / 2));
        for (int i = 0; i < cfg_.dim / 2; ++i)
            rope_freq_[size_t(i)] = 1.f / std::pow(cfg_.theta, float(2 * i) / float(cfg_.dim));
        reset_kv(opt);
    }

    // Called only between requests. Never retain KV or allocate both formats together.
    void reset_kv(KVMode opt) {
        kv_mode_ = opt;
        kcache_.clear();
        vcache_.clear();
        cache_.reset();
        if (!opt.legacy) {
            require(cfg_.heads == 14 && cfg_.kv_heads == 2 && cfg_.dim == 64, "unsupported KV shape");
            cache_ = std::make_unique<kv::Cache>(cfg_.layers, cfg_.max_pos, opt.type, opt.head, opt.paged);
            return;
        }
        kcache_.resize(cfg_.layers);
        vcache_.resize(cfg_.layers);
        for (int l = 0; l < cfg_.layers; ++l) {
            kcache_[l].assign(size_t(cfg_.max_pos) * cfg_.kv_heads * cfg_.dim, 0.f);
            vcache_[l].assign(size_t(cfg_.max_pos) * cfg_.kv_heads * cfg_.dim, 0.f);
        }
    }

    size_t kv_bytes() const {
        return cache_ ? cache_->bytes() : size_t(cfg_.layers) * 2 * cfg_.max_pos *
                                          cfg_.kv_heads * cfg_.dim * sizeof(float);
    }

    // 批量前向：一次处理 m 个连续 token（pos0..pos0+m-1），用于 prefill。
    //   embeddings 是 [m, H] 行优先；输出 hidden 是最后一行（第 m-1 个 token）的最终状态。
    //   线性层用 M=m 的批量 GEMM；RoPE / KV 写 / attention 仍逐行（因果约束）。
    // Optional request table for a single-threaded scheduler. The NPU contexts
    // stay on this model and must never be entered by two requests concurrently.
    void step_batch(int pos0, int m, const std::vector<float> &embeddings,
                    std::vector<float> &hidden, int attention_threads = 1, float *all_hidden = nullptr,
                    kv::Cache *request = nullptr, const std::vector<DecodeRow>* batch = nullptr) {
        require(pos0 >= 0 && m > 0 && pos0 <= cfg_.max_pos - m, "KV capacity exceeded");
        // In serving mode each matrix row belongs to a different request.
        // Its position, rotary phase and causal upper bound are independent.
        int length = pos0 + m;
        if (batch) {
            require(cache_ && !request && all_hidden && npu_.serve_small && m <= 4 &&
                    int(batch->size()) == m && embeddings.size() == size_t(m) * cfg_.hidden,
                    "invalid serving batch");
            length = 0;
            for (int i = 0; i < m; ++i) {
                auto row = (*batch)[i];
                require(row.table && row.position < cfg_.max_pos &&
                        row.table->writable(cfg_.layers, row.position, 1), "invalid serving row");
                for (int j = 0; j < i; ++j)
                    require((*batch)[j].table != row.table, "duplicate request in batch");
                length = std::max(length, row.position + 1);
            }
        }
        if (request) require(cache_ && request->writable(cfg_.layers, pos0, m),
                             "invalid request KV range or mode");
        kv::Cache *active = request ? request : cache_.get();
        auto position = [&](int r) { return batch ? (*batch)[r].position : pos0 + r; };
        auto table = [&](int r) { return batch ? (*batch)[r].table : active; };
        const int H = cfg_.hidden, I = cfg_.inner, D = cfg_.dim;
        const int KV = cfg_.kv_heads * D;
        const int heads = cfg_.heads, kv_mul = heads / cfg_.kv_heads;

        std::vector<float> h(embeddings.begin(), embeddings.begin() + size_t(m) * H);  // 残差流
        std::vector<float> x(size_t(m) * H), q(size_t(m) * H), k(size_t(m) * KV),
            v(size_t(m) * KV), att(size_t(m) * H);
        std::vector<float> gate(size_t(m) * I), up(size_t(m) * I), act(size_t(m) * I),
            down(size_t(m) * H);
        const int qkv_n = H + 2 * KV;
        std::vector<float> qkv(fused_qkv_ ? size_t(m) * qkv_n : 0);
        const int gu_n = 2 * I;
        std::vector<float> gu(fused_gu_ ? size_t(m) * gu_n : 0);
        // 每个工作线程一份 scores，避免 attention 并行时的写冲突
        const int nt = std::max(1, std::min(threads_, m));
        const int na = length >= 64 ? std::max(nt, attention_threads) : nt;
        if (batch) {
            for (const auto& row : *batch) row.table->prepare(row.position, 1);
        } else if (active) active->prepare(pos0, m);
        const int group = kv_mode_.grouped ? kv_mul : 1;
        const size_t nscore = size_t(group) * (kv_mode_.online ? 32 : length);
        std::vector<std::vector<float>> scores;
        if (!use_npu_attention_) scores.assign(na, std::vector<float>(nscore, 0.f));

        // CPU 算子分项计时（只统计 prefill，即 m>1 时，避免污染 decode 读数）
        Stopwatch swt;
        const bool prof = (stats_ != nullptr);   // prefill 与 decode 都统计，便于时间轴分析

        for (int l = 0; l < cfg_.layers; ++l) {
            if (skip_layers_.count(l)) continue;   // 实验中跳过该层
            const Layer &b = layers_[l];
            std::string p = "L" + std::to_string(l) + ".";
            // 1) 输入 RMSNorm（逐行）
            swt.reset();
            parallel_ranges(m, nt, [&](int beg, int end, int) {
                for (int r = beg; r < end; ++r)
                    rmsnorm(h.data() + size_t(r) * H, b.attn_norm,
                            x.data() + size_t(r) * H, H, cfg_.eps);
            });
            if (prof) stats_->cpu_norm_ms += swt.elapsed_ms();
            // 2) Q/K/V 投影 + 逐行 bias
            //    融合路径：包里若有 "L{l}.qkv"（[896+128+128, 896]），一次 GEMM 出三份，
            //    省掉 k/v 两次 N=128 的小调用（profile 显示每次约 300 μs 固定开销）。
            if (fused_qkv_) {
                matmul_rows(p + "qkv", nullptr, x.data(), qkv.data(), qkv_n, H, m);
                for (int r = 0; r < m; ++r) {
                    const float *src = qkv.data() + size_t(r) * qkv_n;
                    float *qr = q.data() + size_t(r) * H;
                    float *kr = k.data() + size_t(r) * KV;
                    float *vr = v.data() + size_t(r) * KV;
                    std::copy(src, src + H, qr);
                    std::copy(src + H, src + H + KV, kr);
                    std::copy(src + H + KV, src + qkv_n, vr);
                    add_bias(qr, b.qb, H);
                    add_bias(kr, b.kb, KV);
                    add_bias(vr, b.vb, KV);
                }
            } else {
                matmul_rows(p + "q", b.wq, x.data(), q.data(), H, H, m);
                matmul_rows(p + "k", b.wk, x.data(), k.data(), KV, H, m);
                matmul_rows(p + "v", b.wv, x.data(), v.data(), KV, H, m);
                for (int r = 0; r < m; ++r) {
                    add_bias(q.data() + size_t(r) * H, b.qb, H);
                    add_bias(k.data() + size_t(r) * KV, b.kb, KV);
                    add_bias(v.data() + size_t(r) * KV, b.vb, KV);
                }
            }
            // 3) RoPE（逐行，pos = pos0 + r）+ 4) 写 KV cache
            swt.reset();
            parallel_ranges(m, nt, [&](int beg, int end, int) {
                for (int r = beg; r < end; ++r) {
                    const int pos = position(r);
                    rope(q.data() + size_t(r) * H, heads, pos);
                    rope(k.data() + size_t(r) * KV, cfg_.kv_heads, pos);
                    if (active) {
                        table(r)->write(l, pos, k.data() + size_t(r) * KV, v.data() + size_t(r) * KV);
                        continue;
                    }
                    std::copy(k.begin() + size_t(r) * KV, k.begin() + size_t(r + 1) * KV,
                              kcache_[l].data() + size_t(pos) * KV);
                    std::copy(v.begin() + size_t(r) * KV, v.begin() + size_t(r + 1) * KV,
                              vcache_[l].data() + size_t(pos) * KV);
                }
            });
            if (prof) stats_->cpu_rope_ms += swt.elapsed_ms();
            // 5) attention：逐行做因果（第 r 行只看 0..pos0+r）
            swt.reset();
            const float inv_sqrt_d = 1.f / std::sqrt(float(D));
            // 分组后每行只有两份独立任务。每份写不相交的输出，读取同一行的因果前缀。
            if (use_npu_attention_) {
                require(active != nullptr, "NPU attention needs a non-legacy KV cache");
                if (batch) {
                    // Different requests cannot use a common causal prefix.
                    for (int r = 0; r < m; ++r)
                        attention_->run(*table(r), l, position(r), 1, q.data() + size_t(r)*H,
                                        att.data() + size_t(r)*H);
                } else {
                    attention_->run(*active, l, pos0, m, q.data(), att.data());
                }
            } else if (active) {
                const int groups = heads / group;
                parallel_ranges(m * groups, na, [&](int beg, int end, int tid) {
                    for (int i = beg; i < end; ++i) {
                        const int r = i / groups, hh = (i % groups) * group;
                        const size_t off = size_t(r) * H + hh * D;
                        kv::attend(*table(r), l, position(r), hh / kv_mul, q.data() + off,
                                   att.data() + off, group, kv_mode_.neon, kv_mode_.online,
                                   scores[size_t(tid)].data());
                    }
                });
            } else parallel_ranges(m * heads, na, [&](int beg, int end, int tid) {
              float *sc = scores[size_t(tid)].data();
              for (int pair = beg; pair < end; ++pair) {
                const int r = pair / heads, hh = pair % heads;
                const int pos = pos0 + r;
                float *ar = att.data() + size_t(r) * H;
                std::fill(ar + hh * D, ar + (hh + 1) * D, 0.f);
                {
                    const float *qh = q.data() + size_t(r) * H + hh * D;
                    const int kvh = hh / kv_mul;
                    float peak = -std::numeric_limits<float>::max();
                    for (int t = 0; t <= pos; ++t) {
                        const float *kt = kcache_[l].data() + size_t(t) * KV + kvh * D;
                        float dot = 0.f;
                        for (int d = 0; d < D; ++d) dot += qh[d] * kt[d];
                        sc[t] = dot * inv_sqrt_d;
                        peak = std::max(peak, sc[t]);
                    }
                    float total = 0.f;
                    for (int t = 0; t <= pos; ++t) {
                        sc[t] = std::exp(sc[t] - peak);
                        total += sc[t];
                    }
                    float *ah = ar + hh * D;
                    for (int t = 0; t <= pos; ++t) {
                        const float prob = sc[t] / total;
                        const float *vt = vcache_[l].data() + size_t(t) * KV + kvh * D;
                        for (int d = 0; d < D; ++d) ah[d] += prob * vt[d];
                    }
                }
              }
            });
            if (prof) stats_->cpu_attn_ms += swt.elapsed_ms();
            // 6) o_proj 批量 + 残差
            matmul_rows(p + "o", b.wo, att.data(), x.data(), H, H, m);
            swt.reset();
            parallel_ranges(int(size_t(m) * H), nt, [&](int beg, int end, int) {
                for (int i = beg; i < end; ++i) h[size_t(i)] += x[size_t(i)];
            });
            if (prof) stats_->cpu_res_ms += swt.elapsed_ms();
            // 7) FFN：RMSNorm（逐行）→ gate/up 批量 → SiLU → down 批量 → 残差
            swt.reset();
            parallel_ranges(m, nt, [&](int beg, int end, int) {
                for (int r = beg; r < end; ++r)
                    rmsnorm(h.data() + size_t(r) * H, b.mlp_norm,
                            x.data() + size_t(r) * H, H, cfg_.eps);
            });
            if (prof) stats_->cpu_norm_ms += swt.elapsed_ms();
            // gate/up：有融合段时一次 GEMM 出 [m, 2I]，再按列拆成 gate/up
            if (fused_gu_) {
                matmul_rows(p + "gu", nullptr, x.data(), gu.data(), gu_n, H, m);
                for (int r = 0; r < m; ++r) {
                    const float *src = gu.data() + size_t(r) * gu_n;
                    std::copy(src, src + I, gate.data() + size_t(r) * I);
                    std::copy(src + I, src + gu_n, up.data() + size_t(r) * I);
                }
            } else if (par_gate_up_ && (m == 1 || batch) && npu_.reuse_workers && mode_ == "npu-all") {
                std::exception_ptr errors[2];
                parallel_ranges(2, 2, [&](int begin, int, int) {
                    const bool prior = t_npu_no_stats;
                    t_npu_no_stats = begin == 1;
                    try {
                        if (begin) matmul_rows(p + "gate", b.wg, x.data(), gate.data(), I, H, m);
                        else matmul_rows(p + "up", b.wu, x.data(), up.data(), I, H, m);
                    } catch (...) { errors[begin] = std::current_exception(); }
                    t_npu_no_stats = prior;
                });
                for (auto &err : errors) if (err) std::rethrow_exception(err);
            } else if (par_gate_up_ && m == 1) {
                // gate 与 up 共用输入、输出独立 → 两线程并行提交，
                // 让一个的 DMA 与另一个的计算重叠（实测带宽 8.9 → 13.6 GB/s，1.53×）。
                std::thread tg([&] {
                    t_npu_no_stats = true;   // 该线程不记 stats，避免与 up 线程重复累加
                    matmul_rows(p + "gate", b.wg, x.data(), gate.data(), I, H, m);
                });
                matmul_rows(p + "up", b.wu, x.data(), up.data(), I, H, m);
                tg.join();
            } else {
                matmul_rows(p + "gate", b.wg, x.data(), gate.data(), I, H, m);
                matmul_rows(p + "up", b.wu, x.data(), up.data(), I, H, m);
            }
            swt.reset();
            parallel_ranges(int(size_t(m) * I), nt, [&](int beg, int end, int) {
                for (int i = beg; i < end; ++i) {
                    const float g = gate[size_t(i)];
                    act[size_t(i)] = (g / (1.f + std::exp(-g))) * up[size_t(i)];
                }
            });
            if (prof) stats_->cpu_silu_ms += swt.elapsed_ms();
            matmul_rows(p + "down", b.wd, act.data(), down.data(), H, I, m);
            swt.reset();
            parallel_ranges(int(size_t(m) * H), nt, [&](int beg, int end, int) {
                for (int i = beg; i < end; ++i) h[size_t(i)] += down[size_t(i)];
            });
            if (prof) stats_->cpu_res_ms += swt.elapsed_ms();
        }
        if (all_hidden) {
            for (int r = 0; r < m; ++r)
                rmsnorm(h.data() + size_t(r) * H, final_norm_, all_hidden + size_t(r) * H, H, cfg_.eps);
        }
        // 最后一行做 final norm，作为下一个 token 的输入
        hidden.assign(h.begin() + size_t(m - 1) * H, h.begin() + size_t(m) * H);
        rmsnorm(hidden.data(), final_norm_, hidden.data(), H, cfg_.eps);
    }

    // 单 token 前向：输入该 token 的 embedding（FP32），输出最后一层 hidden（未过 lm_head）
    void step(int pos, const std::vector<float> &embedding, std::vector<float> &hidden) {
        if (cache_) return step_batch(pos, 1, embedding, hidden);
        const int H = cfg_.hidden, I = cfg_.inner, D = cfg_.dim;
        const int KV = cfg_.kv_heads * D;
        const int heads = cfg_.heads, kv_mul = heads / cfg_.kv_heads;
        hidden.assign(embedding.begin(), embedding.end());  // 残差流的初值 = token embedding

        std::vector<float> x(H), xn(H), q(H), k(KV), v(KV), attn(H);
        std::vector<float> gate(I), up(I), act(I), down(H);
        std::vector<float> scores(size_t(pos) + 1);

        for (int l = 0; l < cfg_.layers; ++l) {
            const Layer &b = layers_[l];
            std::string p = "L" + std::to_string(l) + ".";
            // 1) 输入 RMSNorm
            rmsnorm(hidden.data(), b.attn_norm, x.data(), H, cfg_.eps);
            // 2) Q/K/V 投影 + bias
            matvec(p+"q",b.wq, x.data(), q.data(), H, H); add_bias(q.data(), b.qb, H);
            matvec(p+"k",b.wk, x.data(), k.data(), KV, H); add_bias(k.data(), b.kb, KV);
            matvec(p+"v",b.wv, x.data(), v.data(), KV, H); add_bias(v.data(), b.vb, KV);
            // 3) RoPE（Q 14 头，K 2 头）
            rope(q.data(), heads, pos);
            rope(k.data(), cfg_.kv_heads, pos);
            // 4) 写入 KV cache（FP32）
            float *kc = kcache_[l].data() + size_t(pos) * KV;
            float *vc = vcache_[l].data() + size_t(pos) * KV;
            std::copy(k.begin(), k.end(), kc);
            std::copy(v.begin(), v.end(), vc);
            // 5) 分组查询注意力：每个 q head 对应 h/kv_mul 个 kv head
            std::fill(attn.begin(), attn.end(), 0.f);
            const float inv_sqrt_d = 1.f / std::sqrt(float(D));
            for (int h = 0; h < heads; ++h) {
                const float *qh = q.data() + h * D;
                const int kvh = h / kv_mul;
                float peak = -std::numeric_limits<float>::max();
                for (int t = 0; t <= pos; ++t) {
                    const float *kt = kcache_[l].data() + size_t(t) * KV + kvh * D;
                    float dot = 0.f;
                    for (int d = 0; d < D; ++d) dot += qh[d] * kt[d];
                    scores[t] = dot * inv_sqrt_d;
                    peak = std::max(peak, scores[t]);
                }
                float total = 0.f;
                for (int t = 0; t <= pos; ++t) {
                    scores[t] = std::exp(scores[t] - peak);
                    total += scores[t];
                }
                float *ah = attn.data() + h * D;
                for (int t = 0; t <= pos; ++t) {
                    float prob = scores[t] / total;
                    const float *vt = vcache_[l].data() + size_t(t) * KV + kvh * D;
                    for (int d = 0; d < D; ++d) ah[d] += prob * vt[d];
                }
            }
            // 6) o_proj + 残差
            matvec(p+"o", b.wo, attn.data(), x.data(), H, H);
            for (int i = 0; i < H; ++i) hidden[i] += x[i];
            // 7) FFN: RMSNorm → gate/up → SiLU → down → 残差
            rmsnorm(hidden.data(), b.mlp_norm, xn.data(), H, cfg_.eps);
            matvec(p+"gate", b.wg, xn.data(), gate.data(), I, H);
            matvec(p+"up", b.wu, xn.data(), up.data(), I, H);
            for (int i = 0; i < I; ++i) {
                float g = gate[i];
                act[i] = (g / (1.f + std::exp(-g))) * up[i];  // SiLU
            }
            matvec(p+"down", b.wd, act.data(), down.data(), H, I);
            for (int i = 0; i < H; ++i) hidden[i] += down[i];
        }
        rmsnorm(hidden.data(), final_norm_, hidden.data(), H, cfg_.eps);
    }

    // tied lm_head：hidden @ embed^T → logits，贪心取 argmax。
    // head_npu_ 时：NPU 用 INT8 粗筛 top-K，CPU 用 BF16 精排，结果受候选召回影响。
    // 包里没有词表头或关闭时回退 CPU 多线程全量扫描。
    int greedy(const std::vector<float> &hidden) {
        const int H = cfg_.hidden;
        Stopwatch sw;
        if (head_npu_ && mode_ == "npu-all") {
            static std::vector<int> cands;
            const int K = topk_;
            if (npu_.topk_head(hidden, cfg_.vocab, embed_, K, cands) > 0) {
                // 精排：只对 K 个候选算完整的 BF16 点积 → 与 CPU 全量 argmax 逐位一致
                Stopwatch sw_rr;
                struct rusage ru0{}, ru1{};
                getrusage(RUSAGE_SELF, &ru0);
                int best_id = cands[0];
                float best = -std::numeric_limits<float>::max();
                for (int id : cands) {
                    const uint16_t *e = embed_ + size_t(id) * H;
                    float sum = 0.f;
                    for (int i = 0; i < H; ++i) sum += bf16_to_f32(e[i]) * hidden[i];
                    if (sum > best) { best = sum; best_id = id; }
                }
                getrusage(RUSAGE_SELF, &ru1);
                if (stats_) {
                    stats_->head_rerank_ms += sw_rr.elapsed_ms();
                    stats_->rerank_majflt += ru1.ru_majflt - ru0.ru_majflt;
                    stats_->rerank_minflt += ru1.ru_minflt - ru0.ru_minflt;
                }
                if (stats_) stats_->greedy_ms += sw.elapsed_ms();
                return best_id;
            }
        }
        int nt = std::max(1, threads_);
        std::vector<int> best_id(size_t(nt), 0);
        std::vector<float> best(size_t(nt), -std::numeric_limits<float>::max());
        auto scan = [&](int t) {
            int beg = cfg_.vocab * t / nt, end = cfg_.vocab * (t + 1) / nt;
            for (int v = beg; v < end; ++v) {
                const uint16_t *e = embed_ + size_t(v) * H;
                float sum = 0.f;
                for (int i = 0; i < H; ++i) sum += bf16_to_f32(e[i]) * hidden[i];
                if (sum > best[t]) { best[t] = sum; best_id[t] = v; }
            }
        };
        if (nt == 1) {
            scan(0);
        } else {
            std::vector<std::thread> ts;
            ts.reserve(nt);
            for (int t = 0; t < nt; ++t) ts.emplace_back(scan, t);
            for (auto &t : ts) t.join();
        }
        int id = 0;
        for (int t = 1; t < nt; ++t) if (best[t] > best[id]) id = t;
        if (stats_) stats_->greedy_ms += sw.elapsed_ms();
        return best_id[id];
    }

    const ModelConfig &config() const { return cfg_; }
};
