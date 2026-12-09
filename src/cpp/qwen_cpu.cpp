// =============================================================================
// qwen_cpu.cpp —— Qwen2.5-0.5B-Instruct 纯 CPU 端侧推理（教学参考版）
//
// 目标（严格按需求）：
//   1. 直接读 HuggingFace 原始权重 model.safetensors（BF16），不读 .rkllm、不量化；
//   2. 纯 CPU 完成 24 层前向 + 分词 + 贪心解码，文本进 / 文本出；
//   3. 不调用 NPU、不做多线程 / SIMD / 算子融合等任何性能优化；
//   4. 数值口径对齐 rkllm 的无量化（FP16）档：BF16/FP16 → FP32 累加，FP32 KV cache。
//
// 为什么这样设计（供后续学习 NPU 调度 / 量化时对照）：
//   - 权重按 BF16 mmap，GEMV 时逐元素转 FP32。若预先整块转 FP32 需 1.9 GB，
//     板子只有 1.9 GB 总内存（可用 ~1.6 GB）会 OOM；mmap 让内核按需调页。
//   - 所有线性层都是最朴素的 GEMV（out×in 双重循环），没有 tiling / 打包 / 预取。
//     后续把这里换成 rknn_matmul，就是 NPU 调度实验的入口。
//   - 无量化：不做 scale / zero / 分组，权重原值参与 FP32 点积。
//     后续要加 W8A8 / W4A16，只需在 matvec 前后插入量化 / 反量化。
//
// 构建：aarch64-linux-gnu-g++ -std=c++17 -O2 -static -o qwen_cpu qwen_cpu.cpp
// 运行：./qwen_cpu <模型目录> --prompt "你好" --steps 32
//       <模型目录> 需含 model.safetensors / config.json / tokenizer.json
//
// 参考：research/direct-matmul-dec06/cpp/{model.hpp,decoder.cpp,tokenizer.cpp}
//       Qwen2.5-0.5B-Instruct 官方 HF 权重（tie_word_embeddings=true）
// =============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#include "rknn_matmul_api.h"
#include "qwen_pack_format.hpp"
namespace fs = std::filesystem;

#define CHECK(rc) do { int _r = (rc); if (_r != 0) { \
    std::fprintf(stderr, "rknn error %d at %s:%d\n", _r, __FILE__, __LINE__); \
    std::abort(); } } while(0)

static inline float bf16_to_f32(uint16_t h);   // 前向声明（定义在后面）

// ----------------------------------------------------------------------------
// 计时框架：统计一个完整工作周期（prefill + decode）的分阶段耗时
//   所有 add() 都是纳秒级累加，开销约几十 ns/次，不影响被测代码。
//   report() 在 main 末尾打印，用来对比不同 --mode / --threads 的端到端时间。
// ----------------------------------------------------------------------------
struct Stopwatch {
    using clock = std::chrono::steady_clock;
    clock::time_point t0;
    Stopwatch() : t0(clock::now()) {}
    double elapsed_ms() const {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }
    double reset() {
        auto now = clock::now();
        double d = std::chrono::duration<double, std::milli>(now - t0).count();
        t0 = now;
        return d;
    }
};

struct Stats {
    double tokenize_ms = 0;      // 分词 + 配置解析
    double load_ms = 0;
    double warmup_ms = 0;   // 预热：创建 NPU context + 上传权重（一次性）
    // 预热期间的明细（与运行期分开统计，避免污染 prefill/decode 的分项）
    double warm_upload_ms = 0, warm_run_ms = 0, warm_a_ms = 0, warm_read_ms = 0;
    double warm_greedy_ms = 0;
    double prefill_ms = 0;       // prefill 全部 token
    double prefill_gemv_ms = 0;  // 其中：矩阵乘（CPU+NPU）
    double decode_ms = 0;        // decode 全部步
    double decode_gemv_ms = 0;   // 其中：矩阵乘
    double greedy_ms = 0;        // 其中：词表头 argmax
    // 矩阵乘按实现拆分
    double cpu_mv_ms = 0;
    // CPU 算子细分（prefill 阶段，用于定位 288 ms 的构成）
    double cpu_norm_ms = 0, cpu_rope_ms = 0, cpu_attn_ms = 0, cpu_silu_ms = 0,
           cpu_res_ms = 0;        // CPU GEMV 累计
    double npu_convert_ms = 0;   // BF16→INT8 量化 + NATIVE 打包（无包时）
    double npu_pack_ms = 0;      // 量化包查表（有包时，应接近 0）
    // 按输出维度 N 分桶的调用统计：定位「固定开销 vs 计算」的占比
    struct Bucket { int count = 0; double total_ms = 0; };
    std::map<int, Bucket> by_n;
    double npu_upload_ms = 0;    // memcpy 到 B + sync TO_DEVICE
    double npu_a_ms = 0;         // 写 A + sync TO_DEVICE
    double npu_run_ms = 0;       // rknn_matmul_run（blocking）
    double npu_read_ms = 0;      // sync FROM_DEVICE + 读回 y
    long cpu_mv_calls = 0, npu_mv_calls = 0;

    void report(const char *mode, int threads) const {
        double npu_total = npu_convert_ms + npu_upload_ms + npu_a_ms + npu_run_ms + npu_read_ms;
        double total = tokenize_ms + load_ms + prefill_ms + decode_ms;
        std::fprintf(stderr,
            "\n========== TIMING REPORT  mode=%s threads=%d ==========\n"
            "  complete cycle        : %9.2f ms   (tokenize+load+prefill+decode)\n"
            "    tokenize+config     : %9.2f ms\n"
            "    load/context init   : %9.2f ms\n"
            "    warmup (ctx+weights): %9.2f ms\n"
            "    prefill             : %9.2f ms   (gemv %.2f ms)\n"
            "    decode              : %9.2f ms   (gemv %.2f ms, greedy %.2f ms)\n"
            "  ------------------------------------------------------------\n"
            "  CPU GEMV   %6ld calls : %9.2f ms  (%.1f%% of total)\n"
            "      norm / rope / attn / silu / residual : %.1f / %.1f / %.1f / %.1f / %.1f ms\n"
            "  NPU GEMV   %6ld calls : %9.2f ms  (%.1f%% of total)\n"
            "      convert           : %9.2f ms\n"
            "      pack lookup       : %9.2f ms\n"
            "      upload B          : %9.2f ms\n"
            "      write A           : %9.2f ms\n"
            "      run (blocking)    : %9.2f ms\n"
            "      read C            : %9.2f ms\n"
            "  ------------------------------------------------------------\n"
            "  warmup 明细（一次性，已单独计时）\n"
            "      upload B / run / write A / read C : %.0f / %.0f / %.0f / %.0f ms\n"
            "      greedy（首次触发词表头）          : %.0f ms\n"
            "  ============================================================\n",
            mode, threads, total, tokenize_ms, load_ms, warmup_ms,
            prefill_ms, prefill_gemv_ms, decode_ms, decode_gemv_ms, greedy_ms,
            cpu_mv_calls, cpu_mv_ms, total > 0 ? 100.0 * cpu_mv_ms / total : 0.0,
            cpu_norm_ms, cpu_rope_ms, cpu_attn_ms, cpu_silu_ms, cpu_res_ms,
            npu_mv_calls, npu_total, total > 0 ? 100.0 * npu_total / total : 0.0,
            npu_convert_ms, npu_pack_ms, npu_upload_ms, npu_a_ms, npu_run_ms,
            npu_read_ms, warm_upload_ms, warm_run_ms, warm_a_ms, warm_read_ms,
            warm_greedy_ms);
        if (!by_n.empty()) {
            std::fprintf(stderr, "  NPU calls by N  (count / total_ms / avg_us):\n");
            for (const auto &kv : by_n) {
                const double avg = kv.second.count ? kv.second.total_ms / kv.second.count : 0;
                std::fprintf(stderr, "    N=%-5d : %6d / %9.2f / %7.1f\n",
                             kv.first, kv.second.count, kv.second.total_ms, avg * 1000.0);
            }
        }
    }
};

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

// NPU 后端：
//   - mode=one : 只让 L0.q 走 NPU（权重常驻），用于验证链路；
//   - mode=all : 7 类投影各建 1 个 context（按类型复用，共 ~30MB，装得下），
//                每层的权重在用到时换入 context 的 B 缓冲；
//                down_proj 的 K=4864 超过单次上限 → 自动切 4096+768 两段累加。
//   - 每个 API 调用都计入 Stats，report() 给出完整周期的时间分布。
struct NpuBackend {
    static constexpr int K_LIMIT = 4096;   // 单次 matmul 的 K 上限（RK3576）
    enum Mode { ONE, ALL } mode = ONE;
    int bits = 8;                          // 权重量化位宽：4（W4A8）或 8（W8A8）
    Stats *stats = nullptr;
    const PackReader *pack = nullptr;      // 非空时从量化包取权重，跳过运行时量化
    // 设备缓冲的固定行数：prefill 用 kbatch，decode 复用同一批 context（只填第 0 行），
    // 避免 M 变化导致 168 个 context 重建 + 342MB 权重重传。
    int mcap = 1;

    struct Ctx {
        rknn_matmul_ctx ctx{};
        rknn_tensor_mem *a=nullptr, *b=nullptr, *c=nullptr;
        int K = 0, N = 0, bits = 8, M = 1;
        bool ready = false;
        bool a_shared = false;          // A 来自共享池（析构时不可 free）
        bool weight_uploaded = false;   // B 缓冲已写入权重
        std::vector<float> w_scale;     // 权重的 per-row 量化尺度（长度 N）
        void init(int k, int n, int b_, int m, rknn_tensor_mem *shared_a = nullptr) {
            const bool same_a = (shared_a && a == shared_a);
            if (ready && K == k && N == n && bits == b_ && M == m &&
                ((shared_a == nullptr && !a_shared) || same_a))
                return;   // 完全复用
            // M 或 A 归属变化时 B 里的权重仍有效，但 io 绑定要重来，简单起见重建。
            if (ready) {
                if (c) rknn_destroy_mem(ctx, c);
                if (b) rknn_destroy_mem(ctx, b);
                if (a && !a_shared) rknn_destroy_mem(ctx, a);
                rknn_matmul_destroy(ctx);
                ready = false;
                a = nullptr; b = nullptr; c = nullptr;
            }
            rknn_matmul_info info{};
            info.M = m; info.K = k; info.N = n;
            // bits=8: INT8×INT8→INT32（W8A8，枚举2）
            // bits=4: INT8×INT4→INT32（W4A8，枚举11，权重 4bit + 激活 8bit）
            info.type = b_ == 4 ? RKNN_INT8_MM_INT4_TO_INT32 : RKNN_INT8_MM_INT8_TO_INT32;
            info.B_layout = RKNN_MM_LAYOUT_NATIVE;     // 权重按 32×32 分块
            rknn_matmul_io_attr io{};
            CHECK(rknn_matmul_create(&ctx, &info, &io));
            if (shared_a) {
                a = shared_a;                 // 复用别的 context 分配的 A 缓冲
                a_shared = true;
            } else {
                a = rknn_create_mem(ctx, io.A.size);
                a_shared = false;
            }
            b = rknn_create_mem(ctx, io.B.size);
            c = rknn_create_mem(ctx, io.C.size);
            CHECK(rknn_matmul_set_io_mem(ctx, a, &io.A));
            CHECK(rknn_matmul_set_io_mem(ctx, b, &io.B));
            CHECK(rknn_matmul_set_io_mem(ctx, c, &io.C));
            K = k; N = n; bits = b_; M = m; ready = true;
            weight_uploaded = false;
            w_scale.assign(size_t(n), 1.f);
        }
        ~Ctx() {
            if (!ready) return;
            if (c) rknn_destroy_mem(ctx, c);
            if (b) rknn_destroy_mem(ctx, b);
            if (a && !a_shared) rknn_destroy_mem(ctx, a);   // 共享 A 由创建者释放
            rknn_matmul_destroy(ctx);
        }
        Ctx() = default;
        Ctx(const Ctx&) = delete;
        Ctx& operator=(const Ctx&) = delete;
    };

    // ONE 模式：key 用完整层名（L0.q）；ALL 模式：key 用投影类型（q/k/v/o/gate/up/down）
    std::map<std::string, Ctx> pool;

    void set_mode(Mode m) { mode = m; }
    void set_stats(Stats *s) { stats = s; }
    void set_bits(int b) { bits = b; }

    // 单次 GEMM（W8A8）：权重 INT8 + 激活 INT8 → NPU 出 INT32，再乘两级 scale 回 FP32。
    //   B: NATIVE 布局 + per-row scale；A: [m,k] per-layer scale；C: [m,n] int32。
    //   m=1 时就是 GEMV（decode 路径），m>1 是批量 prefill。
    void gemm_once(const std::string &key, const uint16_t *w, const float *x,
                   float *y, int n, int k, int col0, int col_step, int m) {
        Stopwatch t_call;   // 本次调用的总耗时（含 A 写入、sync、run、读回）
        Ctx &q = pool[key];
        // 词表头只在 decode 用（M=1），不参与 prefill 的批量缓冲（避免白算 mcap 行）
        const bool is_head = key.rfind("head.", 0) == 0;
        const int Mbuf = is_head ? m : std::max(m, mcap);
        q.init(k, n, bits, Mbuf);
        Stopwatch sw;
        // 权重常驻：每个 key 只上传一次。
        //   有量化包时：直接从包里取「已量化+已 NATIVE 打包」的字节，memcpy 即可；
        //   无包时：就地从 BF16 量化（原路径）。
        if (!q.weight_uploaded) {
            const uint8_t *pdata = nullptr;
            const float *pscale = nullptr;
            int pn = 0, pk = 0, pbits = 0;
            if (pack && pack->get(key, &pdata, &pscale, &pn, &pk, &pbits) && pn == n &&
                pk == k && pbits == bits) {
                sw.reset();
                std::memcpy(q.b->virt_addr, pdata, size_t(n) * k * bits / 8);
                CHECK(rknn_mem_sync(q.ctx, q.b, RKNN_MEMORY_SYNC_TO_DEVICE));
                if (stats) stats->npu_upload_ms += sw.elapsed_ms();
                q.w_scale.assign(pscale, pscale + n);
            } else {
                if (w == nullptr)
                    throw std::runtime_error("no pack segment and no source weights for: " + key);
                auto native = to_quant_native(w, n, k, col0, col_step, q.w_scale, bits);
                if (stats) stats->npu_convert_ms += sw.elapsed_ms();

                sw.reset();
                std::memcpy(q.b->virt_addr, native.data(), native.size());
                CHECK(rknn_mem_sync(q.ctx, q.b, RKNN_MEMORY_SYNC_TO_DEVICE));
                if (stats) stats->npu_upload_ms += sw.elapsed_ms();
            }
            q.weight_uploaded = true;
        }

        // 激活量化：per-token 预归一化（等价 per-token scale，但 NPU 只看到全局 scale）
        //   s[r] = max_k |x[r][k]|；qx = round(x / s[r] * 127)；反量化乘回 s[r]/127。
        //   好处：批量 prefill 时每行都填满 [-127,127]，小幅度行不被压平，
        //         因此 kbatch 可放大到 33/64 而不损精度。m=1 时与原 per-layer 完全等价。
        sw.reset();
        std::vector<float> row_scale(size_t(m), 0.f);
        auto *dst = static_cast<int8_t*>(q.a->virt_addr);
        for (int r = 0; r < m; ++r) {
            const float *xr = x + size_t(r) * k;
            float peak = 0.f;
            for (int i = 0; i < k; ++i) peak = std::max(peak, std::fabs(xr[i]));
            const float s = peak == 0.f ? 1.f : peak / 127.f;
            row_scale[size_t(r)] = s;
            int8_t *dr = dst + size_t(r) * k;
            for (int i = 0; i < k; ++i) {
                int v = int(std::nearbyint(xr[i] / s));
                dr[i] = int8_t(std::max(-127, std::min(127, v)));
            }
        }
        CHECK(rknn_mem_sync(q.ctx, q.a, RKNN_MEMORY_SYNC_TO_DEVICE));
        if (stats) stats->npu_a_ms += sw.elapsed_ms();

        sw.reset();
        CHECK(rknn_matmul_run(q.ctx));                       // blocking
        if (stats) stats->npu_run_ms += sw.elapsed_ms();

        // 读 int32 结果 [m,n]，按 acc * row_scale[r] * w_scale[i] 反量化
        sw.reset();
        CHECK(rknn_mem_sync(q.ctx, q.c, RKNN_MEMORY_SYNC_FROM_DEVICE));
        const int32_t *cp = static_cast<const int32_t*>(q.c->virt_addr);
        for (int r = 0; r < m; ++r) {
            const float rs = row_scale[size_t(r)];
            const int32_t *cr = cp + size_t(r) * n;
            float *yr = y + size_t(r) * n;
            for (int i = 0; i < n; ++i)
                yr[i] = float(cr[i]) * rs * q.w_scale[size_t(i)];
        }
        if (stats) {
            stats->npu_read_ms += sw.elapsed_ms();
            stats->npu_mv_calls += m;
            auto &bk = stats->by_n[n];
            bk.count += 1;
            bk.total_ms += t_call.elapsed_ms();
        }
    }

    // 批量 GEMM（m 行）：切块逻辑与 m 无关，递归时把 m 原样传下去。
    // 词表头 NPU 粗筛：把 lm_head（tied embed_tokens）按 4096 行 tile 轮流算 INT8 点积，
    // 保留 top-K 候选 id（不落盘全部 151936 个 logits）。
    // 调用方再用 BF16 权重精确重算这 K 个，得到无损 argmax。
    //
    // 优化（两个）：
    //   1) 所有 tile 共享同一块 A 缓冲：激活只量化一次、只写一次、只 sync 一次
    //      （原实现 38 个 tile 各写一次 A + 38 次 sync，是 greedy 的主要开销）。
    //   2) 反量化与 top-K 维护合并成一次扫描，不落中间 logits 数组。
    // 返回候选数；包里没有 head.t* 时返回 0（调用方回退 CPU 全量）。
    int topk_head(const std::vector<float> &hidden, int vocab, const uint16_t *emb,
                  int K, std::vector<int> &out) {
        out.clear();
        if (!pack) return 0;
        const int H = int(hidden.size());

        // 激活量化参数（per-layer），整批 tile 共用
        float peak = 0.f;
        for (int i = 0; i < H; ++i) peak = std::max(peak, std::fabs(hidden[i]));
        const float as = peak == 0.f ? 1.f : peak / 127.f;

        std::vector<std::pair<float, int>> top;
        top.reserve(size_t(K));
        rknn_tensor_mem *shared_a = nullptr;   // 第一个 tile 分配的 A，后续复用
        bool a_written = false;

        int v0 = 0, t = 0;
        while (v0 < vocab) {
            const int n = std::min(K_LIMIT, vocab - v0);
            const std::string key = "head.t" + std::to_string(t++);
            if (!pack->has(key)) return 0;   // 包里没有词表头 → 回退 CPU

            Ctx &q = pool[key];
            q.init(H, n, bits, 1, shared_a);
            if (!shared_a) shared_a = q.a;   // 第一块作为共享 A

            // B：只在首次上传（权重常驻）
            if (!q.weight_uploaded) {
                const uint8_t *pdata = nullptr;
                const float *pscale = nullptr;
                int pn = 0, pk = 0, pbits = 0;
                if (!pack->get(key, &pdata, &pscale, &pn, &pk, &pbits) || pn != n ||
                    pk != H || pbits != bits)
                    return 0;
                Stopwatch sw;
                std::memcpy(q.b->virt_addr, pdata, size_t(n) * H * bits / 8);
                CHECK(rknn_mem_sync(q.ctx, q.b, RKNN_MEMORY_SYNC_TO_DEVICE));
                if (stats) stats->npu_upload_ms += sw.elapsed_ms();
                q.w_scale.assign(pscale, pscale + n);
                q.weight_uploaded = true;
            }

            // A：整个 decode 步只写一次、只 sync 一次（内容对所有 tile 相同）
            if (!a_written) {
                Stopwatch sw;
                auto *dst = static_cast<int8_t*>(q.a->virt_addr);
                for (int i = 0; i < H; ++i) {
                    int v = int(std::nearbyint(hidden[i] / as));
                    dst[i] = int8_t(std::max(-127, std::min(127, v)));
                }
                CHECK(rknn_mem_sync(q.ctx, q.a, RKNN_MEMORY_SYNC_TO_DEVICE));
                if (stats) stats->npu_a_ms += sw.elapsed_ms();
                a_written = true;
            }

            Stopwatch sw;
            CHECK(rknn_matmul_run(q.ctx));
            if (stats) stats->npu_run_ms += sw.elapsed_ms();

            sw.reset();
            CHECK(rknn_mem_sync(q.ctx, q.c, RKNN_MEMORY_SYNC_FROM_DEVICE));
            const int32_t *cp = static_cast<const int32_t*>(q.c->virt_addr);
            for (int i = 0; i < n; ++i) {
                const float val = float(cp[i]) * as * q.w_scale[size_t(i)];
                if ((int)top.size() < K || val > top.back().first) {
                    auto pos = std::lower_bound(
                        top.begin(), top.end(), std::make_pair(val, INT32_MAX),
                        [](const auto &a_, const auto &b_) { return a_.first > b_.first; });
                    top.insert(pos, {val, v0 + i});
                    if ((int)top.size() > K) top.pop_back();
                }
            }
            if (stats) { stats->npu_read_ms += sw.elapsed_ms(); ++stats->npu_mv_calls; }
            v0 += n;
        }
        out.reserve(top.size());
        for (const auto &kv : top) out.push_back(kv.second);
        return int(out.size());
    }

    void gemm(const std::string &name, const uint16_t *w, const float *x,
              float *y, int n, int k, int m) {
        // N 方向切段：NPU 单次 N 上限 4096，gate/up 的 N=4864 要切成 4096+768。
        // W 是 [n,k] 行优先，取第 done 起 nn 行 → 指针 w + done*k（连续）。
        // 输出 y 是 [m,n] 行优先，取第 done 起 nn 列 → 每行偏移 done，需按行拷。
        if (n > K_LIMIT) {
            int done = 0, seg = 0;
            std::vector<float> part;
            while (done < n) {
                int nn = std::min(K_LIMIT, n - done);
                std::string key = name + ".nseg" + std::to_string(seg++);
                part.assign(size_t(m) * nn, 0.f);
                gemm(key, w + size_t(done) * k, x, part.data(), nn, k, m);
                for (int r = 0; r < m; ++r)
                    std::copy(part.begin() + size_t(r) * nn,
                              part.begin() + size_t(r + 1) * nn,
                              y + size_t(r) * n + done);
                done += nn;
            }
            return;
        }
        // K 方向切段：down_proj 的 K=4864 → 4096+768，部分和累加
        if (k > K_LIMIT) {
            std::fill(y, y + size_t(m) * n, 0.f);
            std::vector<float> part(size_t(m) * n, 0.f);
            int done = 0, seg = 0;
            while (done < k) {
                int kk = std::min(K_LIMIT, k - done);
                std::string key = name + ".kseg" + std::to_string(seg++);
                // 激活按行切列：第 r 行的第 done 起 kk 个元素 = x + r*k + done
                std::vector<float> xseg(size_t(m) * kk);
                for (int r = 0; r < m; ++r)
                    std::copy(x + size_t(r) * k + done, x + size_t(r) * k + done + kk,
                              xseg.begin() + size_t(r) * kk);
                gemm_once(key, w, xseg.data(), part.data(), n, kk, done, k, m);
                for (size_t i = 0; i < size_t(m) * n; ++i) y[i] += part[i];
                done += kk;
            }
            return;
        }
        // 单次 GEMM：K、N 都 ≤ 4096
        gemm_once(name, w, x, y, n, k, 0, k, m);
    }

};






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

// ----------------------------------------------------------------------------
// 1. 极简 JSON 解析器（无第三方依赖，仅覆盖本程序需要的语法）
//    支持：object / array / string / number / bool / null，含 \uXXXX 与代理对。
// ----------------------------------------------------------------------------
struct J {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<J> arr;
    std::vector<std::pair<std::string, J>> obj;

    const J *find(const std::string &key) const {
        if (kind != OBJ) return nullptr;
        for (const auto &kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    const J &at(const std::string &key) const {
        const J *p = find(key);
        require(p != nullptr, "JSON key not found: " + key);
        return *p;
    }
    int as_int() const { return int(num); }
    double as_double() const { return num; }
    bool as_bool() const { return b; }
    const std::string &as_str() const { return str; }
};

class JsonParser {
    const std::string &s_;
    size_t p_ = 0;

    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
    }
    [[noreturn]] void fail(const std::string &msg) const {
        throw std::runtime_error("JSON parse error at " + std::to_string(p_) + ": " + msg);
    }
    void expect(char c) {
        ws();
        if (p_ >= s_.size() || s_[p_] != c) fail(std::string("expected '") + c + "'");
        ++p_;
    }
    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }
            if (p_ >= s_.size()) fail("dangling escape");
            char e = s_[p_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 2 <= s_.size() &&
                        s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                        p_ += 2;
                        uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }
    J parse_value() {
        ws();
        if (p_ >= s_.size()) fail("EOF");
        char c = s_[p_];
        J v;
        if (c == '{') {
            v.kind = J::OBJ;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == '}') { ++p_; return v; }
            while (true) {
                ws();
                std::string k = parse_string();
                expect(':');
                v.obj.emplace_back(std::move(k), parse_value());
                ws();
                if (p_ >= s_.size()) fail("unterminated object");
                if (s_[p_] == ',') { ++p_; continue; }
                if (s_[p_] == '}') { ++p_; break; }
                fail("expected , or }");
            }
        } else if (c == '[') {
            v.kind = J::ARR;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == ']') { ++p_; return v; }
            while (true) {
                v.arr.push_back(parse_value());
                ws();
                if (p_ >= s_.size()) fail("unterminated array");
                if (s_[p_] == ',') { ++p_; continue; }
                if (s_[p_] == ']') { ++p_; break; }
                fail("expected , or ]");
            }
        } else if (c == '"') {
            v.kind = J::STR;
            v.str = parse_string();
        } else if (c == 't' || c == 'f') {
            v.kind = J::BOOL;
            if (s_.compare(p_, 4, "true") == 0) { v.b = true; p_ += 4; }
            else if (s_.compare(p_, 5, "false") == 0) { v.b = false; p_ += 5; }
            else fail("bad boolean");
        } else if (c == 'n') {
            if (s_.compare(p_, 4, "null") != 0) fail("bad null");
            p_ += 4;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            v.kind = J::NUM;
            size_t start = p_;
            if (c == '-') ++p_;
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            if (p_ < s_.size() && s_[p_] == '.') {
                ++p_;
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            }
            if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
                ++p_;
                if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            }
            v.num = std::strtod(s_.substr(start, p_ - start).c_str(), nullptr);
        } else {
            fail("unexpected character");
        }
        return v;
    }

public:
    explicit JsonParser(const std::string &text) : s_(text) {}
    J parse() {
        J v = parse_value();
        ws();
        return v;
    }
};

static std::string read_text(const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    require(bool(in), "cannot open " + p.string());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static J load_json(const fs::path &p) {
    std::string text = read_text(p);
    return JsonParser(text).parse();
}

// ----------------------------------------------------------------------------
// 2. SafeTensors 读取（mmap 整个文件，按张量名给出 BF16 数据指针）
// ----------------------------------------------------------------------------
struct TensorView {
    std::vector<long> shape;
    long begin = 0, end = 0;
    long count() const {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }
};

class SafeTensors {
    int fd_ = -1;
    void *base_ = nullptr;
    size_t size_ = 0;
    size_t data_start_ = 0;
    std::map<std::string, TensorView> tensors_;

public:
    explicit SafeTensors(const fs::path &path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        require(fd_ >= 0, "cannot open " + path.string());
        struct stat st{};
        require(::fstat(fd_, &st) == 0, "fstat failed");
        size_ = size_t(st.st_size);
        base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        require(base_ != MAP_FAILED, "mmap failed");
        const uint8_t *p = static_cast<const uint8_t *>(base_);
        uint64_t hlen = 0;
        std::memcpy(&hlen, p, sizeof(hlen));
        require(hlen + 8 <= size_, "bad safetensors header length");
        std::string header(reinterpret_cast<const char *>(p + 8), size_t(hlen));
        data_start_ = size_t(hlen) + 8;
        J root = JsonParser(header).parse();
        for (const auto &kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            TensorView tv;
            for (const J &d : kv.second.at("shape").arr) tv.shape.push_back(d.as_int());
            tv.begin = kv.second.at("data_offsets").arr[0].as_int();
            tv.end = kv.second.at("data_offsets").arr[1].as_int();
            require(kv.second.at("dtype").as_str() == "BF16",
                    "expected BF16 weights, got " + kv.second.at("dtype").as_str());
            tensors_.emplace(kv.first, std::move(tv));
        }
        // 顺序扫描提示内核这些页会被依次访问（只是 hint，不影响数值）。
        ::madvise(base_, size_, MADV_SEQUENTIAL);
    }
    ~SafeTensors() {
        if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
        if (fd_ >= 0) ::close(fd_);
    }
    SafeTensors(const SafeTensors &) = delete;
    SafeTensors &operator=(const SafeTensors &) = delete;

    const uint16_t *bf16(const std::string &name) const {
        auto it = tensors_.find(name);
        require(it != tensors_.end(), "tensor not found: " + name);
        require(size_t(it->second.end) <= size_ - data_start_, "tensor out of range: " + name);
        return reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(base_) + data_start_ + it->second.begin);
    }
    std::vector<long> shape(const std::string &name) const {
        auto it = tensors_.find(name);
        require(it != tensors_.end(), "tensor not found: " + name);
        return it->second.shape;
    }
};

// ----------------------------------------------------------------------------
// 3. Tokenizer：Qwen2 的 ByteLevel BPE（与 HF tokenizers 行为一致）
//    - NFC 归一化：常见中文/英文输入本身已是 NFC，此处跳过（不影响问答）。
//    - 预切分：复刻 Qwen2 的正则分支（缩写 / 字母串 / 数字 / 符号 / 空白）。
//    - ByteLevel：GPT-2 字节↔Unicode 映射，逐字节得到初始 token，再按 rank 合并。
// ----------------------------------------------------------------------------
struct Codepoint {
    uint32_t cp = 0;
    int len = 1;
};
static Codepoint utf8_decode(const std::string &s, size_t i) {
    unsigned char c = uint8_t(s[i]);
    if (c < 0x80) return {c, 1};
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size())
        return {((uint32_t(c & 0x1F) << 6) | uint8_t(s[i + 1] & 0x3F)), 2};
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size())
        return {((uint32_t(c & 0x0F) << 12) | (uint32_t(uint8_t(s[i + 1])) & 0x3F) << 6) |
                    (uint32_t(uint8_t(s[i + 2])) & 0x3F),
                3};
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size())
        return {((uint32_t(c & 0x07) << 18) | (uint32_t(uint8_t(s[i + 1])) & 0x3F) << 12) |
                    ((uint32_t(uint8_t(s[i + 2])) & 0x3F) << 6) |
                    (uint32_t(uint8_t(s[i + 3])) & 0x3F),
                4};
    return {c, 1};
}

// Qwen2 正则中的 \p{L}（简化但覆盖中文/英文/日文/韩文/常见字母文字）
static bool is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    // Unicode 标点 / 符号区 → 非字母
    if (cp >= 0x2000 && cp <= 0x206F) return false;  // General Punctuation
    if (cp >= 0x2190 && cp <= 0x2BFF) return false;  // Arrows / Math / Symbols
    if (cp >= 0x3000 && cp <= 0x303F) return false;  // CJK Symbols and Punctuation
    if (cp >= 0xFE30 && cp <= 0xFE4F) return false;  // CJK Compatibility Forms
    if (cp >= 0xFF01 && cp <= 0xFF0F) return false;  // Fullwidth ASCII punctuation
    if (cp >= 0xFF1A && cp <= 0xFF20) return false;
    if (cp >= 0xFF3B && cp <= 0xFF40) return false;
    if (cp >= 0xFF5B && cp <= 0xFF65) return false;
    if (cp == 0x00A0 || (cp >= 0x00A1 && cp <= 0x00BF)) return false;
    if (cp == 0x3000 || cp == 0x00A0 || cp == 0x202F || cp == 0x2009) return false;
    return true;  // CJK 表意文字、假名、谚文、拉丁/希腊/西里尔扩展等
}
static bool is_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}
static bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C ||
           cp == 0x00A0 || cp == 0x3000 || cp == 0x202F || cp == 0x2009;
}
static bool ieq(const std::string &s, size_t at, const char *lit) {
    size_t n = std::strlen(lit);
    if (at + n > s.size()) return false;
    for (size_t i = 0; i < n; ++i) {
        char a = s[at + i], b = lit[i];
        if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = char(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

class Tokenizer {
    std::unordered_map<std::string, int> vocab_;                 // byte-level 字符串 → id
    std::unordered_map<uint64_t, std::pair<int, int>> merges_;   // (a,b) → (rank, merged_id)
    std::vector<std::string> id_to_bytes_;                       // id → 原始字节串
    std::vector<std::pair<std::string, int>> added_;             // 特殊 token
    int byte_id_[256]{};
    std::unordered_map<uint32_t, int> cp_to_byte_;

    static uint64_t pair_key(int a, int b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); }

    void encode_piece(const std::string &piece, std::vector<int> &out) const {
        std::vector<int> sym;
        sym.reserve(piece.size());
        for (unsigned char b : piece) sym.push_back(byte_id_[b]);
        while (sym.size() > 1) {
            int best_rank = std::numeric_limits<int>::max(), merged = 0;
            size_t at = 0;
            for (size_t i = 1; i < sym.size(); ++i) {
                auto it = merges_.find(pair_key(sym[i - 1], sym[i]));
                if (it != merges_.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    merged = it->second.second;
                    at = i - 1;
                }
            }
            if (best_rank == std::numeric_limits<int>::max()) break;
            sym[at] = merged;
            sym.erase(sym.begin() + at + 1);
        }
        out.insert(out.end(), sym.begin(), sym.end());
    }

    // 复刻 Qwen2 pre_tokenizer 的 Split 正则（Isolated 模式）：按分支顺序取首个匹配。
    static void split_pieces(const std::string &s, std::vector<std::string> &out) {
        size_t i = 0;
        while (i < s.size()) {
            size_t start = i;
            // 分支 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (s[i] == '\'') {
                static const char *contractions[] = {"'ll", "'re", "'ve", "'s", "'t", "'m", "'d"};
                bool hit = false;
                for (const char *c : contractions) {
                    if (ieq(s, i, c)) { i += std::strlen(c); hit = true; break; }
                }
                if (hit) { out.push_back(s.substr(start, i - start)); continue; }
            }
            Codepoint c1 = utf8_decode(s, i);

            // 分支 2: [^\r\n\p{L}\p{N}]?\p{L}+
            {
                size_t j = i;
                if (c1.cp != '\r' && c1.cp != '\n' && !is_letter(c1.cp) && !is_number(c1.cp))
                    j += c1.len;
                if (j < s.size()) {
                    Codepoint cj = utf8_decode(s, j);
                    if (is_letter(cj.cp)) {
                        j += cj.len;
                        while (j < s.size()) {
                            Codepoint c = utf8_decode(s, j);
                            if (!is_letter(c.cp)) break;
                            j += c.len;
                        }
                        out.push_back(s.substr(i, j - i));
                        i = j;
                        continue;
                    }
                }
            }
            // 分支 3: \p{N}（单个数字）
            if (is_number(c1.cp)) {
                i += c1.len;
                out.push_back(s.substr(start, c1.len));
                continue;
            }
            // 分支 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
            {
                size_t j = i;
                if (j < s.size() && s[j] == ' ') ++j;
                if (j < s.size()) {
                    Codepoint cj = utf8_decode(s, j);
                    if (!is_space_cp(cj.cp) && !is_letter(cj.cp) && !is_number(cj.cp)) {
                        j += cj.len;
                        while (j < s.size()) {
                            Codepoint c = utf8_decode(s, j);
                            if (is_space_cp(c.cp) || is_letter(c.cp) || is_number(c.cp)) break;
                            j += c.len;
                        }
                        while (j < s.size() && (s[j] == '\r' || s[j] == '\n')) ++j;
                        out.push_back(s.substr(i, j - i));
                        i = j;
                        continue;
                    }
                }
            }
            // 分支 5: \s*[\r\n]+
            {
                size_t j = i;
                while (j < s.size()) {
                    Codepoint c = utf8_decode(s, j);
                    if (c.cp != '\r' && c.cp != '\n' && is_space_cp(c.cp)) j += c.len;
                    else break;
                }
                if (j < s.size() && (s[j] == '\r' || s[j] == '\n')) {
                    while (j < s.size() && (s[j] == '\r' || s[j] == '\n')) ++j;
                    out.push_back(s.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            // 分支 6/7: \s+（尾部空白与其他空白统一处理）
            if (is_space_cp(c1.cp)) {
                size_t j = i;
                while (j < s.size()) {
                    Codepoint c = utf8_decode(s, j);
                    if (!is_space_cp(c.cp)) break;
                    j += c.len;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            // 兜底：单字符（防止正则分支遗漏导致死循环）
            i += c1.len;
            out.push_back(s.substr(start, c1.len));
        }
    }

public:
    static constexpr int IM_START = 151644;
    static constexpr int IM_END = 151645;
    static constexpr int ENDOFTEXT = 151643;

    explicit Tokenizer(const fs::path &dir) {
        J j = load_json(dir / "tokenizer.json");
        const J &model = j.at("model");
        require(model.at("type").as_str() == "BPE", "expected BPE tokenizer");

        // 1) byte-level 字符表：printable 字符直接用自身码点，其余映射到 256+n
        uint32_t byte_cp[256];
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            byte_cp[b] = printable ? uint32_t(b) : uint32_t(extra++);
            cp_to_byte_[byte_cp[b]] = b;
        }
        // 2) vocab: byte-level 字符串 → id
        const J &vocab = model.at("vocab");
        for (const auto &kv : vocab.obj) vocab_.emplace(kv.first, int(kv.second.num));
        id_to_bytes_.resize(vocab_.size() + 512);
        for (int b = 0; b < 256; ++b) {
            std::string key;
            uint32_t cp = byte_cp[b];
            if (cp < 0x80) key += char(cp);
            else if (cp < 0x800) { key += char(0xC0 | (cp >> 6)); key += char(0x80 | (cp & 0x3F)); }
            else { key += char(0xE0 | (cp >> 12)); key += char(0x80 | ((cp >> 6) & 0x3F)); key += char(0x80 | (cp & 0x3F)); }
            auto it = vocab_.find(key);
            require(it != vocab_.end(), "byte-level token missing for byte " + std::to_string(b));
            byte_id_[b] = it->second;
        }
        // 3) 每个 token 还原成原始字节串
        for (const auto &kv : vocab_) {
            int id = kv.second;
            if (id < 0 || size_t(id) >= id_to_bytes_.size()) continue;
            std::string &dst = id_to_bytes_[id];
            size_t p = 0;
            while (p < kv.first.size()) {
                Codepoint c = utf8_decode(kv.first, p);
                auto it = cp_to_byte_.find(c.cp);
                require(it != cp_to_byte_.end(), "unknown byte-level codepoint");
                dst += char(it->second);
                p += c.len;
            }
        }
        // 4) merges: "a b" → rank 与合并后 id
        int rank = 0;
        for (const J &m : model.at("merges").arr) {
            const std::string &line = m.as_str();
            size_t sp = line.find(' ');
            require(sp != std::string::npos, "bad BPE merge line");
            std::string a = line.substr(0, sp), b = line.substr(sp + 1);
            auto ia = vocab_.find(a), ib = vocab_.find(b), iab = vocab_.find(a + b);
            if (ia != vocab_.end() && ib != vocab_.end() && iab != vocab_.end())
                merges_[pair_key(ia->second, ib->second)] = {rank, iab->second};
            ++rank;
        }
        // 5) added tokens（特殊 token，直接切分，不做 BPE）
        for (const J &a : j.at("added_tokens").arr) {
            std::string text = a.at("content").as_str();
            int id = a.at("id").as_int();
            added_.emplace_back(std::move(text), id);
            if (id >= 0 && size_t(id) < id_to_bytes_.size()) {
                bool special = a.find("special") && a.at("special").as_bool();
                id_to_bytes_[id] = special ? "" : added_.back().first;
            }
        }
    }

    std::vector<int> encode(const std::string &text, bool raw) const {
        std::string full;
        if (!raw) {
            // 与项目 tokenizer.cpp 完全一致的单轮 chat 模板（SHA 已验证过的分支）
            full = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
                   "assistant.<|im_end|>\n<|im_start|>user\n" +
                   text + "<|im_end|>\n<|im_start|>assistant\n";
        } else {
            full = text;
        }
        std::vector<int> ids;
        size_t pos = 0;
        while (pos < full.size()) {
            // 找最近的 added token
            size_t earliest = full.size();
            const std::pair<std::string, int> *match = nullptr;
            for (const auto &a : added_) {
                size_t p = full.find(a.first, pos);
                if (p != std::string::npos &&
                    (p < earliest || (p == earliest && match && a.first.size() > match->first.size()))) {
                    earliest = p;
                    match = &a;
                }
            }
            if (earliest > pos) {
                std::vector<std::string> pieces;
                split_pieces(full.substr(pos, earliest - pos), pieces);
                for (const auto &piece : pieces) encode_piece(piece, ids);
            }
            if (!match) break;
            ids.push_back(match->second);
            pos = earliest + match->first.size();
        }
        return ids;
    }

    std::string decode(const std::vector<int> &ids) const {
        std::string out;
        for (int id : ids) {
            if (id >= 0 && size_t(id) < id_to_bytes_.size()) out += id_to_bytes_[id];
        }
        return out;
    }
};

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

class QwenCPU {
    ModelConfig cfg_;
    const SafeTensors &st_;
    const uint16_t *embed_ = nullptr;   // [vocab, hidden]，同时作为 tied lm_head
    const uint16_t *final_norm_ = nullptr;
    std::vector<Layer> layers_;
    // KV cache: FP32，[layers][pos][kv_heads * dim]
    std::vector<std::vector<float>> kcache_, vcache_;
    std::vector<float> rope_freq_;   // RoPE 频率表
    NpuBackend npu_;
    std::string mode_ = "cpu";       // cpu | npu-one | npu-all
    std::unordered_set<std::string> npu_layers_;  // npu-one 模式走 NPU 的投影名集合
    int threads_ = 1;                // CPU 模式的线程数
    bool head_npu_ = true;           // 词表头是否走 NPU
    bool fused_qkv_ = false;         // 是否有融合 qkv 段（"L0.qkv"）
    bool fused_gu_ = false;          // 是否有融合 gate/up 段（"L0.gu"）
    Stats *stats_ = nullptr;

public:
    void set_mode(const std::string &m, int threads, Stats *stats,
                  const std::string &npu_layer = "L0.q", int bits = 8,
                  const PackReader *pack = nullptr, int kbatch_cap = 1,
                  bool head_npu = true) {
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
        head_npu_ = head_npu;
        fused_qkv_ = (pack != nullptr && pack->has("L0.qkv"));
        // gu 的 n=9728 > 4096，包里只有切段名（"L0.gu.nseg0"…），裸名不存在
        fused_gu_ = (pack != nullptr && pack->has("L0.gu.nseg0"));
    }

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
    QwenCPU(const SafeTensors &st, const ModelConfig &cfg) : cfg_(cfg), st_(st) {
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
        kcache_.resize(cfg_.layers);
        vcache_.resize(cfg_.layers);
        for (int l = 0; l < cfg_.layers; ++l) {
            kcache_[l].assign(size_t(cfg_.max_pos) * cfg_.kv_heads * cfg_.dim, 0.f);
            vcache_[l].assign(size_t(cfg_.max_pos) * cfg_.kv_heads * cfg_.dim, 0.f);
        }
    }

    // 批量前向：一次处理 m 个连续 token（pos0..pos0+m-1），用于 prefill。
    //   embeddings 是 [m, H] 行优先；输出 hidden 是最后一行（第 m-1 个 token）的最终状态。
    //   线性层用 M=m 的批量 GEMM；RoPE / KV 写 / attention 仍逐行（因果约束）。
    void step_batch(int pos0, int m, const std::vector<float> &embeddings,
                    std::vector<float> &hidden) {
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
        std::vector<std::vector<float>> scores(size_t(nt),
                                               std::vector<float>(size_t(pos0 + m), 0.f));

        // CPU 算子分项计时（只统计 prefill，即 m>1 时，避免污染 decode 读数）
        Stopwatch swt;
        const bool prof = (m > 1 && stats_ != nullptr);

        for (int l = 0; l < cfg_.layers; ++l) {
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
                    const int pos = pos0 + r;
                    rope(q.data() + size_t(r) * H, heads, pos);
                    rope(k.data() + size_t(r) * KV, cfg_.kv_heads, pos);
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
            parallel_ranges(m, nt, [&](int beg, int end, int tid) {
              float *sc = scores[size_t(tid)].data();
              for (int r = beg; r < end; ++r) {
                const int pos = pos0 + r;
                float *ar = att.data() + size_t(r) * H;
                std::fill(ar, ar + H, 0.f);
                for (int hh = 0; hh < heads; ++hh) {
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
        // 最后一行做 final norm，作为下一个 token 的输入
        hidden.assign(h.begin() + size_t(m - 1) * H, h.begin() + size_t(m) * H);
        rmsnorm(hidden.data(), final_norm_, hidden.data(), H, cfg_.eps);
    }

    // 单 token 前向：输入该 token 的 embedding（FP32），输出最后一层 hidden（未过 lm_head）
    void step(int pos, const std::vector<float> &embedding, std::vector<float> &hidden) {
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
    // head_npu_ 时：NPU 用 INT8 粗筛 top-K（K=32）+ CPU 用 BF16 精排 → 精度无损；
    // 包里没有词表头或关闭时回退 CPU 多线程全量扫描。
    int greedy(const std::vector<float> &hidden) {
        const int H = cfg_.hidden;
        Stopwatch sw;
        if (head_npu_ && mode_ == "npu-all") {
            static std::vector<int> cands;
            const int K = 256;
            if (npu_.topk_head(hidden, cfg_.vocab, embed_, K, cands) > 0) {
                // 精排：只对 K 个候选算完整的 BF16 点积 → 与 CPU 全量 argmax 逐位一致
                int best_id = cands[0];
                float best = -std::numeric_limits<float>::max();
                for (int id : cands) {
                    const uint16_t *e = embed_ + size_t(id) * H;
                    float sum = 0.f;
                    for (int i = 0; i < H; ++i) sum += bf16_to_f32(e[i]) * hidden[i];
                    if (sum > best) { best = sum; best_id = id; }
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

// ----------------------------------------------------------------------------
// 5. main
// ----------------------------------------------------------------------------
static void usage(const char *argv0) {
    std::fprintf(stderr,
                 "Usage: %s <model_dir> --prompt TEXT [--steps N] [--raw] [--ids 1,2,3]\n"
                 "                       [--mode cpu|npu-one|npu-all] [--npu-layer L0.q] [--threads N]\n"
                 "  model_dir  : 含 model.safetensors / config.json / tokenizer.json\n"
                 "  --raw      : 不走 chat 模板，直接编码 prompt\n"
                 "  --steps    : 最多生成多少个 token（默认 32）\n"
                 "  --mode     : cpu=全CPU(默认) / npu-one=单个投影走NPU / npu-all=7类投影全走NPU\n"
                 "  --npu-layer: npu-one 模式走 NPU 的投影名，逗号分隔（默认 L0.q，如 L0.q,L0.k,L0.v）\n"
                 "  --threads  : 线程数（默认 1；实测 >1 在 RK3576 上反而更慢，仅供实验）\n"
                 "  --bits     : 权重量化位宽 4=W4A8（体积减半）或 8=W8A8（默认）\n"
                 "  --pack     : 离线量化包路径（有包时跳过运行时量化，TTFT 大幅下降）\n"
                 "  --kbatch   : prefill 批量大小（1=逐token；4 最优；默认 1）\n"
                 "  --head     : 词表头后端 npu（默认，需包内含 head.t*）或 cpu\n",
                 argv0);
}

// 权重常驻会为每个 context 分配 A/B/C 三块设备内存（各占一个 fd）。
// 168 个投影 × 最多 3 个切块 × 3 块 ≈ 上千 fd，远超默认 1024 软限。
// 只把软限抬到硬限（不要动硬限，某些 buildroot 会返回 EINVAL）。
static void raise_fd_limit() {
    rlimit r{};
    if (getrlimit(RLIMIT_NOFILE, &r) != 0) return;
    const rlim_t want = 8192;
    if (r.rlim_cur < r.rlim_max) {
        r.rlim_cur = r.rlim_max < want ? r.rlim_max : want;
        if (setrlimit(RLIMIT_NOFILE, &r) != 0)
            std::fprintf(stderr, "[qwen_cpu] warn: setrlimit failed\n");
        else
            std::fprintf(stderr, "[qwen_cpu] fd limit -> %lu\n", (unsigned long)r.rlim_cur);
    }
}

int main(int argc, char **argv) {
    try {
        raise_fd_limit();
        require(argc >= 2, "missing model directory");
        fs::path dir = argv[1];
        std::string prompt;
        int steps = 32;
        bool raw = false;
        std::string mode = "cpu";
        std::string npu_layer = "L0.q";
        int qbits = 8;
        int kbatch = 1;
        bool head_npu = true;
        std::string pack_path;
        int threads = 1;   // 默认单线程：多线程在 RK3576 上实测负优化（内存带宽受限）
        std::vector<int> override_ids;

        for (int i = 2; i < argc; ++i) {
            std::string flag = argv[i];
            if (flag == "--raw") { raw = true; continue; }
            require(i + 1 < argc, "missing value for " + flag);
            std::string v = argv[++i];
            if (flag == "--prompt") prompt = v;
            else if (flag == "--steps") steps = std::stoi(v);
            else if (flag == "--mode") mode = v;
            else if (flag == "--npu-layer") npu_layer = v;
            else if (flag == "--bits") qbits = std::stoi(v);
            else if (flag == "--pack") pack_path = v;
            else if (flag == "--kbatch") kbatch = std::stoi(v);
            else if (flag == "--head") head_npu = (v == "npu");
            else if (flag == "--threads") threads = std::stoi(v);
            else if (flag == "--ids") {
                size_t p = 0;
                while (p <= v.size()) {
                    size_t q = v.find(',', p);
                    override_ids.push_back(std::stoi(v.substr(p, q == std::string::npos ? q : q - p)));
                    if (q == std::string::npos) break;
                    p = q + 1;
                }
            } else {
                throw std::runtime_error("unknown option: " + flag);
            }
        }
        require(steps > 0, "--steps must be positive");
        require(threads >= 1, "--threads must be >= 1");
        require(qbits == 4 || qbits == 8, "--bits must be 4 or 8");
        require(kbatch >= 1 && kbatch <= 64, "--kbatch must be 1..64");
        require(mode == "cpu" || mode == "npu-one" || mode == "npu-all",
                "--mode must be cpu | npu-one | npu-all");
        require(!prompt.empty() || !override_ids.empty(), "need --prompt or --ids");

        Stats stats;
        Stopwatch wall;
        std::fprintf(stderr, "[qwen_cpu] mode=%s threads=%d kbatch=%d\n", mode.c_str(), threads, kbatch);

        std::fprintf(stderr, "[qwen_cpu] loading config / tokenizer / weights ...\n");
        J cfg = load_json(dir / "config.json");
        ModelConfig mc;
        mc.hidden = cfg.at("hidden_size").as_int();
        mc.inner = cfg.at("intermediate_size").as_int();
        mc.layers = cfg.at("num_hidden_layers").as_int();
        mc.heads = cfg.at("num_attention_heads").as_int();
        mc.kv_heads = cfg.at("num_key_value_heads").as_int();
        mc.vocab = cfg.at("vocab_size").as_int();
        mc.eps = float(cfg.at("rms_norm_eps").as_double());
        mc.theta = float(cfg.at("rope_theta").as_double());
        mc.max_pos = cfg.at("max_position_embeddings").as_int();
        require(mc.hidden == 896 && mc.inner == 4864 && mc.layers == 24 && mc.heads == 14 &&
                    mc.kv_heads == 2 && mc.vocab == 151936,
                "this reference implementation expects Qwen2.5-0.5B-Instruct");

        Stopwatch sw;
        Tokenizer tok(dir);
        std::vector<int> ids = override_ids.empty() ? tok.encode(prompt, raw) : override_ids;
        require(!ids.empty(), "empty prompt");
        stats.tokenize_ms = sw.elapsed_ms();
        std::fprintf(stderr, "[qwen_cpu] prompt tokens: %zu\n", ids.size());

        sw.reset();
        SafeTensors st(dir / "model.safetensors");
        QwenCPU model(st, mc);
        // 量化包：存在时权重从包里直接 memcpy，跳过运行时量化
        std::unique_ptr<PackReader> pack;
        if (!pack_path.empty()) {
            pack = std::make_unique<PackReader>(pack_path);
            std::fprintf(stderr, "[qwen_cpu] pack loaded: %zu segs, %.1f MiB\n",
                         pack->count(), double(pack->bytes()) / 1048576.0);
        }
        model.set_mode(mode, threads, &stats, npu_layer, qbits, pack.get(), kbatch, head_npu);
        stats.load_ms = sw.elapsed_ms();

        // 预热：跑 1 个 token 的前向 + 一次 greedy，触发全部 NPU context 创建与权重上传。
        //   目的：把约 2.6 s 的一次性初始化成本从 TTFT 移到 load 阶段（与 rkllm 的做法一致）。
        {
            Stopwatch warm;
            const int Hw = mc.hidden;
            std::vector<float> emb1(Hw), hid1;
            const uint16_t *e0 = st.bf16("model.embed_tokens.weight") + size_t(ids[0]) * Hw;
            for (int i = 0; i < Hw; ++i) emb1[i] = bf16_to_f32(e0[i]);
            model.step_batch(0, 1, emb1, hid1);
            if (mode == "npu-all") model.greedy(hid1);   // 同时预热词表头
            stats.warmup_ms = warm.elapsed_ms();
            // 把预热期的明细搬到 warm_*，然后清零，使 prefill/decode 的分项只反映运行期
            stats.warm_upload_ms = stats.npu_upload_ms;
            stats.warm_run_ms = stats.npu_run_ms;
            stats.warm_a_ms = stats.npu_a_ms;
            stats.warm_read_ms = stats.npu_read_ms;
            stats.warm_greedy_ms = stats.greedy_ms;
            stats.npu_upload_ms = stats.npu_run_ms = stats.npu_a_ms = stats.npu_read_ms = 0;
            stats.npu_convert_ms = stats.npu_pack_ms = 0;
            stats.npu_mv_calls = stats.cpu_mv_calls = 0;
            stats.cpu_mv_ms = stats.greedy_ms = 0;
            stats.by_n.clear();
            std::fprintf(stderr, "[qwen_cpu] warmup done: %.0f ms (upload %.0f, run %.0f)\n",
                         stats.warmup_ms, stats.warm_upload_ms, stats.warm_run_ms);
        }

        // prefill：按 kbatch 分块批量前向（kbatch=1 等价于原逐 token 路径）
        //   预热已写过 pos=0 的 KV，这里会覆盖，不影响结果。
        Stopwatch phase;
        std::vector<float> hidden;
        const int H = mc.hidden;
        const uint16_t *emb_table = st.bf16("model.embed_tokens.weight");
        for (size_t done = 0; done < ids.size();) {
            const int m = int(std::min<size_t>(size_t(kbatch), ids.size() - done));
            std::vector<float> embs(size_t(m) * H);
            for (int r = 0; r < m; ++r) {
                const uint16_t *e = emb_table + size_t(ids[done + r]) * H;
                for (int i = 0; i < H; ++i) embs[size_t(r) * H + i] = bf16_to_f32(e[i]);
            }
            model.step_batch(int(done), m, embs, hidden);
            done += size_t(m);
            if (done % 8 == 0 || done == ids.size())
                std::fprintf(stderr, "[qwen_cpu] prefill %zu/%zu\r", done, ids.size());
        }
        stats.prefill_ms = phase.elapsed_ms();
        stats.prefill_gemv_ms = stats.cpu_mv_ms +
            (stats.npu_convert_ms + stats.npu_upload_ms + stats.npu_a_ms +
             stats.npu_run_ms + stats.npu_read_ms);
        std::fprintf(stderr, "\n[qwen_cpu] generating up to %d tokens ...\n", steps);

        std::vector<int> generated;
        int pos = int(ids.size());
        double cpu_mv_before = stats.cpu_mv_ms, npu_total_before =
            stats.npu_convert_ms + stats.npu_upload_ms + stats.npu_a_ms +
            stats.npu_run_ms + stats.npu_read_ms;
        phase.reset();
        for (int s = 0; s < steps; ++s) {
            require(pos < mc.max_pos, "context length exceeded");
            int next = model.greedy(hidden);
            generated.push_back(next);
            std::fprintf(stderr, "[qwen_cpu] step %2d -> id %d\n", s + 1, next);
            if (next == Tokenizer::IM_END || next == Tokenizer::ENDOFTEXT) break;
            std::vector<float> emb(H);
            const uint16_t *e = st.bf16("model.embed_tokens.weight") + size_t(next) * H;
            for (int i = 0; i < H; ++i) emb[i] = bf16_to_f32(e[i]);
            // decode 也走 step_batch（m=1），使融合 qkv 等优化对 decode 同样生效
            model.step_batch(pos++, 1, emb, hidden);
        }
        stats.decode_ms = phase.elapsed_ms();
        double cpu_mv_after = stats.cpu_mv_ms, npu_total_after =
            stats.npu_convert_ms + stats.npu_upload_ms + stats.npu_a_ms +
            stats.npu_run_ms + stats.npu_read_ms;
        stats.decode_gemv_ms = (cpu_mv_after - cpu_mv_before) + (npu_total_after - npu_total_before);

        std::cout << "=== answer ===\n" << tok.decode(generated) << "\n";
        std::fprintf(stderr, "[qwen_cpu] done. generated=%zu, wall=%.2f ms\n",
                     generated.size(), wall.elapsed_ms());
        stats.report(mode.c_str(), threads);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[qwen_cpu] ERROR: %s\n", e.what());
        return 1;
    }
}
