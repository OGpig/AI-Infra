// =============================================================================
// npu/backend.hpp —— NPU 矩阵乘后端（context 池 / 量化包上传 / 词表头粗筛）
// =============================================================================
#pragma once
#include <atomic>

#include "../base/common.hpp"
#include "../base/profiling.hpp"
#include "../base/quant.hpp"
#include "pack_format.hpp"

#include "rknn_matmul_api.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <sys/resource.h>
#include <thread>
#include <exception>
#include <vector>

// NPU 后端：
//   - mode=one : 只让 L0.q 走 NPU（权重常驻），用于验证链路；
//   - mode=all : 每层的每个投影分块保留自己的 B 缓冲；
//                Down 的 K=4864 仍沿用旧的 4096+768 累加路径。
//                Gate/Up 的 N=4864 单次提交已在板测中胜出，当前文件的 N 分段属于待迁移旧路径。
//   - 每个 API 调用都计入 Stats，report() 给出完整周期的时间分布。
// 并行提交时，其中一个线程需关闭 stats 累加，否则 run/A/C 会被重复计数
static thread_local bool t_npu_no_stats = false;

struct NpuBackend {
    static constexpr int K_LIMIT = 4096;   // 旧版 N/K 分段阈值，Gate/Up 的 N 分段待迁移为单次 4864
    bool split_cores = false, reuse_workers = false, decode_m1 = false;
    // Set before warmup. Gated counters include completions from both
    // gate/up workers and all vocabulary workers, even if timing is disabled.
    bool serve_small = false;
    std::atomic<uint64_t> trunk_runs{0}, head_runs{0}, trunk_rows{0};
    bool affine_a = false;
    enum Mode { ONE, ALL } mode = ONE;
    int bits = 8;                          // 权重量化位宽：4（W4A8）或 8（W8A8）
    Stats *stats = nullptr;
    const PackReader *pack = nullptr;      // 非空时从量化包取权重，跳过运行时量化
    // 设备缓冲的固定行数：prefill 用 kbatch，decode 复用同一批 context（只填第 0 行），
    // 避免 M 变化导致 168 个 context 重建 + 342MB 权重重传。
    int mcap = 1;
    int head_threads = 1;   // 词表头 tile 并行线程数

    struct Ctx {
        rknn_matmul_ctx ctx{};
        rknn_tensor_mem *a=nullptr, *b=nullptr, *c=nullptr;
        int K = 0, N = 0, bits = 8, M = 1;
        bool ready = false;
        bool a_shared = false;          // A 来自共享池（析构时不可 free）
        bool b_shared = false;
        rknn_matmul_tensor_attr b_layout{};
        std::unique_ptr<Ctx> decode;
        std::unique_ptr<Ctx> rows2, rows4;
        bool weight_uploaded = false;   // B 缓冲已写入权重
        std::vector<float> w_scale;     // 权重的 per-row 量化尺度（长度 N）
        std::vector<int32_t> w_zero, w_centered_sum;
        unsigned quant_policy = 0;
        void init(int k, int n, int b_, int m, rknn_tensor_mem *shared_a = nullptr,
                  const Ctx *owner = nullptr) {
            const bool same_a = (shared_a && a == shared_a);
            if (ready && K == k && N == n && bits == b_ && M == m &&
                ((shared_a == nullptr && !a_shared) || same_a))
                return;   // 完全复用
            release();
            rknn_matmul_info info{};
            info.M = m; info.K = k; info.N = n;
            // bits=8: INT8×INT8→INT32（W8A8，枚举2）
            // bits=4: INT8×INT4→INT32（W4A8，枚举11，权重 4bit + 激活 8bit）
            info.type = b_ == 4 ? RKNN_INT8_MM_INT4_TO_INT32 : RKNN_INT8_MM_INT8_TO_INT32;
            info.B_layout = RKNN_MM_LAYOUT_NATIVE;     // 权重按 32×32 分块
            rknn_matmul_io_attr io{};
            CHECK(rknn_matmul_create(&ctx, &info, &io));
            ready = true;
            b_layout = io.B;
            b_shared = owner != nullptr;
            if (owner) {
                const auto &src = owner->b_layout;
                require(src.size == io.B.size && src.type == io.B.type && src.n_dims == io.B.n_dims &&
                        std::equal(src.dims, src.dims + src.n_dims, io.B.dims),
                        "incompatible native weight layout for decode");
            }
            if (shared_a) {
                a = shared_a;                 // 复用别的 context 分配的 A 缓冲
                a_shared = true;
            } else {
                a = rknn_create_mem(ctx, io.A.size);
                a_shared = false;
            }
            b = owner ? owner->b : rknn_create_mem(ctx, io.B.size);
            c = rknn_create_mem(ctx, io.C.size);
            require(a && b && c, "failed to allocate matmul buffers");
            CHECK(rknn_matmul_set_io_mem(ctx, a, &io.A));
            CHECK(rknn_matmul_set_io_mem(ctx, b, &io.B));
            CHECK(rknn_matmul_set_io_mem(ctx, c, &io.C));
            K = k; N = n; bits = b_; M = m;
            weight_uploaded = false;
            if (!owner) w_scale.assign(size_t(n), 1.f);
        }
        void release() {
            if (!ready) return;
            rows4.reset();
            rows2.reset();
            decode.reset();  // Detach all clients before freeing their shared B.
            if (c) rknn_destroy_mem(ctx, c);
            if (b && !b_shared) rknn_destroy_mem(ctx, b);
            if (a && !a_shared) rknn_destroy_mem(ctx, a);   // 共享 A 由创建者释放
            rknn_matmul_destroy(ctx);
            ready = false;
            a = nullptr; b = nullptr; c = nullptr;
        }
        ~Ctx() { release(); }
        Ctx() = default;
        Ctx(const Ctx&) = delete;
        Ctx& operator=(const Ctx&) = delete;
    };

    // 按完整层名和切块编号缓存，B 常驻。
    std::map<std::string, Ctx> pool;
    std::mutex pool_mtx_;   // 保护 pool 的插入（gate/up 并行时会并发访问不同 key）

    Ctx &ctx_of(const std::string &key) {
        std::lock_guard<std::mutex> lk(pool_mtx_);
        return pool[key];
    }

    void set_mode(Mode m) { mode = m; }
    void set_stats(Stats *s) { stats = s; }
    void set_bits(int b) { bits = b; }
    void set_head_threads(int t) { head_threads = t; }

    // 单次 GEMM（W8A8）：权重 INT8 + 激活 INT8 → NPU 出 INT32，再乘两级 scale 回 FP32。
    //   B: NATIVE 布局 + per-row scale；A: [m,k] per-token scale；C: [m,n] int32。
    //   m=1 时就是 GEMV（decode 路径），m>1 是批量 prefill。
    void gemm_once(const std::string &key, const uint16_t *w, const float *x,
                   float *y, int n, int k, int col0, int col_step, int m) {
        Stopwatch t_call;   // 本次调用的总耗时（含 A 写入、sync、run、读回）
        Ctx &base = ctx_of(key);
        // 词表头只在 decode 用（M=1），不参与 prefill 的批量缓冲（避免白算 mcap 行）
        const bool is_head = key.rfind("head.", 0) == 0;
        const int Mbuf = is_head ? m : std::max(m, mcap);
        base.init(k, n, bits, Mbuf);
        if ((decode_m1 || serve_small) && Mbuf > 1 && !base.decode) {
            base.decode = std::make_unique<Ctx>();
            base.decode->init(k, n, bits, 1, nullptr, &base);
        }
        if (serve_small && !is_head && Mbuf >= 4 && !base.rows2) {
            base.rows2 = std::make_unique<Ctx>();
            base.rows2->init(k, n, bits, 2, nullptr, &base);
            if (Mbuf > 4) {  // Mbuf == 4 already provides this shape.
                base.rows4 = std::make_unique<Ctx>();
                base.rows4->init(k, n, bits, 4, nullptr, &base);
            }
        }
        Stopwatch sw;
        // 权重常驻：每个 key 只上传一次。
        //   有量化包时：直接从包里取「已量化+已 NATIVE 打包」的字节，memcpy 即可；
        //   无包时：就地从 BF16 量化（原路径）。
        if (!base.weight_uploaded) {
            Ctx &q = base;
            q.quant_policy = pack && pack->mixed() ? pack->policy(key)
                : ((pack && pack->affine_weights() ? 1u : 0u) | (affine_a ? 2u : 0u));
            if (split_cores) {
                for (Ctx *target : {&base, base.decode.get(), base.rows2.get(), base.rows4.get()}) {
                    if (!target) continue;
                    if (key.find(".gate.") != std::string::npos)
                        CHECK(rknn_matmul_set_core_mask(target->ctx, RKNN_NPU_CORE_0));
                    if (key.find(".up.") != std::string::npos)
                        CHECK(rknn_matmul_set_core_mask(target->ctx, RKNN_NPU_CORE_1));
                }
            }
            const uint8_t *pdata = nullptr;
            const float *pscale = nullptr;
            int pn = 0, pk = 0, pbits = 0;
            if (pack && pack->get(key, &pdata, &pscale, &pn, &pk, &pbits) && pn == n &&
                pk == k && pbits == bits) {
                sw.reset();
                std::memcpy(q.b->virt_addr, pdata, size_t(n) * k * bits / 8);
                CHECK(rknn_mem_sync(q.ctx, q.b, RKNN_MEMORY_SYNC_TO_DEVICE));
                if (stats && !t_npu_no_stats) stats->npu_upload_ms += sw.elapsed_ms();
                q.w_scale.assign(pscale, pscale + n);
                if (pack->has_correction())
                    pack->correction(key, n, q.w_zero, q.w_centered_sum);
            } else {
                require(!pack || !pack->has_correction(), "missing or incompatible v2 projection: " + key);
                if (w == nullptr)
                    throw std::runtime_error("no pack segment and no source weights for: " + key);
                auto native = to_quant_native(w, n, k, col0, col_step, q.w_scale, bits);
                if (stats && !t_npu_no_stats) stats->npu_convert_ms += sw.elapsed_ms();

                sw.reset();
                std::memcpy(q.b->virt_addr, native.data(), native.size());
                CHECK(rknn_mem_sync(q.ctx, q.b, RKNN_MEMORY_SYNC_TO_DEVICE));
                if (stats && !t_npu_no_stats) stats->npu_upload_ms += sw.elapsed_ms();
            }
            q.weight_uploaded = true;
        }

        Ctx &q = (m == 1 && base.decode) ? *base.decode
               : (m == 2 && base.rows2) ? *base.rows2
               : ((m == 3 || m == 4) && base.rows4) ? *base.rows4 : base;
        // Each K segment has independent weight and activation scales.
        sw.reset();
        const bool affine_w = (base.quant_policy & 1u) != 0;
        const bool use_affine_a = (base.quant_policy & 2u) != 0;
        const bool correct = use_affine_a || affine_w;
        std::vector<int32_t> zero_a(use_affine_a ? m : 0), sum_a(affine_w ? m : 0);
        std::vector<float> row_scale(size_t(m), 0.f);
        auto *dst = static_cast<int8_t*>(q.a->virt_addr);
        for (int r = 0; r < m; ++r) {
            const float *xr = x + size_t(r) * k;
            float s;
            int z = 0;
            if (use_affine_a) {
                float lo = 0.f, hi = 0.f;
                for (int i = 0; i < k; ++i) {
                    lo = std::min(lo, xr[i]);
                    hi = std::max(hi, xr[i]);
                }
                s = hi == lo ? 1.f : (hi - lo) / 255.f;
                if (hi != lo) z = std::clamp(int(std::nearbyint(-lo / s)) - 128, -128, 127);
                zero_a[r] = z;
            } else {
                float peak = 0.f;
                for (int i = 0; i < k; ++i) peak = std::max(peak, std::fabs(xr[i]));
                s = peak == 0.f ? 1.f : peak / 127.f;
            }
            row_scale[size_t(r)] = s;
            int8_t *dr = dst + size_t(r) * k;
            int32_t sum = 0;
            const int lower = use_affine_a ? -128 : -127;
            for (int i = 0; i < k; ++i) {
                int v = int(std::nearbyint(xr[i] / s)) + z;
                dr[i] = int8_t(std::clamp(v, lower, 127));
                if (affine_w) sum += dr[i];
            }
            if (affine_w) sum_a[r] = sum;
        }
        if (serve_small && m == 3 && q.M == 4)
            std::fill_n(dst + size_t(m) * k, k, int8_t{0});
        CHECK(rknn_mem_sync(q.ctx, q.a, RKNN_MEMORY_SYNC_TO_DEVICE));
        if (stats && !t_npu_no_stats) stats->npu_a_ms += sw.elapsed_ms();

        sw.reset();
        CHECK(rknn_matmul_run(q.ctx));                       // blocking
        if (serve_small) {
            trunk_runs.fetch_add(1, std::memory_order_relaxed);
            trunk_rows.fetch_add(q.M, std::memory_order_relaxed);
        }
        if (stats && !t_npu_no_stats) stats->npu_run_ms += sw.elapsed_ms();

        // 读 int32 结果 [m,n]，按 acc * row_scale[r] * w_scale[i] 反量化
        sw.reset();
        CHECK(rknn_mem_sync(q.ctx, q.c, RKNN_MEMORY_SYNC_FROM_DEVICE));
        const int32_t *cp = static_cast<const int32_t*>(q.c->virt_addr);
        for (int r = 0; r < m; ++r) {
            const float rs = row_scale[size_t(r)];
            const int32_t *cr = cp + size_t(r) * n;
            float *yr = y + size_t(r) * n;
            if (!correct) {
                for (int i = 0; i < n; ++i)
                    yr[i] = float(cr[i]) * rs * base.w_scale[size_t(i)];
            } else {
                // sum((a-za)*(w-zw)) = dot(a,w) - zw*sum(a) - za*sum(w-zw).
                const int32_t sa = affine_w ? sum_a[r] : 0;
                const int32_t za = use_affine_a ? zero_a[r] : 0;
                for (int i = 0; i < n; ++i) {
                    const int32_t acc = cr[i] - base.w_zero[i]*sa - za*base.w_centered_sum[i];
                    yr[i] = float(acc) * rs * base.w_scale[i];
                }
            }
        }
        if (stats && !t_npu_no_stats) {
            stats->npu_read_ms += sw.elapsed_ms();
            stats->npu_mv_calls += m;
            auto &bk = stats->by_n[n];
            bk.count += 1;
            bk.total_ms += t_call.elapsed_ms();
        }
    }

    // 词表头 NPU 粗筛：把 lm_head（tied embed_tokens）按 4096 行 tile 轮流算 INT8 点积，
    // 保留 top-K 候选 id（不落盘全部 151936 个 logits）。
    // BF16 仅重算入围项；全词表最优项未入围时仍会有误差。
    //
    // 优化（两个）：
    //   1) 所有 tile 共享同一块 A 缓冲：激活只量化一次、只写一次、只 sync 一次
    //      （原实现 38 个 tile 各写一次 A + 38 次 sync，是 greedy 的主要开销）。
    //   2) 反量化与 top-K 维护合并成一次扫描，不落中间 logits 数组。
    // 返回候选数；包里没有 head.t* 时返回 0（调用方回退 CPU 全量）。
    // 38 个独立 tile 可分线程，split_cores 时按奇偶绑定 NPU 0/1。
    int topk_head(const std::vector<float> &hidden, int vocab, const uint16_t *emb,
                  int K, std::vector<int> &out) {
        out.clear();
        if (!pack) return 0;
        const int H = int(hidden.size());
        const int ntiles = (vocab + K_LIMIT - 1) / K_LIMIT;

        // 激活量化参数（per-layer），所有 tile 共用
        float peak = 0.f;
        for (int i = 0; i < H; ++i) peak = std::max(peak, std::fabs(hidden[i]));
        const float as = peak == 0.f ? 1.f : peak / 127.f;

        // ---- 阶段 1：建好全部 tile 的 ctx 并上传权重（首次），共享同一块 A ----
        rknn_tensor_mem *shared_a = nullptr;
        for (int t = 0; t < ntiles; ++t) {
            const int n = std::min(K_LIMIT, vocab - t * K_LIMIT);
            const std::string key = "head.t" + std::to_string(t);
            if (!pack->has(key)) return 0;   // 包里没有词表头 → 回退 CPU
            Ctx &q = ctx_of(key);
            q.init(H, n, bits, 1, shared_a);
            if (split_cores && !q.weight_uploaded)
                CHECK(rknn_matmul_set_core_mask(q.ctx, (t & 1) ? RKNN_NPU_CORE_1 : RKNN_NPU_CORE_0));
            if (!shared_a) shared_a = q.a;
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
        }
        if (!shared_a) return 0;

        // ---- 阶段 2：激活只写一次、sync 一次 ----
        {
            Stopwatch sw;
            auto *dst = static_cast<int8_t*>(shared_a->virt_addr);
            for (int i = 0; i < H; ++i) {
                int v = int(std::nearbyint(hidden[i] / as));
                dst[i] = int8_t(std::max(-127, std::min(127, v)));
            }
            Ctx &q0 = pool["head.t0"];
            CHECK(rknn_mem_sync(q0.ctx, shared_a, RKNN_MEMORY_SYNC_TO_DEVICE));
            if (stats) stats->npu_a_ms += sw.elapsed_ms();
        }

        // ---- 阶段 3：逐 tile run + 读回 + 维护局部 top-K（可多线程） ----
        const bool prof_head = (head_threads == 1 && stats != nullptr);
        struct rusage ru_a{}, ru_b{};
        if (prof_head) getrusage(RUSAGE_SELF, &ru_a);
        auto scan = [&](int beg, int end, std::vector<std::pair<float, int>> &local) {
            Stopwatch sw_scan_all, sw_topk;
            for (int t = beg; t < end; ++t) {
                const int n = std::min(K_LIMIT, vocab - t * K_LIMIT);
                Ctx &q = pool.at("head.t" + std::to_string(t));
                CHECK(rknn_matmul_run(q.ctx));
                if (serve_small) head_runs.fetch_add(1, std::memory_order_relaxed);
                CHECK(rknn_mem_sync(q.ctx, q.c, RKNN_MEMORY_SYNC_FROM_DEVICE));
                const int32_t *cp = static_cast<const int32_t*>(q.c->virt_addr);
                const int v0 = t * K_LIMIT;
                sw_topk.reset();
                for (int i = 0; i < n; ++i) {
                    const float val = float(cp[i]) * as * q.w_scale[size_t(i)];
                    if ((int)local.size() < K || val > local.back().first) {
                        auto pos = std::lower_bound(
                            local.begin(), local.end(), std::make_pair(val, INT32_MAX),
                            [](const auto &a_, const auto &b_) { return a_.first > b_.first; });
                        local.insert(pos, {val, v0 + i});
                        if ((int)local.size() > K) local.pop_back();
                    }
                }
                if (prof_head) stats->head_topk_ms += sw_topk.elapsed_ms();
            }
            if (prof_head) {
                stats->head_scan_ms += sw_scan_all.elapsed_ms();
                getrusage(RUSAGE_SELF, &ru_b);
                stats->scan_majflt = ru_b.ru_majflt - ru_a.ru_majflt;
                stats->scan_minflt = ru_b.ru_minflt - ru_a.ru_minflt;
            }
        };

        std::vector<std::pair<float, int>> top;
        top.reserve(size_t(K) * size_t(std::max(1, head_threads)));
        const int nth = std::max(1, std::min(head_threads, ntiles));
        if (nth == 1) {
            scan(0, ntiles, top);
        } else {
            std::vector<std::vector<std::pair<float, int>>> locals;
            locals.resize(size_t(nth));
            std::vector<std::exception_ptr> errors(nth);
            auto worker = [&](int t) {
                const int beg = ntiles * t / nth, end = ntiles * (t + 1) / nth;
                try { scan(beg, end, locals[size_t(t)]); }
                catch (...) { errors[t] = std::current_exception(); }
            };
#ifdef _OPENMP
            if (reuse_workers) {
#pragma omp parallel for schedule(static) num_threads(nth)
                for (int t = 0; t < nth; ++t) worker(t);
            } else
#endif
            {
                std::vector<std::thread> ts;
                for (int t = 0; t < nth; ++t) ts.emplace_back(worker, t);
                for (auto &th : ts) th.join();
            }
            for (auto &err : errors) if (err) std::rethrow_exception(err);
            for (auto &loc : locals) {
                for (const auto &kv : loc) {
                    if ((int)top.size() < K || kv.first > top.back().first) {
                        auto pos = std::lower_bound(
                            top.begin(), top.end(), kv,
                            [](const auto &a_, const auto &b_) { return a_.first > b_.first; });
                        top.insert(pos, kv);
                        if ((int)top.size() > K) top.pop_back();
                    }
                }
            }
        }

        out.reserve(top.size());
        for (const auto &kv : top) out.push_back(kv.second);
        return int(out.size());
    }

    void gemm(const std::string &name, const uint16_t *w, const float *x,
              float *y, int n, int k, int m) {
        // 旧版 N 方向切段：gate/up 的 N=4864 曾切成 4096+768。
        // 板测已选择单次 4864，Pack/runtime 段表同步完成后应移除此分支的 gate/up 适用范围。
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
        // K 方向旧版切段：down_proj 的 K=4864 → 4096+768，部分和累加。
        // Down 的 K 维是否保留该方案，另行以归约维微基准决定。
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
