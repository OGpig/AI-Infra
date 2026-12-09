// =============================================================================
// base/profiling.hpp —— 计时框架：Stopwatch 与分阶段 Stats
// =============================================================================
#pragma once

#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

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
    // 词表头两阶段的开销拆分（仅 head_threads==1 时统计，避免多线程竞态）
    double head_scan_ms = 0;     // 38 个 tile 的 run + 读回
    double head_topk_ms = 0;     // top-K 维护（插入/淘汰）
    double head_rerank_ms = 0;   // BF16 精排 K 个候选
    // 精排期间的缺页计数：用于区分「TLB miss」与「page fault（磁盘 IO）」
    long rerank_majflt = 0, rerank_minflt = 0;
    long scan_majflt = 0, scan_minflt = 0;   // tile scan 期间的缺页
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
            "  ------------------------------------------------------------\n"
            "  词表头两阶段拆分（运行期累计，head_threads=1 时有效）\n"
            "      tile scan / top-K 维护 / 精排 : %.1f / %.1f / %.1f ms\n"
            "      精排缺页：major %ld / minor %ld 次\n"
            "      tile scan 缺页：major %ld / minor %ld 次\n"
            "  ============================================================\n",
            mode, threads, total, tokenize_ms, load_ms, warmup_ms,
            prefill_ms, prefill_gemv_ms, decode_ms, decode_gemv_ms, greedy_ms,
            cpu_mv_calls, cpu_mv_ms, total > 0 ? 100.0 * cpu_mv_ms / total : 0.0,
            cpu_norm_ms, cpu_rope_ms, cpu_attn_ms, cpu_silu_ms, cpu_res_ms,
            npu_mv_calls, npu_total, total > 0 ? 100.0 * npu_total / total : 0.0,
            npu_convert_ms, npu_pack_ms, npu_upload_ms, npu_a_ms, npu_run_ms,
            npu_read_ms, warm_upload_ms, warm_run_ms, warm_a_ms, warm_read_ms,
            warm_greedy_ms, head_scan_ms, head_topk_ms, head_rerank_ms,
            rerank_majflt, rerank_minflt, scan_majflt, scan_minflt);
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
