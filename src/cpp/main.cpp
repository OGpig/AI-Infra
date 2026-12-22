// =============================================================================
// main.cpp —— 命令行入口：解析参数、加载模型、预热、prefill、decode、报告
// =============================================================================
#include "base/common.hpp"
#include "base/profiling.hpp"
#include "io/safetensors.hpp"
#include "io/tokenizer.hpp"
#include "model/qwen.hpp"
#include "npu/backend.hpp"
#include "npu/pack_format.hpp"

#include <sys/resource.h>

#include <iostream>
#include <fstream>
#include <chrono>
#include <cstdlib>
#include <unordered_set>
#include <memory>
#include <string>
#include <vector>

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
                 "  --kbatch   : prefill 批量大小（1..64，默认 1）\n"
                 "  --decode-m1 : 单行计算使用独立 A/C，复用批量 B 权重\n"
                 "  --affine-a : 主干激活逐行非对称 INT8，需要带补偿数据的 W8 包\n"
                 "  --full-kv : 按模型上下文上限分配 KV，默认按请求长度分配\n"
                 "  --kv-mode : legacy (默认) | plain | gqa+neon+head+online+paged+f16 (按需组合，i8 可替换 f16)\n"
                 "  --kv-plan : 逗号分隔多个模式，逐次清空 KV 并复用权重，导出文件追加 .0 .1 等\n"
                 "  --drop-pack-pages : 预热上传后释放量化包的只读映射页\n"
                 "  --split-cores : gate/up 和词表分块分别绑定双 NPU 核\n"
                 "  --reuse-workers : gate/up 与词表分块复用 OpenMP 线程\n"
                 "  --attention : cpu（默认）| npu | npu-prefill（解码用 CPU）| npu-resident（原生 KV 常驻）\n"
                 "  --attention-threads N : 从 64 位置起的 CPU attention 并行度（1..8）\n"
                 "  --dump-hidden FILE : 导出各输入位置的最终 FP32 向量，不生成\n"
                 "  --head     : 词表头后端 npu（默认，需包内含 head.t*）或 cpu\n"
                 "  --head-threads : 词表头 tile 并行线程数（默认 4）\n"
                 "  --topk     : 词表头粗筛候选数（默认 64；影响精排成本与召回）\n"
                 "  --no-prefetch-embed : 关闭词表页预读（用于对比 major fault 开销）\n"
                 "  --no-par-gate-up   : 关闭 gate/up 并行提交（用于对比 DMA 重叠收益）\n"
                 "  --skip-layers      : 逗号分隔层号，实验用（跳过执行，不改变权重包）\n",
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

static void mark(const std::string &tag) {
    if (!std::getenv("INT8_EVAL")) return;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    double cpu = (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1000.0
               + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1000.0;
    std::fprintf(stderr, "EVAL %s %lld %.3f %ld\n", tag.c_str(), (long long)ns, cpu, u.ru_maxrss);
}

int main(int argc, char **argv) {
    try {
        mark("main");
        if (argc == 2 && std::string(argv[1]) == "--help") { usage(argv[0]); return 0; }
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
        int head_threads = 4;
        int topk = 64;
        bool prefetch_embed = true;
        bool par_gate_up = true;
        std::string skip_layers;   // 逗号分隔的层号，实验中跳过执行    // 词表头粗筛候选数：实测 32 召回崩、64 通过 160 token 检验   // 实测 4 最优（38 个 tile 独立，掩盖 CPU 侧开销）
        std::string pack_path;
        int threads = 1;   // 默认单线程：多线程在 RK3576 上实测负优化（内存带宽受限）
        std::vector<int> override_ids;
        bool full_kv = false;
        bool drop_pack = false, split = false, reuse = false, decode_m1 = false;
        bool affine_a = false;
        int attention_threads = 1;
        std::string attention = "cpu";
        std::string hidden_path;
        std::string kv_mode = "legacy";
        bool plan = false, kv_set = false;

        for (int i = 2; i < argc; ++i) {
            std::string flag = argv[i];
            // 无值开关必须先判断，否则会被后面的 "需要取值" 检查挡住
            if (flag == "--raw") { raw = true; continue; }
            if (flag == "--full-kv") { full_kv = true; continue; }
            if (flag == "--drop-pack-pages") { drop_pack = true; continue; }
            if (flag == "--split-cores") { split = true; continue; }
            if (flag == "--reuse-workers") { reuse = true; continue; }
            if (flag == "--decode-m1") { decode_m1 = true; continue; }
            if (flag == "--affine-a") { affine_a = true; continue; }
            if (flag == "--no-prefetch-embed") { prefetch_embed = false; continue; }
            if (flag == "--no-par-gate-up") { par_gate_up = false; continue; }
            require(i + 1 < argc, "missing value for " + flag);
            std::string v = argv[++i];
            if (flag == "--prompt") prompt = v;
            else if (flag == "--dump-hidden") hidden_path = v;
            else if (flag == "--kv-mode" || flag == "--kv-plan") {
                require(!kv_set, "specify --kv-mode or --kv-plan only once");
                kv_set = true;
                plan = flag == "--kv-plan";
                kv_mode = v;
            }
            else if (flag == "--attention-threads") attention_threads = std::stoi(v);
            else if (flag == "--attention") attention = v;
            else if (flag == "--steps") steps = std::stoi(v);
            else if (flag == "--mode") mode = v;
            else if (flag == "--npu-layer") npu_layer = v;
            else if (flag == "--bits") qbits = std::stoi(v);
            else if (flag == "--pack") pack_path = v;
            else if (flag == "--kbatch") kbatch = std::stoi(v);
            else if (flag == "--head") head_npu = (v == "npu");
            else if (flag == "--head-threads") head_threads = std::stoi(v);
            else if (flag == "--topk") topk = std::stoi(v);
            else if (flag == "--skip-layers") skip_layers = v;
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
        require(head_threads >= 1 && head_threads <= 8, "--head-threads must be 1..8");
        require(topk >= 8 && topk <= 1024, "--topk must be 8..1024");
        require(mode == "cpu" || mode == "npu-one" || mode == "npu-all",
                "--mode must be cpu | npu-one | npu-all");
        require(!prompt.empty() || !override_ids.empty(), "need --prompt or --ids");
        const bool resident = attention == "npu-resident";
        require(attention == "cpu" || attention == "npu" || attention == "npu-prefill" || resident,
                "--attention must be cpu | npu | npu-prefill | npu-resident");
        if (attention != "cpu") {
            require(mode == "npu-all", "NPU attention requires --mode npu-all");
            if (!kv_set) kv_mode = "gqa+neon+head+paged";
        }
        std::vector<std::pair<std::string, KVMode>> requests;
        for (size_t p = 0;;) {
            const size_t end = plan ? kv_mode.find(',', p) : std::string::npos;
            const std::string name = kv_mode.substr(p, end - p);
            requests.emplace_back(name, KVMode::parse(name));
            require(attention == "cpu" || !requests.back().second.legacy,
                    "NPU attention needs a non-legacy --kv-mode, e.g. gqa+neon+head+paged");
            if (end == std::string::npos) break;
            p = end + 1;
        }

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
        require(attention_threads >= 1 && attention_threads <= 8, "invalid attention threads (1..8)");
        for (int id : ids) require(id >= 0 && id < mc.vocab, "invalid token ID");
        const size_t capacity = ids.size() + (hidden_path.empty() ? size_t(steps - 1) : 0);
        require(capacity <= size_t(mc.max_pos), "context length exceeded");
        if (!full_kv) mc.max_pos = int(capacity);
        std::fprintf(stderr, "KV_CAPACITY %d\n", mc.max_pos);
        stats.tokenize_ms = sw.elapsed_ms();
        std::fprintf(stderr, "[qwen_cpu] prompt tokens: %zu\n", ids.size());

        sw.reset();
        SafeTensors st(dir / "model.safetensors");
        QwenCPU model(st, mc, requests.front().second);
        // 量化包：存在时权重从包里直接 memcpy，跳过运行时量化
        std::unique_ptr<PackReader> pack;
        if (!pack_path.empty()) {
            pack = std::make_unique<PackReader>(pack_path);
            std::fprintf(stderr, "[qwen_cpu] pack loaded: %zu segs, %.1f MiB\n",
                         pack->count(), double(pack->bytes()) / 1048576.0);
        }
        if (affine_a || (pack && pack->has_correction())) {
            require(mode == "npu-all" && qbits == 8 && pack && pack->has_correction(),
                    "affine quantization requires --mode npu-all --bits 8 and a v2 or v3 pack");
        }
        if (pack && pack->mixed()) {
            require(!affine_a, "v3 pack already specifies activation modes; omit --affine-a");
            std::fprintf(stderr, "BACKBONE mixed v3\n");
        } else {
            std::fprintf(stderr, "BACKBONE W=%s A=%s\n",
                         pack && pack->affine_weights() ? "affine" : "sym", affine_a ? "affine" : "sym");
        }
        model.set_mode(mode, threads, &stats, npu_layer, qbits, pack.get(), kbatch, head_npu,
                       head_threads);
        model.set_topk(topk);
        model.set_scheduling(split, reuse, decode_m1);
        model.set_npu_attention(attention != "cpu", resident);
        model.set_affine_activations(affine_a);
        model.set_par_gate_up(par_gate_up);
        if (!skip_layers.empty()) {
            std::unordered_set<int> sk;
            size_t p0 = 0;
            while (p0 <= skip_layers.size()) {
                size_t q0 = skip_layers.find(',', p0);
                std::string tok = skip_layers.substr(p0, q0 == std::string::npos ? q0 : q0 - p0);
                if (!tok.empty()) sk.insert(std::stoi(tok));
                if (q0 == std::string::npos) break;
                p0 = q0 + 1;
            }
            model.set_skip_layers(sk);
            std::fprintf(stderr, "[qwen_cpu] skip layers: %s\n", skip_layers.c_str());
        }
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
            if (pack && drop_pack) pack->discard_uploads();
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
            stats.head_scan_ms = stats.head_topk_ms = stats.head_rerank_ms = 0;
            stats.rerank_majflt = stats.rerank_minflt = 0;
            stats.by_n.clear();
            std::fprintf(stderr, "[qwen_cpu] warmup done: %.0f ms (upload %.0f, run %.0f)\n",
                         stats.warmup_ms, stats.warm_upload_ms, stats.warm_run_ms);
            // 预读放在 warmup 之后：KV cache 与 NPU 缓冲已分配完，
            // 此时读入的词表页不会再被后续大块分配挤掉。
            if (prefetch_embed && mode == "npu-all") {
                Stopwatch sw_pf;
                const bool locked = model.prefetch_embed();
                std::fprintf(stderr, "[qwen_cpu] prefetch embed: %.0f ms (locked=%d)\n",
                             sw_pf.elapsed_ms(), int(locked));
                // 精排成本取决于词表页是否常驻：
                //   mlock 成功 → 用更大的 K 降低漏召回风险
                //   mlock 失败 → 每次 random read 都可能 major fault，必须收回小 K
                model.set_topk(locked ? 256 : 64);
                std::fprintf(stderr, "[qwen_cpu] topk -> %d (%s)\n", locked ? 256 : 64,
                             locked ? "页已锁定，精排便宜" : "页可回收，精排昂贵");
            }
        }

        auto run_request = [&](size_t request) {
            model.set_npu_attention(attention != "cpu", resident);
            model.reset_attention_metrics();
            const double warm_attn = stats.cpu_attn_ms;
            const double warm_rope = stats.cpu_rope_ms;
            std::fprintf(stderr, "KV_MODE %s\n", requests[request].first.c_str());
            // prefill：按 kbatch 分块批量前向（kbatch=1 等价于原逐 token 路径）
            //   预热已写过 pos=0 的 KV，这里会覆盖，不影响结果。
            mark("ready");
            std::vector<float> all_hidden(hidden_path.empty() ? 0 : ids.size() * mc.hidden);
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
                model.step_batch(int(done), m, embs, hidden, attention_threads,
                                 all_hidden.empty() ? nullptr : all_hidden.data() + done * H);
                done += size_t(m);
                if (done % 8 == 0 || done == ids.size())
                    std::fprintf(stderr, "[qwen_cpu] prefill %zu/%zu\r", done, ids.size());
            }
            stats.prefill_ms = phase.elapsed_ms();
            const auto pre = model.attention_metrics();
            if (attention == "npu-prefill") model.set_npu_attention(false);
            if (!hidden_path.empty()) {
                std::ofstream file(plan ? hidden_path + "." + std::to_string(request) : hidden_path,
                                   std::ios::binary);
                file.write(reinterpret_cast<const char *>(all_hidden.data()), all_hidden.size() * sizeof(float));
                file.close();
                require(bool(file), "failed to export hidden states");
                return;
            }
            stats.prefill_gemv_ms = stats.cpu_mv_ms +
                (stats.npu_convert_ms + stats.npu_upload_ms + stats.npu_a_ms +
                 stats.npu_run_ms + stats.npu_read_ms);
            std::fprintf(stderr, "\n[qwen_cpu] generating up to %d tokens ...\n", steps);

            std::vector<int> generated;
            int pos = int(ids.size());
            double cpu_mv_before = stats.cpu_mv_ms, npu_total_before =
                stats.npu_convert_ms + stats.npu_upload_ms + stats.npu_a_ms +
                stats.npu_run_ms + stats.npu_read_ms;
            // decode 阶段的精确分段快照（只统计生成期，用于时间轴分析）
            const double d_cpu_mv0 = stats.cpu_mv_ms, d_up0 = stats.npu_upload_ms,
                         d_a0 = stats.npu_a_ms, d_run0 = stats.npu_run_ms,
                         d_rd0 = stats.npu_read_ms, d_norm0 = stats.cpu_norm_ms,
                         d_rope0 = stats.cpu_rope_ms, d_attn0 = stats.cpu_attn_ms,
                         d_silu0 = stats.cpu_silu_ms, d_res0 = stats.cpu_res_ms,
                         d_greedy0 = stats.greedy_ms;
            phase.reset();
            for (int s = 0; s < steps; ++s) {
                int next = model.greedy(hidden);
                mark("token_" + std::to_string(next));
                generated.push_back(next);
                std::fprintf(stderr, "[qwen_cpu] step %2d -> id %d\n", s + 1, next);
                if (next == Tokenizer::IM_END || next == Tokenizer::ENDOFTEXT || s + 1 == steps) break;
                std::vector<float> emb(H);
                const uint16_t *e = st.bf16("model.embed_tokens.weight") + size_t(next) * H;
                for (int i = 0; i < H; ++i) emb[i] = bf16_to_f32(e[i]);
                // decode 也走 step_batch（m=1），使融合 qkv 等优化对 decode 同样生效
                model.step_batch(pos++, 1, emb, hidden, attention_threads);
            }
            stats.decode_ms = phase.elapsed_ms();
            if (attention != "cpu") {
                const auto end = model.attention_metrics();
                std::fprintf(stderr,
                    "NATIVE_KV pre_rows=%llu dec_rows=%llu pre_moved=%llu dec_moved=%llu "
                    "dec_sync=%llu active_bytes=%zu allocated_bytes=%zu dec_pack_ms=%.6f\n",
                    (unsigned long long)pre.packed_rows,
                    (unsigned long long)(end.packed_rows-pre.packed_rows),
                    (unsigned long long)pre.migrated_bytes,
                    (unsigned long long)(end.migrated_bytes-pre.migrated_bytes),
                    (unsigned long long)(end.synced_bytes-pre.synced_bytes),
                    model.resident_bytes(), model.native_allocated_bytes(), end.pack_ms-pre.pack_ms);
            }
            std::fprintf(stderr, "KV_STATS %zu %.6f %.6f %.6f %.6f\n", model.kv_bytes(),
                         d_attn0 - warm_attn, stats.cpu_attn_ms - d_attn0,
                         d_rope0 - warm_rope, stats.cpu_rope_ms - d_rope0);
            {
                const double tot = stats.decode_ms;
                const double a = stats.npu_a_ms - d_a0, rn = stats.npu_run_ms - d_run0,
                             rd = stats.npu_read_ms - d_rd0, up = stats.npu_upload_ms - d_up0,
                             nm = stats.cpu_norm_ms - d_norm0, rp = stats.cpu_rope_ms - d_rope0,
                             at = stats.cpu_attn_ms - d_attn0, si = stats.cpu_silu_ms - d_silu0,
                             re = stats.cpu_res_ms - d_res0, gr = stats.greedy_ms - d_greedy0;
                const double cpu_ops = nm + rp + si + re;
                const double xfer = a + rd + up;
                // greedy 里含 head 的 NPU run 与精排，单独看
                auto pc = [&](double v) { return tot > 0 ? 100.0 * v / tot : 0.0; };
                std::fprintf(stderr,
                    "\n[decode 时间轴] 总 %.1f ms / %d token = %.1f ms/token\n"
                    "    NPU 执行(run)      : %7.1f ms (%5.1f%%)  ← 期间 CPU 阻塞等待\n"
                    "    CPU 搬运(A写+C读)  : %7.1f ms (%5.1f%%)\n"
                    "    CPU 算子(norm/rope/silu/res) : %7.1f ms (%5.1f%%)\n"
                    "    Attention 墙钟(%s) : %7.1f ms (%5.1f%%)\n"
                    "    greedy 合计(含 head run+精排) : %7.1f ms (%5.1f%%)\n"
                    "    其余(embedding/拆分/bias 等)  : %7.1f ms (%5.1f%%)\n",
                    tot, int(generated.size()), tot / generated.size(),
                    rn, pc(rn), xfer, pc(xfer), cpu_ops, pc(cpu_ops),
                    attention == "npu" || resident ? "NPU+CPU" : "CPU", at, pc(at), gr, pc(gr),
                    std::max(0.0, tot - rn - xfer - cpu_ops - at - gr),
                    pc(std::max(0.0, tot - rn - xfer - cpu_ops - at - gr)));
                if (rn > tot * 0.95)
                    std::fprintf(stderr,
                        "    注：gate/up 并行提交时，各线程分别累加 run 时间，故上面 NPU 一项"
                        "大于墙钟，不代表真实占用。\n");
            }
            double cpu_mv_after = stats.cpu_mv_ms, npu_total_after =
                stats.npu_convert_ms + stats.npu_upload_ms + stats.npu_a_ms +
                stats.npu_run_ms + stats.npu_read_ms;
            stats.decode_gemv_ms = (cpu_mv_after - cpu_mv_before) + (npu_total_after - npu_total_before);

            std::cout << "=== answer ===\n" << tok.decode(generated) << "\n";
            std::fprintf(stderr, "[qwen_cpu] done. generated=%zu, wall=%.2f ms\n",
                         generated.size(), wall.elapsed_ms());
            stats.report(mode.c_str(), threads);
        };
        for (size_t i = 0; i < requests.size(); ++i) {
            if (plan) {
                model.reset_kv(requests[i].second);
                stats = Stats{};
                wall.reset();
            }
            run_request(i);
            if (attention != "cpu") {
                auto a = model.attention_metrics();
                std::fprintf(stderr,
                    "ATTN_NPU qk=%llu pv=%llu pack_ms=%.6f run_ms=%.6f softmax_ms=%.6f\n",
                    (unsigned long long)a.qk, (unsigned long long)a.pv,
                    a.pack_ms, a.run_ms, a.softmax_ms);
            }
        }
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[qwen_cpu] ERROR: %s\n", e.what());
        return 1;
    }
}
