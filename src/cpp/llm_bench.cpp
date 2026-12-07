/*
 * llm_bench.cpp —— RKLLM 端侧推理 + 分阶段硬件占用采集
 *
 * 编译（VM 交叉编译）:
 *   aarch64-linux-gnu-g++ -O2 -std=c++17 -I third_party/rkllm/include \
 *       src/cpp/llm_bench.cpp -o build/out/bin/llm_bench \
 *       -L third_party/rkllm/lib/aarch64 -lrkllmrt -pthread
 *
 * 运行（BOARD）:
 *   ./llm_bench --model /userdata/ai-infra/models/qwen2.5-0.5b_w8a8.rkllm \
 *               --prompt-tokens 22 --max-new-tokens 128 --tag w8a8 \
 *               --out /userdata/ai-infra/results/exp-qwen05b_w8a8_perf.json
 *
 * 采集四个阶段（LOAD / PREFILL / DECODE / IDLE）的：
 *   进程 RSS 与峰值 HWM、进程 CPU 占用、系统可用内存、NPU 频率与负载、
 *   CPU 频率、SoC 温度；以及 TTFT、prefill 吞吐、逐 token 延迟分布、tok/s。
 *
 * 采样线程每 20 ms 读一次 /proc 与 sysfs，按阶段打标签，不做任何估算。
 */
// 注：Rockchip 的 rkllm.h 未自带 <stdint.h>，必须先把基础类型头引入
#include <cstdbool>
#include <cstddef>
#include <cstdint>

#include <rkllm.h>
#include "../../tools/ttft_phase.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace {

// ---------------------------------------------------------------- 工具函数
using Clock = std::chrono::steady_clock;
using TP = Clock::time_point;

inline double ms_since(const TP& t0, const TP& t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
}
inline double now_ms() {
    static TP t0 = Clock::now();
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// 读一个文件的第一个整数（sysfs 大多如此）
// 注：/sys、/proc 下的伪文件用 ifstream 偶发打不开，统一走 open/read
bool read_long(const char* path, long* out) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) return false;
    char buf[64] = {0};
    ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
    ::close(fd);
    if (n <= 0) return false;
    *out = std::atol(buf);
    return true;
}

bool read_text(const char* path, std::string* out) {
    int fd = ::open(path, O_RDONLY);
    if (fd < 0) {
        if (std::getenv("LLM_BENCH_DEBUG")) std::fprintf(stderr, "[DBG] open %s failed: %s\n", path, std::strerror(errno));
        return false;
    }
    char buf[512];
    ssize_t n;
    out->clear();
    bool ok = false;
    while ((n = ::read(fd, buf, sizeof(buf))) > 0) {
        out->append(buf, (size_t)n);
        ok = true;
    }
    ::close(fd);
    return ok;
}

// 从 /proc/self/status 取 VmRSS / VmHWM (kB)
void proc_status(long* rss_kb, long* hwm_kb) {
    std::ifstream f("/proc/self/status");
    std::string line;
    *rss_kb = *hwm_kb = -1;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) *rss_kb = std::atol(line.c_str() + 6);
        else if (line.rfind("VmHWM:", 0) == 0) *hwm_kb = std::atol(line.c_str() + 6);
    }
}

// 进程累计 CPU 时间（jiffies）：utime + stime
long proc_cpu_jiffies() {
    std::ifstream f("/proc/self/stat");
    std::string s;
    std::getline(f, s);
    // comm 可能含空格，从最后一个 ')' 之后开始数
    size_t p = s.rfind(')');
    if (p == std::string::npos) return -1;
    std::istringstream iss(s.substr(p + 2));
    std::string tok;
    long vals[15];
    for (int i = 0; i < 13; ++i) {
        if (!(iss >> tok)) return -1;
        vals[i] = std::atol(tok.c_str());
    }
    // 第 14/15 字段 = utime/stime，对应 vals[11]/vals[12]（state 是第 1 个）
    return vals[11] + vals[12];
}

long mem_available_kb() {
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("MemAvailable:", 0) == 0) return std::atol(line.c_str() + 13);
    }
    return -1;
}

// "NPU load:  Core0:  37%, Core1:   0%," -> 取各核平均
int npu_load_avg_pct() {
    std::string s;
    if (!read_text("/sys/kernel/debug/rknpu/load", &s)) return -1;
    int sum = 0, cnt = 0;
    for (size_t i = 0; i < s.size(); ++i) {
        if (s.compare(i, 4, "Core") == 0) {
            size_t c = s.find(':', i);
            if (c == std::string::npos) break;
            int v = std::atoi(s.c_str() + c + 1);
            sum += v;
            ++cnt;
            i = c;
        }
    }
    return cnt ? sum / cnt : -1;
}

// ---------------------------------------------------------------- 采样
enum Phase { PH_IDLE = 0, PH_LOAD = 1, PH_PREFILL = 2, PH_DECODE = 3, PH_DONE = 4 };

struct SysSample {
    int phase;
    double t_ms;
    long rss_kb, hwm_kb, cpu_jiffies, mem_avail_kb;
    long npu_freq_hz, cpu_freq_khz, temp_mc;
    int npu_load_pct;
};

struct PhaseStat {
    int phase = -1;
    int n = 0;
    double begin_ms = 0, end_ms = 0;      // 由主线程标记
    double duration_ms = 0;
    long rss_kb_begin = -1, rss_kb_max = -1;
    long hwm_kb_max = -1;
    long mem_avail_kb_min = -1;
    double cpu_pct = -1;                   // 阶段内平均进程 CPU 占用
    double npu_freq_mhz_avg = -1, npu_freq_mhz_max = -1;
    double npu_load_pct_avg = -1, npu_load_pct_max = -1;
    double temp_c_max = -1;
    long cpu_freq_mhz_avg = -1;
};

class Sampler {
public:
    void start(int interval_ms) {
        interval_ms_ = interval_ms;
        stop_ = false;
        th_ = std::thread([this] { loop(); });
    }
    void stop() {
        stop_ = true;
        if (th_.joinable()) th_.join();
    }
    void set_phase(int p) { phase_ = p; }
    std::vector<SysSample> take() {
        std::lock_guard<std::mutex> lk(m_);
        return samples_;
    }

private:
    void loop() {
        const long hz = sysconf(_SC_CLK_TCK);
        long prev_j = -1;
        double prev_t = -1;
        while (!stop_) {
            SysSample s{};
            s.phase = phase_;
            s.t_ms = now_ms();
            proc_status(&s.rss_kb, &s.hwm_kb);
            s.cpu_jiffies = proc_cpu_jiffies();
            s.mem_avail_kb = mem_available_kb();
            s.npu_freq_hz = 0;
            read_long("/sys/class/devfreq/27700000.npu/cur_freq", &s.npu_freq_hz);
            s.npu_load_pct = npu_load_avg_pct();
            s.temp_mc = 0;
            read_long("/sys/class/thermal/thermal_zone0/temp", &s.temp_mc);
            s.cpu_freq_khz = 0;
            read_long("/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", &s.cpu_freq_khz);

            if (prev_j >= 0 && s.cpu_jiffies >= 0 && s.t_ms > prev_t) {
                double dt = (s.t_ms - prev_t) / 1000.0;
                // 附带 CPU% 到采样点，供逐样本查看；阶段统计里会重算
                (void)hz;
                (void)dt;
            }
            prev_j = s.cpu_jiffies;
            prev_t = s.t_ms;

            {
                std::lock_guard<std::mutex> lk(m_);
                samples_.push_back(s);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(interval_ms_));
        }
    }

    std::thread th_;
    std::atomic<bool> stop_{false};
    std::atomic<int> phase_{PH_IDLE};
    int interval_ms_ = 20;
    std::mutex m_;
    std::vector<SysSample> samples_;
};

// 按阶段汇总采样
PhaseStat summarize(const std::vector<SysSample>& v, int phase, const long hz) {
    PhaseStat st;
    st.phase = phase;
    long j_first = -1, j_last = -1;
    double t_first = -1, t_last = -1;
    double freq_sum = 0, load_sum = 0, cpu_freq_sum = 0;
    int freq_n = 0, load_n = 0, cpu_freq_n = 0;
    for (const auto& s : v) {
        if (s.phase != phase) continue;
        if (st.n == 0) {
            st.rss_kb_begin = s.rss_kb;
            st.mem_avail_kb_min = s.mem_avail_kb;
        }
        ++st.n;
        st.rss_kb_max = std::max(st.rss_kb_max, s.rss_kb);
        st.hwm_kb_max = std::max(st.hwm_kb_max, s.hwm_kb);
        if (s.mem_avail_kb > 0)
            st.mem_avail_kb_min = (st.mem_avail_kb_min < 0)
                                      ? s.mem_avail_kb
                                      : std::min(st.mem_avail_kb_min, s.mem_avail_kb);
        if (s.npu_freq_hz > 0) {
            freq_sum += s.npu_freq_hz / 1e6;
            st.npu_freq_mhz_max = std::max(st.npu_freq_mhz_max, s.npu_freq_hz / 1e6);
            ++freq_n;
        }
        if (s.npu_load_pct >= 0) {
            load_sum += s.npu_load_pct;
            st.npu_load_pct_max = std::max(st.npu_load_pct_max, (double)s.npu_load_pct);
            ++load_n;
        }
        if (s.temp_mc > 0) st.temp_c_max = std::max(st.temp_c_max, s.temp_mc / 1000.0);
        if (s.cpu_freq_khz > 0) {
            cpu_freq_sum += s.cpu_freq_khz / 1000.0;
            ++cpu_freq_n;
        }
        if (s.cpu_jiffies >= 0) {
            if (j_first < 0) {
                j_first = s.cpu_jiffies;
                t_first = s.t_ms;
            }
            j_last = s.cpu_jiffies;
            t_last = s.t_ms;
        }
    }
    if (freq_n) st.npu_freq_mhz_avg = freq_sum / freq_n;
    if (load_n) st.npu_load_pct_avg = load_sum / load_n;
    if (cpu_freq_n) st.cpu_freq_mhz_avg = (long)(cpu_freq_sum / cpu_freq_n);
    if (j_first >= 0 && j_last > j_first && t_last > t_first) {
        double dt = (t_last - t_first) / 1000.0;
        st.cpu_pct = (double)(j_last - j_first) / hz / dt * 100.0;
    }
    return st;
}

// ---------------------------------------------------------------- 推理回调
struct RunCtx {
    std::atomic<long> n_tokens{0};
    std::atomic<bool> first_seen{false};
    std::atomic<bool> finished{false};
    std::atomic<bool> errored{false};
    std::string text;              // 受 mu 保护
    std::vector<double> token_ms;  // 每个 token 的到达时刻（相对 run 起始）
    double run_t0_ms = 0;
    double first_token_ms = 0;     // 相对 run 起始
    double end_ms = 0;
    std::mutex mu;
    Sampler* sampler = nullptr;

    // 复位（atomic / mutex 不可赋值，逐个清理）
    void reset(Sampler* s) {
        n_tokens.store(0);
        first_seen.store(false);
        finished.store(false);
        errored.store(false);
        std::lock_guard<std::mutex> lk(mu);
        text.clear();
        token_ms.clear();
        first_token_ms = 0;
        end_ms = 0;
        sampler = s;
    }
};

RunCtx g_ctx;

void on_result(RKLLMResult* result, void* userdata, LLMCallState state) {
    RunCtx* ctx = static_cast<RunCtx*>(userdata ? userdata : &g_ctx);
    switch (state) {
        case RKLLM_RUN_NORMAL: {
            double t = now_ms() - ctx->run_t0_ms;
            bool first = false;
            if (!ctx->first_seen.exchange(true)) {
                ttft_phase("first");
                first = true;
                ctx->first_token_ms = t;
                if (ctx->sampler) ctx->sampler->set_phase(PH_DECODE);
            }
            (void)first;
            ttft_token(result ? result->token_id : -1);
            if (std::getenv("LLM_BENCH_DEBUG") && ctx->n_tokens.load() < 3) {
                std::fprintf(stderr, "[DBG] cb#%ld t=%.1fms token_id=%d text_len=%zu text=[%s]\n",
                             (long)ctx->n_tokens.load(), t, result ? result->token_id : -999,
                             (result && result->text) ? std::strlen(result->text) : 0,
                             (result && result->text) ? result->text : "");
            }
            {
                std::lock_guard<std::mutex> lk(ctx->mu);
                ctx->token_ms.push_back(t);
                if (result && result->text) ctx->text += result->text;
            }
            ctx->n_tokens.fetch_add(1);
            break;
        }
        case RKLLM_RUN_WAITING:
            ttft_token(result ? result->token_id : -1, true);
            // 半个 UTF-8 字符，不算一个 token
            break;
        case RKLLM_RUN_FINISH:
            ctx->end_ms = now_ms() - ctx->run_t0_ms;
            ctx->finished.store(true);
            break;
        case RKLLM_RUN_ERROR:
            ctx->errored.store(true);
            ctx->end_ms = now_ms() - ctx->run_t0_ms;
            break;
        default:
            break;
    }
}

std::atomic<bool> g_stop{false};
void on_signal(int) { g_stop.store(true); }

// ---------------------------------------------------------------- JSON 输出
std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 16);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += (char)c;
                }
        }
    }
    return out;
}

double pct(std::vector<double> v, double p) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    if (lo == hi) return v[lo];
    return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

// Qwen2.5 使用 ChatML 模板；RKLLM 1.1.x 不会自动套模板，必须由调用方拼好
std::string apply_qwen_chat_template(const std::string& user_text) {
    return "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n";
}

void usage(const char* prog) {
    std::printf(
        "用法: %s --model <x.rkllm> [选项]\n"
        "  --model PATH          .rkllm 模型路径（必填）\n"
        "  --prompt TEXT         输入 prompt（默认内置中文短句）\n"
        "  --ids I,J,...         bypass text tokenization; IDs include any template\n"
        "  --prompt-tokens N     该 prompt 的 token 数（由 tokenizer 预先算好，用于 prefill 吞吐）\n"
        "  --max-new-tokens N    最多生成 token 数（默认 128）\n"
        "  --max-context-len N   上下文上限（默认 2048）\n"
        "  --tag NAME            实验标签，写进 JSON（默认取模型文件名）\n"
        "  --out PATH            指标 JSON 输出路径\n"
        "  --csv PATH            逐 token 延迟 CSV 输出路径\n"
        "  --warmup              先跑一轮不计入统计（默认开启，--no-warmup 关闭）\n"
        "  --no-chat             不套 Qwen ChatML 模板（默认会套）\n",
        prog);
}

}  // namespace

int self_test() {
    struct Item { const char* path; int kind; };
    const Item items[] = {
        {"/sys/class/devfreq/27700000.npu/cur_freq", 0},
        {"/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq", 0},
        {"/sys/class/thermal/thermal_zone0/temp", 0},
        {"/sys/kernel/debug/rknpu/load", 1},
    };
    for (const auto& it : items) {
        if (it.kind == 0) {
            long v = 0;
            bool ok = read_long(it.path, &v);
            std::printf("%-52s -> %s (%ld)\n", it.path, ok ? "ok" : "FAIL", ok ? v : 0);
        } else {
            std::string s;
            bool ok = read_text(it.path, &s);
            while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
            std::printf("%-52s -> %s [%s] avg=%d\n", it.path, ok ? "ok" : "FAIL", s.c_str(), npu_load_avg_pct());
        }
    }
    long rss = -1, hwm = -1;
    proc_status(&rss, &hwm);
    std::printf("proc rss=%ld kB hwm=%ld kB cpu_jiffies=%ld\n", rss, hwm, proc_cpu_jiffies());
    return 0;
}

int main(int argc, char** argv) {
    ttft_phase("main");
    std::signal(SIGINT, on_signal);
    if (argc == 2 && std::strcmp(argv[1], "--selftest") == 0) return self_test();

    std::string model_path, prompt =
        "请用三句话解释什么是边缘计算，以及它与云计算的区别。";
    std::string tag, out_json, out_csv;
    std::vector<int32_t> ids;
    int prompt_tokens = -1;
    int max_new_tokens = 128;
    int max_context_len = 2048;
    bool do_warmup = true;
    bool use_chat_template = true;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "[ERROR] %s 缺少参数\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_path = need("--model");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--ids") {
            std::string value = need("--ids");
            std::stringstream ss(value);
            std::string field;
            if (value.empty() || value.back()==',') return 2;
            while (std::getline(ss, field, ',')) {
                int id; char extra;
                std::stringstream item(field);
                if (!(item >> id) || id < 0 || (item >> extra)) return 2;
                ids.push_back(id);
            }
        }
        else if (a == "--prompt-tokens") prompt_tokens = std::atoi(need("--prompt-tokens"));
        else if (a == "--max-new-tokens") max_new_tokens = std::atoi(need("--max-new-tokens"));
        else if (a == "--max-context-len") max_context_len = std::atoi(need("--max-context-len"));
        else if (a == "--tag") tag = need("--tag");
        else if (a == "--out") out_json = need("--out");
        else if (a == "--csv") out_csv = need("--csv");
        else if (a == "--no-chat") use_chat_template = false;
        else if (a == "--no-warmup") do_warmup = false;
        else if (a == "--warmup") do_warmup = true;
        else if (a == "-h" || a == "--help") { usage(argv[0]); return 0; }
        else { std::fprintf(stderr, "[ERROR] 未知参数: %s\n", a.c_str()); usage(argv[0]); return 2; }
    }
    if (model_path.empty()) { usage(argv[0]); return 2; }
    if (tag.empty()) {
        size_t p = model_path.find_last_of('/');
        tag = (p == std::string::npos) ? model_path : model_path.substr(p + 1);
    }

    const std::string user_prompt = ids.empty() ? prompt : "";
    if (!ids.empty()) { use_chat_template=false; prompt_tokens=static_cast<int>(ids.size()); }
    if (use_chat_template) prompt = apply_qwen_chat_template(user_prompt);

    // 模型文件大小
    long model_bytes = -1;
    {
        std::ifstream f(model_path, std::ios::binary | std::ios::ate);
        if (f.is_open()) model_bytes = (long)f.tellg();
    }

    Sampler sampler;
    if (!std::getenv("LLM_BENCH_EXTERNAL_SAMPLER")) sampler.start(20);

    long rss_before = -1, hwm_before = -1;
    proc_status(&rss_before, &hwm_before);
    const long hz = sysconf(_SC_CLK_TCK);

    // -------- 阶段 1: LOAD --------
    sampler.set_phase(PH_LOAD);
    double t_load0 = now_ms();

    RKLLMParam param = rkllm_createDefaultParam();
    param.model_path = model_path.c_str();
    param.max_context_len = max_context_len;
    param.max_new_tokens = max_new_tokens;
    param.top_k = 1;              // 贪心解码，保证可复现
    param.top_p = 0.9f;
    param.temperature = 0.0f;
    param.repeat_penalty = 1.1f;
    param.frequency_penalty = 0.0f;
    param.presence_penalty = 0.0f;
    param.skip_special_token = true;
    param.is_async = false;
    param.extend_param.base_domain_id = 0;

    LLMHandle handle = nullptr;
    int ret = rkllm_init(&handle, &param, on_result);
    double t_load = now_ms() - t_load0;
    long rss_after = -1, hwm_after = -1;
    proc_status(&rss_after, &hwm_after);
    sampler.set_phase(PH_IDLE);

    if (ret != 0 || handle == nullptr) {
        std::fprintf(stderr, "[ERROR] rkllm_init 失败: %d（多为内存不足或模型与运行时版本不匹配）\n", ret);
        sampler.stop();
        return 3;
    }
    std::printf("[BOARD] model loaded: %s (%.1f MiB), load %.0f ms, RSS %.1f -> %.1f MiB\n",
                model_path.c_str(), model_bytes / 1048576.0, t_load,
                rss_before / 1024.0, rss_after / 1024.0);

    RKLLMInput input{};
    input.input_type = RKLLM_INPUT_PROMPT;
    input.prompt_input = prompt.c_str();
    if (!ids.empty()) {
        input.input_type = RKLLM_INPUT_TOKEN;
        input.token_input.input_ids = ids.data();
        input.token_input.n_tokens = ids.size();
    }

    RKLLMInferParam infer{};
    std::memset(&infer, 0, sizeof(infer));
    infer.mode = RKLLM_INFER_GENERATE;

    // -------- 预热（不计入统计）--------
    if (do_warmup) {
        g_ctx.reset(&sampler);
        g_ctx.run_t0_ms = now_ms();
        sampler.set_phase(PH_PREFILL);
        rkllm_run(handle, &input, &infer, &g_ctx);
        sampler.set_phase(PH_IDLE);
        std::printf("[BOARD] warmup done: %ld tokens\n", (long)g_ctx.n_tokens.load());
    }

    // -------- 阶段 2+3: PREFILL / DECODE（正式测量）--------
    g_ctx.reset(&sampler);
    g_ctx.run_t0_ms = now_ms();
    sampler.set_phase(PH_PREFILL);

    ttft_phase("ready");
    ret = rkllm_run(handle, &input, &infer, &g_ctx);
    sampler.set_phase(PH_DONE);

    if (ret != 0 || g_ctx.errored.load()) {
        std::fprintf(stderr, "[ERROR] rkllm_run 失败: %d\n", ret);
        rkllm_destroy(handle);
        sampler.stop();
        return 4;
    }
    sampler.stop();

    // -------- 统计 --------
    double gen_start = 0.0, gen_end = 0.0;
    std::vector<double> token_ms, inter_ms;
    {
        std::lock_guard<std::mutex> lk(g_ctx.mu);
        token_ms = g_ctx.token_ms;
        gen_start = g_ctx.first_token_ms;
        gen_end = g_ctx.finished.load() ? g_ctx.end_ms : token_ms.back();
    }
    for (size_t i = 1; i < token_ms.size(); ++i) inter_ms.push_back(token_ms[i] - token_ms[i - 1]);

    long n_tok = (long)token_ms.size();
    double ttft_ms = gen_start;
    double prefill_tok_s = (prompt_tokens > 0 && ttft_ms > 0) ? prompt_tokens / (ttft_ms / 1000.0) : -1;
    double decode_tok_s = (n_tok > 1 && gen_end > gen_start) ? (n_tok - 1) / ((gen_end - gen_start) / 1000.0) : -1;
    double e2e_tok_s = (n_tok > 0 && gen_end > 0) ? n_tok / (gen_end / 1000.0) : -1;

    auto samples = sampler.take();
    PhaseStat st_load = summarize(samples, PH_LOAD, hz);
    PhaseStat st_pre = summarize(samples, PH_PREFILL, hz);
    PhaseStat st_dec = summarize(samples, PH_DECODE, hz);
    st_load.duration_ms = t_load;
    st_pre.duration_ms = ttft_ms;
    st_dec.duration_ms = gen_end - gen_start;

    // 全流程峰值
    long hwm_peak = -1, mem_avail_min = -1;
    double temp_max = -1;
    for (const auto& s : samples) {
        hwm_peak = std::max(hwm_peak, s.hwm_kb);
        if (s.mem_avail_kb > 0)
            mem_avail_min = (mem_avail_min < 0) ? s.mem_avail_kb : std::min(mem_avail_min, s.mem_avail_kb);
        if (s.temp_mc > 0) temp_max = std::max(temp_max, s.temp_mc / 1000.0);
    }

    std::string out_text;
    {
        std::lock_guard<std::mutex> lk(g_ctx.mu);
        out_text = g_ctx.text;
    }

    // -------- 控制台摘要 --------
    std::printf("\n================ llm_bench 结果 (%s) ================\n", tag.c_str());
    std::printf("model              : %s\n", model_path.c_str());
    std::printf("model size         : %.1f MiB\n", model_bytes / 1048576.0);
    std::printf("load time          : %.0f ms\n", t_load);
    std::printf("prompt tokens      : %d (调用方给定)\n", prompt_tokens);
    std::printf("generated tokens   : %ld\n", n_tok);
    std::printf("TTFT               : %.1f ms\n", ttft_ms);
    std::printf("prefill throughput : %.1f tok/s\n", prefill_tok_s);
    std::printf("decode throughput  : %.1f tok/s\n", decode_tok_s);
    std::printf("e2e throughput     : %.1f tok/s\n", e2e_tok_s);
    if (!inter_ms.empty()) {
        std::printf("inter-token        : mean %.2f ms, p50 %.2f, p90 %.2f, p99 %.2f, max %.2f\n",
                    [&] { double s = 0; for (double v : inter_ms) s += v; return s / inter_ms.size(); }(),
                    pct(inter_ms, 0.50), pct(inter_ms, 0.90), pct(inter_ms, 0.99),
                    *std::max_element(inter_ms.begin(), inter_ms.end()));
    }
    std::printf("proc RSS           : %.1f MiB (peak %.1f MiB)\n", rss_after / 1024.0, hwm_peak / 1024.0);
    std::printf("sys mem available  : min %.1f MiB\n", mem_avail_min / 1024.0);
    std::printf("CPU %% (load/prefill/decode): %.1f / %.1f / %.1f\n",
                st_load.cpu_pct, st_pre.cpu_pct, st_dec.cpu_pct);
    std::printf("NPU freq (prefill/decode): %.0f / %.0f MHz (max %.0f)\n",
                st_pre.npu_freq_mhz_avg, st_dec.npu_freq_mhz_avg,
                std::max(st_pre.npu_freq_mhz_max, st_dec.npu_freq_mhz_max));
    std::printf("NPU load (prefill/decode): %.1f%% / %.1f%%\n", st_pre.npu_load_pct_avg, st_dec.npu_load_pct_avg);
    std::printf("SoC temp max       : %.1f C\n", temp_max);
    std::printf("=== 输出文本 ===\n%s\n", out_text.c_str());

    // -------- JSON --------
    auto put_phase = [](std::ostringstream& o, const PhaseStat& s) {
        o << "{\"duration_ms\":" << s.duration_ms
          << ",\"samples\":" << s.n
          << ",\"rss_kb_begin\":" << s.rss_kb_begin
          << ",\"rss_kb_max\":" << s.rss_kb_max
          << ",\"hwm_kb_max\":" << s.hwm_kb_max
          << ",\"mem_avail_kb_min\":" << s.mem_avail_kb_min
          << ",\"cpu_pct\":" << s.cpu_pct
          << ",\"npu_freq_mhz_avg\":" << s.npu_freq_mhz_avg
          << ",\"npu_freq_mhz_max\":" << s.npu_freq_mhz_max
          << ",\"npu_load_pct_avg\":" << s.npu_load_pct_avg
          << ",\"npu_load_pct_max\":" << s.npu_load_pct_max
          << ",\"cpu_freq_mhz_avg\":" << s.cpu_freq_mhz_avg
          << ",\"temp_c_max\":" << s.temp_c_max << "}";
    };

    std::ostringstream o;
    o << "{\n";
    o << "  \"tag\": \"" << json_escape(tag) << "\",\n";
    o << "  \"model_path\": \"" << json_escape(model_path) << "\",\n";
    o << "  \"model_bytes\": " << model_bytes << ",\n";
    o << "  \"user_prompt\": \"" << json_escape(user_prompt) << "\",\n";
    if (!ids.empty()) {
        o << "  \"prompt_ids\": [";
        for (size_t i = 0; i < ids.size(); ++i) o << (i ? "," : "") << ids[i];
        o << "],\n";
    }
    o << "  \"chat_template\": " << (use_chat_template ? "true" : "false") << ",\n";
    o << "  \"prompt_tokens\": " << prompt_tokens << ",\n";
    o << "  \"max_new_tokens\": " << max_new_tokens << ",\n";
    o << "  \"max_context_len\": " << max_context_len << ",\n";
    o << "  \"generated_tokens\": " << n_tok << ",\n";
    o << "  \"ttft_ms\": " << ttft_ms << ",\n";
    o << "  \"prefill_tok_s\": " << prefill_tok_s << ",\n";
    o << "  \"decode_tok_s\": " << decode_tok_s << ",\n";
    o << "  \"e2e_tok_s\": " << e2e_tok_s << ",\n";
    o << "  \"inter_token_ms\": {\"mean\": " << (inter_ms.empty() ? -1 : [&] { double s = 0; for (double v : inter_ms) s += v; return s / inter_ms.size(); }())
      << ", \"p50\": " << pct(inter_ms, 0.50) << ", \"p90\": " << pct(inter_ms, 0.90)
      << ", \"p99\": " << pct(inter_ms, 0.99) << "},\n";
    o << "  \"mem_kb\": {\"rss_before\": " << rss_before << ", \"rss_after_load\": " << rss_after
      << ", \"rss_model_delta\": " << (rss_after - rss_before) << ", \"hwm_peak\": " << hwm_peak
      << ", \"sys_avail_min\": " << mem_avail_min << "},\n";
    o << "  \"phases\": {\"load\": ";
    put_phase(o, st_load);
    o << ", \"prefill\": ";
    put_phase(o, st_pre);
    o << ", \"decode\": ";
    put_phase(o, st_dec);
    o << "},\n";
    o << "  \"sampler_interval_ms\": 20,\n";
    o << "  \"output_text\": \"" << json_escape(out_text) << "\"\n";
    o << "}\n";

    if (!out_json.empty()) {
        std::ofstream f(out_json, std::ios::out | std::ios::trunc);
        if (f.is_open()) {
            f << o.str();
            std::printf("[BOARD] JSON 已写: %s\n", out_json.c_str());
        } else {
            std::fprintf(stderr, "[WARN] 无法写 %s\n", out_json.c_str());
        }
    }
    std::printf("%s\n", o.str().c_str());

    if (!out_csv.empty()) {
        std::ofstream f(out_csv, std::ios::out | std::ios::trunc);
        if (f.is_open()) {
            f << "idx,t_since_run_start_ms,inter_token_ms\n";
            for (size_t i = 0; i < token_ms.size(); ++i) {
                double d = (i == 0) ? 0.0 : token_ms[i] - token_ms[i - 1];
                f << i << "," << token_ms[i] << "," << d << "\n";
            }
            std::printf("[BOARD] CSV 已写: %s\n", out_csv.c_str());
        }
    }

    rkllm_destroy(handle);
    return 0;
}
