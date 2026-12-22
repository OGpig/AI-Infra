// RKLLM ID-only runner. Hidden-state export is for a separate, shared-head evaluator.
#include <cstddef>
#include <cstdint>
#include <rkllm.h>
#include <chrono>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <vector>

namespace {
constexpr int width = 896, vocab = 151936;

void mark(const char *name) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    const double cpu = (u.ru_utime.tv_sec + u.ru_stime.tv_sec) * 1000.0
                     + (u.ru_utime.tv_usec + u.ru_stime.tv_usec) / 1000.0;
    std::fprintf(stderr, "EVAL %s %lld %.3f %ld\n", name, (long long)ns, cpu, u.ru_maxrss);
}

struct Run {
    std::vector<float> hidden;
    size_t filled = 0;
    int tokens = 0, waiting = 0;
    bool error = false;
};

void callback(RKLLMResult *out, void *userdata, LLMCallState state) {
    if (!userdata) return;
    auto &r = *static_cast<Run *>(userdata);
    switch (state) {
    case RKLLM_RUN_NORMAL: {
        if (!out || out->token_id < 0 || out->token_id >= vocab) {
            r.error = true;
            return;
        }
        char name[32];
        std::snprintf(name, sizeof(name), "token_%d", out->token_id);
        mark(name);
        ++r.tokens;
        return;
    }
    case RKLLM_RUN_WAITING:
        // Partial UTF-8 callbacks cannot safely be counted as another token.
        ++r.waiting;
        std::fprintf(stderr, "RK_WAITING id=%d\n", out ? out->token_id : -1);
        return;
    case RKLLM_RUN_GET_LAST_HIDDEN_LAYER: {
        if (!out) { r.error = true; return; }
        const auto &h = out->last_hidden_layer;
        std::fprintf(stderr, "RK_HIDDEN rows=%d width=%d\n", h.num_tokens, h.embd_size);
        if (!h.hidden_states || h.embd_size != width || h.num_tokens <= 0 ||
            size_t(h.num_tokens) > (r.hidden.size() - r.filled) / width) {
            r.error = true;
            return;
        }
        const size_t count = size_t(h.num_tokens) * width;
        std::memcpy(r.hidden.data() + r.filled, h.hidden_states, count * sizeof(float));
        r.filled += count;
        return;
    }
    case RKLLM_RUN_FINISH: return;
    default: r.error = true;
    }
}

int integer(const std::string &s) {
    size_t end;
    int n = std::stoi(s, &end);
    if (end != s.size()) throw std::invalid_argument("invalid integer: " + s);
    return n;
}
} // namespace

int main(int argc, char **argv) try {
    mark("main");
    if (argc != 4 && argc != 5) throw std::invalid_argument("usage: rk MODEL IDS_CSV STEPS [HIDDEN_FILE]");
    const bool export_hidden = argc == 5;
    const int steps = integer(argv[3]);
    const char *limit = std::getenv("EVAL_RK_CONTEXT");
    const int context = limit ? integer(limit) : 512;
    if (context <= 0) throw std::invalid_argument("invalid EVAL_RK_CONTEXT");
    std::vector<int32_t> ids;
    std::istringstream stream(argv[2]);
    for (std::string field; std::getline(stream, field, ',');) {
        int id = integer(field);
        if (id < 0 || id >= vocab) throw std::invalid_argument("token ID outside vocabulary");
        ids.push_back(id);
    }
    if (ids.empty() || std::string(argv[2]).back() == ',' || steps <= 0 ||
        ids.size() + (export_hidden ? 0 : size_t(steps)) > size_t(context))
        throw std::invalid_argument("invalid ID list, step count or context length");

    Run run;
    if (export_hidden) run.hidden.resize(ids.size() * width);
    RKLLMParam p = rkllm_createDefaultParam();
    p.model_path = argv[1];
    p.max_context_len = context;
    p.max_new_tokens = steps;
    p.top_k = 1;
    p.top_p = 1.f;
    p.temperature = 0.f;
    p.repeat_penalty = 1.f;
    p.presence_penalty = p.frequency_penalty = 0.f;
    p.mirostat = 0;
    p.skip_special_token = false;
    p.is_async = false;
    LLMHandle handle = nullptr;
    const int init = rkllm_init(&handle, &p, callback);
    if (init || !handle) throw std::runtime_error("rkllm_init failed: " + std::to_string(init));
    RKLLMInput in{};
    in.input_type = RKLLM_INPUT_TOKEN;
    in.token_input = {ids.data(), ids.size()};
    RKLLMInferParam infer{};
    infer.mode = export_hidden ? RKLLM_INFER_GET_LAST_HIDDEN_LAYER : RKLLM_INFER_GENERATE;
    mark("ready");
    const int ret = rkllm_run(handle, &in, &infer, &run);
    rkllm_destroy(handle);
    std::fprintf(stderr, "RK_RESULT ret=%d tokens=%d waiting=%d hidden_rows=%zu\n",
                 ret, run.tokens, run.waiting, run.filled / width);
    if (ret || run.error) throw std::runtime_error("RKLLM inference or callback failed");
    if (export_hidden) {
        if (run.filled != run.hidden.size()) throw std::runtime_error("incomplete hidden-state sequence");
        std::ofstream file(argv[4], std::ios::binary);
        file.write(reinterpret_cast<const char *>(run.hidden.data()), run.filled * sizeof(float));
        file.close();
        if (!file) throw std::runtime_error("hidden-state file write failed");
    } else if (run.waiting || run.tokens == 0 || run.tokens > steps) {
        throw std::runtime_error("ambiguous RKLLM token count; exclude from timing");
    }
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "rk: %s\n", e.what());
    return 1;
}
