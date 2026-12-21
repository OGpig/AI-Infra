// Single-engine RK3576 lab. Four requests arrive together. Each turn is
// one prefill chunk (a cache hit also consumes its turn) or one decode step.
#include "model/qwen.hpp"

#include <array>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

namespace {
using IDs = std::vector<int>;
using Prompts = std::array<IDs, 4>;
constexpr int input = 103, output = 8, cap = input + 128 - 1, chunk = 64;
constexpr int H = 896;
struct Plan { const char* label; bool rr, paged, share; int capacity; };
const std::array<Plan,6> plans{{
    {"flat_rr",   true,  false, false, cap},
    {"tight_rr",  true,  false, false, input + output - 1},
    {"page_rr",   true,  true,  false, cap},
    {"share_rr",  true,  true,  true,  cap},
    {"page_fcfs", false, true,  false, cap},
    {"share_fcfs",false, true,  true,  cap}
}};

struct Request {
    std::unique_ptr<kv::Cache> table;
    int pos = 0, hit = 0, computed = 0;
    double start = 0, service = 0;
    IDs generated;
    std::vector<double> when;
    // Non-cryptographic checksum of all hidden vectors used by the LM head.
    uint64_t checksum = 14695981039346656037ULL;
};

Prompts make_prompts(const IDs& x, int lcp) {
    Prompts out;
    for (int i = 0; i < 4; ++i) {
        out[i] = x;
        // Change the first unmatched ID, keeping every other input position fixed.
        out[i][lcp] = (x[lcp] + i) % 151936;
    }
    return out;
}

std::vector<float> embeddings(const uint16_t* table, const int* tokens, int n) {
    std::vector<float> dst(n * H);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < H; ++d)
            dst[i * H + d] = bf16_to_f32(table[size_t(tokens[i]) * H + d]);
    return dst;
}

template<class T> void emit(const std::vector<T>& v) {
    std::cout << "[";
    for (size_t i = 0; i < v.size(); ++i) std::cout << (i ? "," : "") << v[i];
    std::cout << "]";
}

void run(QwenCPU& model, const uint16_t* embed, const Prompts& ids,
         const Plan& plan, int lcp, int rep) {
    std::array<Request,4> req;
    std::unique_ptr<kv::Cache> anchor;
    size_t peak = 0;
    auto new_table = [&] {
        return std::make_unique<kv::Cache>(24, plan.capacity, kv::Type::F32, true, plan.paged);
    };
    Stopwatch wall;  // simultaneous arrival, before allocating the first request
    auto turn = [&](int i) {
        auto& r = req[i];
        const double start = wall.elapsed_ms();
        const bool prefill = r.pos < input;
        const int end = prefill ? std::min(r.pos + chunk, input) : r.pos + 1;
        if (!r.table) {
            r.start = start;
            r.table = new_table();
            if (anchor) {
                // This local index only publishes request 0's first chunk.
                // Compare actual IDs in order; no use of the workload's LCP label.
                int common = 0;
                while (common < chunk && ids[i][common] == ids[0][common]) ++common;
                r.hit = common / kv::Cache::page_size * kv::Cache::page_size;
                if (r.hit) r.table->share_prefix(*anchor, r.hit);
                r.pos = r.hit;
            }
        }
        const int m = end - r.pos;
        if (m) {
            const int* tokens = prefill ? ids[i].data() + r.pos : &r.generated.back();
            std::vector<float> hidden;
            model.step_batch(r.pos, m, embeddings(embed, tokens, m), hidden, 1, nullptr, r.table.get());
            r.pos = end;
            if (prefill) r.computed += m;
            if (plan.share && i == 0 && end == chunk) {
                anchor = new_table();
                anchor->share_prefix(*r.table, chunk);
            }
            if (r.pos >= input) {
                r.generated.push_back(model.greedy(hidden));
                r.when.push_back(wall.elapsed_ms());
                for (float f : hidden) {
                    uint32_t bits;
                    std::memcpy(&bits, &f, sizeof(bits));
                    r.checksum = (r.checksum ^ bits) * 1099511628211ULL;
                }
            }
        }
        std::vector<const kv::Cache*> live{anchor.get()};
        for (const auto& other : req) live.push_back(other.table.get());
        peak = std::max(peak, kv::Cache::unique_bytes(live));
        if (int(r.generated.size()) == output) r.table.reset();
        r.service += wall.elapsed_ms() - start;
    };
    // The same model is entered sequentially. No cross-request GEMM batching.
    if (plan.rr) {
        for (int tick = 0; tick < 2 + output - 1; ++tick)
            for (int i = 0; i < 4; ++i) turn(i);
    } else {
        for (int i = 0; i < 4; ++i)
            while (int(req[i].generated.size()) < output) turn(i);
    }
    anchor.reset();
    const double elapsed = wall.elapsed_ms();
    for (int i = 0; i < 4; ++i) {
        const auto& r = req[i];
        require(!r.table && r.computed + r.hit == input && int(r.when.size()) == output,
                "incomplete request");
        std::cout << std::fixed << std::setprecision(6)
                  << "{\"mode\":\"" << plan.label << "\",\"rep\":" << rep << ",\"lcp\":" << lcp
                  << ",\"request\":" << i << ",\"start_ms\":" << r.start << ",\"service_ms\":" << r.service
                  << ",\"hit\":" << r.hit << ",\"computed\":" << r.computed
                  << ",\"peak_bytes\":" << peak << ",\"elapsed_ms\":" << elapsed
                  << ",\"hidden_checksum\":\"" << r.checksum << "\",\"tokens\":";
        emit(r.generated);
        std::cout << ",\"token_ms\":";
        emit(r.when);
        std::cout << "}\n";
    }
    std::cout.flush();
    std::fprintf(stderr, "%s lcp=%d rep=%d elapsed=%.0fms peak=%.3fMiB hit=%d\n",
                 plan.label, lcp, rep, elapsed, peak / 1048576., req[1].hit);
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 4, "usage: paged_lab <model_dir> <w60.pack> <cases.json>");
    rlimit lim{};
    if (getrlimit(RLIMIT_NOFILE, &lim) == 0 && lim.rlim_cur < 8192) {
        lim.rlim_cur = std::min<rlim_t>(lim.rlim_max, 8192);
        require(setrlimit(RLIMIT_NOFILE, &lim) == 0, "file limit");
    }
    const fs::path dir(argv[1]);
    const J cases = load_json(argv[3]);
    IDs x;
    for (const auto& id : cases.at("long").arr) {
        require(id.as_int() >= 0 && id.as_int() < 151936, "bad input ID");
        x.push_back(id.as_int());
    }
    require(int(x.size()) == input, "lab requires the 103-token input");
    ModelConfig cfg;
    const J meta = load_json(dir / "config.json");
    require(meta.at("hidden_size").as_int() == H && meta.at("num_hidden_layers").as_int() == 24 &&
            meta.at("intermediate_size").as_int() == cfg.inner && meta.at("vocab_size").as_int() == cfg.vocab &&
            meta.at("num_attention_heads").as_int() == 14 && meta.at("num_key_value_heads").as_int() == 2 &&
            meta.at("max_position_embeddings").as_int() >= cap, "expected Qwen2.5-0.5B");
    cfg.max_pos = cap;
    cfg.eps = float(meta.at("rms_norm_eps").as_double());
    cfg.theta = float(meta.at("rope_theta").as_double());
    SafeTensors st(dir / "model.safetensors");
    const auto* embed = st.bf16("model.embed_tokens.weight");
    PackReader pack(argv[2]);
    require(pack.mixed() && pack.has("head.t37"), "expected w60 with head");
    Stats stats;
    QwenCPU model(st, cfg, KVMode::parse("gqa+neon+head+paged"));
    model.set_mode("npu-all", 4, &stats, "L0.q", 8, &pack, chunk, true, 4);
    model.set_scheduling(true, true, true);
    {
        kv::Cache warm(24, cap, kv::Type::F32, true, true);
        std::vector<float> h;
        model.step_batch(0, 1, embeddings(embed, x.data(), 1), h, 1, nullptr, &warm);
        model.greedy(h);
    }
    pack.discard_uploads();
    require(model.prefetch_embed(), "embedding lock failed");
    model.set_topk(256);
    for (int r = 0; r < 3; ++r) {
        const auto prompts = make_prompts(x, 64);
        for (int i = 0; i < 6; ++i) {
            const int j = r == 0 ? i : r == 1 ? 5-i : (i+3)%6;
            run(model, embed, prompts, plans[j], 64, r);
        }
    }
    for (int lcp : {0, 63, 65}) {
        const auto prompts = make_prompts(x, lcp);
        for (int i : {2, 3}) run(model, embed, prompts, plans[i], lcp, 0);
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "lab: %s\n", e.what());
    return 1;
}
