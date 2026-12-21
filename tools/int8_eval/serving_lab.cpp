// Qwen2.5-0.5B / RK3576: single-engine serving experiment, fixed ID workloads.
// Never call the same engine concurrently. Only independent Decode rows are coalesced.
#include "model/qwen.hpp"
#include <array>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

using IDs = std::vector<int>;
using Table = std::unique_ptr<kv::Cache>;
constexpr int H = 896, cap = 230;
static std::vector<float> embeddings(const uint16_t* table, const int* tokens, int n) {
    std::vector<float> dst(n * H);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < H; ++d)
            dst[i * H + d] = bf16_to_f32(table[size_t(tokens[i]) * H + d]);
    return dst;
}

#include "serving_eviction.hpp"

struct Plan {
    std::string name;
    int width = 4;
    std::string policy = "sweep";  // sweep, fair (one prefill slice), strict
    int page = 16, budget = 64;
    std::string reuse = "whole";  // whole page, cow, copy, none
};

struct Request {
    IDs prompt, output;
    Table table;
    int arrival, goal, pos = 0, hit = 0, reserved = 0;
    double start = -1;
    std::vector<double> marks;
    uint64_t digest = 14695981039346656037ULL;
};

template<typename List> void emit(const List& list) {
    std::cout << '[';
    for (size_t i = 0; i < list.size(); ++i) std::cout << (i ? "," : "") << list[i];
    std::cout << ']';
}

static void run(QwenCPU& model, const uint16_t* embed, const IDs& base, const std::string& suite,
                int chunk, const Plan& p, int rep) {
    // Known output budgets are hard limits. One token is produced directly by prefill.
    const bool dynamic = suite == "arrival" || suite == "pool" || suite == "tune" || suite == "eos";
    const int lcp = suite == "page" || suite == "cow" ? 63 : 64;
    const int n = dynamic ? 6 : 4;
    const int arrivals[] = {0, 250, 600, 1100, 1750, 2400};
    const int goals[] = {16, 8, 12, 8, 12, 8};
    std::vector<Request> req(n);
    for (int i = 0; i < n; ++i) {
        auto& r = req[i];
        r.prompt = base;
        r.prompt[lcp] = (r.prompt[lcp] + i) % 151936;
        if (dynamic) r.prompt.resize(103 - 12 * (i % 3));
        r.arrival = dynamic ? arrivals[i] : 0;
        r.goal = dynamic ? goals[i] : suite == "long" ? (i == 1 ? 128 : 32) : 12;
    }
    kv::Cache::Pool pool(24, kv::Type::F32, p.page, p.budget);
    auto fresh = [&] {return std::make_unique<kv::Cache>(24,cap,kv::Type::F32,true,true,p.page,&pool);};
    const auto t0 = model.trunk_runs(), h0 = model.head_runs(), r0 = model.trunk_rows();
    int reserve = 0, finished = 0, pending = 0, stalls = 0, pre_rows = 0, pre_calls = 0;
    int max_live = 0;
    std::array<int,4> batches{};
    double trunk_ms = 0, head_ms = 0;
    uint64_t decode_runs = 0, decode_rows = 0;
    Table anchor;
    std::deque<int> prefill;
    Stopwatch wall;
    auto pages = [&](int x) {return (x + p.page - 1) / p.page;};
    auto publish = [&](Request& r, const float* h) {
        std::vector<float> v(h, h + H);
        Stopwatch sw;
        r.output.push_back(model.greedy(v));
        head_ms += sw.elapsed_ms();
        r.marks.push_back(wall.elapsed_ms());
        for (float f : v) {
            uint32_t b;
            std::memcpy(&b, &f, sizeof(b));
            r.digest = (r.digest ^ b) * 1099511628211ULL;
        }
        const bool eos = r.output.back() == Tokenizer::IM_END || r.output.back() == Tokenizer::ENDOFTEXT;
        if (int(r.output.size()) == r.goal || (suite == "eos" && eos)) {
            reserve -= r.reserved;
            r.table.reset();
            ++finished;
        }
    };
    // A cold prefix is always paid for in the measured interval. Its first
    // 64 positions are pinned once; subsequent lookup compares actual token IDs.
    auto& a = req.front();
    a.start = wall.elapsed_ms();
    a.table = fresh();
    for (int pos = 0; pos < 64; pos += chunk) {
        std::vector<float> h;
        model.step_batch(pos, chunk, embeddings(embed, a.prompt.data()+pos, chunk),
                         h, 1, nullptr, a.table.get());
        pre_rows += chunk;
        ++pre_calls;
    }
    a.pos = 64;
    anchor = fresh();
    anchor->share_prefix(*a.table, 64);
    reserve = pages(64);
    auto admit = [&] {
        while (pending < n && req[pending].arrival <= wall.elapsed_ms()) {
            auto& q = req[pending];
            int common = 0;
            if (pending && p.reuse != "none")
                while (common < 64 && q.prompt[common] == a.prompt[common]) ++common;
            const int hit = p.reuse == "whole" ? common / p.page * p.page : common;
            // A partially reused tail must have room to detach. Admission
            // reserves credits, not slabs, so a live request can always finish.
            const int shared = pending == 0 ? pages(64) : p.reuse == "copy" ? 0 : hit / p.page;
            const int need = pages(int(q.prompt.size()) + q.goal - 1) - shared;
            if (reserve + need > p.budget) { ++stalls; break; }
            if (pending) {
                q.start = wall.elapsed_ms();
                q.table = fresh();
                if (hit) {
                    if (p.reuse == "copy") q.table->copy_prefix(*anchor, hit);
                    else if (p.reuse == "cow") q.table->fork_prefix(*anchor, hit);
                    else q.table->share_prefix(*anchor, hit);
                }
                q.pos = q.hit = hit;
            }
            q.reserved = need;
            reserve += need;
            prefill.push_back(pending++);
            max_live = std::max(max_live, pending - finished);
        }
    };
    while (finished < n) {
        admit();
        IDs ready;
        for (int i = 0; i < pending; ++i)
            if (req[i].table && !req[i].output.empty()) ready.push_back(i);
        if (ready.empty() && prefill.empty()) {
            require(pending < n && wall.elapsed_ms() < req[pending].arrival,
                    "impossible admission");
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        // Rebuild the decode set on every iteration, including after completions.
        for (int begin = 0; begin < int(ready.size()); begin += p.width) {
            const int m = std::min(p.width, int(ready.size()) - begin);
            IDs ids;
            std::vector<QwenCPU::DecodeRow> rows;
            for (int j = 0; j < m; ++j) {
                auto& r = req[ready[begin+j]];
                ids.push_back(r.output.back());
                rows.push_back({r.table.get(),r.pos});
            }
            const auto before = model.trunk_runs(), before_rows = model.trunk_rows();
            Stopwatch sw;
            std::vector<float> hidden, all(m * H);
            model.step_batch(0, m, embeddings(embed, ids.data(), m), hidden, 1,
                             all.data(), nullptr, &rows);
            trunk_ms += sw.elapsed_ms();
            decode_runs += model.trunk_runs() - before;
            decode_rows += model.trunk_rows() - before_rows;
            ++batches[m-1];
            for (int j = 0; j < m; ++j) {
                auto& r = req[ready[begin+j]];
                ++r.pos;
                publish(r, all.data() + j*H);
            }
        }
        int quota = int(prefill.size());
        if (p.policy != "sweep") quota = std::min(1, quota);
        if (p.policy == "strict" && !ready.empty()) quota = 0;
        while (quota-- > 0) {
            int i = prefill.front();
            prefill.pop_front();
            auto& r = req[i];
            int m = std::min(chunk, int(r.prompt.size()) - r.pos);
            std::vector<float> h;
            model.step_batch(r.pos, m, embeddings(embed, r.prompt.data()+r.pos, m),
                             h, 1, nullptr, r.table.get());
            r.pos += m;
            pre_rows += m;
            ++pre_calls;
            if (r.pos == int(r.prompt.size())) publish(r, h.data());
            else prefill.push_back(i);
        }
    }
    anchor.reset();
    const double elapsed = wall.elapsed_ms();
    require(pool.live() == 0 && reserve == pages(64), "leaked KV pages or credits");
    std::cout << std::fixed << std::setprecision(5)
              << "{\"suite\":\"" << suite << "\",\"mode\":\"" << p.name << "\",\"rep\":" << rep
              << ",\"width\":" << p.width << ",\"policy\":\"" << p.policy << "\",\"page\":" << p.page
              << ",\"reuse\":\"" << p.reuse << "\",\"budget\":" << p.budget << ",\"chunk\":" << chunk
              << ",\"peak\":" << pool.peak() << ",\"allocated\":" << pool.allocated()
              << ",\"deferred\":" << stalls << ",\"max_live\":" << max_live << ",\"lcp\":" << lcp
              << ",\"ms\":" << elapsed << ",\"pre_rows\":" << pre_rows << ",\"pre_calls\":" << pre_calls
              << ",\"runs\":" << model.trunk_runs()-t0 << ",\"rows\":" << model.trunk_rows()-r0
              << ",\"head_runs\":" << model.head_runs()-h0 << ",\"decode_runs\":" << decode_runs
              << ",\"decode_rows\":" << decode_rows << ",\"decode_trunk_ms\":" << trunk_ms
              << ",\"head_ms\":" << head_ms << ",\"batches\":";
    emit(batches);
    std::cout << ",\"requests\":[";
    for (int i = 0; i < n; ++i) {
        auto& r = req[i];
        std::cout << (i ? "," : "") << "{\"arrival\":" << r.arrival << ",\"start\":" << r.start
                  << ",\"input\":" << r.prompt.size() << ",\"hit\":" << r.hit
                  << ",\"digest\":\"" << r.digest << "\",\"tokens\":";
        emit(r.output);
        std::cout << ",\"marks\":";
        emit(r.marks);
        std::cout << "}";
    }
    std::cout << "]}\n" << std::flush;
    std::fprintf(stderr,"%s %s r%d %.0fms decode %.0fms peak %d batches %d/%d/%d/%d\n",
                 suite.c_str(), p.name.c_str(), rep, elapsed, trunk_ms, pool.peak(),
                 batches[0], batches[1], batches[2], batches[3]);
}

int main(int argc, char** argv) try {
    require(argc == 7, "usage: serving_lab <model_dir> <w60.pack> <cases.json> <suite> <chunk> <rounds>");
    rlimit lim{};
    if (getrlimit(RLIMIT_NOFILE, &lim) == 0 && lim.rlim_cur < 8192) {
        lim.rlim_cur = std::min<rlim_t>(lim.rlim_max, 8192);
        require(setrlimit(RLIMIT_NOFILE, &lim) == 0, "file limit");
    }
    const std::string suite(argv[4]);
    const int chunk = std::stoi(argv[5]), rounds = std::stoi(argv[6]);
    require((chunk==16 || chunk==32 || chunk==64) && rounds > 0, "bad chunk or repeat count");
    const fs::path dir(argv[1]);
    const J cases = load_json(argv[3]);
    IDs x;
    for (const auto& id : cases.at("long").arr) {
        require(id.as_int() >= 0 && id.as_int() < 151936, "bad input ID");
        x.push_back(id.as_int());
    }
    require(x.size() == 103, "lab requires the 103-token input");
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
    model.enable_serving();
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
    std::vector<Plan> plans;
    if (suite == "batch") plans = {{"m1",1},{"m2",2},{"m4",4}};
    else if (suite == "priority") plans = {{"sweep"},{"fair",4,"fair"},{"strict",4,"strict"}};
    else if (suite == "chunk") plans = {{"fair",4,"fair"}};
    else if (suite == "arrival" || suite == "eos")
        plans = {{"single",1,"fair"},{"sweep"},{"fair",4,"fair"},{"strict",4,"strict"}};
    else if (suite == "tune") plans = {{"m2",2,"fair"},{"m4",4,"fair"}};
    else if (suite == "long") plans = {{"m1",1},{"m2",2},{"m4",4}};
    else if (suite == "page" || suite == "aligned")
        for (int size : {8,16,32,64}) plans.push_back({"p"+std::to_string(size),4,"sweep",size});
    else if (suite == "pool")
        for (int limit : {16,24,32}) plans.push_back({"b"+std::to_string(limit),4,"fair",16,limit});
    else if (suite == "cow")
        for (const char* how : {"none","whole","copy","cow"}) plans.push_back({how,4,"sweep",16,64,how});
    else require(suite=="eviction" && chunk==32, "unknown suite or wrong eviction chunk");
    // Warm each shared-weight decode context before starting the stopwatch.
    for (int m : {2,4}) {
        kv::Cache tmp(24,cap,kv::Type::F32,true,true);
        std::vector<float> h;
        model.step_batch(0,m,embeddings(embed,x.data(),m),h,1,nullptr,&tmp);
    }
    for (int rep = 0; rep < rounds; ++rep) {
        if (suite=="eviction") eviction_lab(model,embed,x,rep);
        const int count = int(plans.size());
        for (int i = 0; i < count; ++i) {
            const int j = rep%3==0 ? i : rep%3==1 ? count-i-1 : (i+count/2)%count;
            run(model,embed,x,suite,chunk,plans[j],rep);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"serving_lab: %s\n", e.what());
    return 1;
}
