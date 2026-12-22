#include "model/qwen.hpp"
#include <array>
#include <deque>
#include <iomanip>
#include <iostream>
#include <sys/resource.h>

using IDs = std::vector<int>;
#include "long_load.hpp"
#include <fstream>
static long metric(const char* path) {
    long x = -1;
    std::ifstream(path) >> x;
    return x;
}
constexpr int H = 896, cap = 8208, chunk = 64;
static std::vector<float> embeddings(const uint16_t* table, const int* tokens, int n) {
    std::vector<float> dst(n * H);
    for (int i = 0; i < n; ++i)
        for (int d = 0; d < H; ++d)
            dst[i * H + d] = bf16_to_f32(table[size_t(tokens[i]) * H + d]);
    return dst;
}

int main(int argc, char** argv) try {
    require(argc==4, "long_model MODEL W60 CASES");
    rlimit lim{};
    require(getrlimit(RLIMIT_NOFILE,&lim)==0, "getrlimit");
    lim.rlim_cur = std::min<rlim_t>(lim.rlim_max,8192);
    require(setrlimit(RLIMIT_NOFILE,&lim)==0, "NPU file limit");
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
    LongLoad load;
    // Reuse only prefix rows. Each measured continuation is overwritten before
    // the next run. The following M64 prefill also overwrites those positions.
    kv::Cache table(24, cap, kv::Type::F32, true, true);
    IDs prompt;
    for (int i=0; i<8192; ++i) prompt.push_back(i < 24 ? x[i] : x[24+(i-24)%64]);
    int pos = 0;
    std::vector<float> h;
    double pre_ms=0;
    std::cout << std::fixed << std::setprecision(6);
    for (int length : {128,256,512,1024,2048,4096,6144,8192}) {
        load.set(0);
        for (;pos < length;pos+=chunk) {
            Stopwatch step;
            model.step_batch(pos,chunk,embeddings(embed,prompt.data()+pos,chunk),h,1,nullptr,&table);
            pre_ms+=step.elapsed_ms();
            if ((pos+chunk)%512==0)
                std::fprintf(stderr,"prefilled %d in %.1f s\n",pos+chunk,pre_ms/1000.);
        }
        const int first=model.greedy(h);
        const size_t payload=table.bytes();
        IDs ref;
        // Same five greedy transitions from each prefix. Pre-touch the tail
        // page to eliminate allocation from all three conditions.
        table.ensure(length+5);
        for (int rep=0;rep<3;++rep) for (int k=0;k<3;++k) {
            const int mode=(rep+k)%3;
            load.set(mode);
            IDs tokens{first};
            rusage start{},stop{};
            getrusage(RUSAGE_SELF,&start);
            const auto bytes0=load.bytes();
            const double a0=stats.cpu_attn_ms;
            Stopwatch sw;
            double head=0;
            std::array<double,5> times{},att{};
            for (int i=0;i<5;++i) {
                const double a=stats.cpu_attn_ms;
                Stopwatch one;
                std::vector<float> hidden;
                model.step_batch(length+i,1,embeddings(embed,&tokens.back(),1),hidden,2,nullptr,&table);
                Stopwatch greedy;
                tokens.push_back(model.greedy(hidden));
                head+=greedy.elapsed_ms();
                times[i]=one.elapsed_ms();
                att[i]=stats.cpu_attn_ms-a;
            }
            const double elapsed=sw.elapsed_ms();
            const auto logical=load.bytes()-bytes0;
            getrusage(RUSAGE_SELF,&stop);
            if (ref.empty()) ref=tokens;
            require(tokens==ref,"greedy output changed with contention");
            std::cout<<"{\"length\":"<<length<<",\"rep\":"<<rep<<",\"mode\":"<<mode
                     <<",\"prefix_bytes\":"<<payload<<",\"prefill_ms\":"<<pre_ms
                     <<",\"step_ms\":"<<elapsed/5<<",\"att_ms\":"<<(stats.cpu_attn_ms-a0)/5
                     <<",\"head_ms\":"<<head/5<<",\"load_bytes\":"<<logical
                     <<",\"majflt\":"<<stop.ru_majflt-start.ru_majflt
                     <<",\"minflt\":"<<stop.ru_minflt-start.ru_minflt
                     <<",\"cpu_khz\":"<<metric("/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq")
                     <<",\"npu_hz\":"<<metric("/sys/class/devfreq/27700000.npu/cur_freq")
                     <<",\"ddr_clk\":"<<metric("/sys/kernel/debug/clk/scmi_clk_ddr/clk_rate")
                     <<",\"temp\":"<<metric("/sys/class/thermal/thermal_zone0/temp");
            auto emit=[](const char* key,const auto& v){
                std::cout<<",\""<<key<<"\":[";
                for(size_t j=0;j<v.size();++j) std::cout<<(j?",":"")<<v[j];
                std::cout<<"]";
            };
            emit("tokens",tokens);emit("steps",times);emit("attention",att);
            std::cout<<"}\n"<<std::flush;
            std::fprintf(stderr,"T=%d rep=%d mode=%d step=%.2f att=%.2f ms\n",
                         length,rep,mode,elapsed/5,(stats.cpu_attn_ms-a0)/5);
        }
    }
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr,"long_model: %s\n",e.what());
    return 1;
}
