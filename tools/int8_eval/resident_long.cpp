// RK3576, one new token across all 24 layers. CPU and both NPU paths
// share the same paged source. Allocation and the common KV write are
// outside the attention timers. Native updates stay inside the timers.
#include "model/kv_attention.hpp"
#include "npu/attention.hpp"

#include <omp.h>
#include <sys/resource.h>
#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <vector>

int main() try {
    constexpr int layers=24, limit=16384, hidden=896, heads=2, reps=3;
    rlimit files{};
    if (getrlimit(RLIMIT_NOFILE,&files)==0 && files.rlim_cur<files.rlim_max) {
        files.rlim_cur=std::max(files.rlim_cur,std::min<rlim_t>(8192,files.rlim_max));
        if (setrlimit(RLIMIT_NOFILE,&files)!=0) throw std::runtime_error("fd limit");
    }
    omp_set_dynamic(0);
    kv::Cache cache(layers,limit,kv::Type::F32,true,true);
    attn_npu::Engine resident(true), reference(false);
    std::vector<float> query(layers*hidden), cpu(layers*hidden), repack(layers*hidden),
                       native(layers*hidden), scratch(heads*limit*7);
    std::mt19937 rng(127);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    int length=0;
    auto append=[&]() {
        cache.prepare(length,1);
        for(int l=0;l<layers;++l) {
            float k[128],v[128];
            for(int d=0;d<128;++d) {
                k[d]=2*dist(rng);
                v[d]=dist(rng);
            }
            cache.write(l,length,k,v);
        }
        ++length;
    };
    std::printf("target,length,rep,first,cpu_ms,repack_ms,resident_ms,"
                "repack_pack_workers_ms,repack_run_workers_ms,repack_softmax_workers_ms,"
                "resident_pack_workers_ms,resident_run_workers_ms,resident_softmax_workers_ms,"
                "repack_rows,resident_rows,kv_bytes,resident_bytes,qk,pv,cpu_max_abs,bitwise_equal\n");
    for (int target : {128,1024,4096,8192,16384}) {
        // Warm up at target-3. All three subsequent appends fit this width,
        // so no shape creation, tile growth or width promotion is timed.
        while(length<target-reps-1) append();
        for(int rep=-1;rep<reps;++rep) {
            append();
            for(float& x:query) x=2*dist(rng);
            reference.reset_metrics();
            resident.reset_metrics();
            double ms[3]{};
            for(int i=0;i<3;++i) {
                const int mode=(std::max(0,rep)+i)%3;
                Stopwatch timer;
                if (mode==0) {
                    for(int l=0;l<layers;++l) {
#pragma omp parallel for num_threads(2) schedule(static)
                        for(int h=0;h<heads;++h) {
                            const int off=l*hidden+h*448;
                            kv::attend(cache,l,length-1,h,query.data()+off,cpu.data()+off,
                                       7,true,false,scratch.data()+h*limit*7);
                        }
                    }
                } else {
                    auto& engine=mode==1 ? reference : resident;
                    auto& dst=mode==1 ? repack : native;
                    for(int l=0;l<layers;++l)
                        engine.run(cache,l,length-1,1,query.data()+l*hidden,dst.data()+l*hidden);
                }
                ms[mode]=timer.elapsed_ms();
            }
            if (std::memcmp(repack.data(),native.data(),native.size()*sizeof(float))!=0)
                throw std::runtime_error("resident output differs from full repack at "+std::to_string(length));
            double worst=0;
            for(size_t j=0;j<cpu.size();++j) {
                const double delta=std::abs(cpu[j]-native[j]);
                if (!(delta<0.003)) throw std::runtime_error("CPU mismatch at "+std::to_string(length));
                worst=std::max(worst,delta);
            }
            const auto r=reference.metrics(),s=resident.metrics();
            const uint64_t expected=layers*heads*((length+4095)/4096);
            if(r.qk!=expected || r.pv!=expected || s.qk!=expected || s.pv!=expected)
                throw std::runtime_error("unexpected NPU call count");
            if(rep<0) continue;
            if(s.packed_rows!=layers*heads)
                throw std::runtime_error("unexpected number of new KV rows at "+std::to_string(length));
            std::printf("%d,%d,%d,%s,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,"
                        "%" PRIu64 ",%" PRIu64 ",%zu,%zu,%" PRIu64 ",%" PRIu64 ",%.9g,1\n",
                        target,length,rep,rep==0?"cpu":rep==1?"repack":"resident",
                        ms[0],ms[1],ms[2],r.pack_ms,r.run_ms,r.softmax_ms,
                        s.pack_ms,s.run_ms,s.softmax_ms,uint64_t(r.packed_rows),uint64_t(s.packed_rows),
                        cache.bytes(),size_t(resident.resident_bytes()),uint64_t(s.qk),uint64_t(s.pv),worst);
            std::fflush(stdout);
        }
    }
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"resident_long: %s\n",e.what());
    return 1;
}
