// Matched attention kernels at long contexts, without the rest of the model.
#include "model/kv_attention.hpp"
#include "npu/attention.hpp"
#include <omp.h>
#include <cstdio>
#include <random>

int main() try {
    constexpr int layers=24, limit=16384, H=896;
    kv::Cache cache(layers,limit,kv::Type::F32,true,true);
    cache.ensure(limit);
    std::mt19937 rng(127);
    std::uniform_real_distribution<float> dist(-1,1);
    for(int l=0;l<layers;++l) for(int t=0;t<limit;++t) {
        float k[128],v[128];
        for(int d=0;d<128;++d) {
            k[d]=2*dist(rng);
            v[d]=dist(rng);
        }
        cache.write(l,t,k,v);
    }
    std::vector<float> q(64*H);
    for(auto& x:q) x=2*dist(rng);
    attn_npu::Engine engine;
    std::printf("length,m,layers,rep,cpu_ms,npu_ms,pack_workers_ms,run_workers_ms,softmax_workers_ms,qk,pv,max_abs\n");
    for(int n:{128,1024,4096,8192,16384}) for(int m:{1,64}) {
        // M=1 streams all 24 layers. M=64 tests one full chunk in one layer.
        const int nl=m==1?layers:1, threads=m==1?2:4;
        std::vector<float> cpu(nl*m*H),npu(nl*m*H),scratch(threads*n*7);
        for(int rep=-1;rep<3;++rep) {
            double a=0,b=0;
            engine.reset_metrics();
            for(int i=0;i<2;++i) {
                Stopwatch sw;
                if((i+rep+1)%2==0) {
                    for(int l=0;l<nl;++l) {
#pragma omp parallel for num_threads(threads) schedule(static)
                        for(int j=0;j<m*2;++j) {
                            int off=(j/2)*H+(j%2)*448;
                            kv::attend(cache,l,n-m+j/2,j%2,q.data()+off,
                                cpu.data()+l*m*H+off,7,true,false,
                                scratch.data()+omp_get_thread_num()*n*7);
                        }
                    }
                    a=sw.elapsed_ms();
                } else {
                    for(int l=0;l<nl;++l)
                        engine.run(cache,l,n-m,m,q.data(),npu.data()+l*m*H);
                    b=sw.elapsed_ms();
                }
            }
            double worst=0;
            for(size_t j=0;j<cpu.size();++j) {
                const double delta=std::abs(cpu[j]-npu[j]);
                if(!(delta<0.003)) throw std::runtime_error("attention mismatch");
                worst=std::max(worst,delta);
            }
            if(rep<0) continue;
            auto s=engine.metrics();
            const uint64_t expected=2*nl*((n+4095)/4096);
            if(s.qk!=expected || s.pv!=expected) throw std::runtime_error("missing matmuls");
            std::printf("%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%llu,%llu,%.8g\n",
                n,m,nl,rep,a,b,s.pack_ms,s.run_ms,s.softmax_ms,
                (unsigned long long)s.qk,(unsigned long long)s.pv,worst);
            std::fflush(stdout);
        }
    }
    return 0;
} catch(const std::exception& e) {
    std::fprintf(stderr,"attention_long: %s\n",e.what());
    return 1;
}
