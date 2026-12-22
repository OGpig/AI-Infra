// Isolate the same FP32 paged NEON attention loop used by long_model.
// Full and hot K/V are exactly equal. Only addresses vary. No RKNN dependency.
#include "model/kv_attention.hpp"
#include "long_pmu.hpp"
#include "long_load.hpp"
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <omp.h>
#include <string>
using Clock = std::chrono::steady_clock;
constexpr int layers=4, limit=32768;
struct View {
    const kv::Cache& kv;
    int mask;
    const float* read(int l,int t,int h,bool value,float* tmp) const {
        return kv.read(l,t & mask,h,value,tmp);
    }
};
static long metric(const char* path) {
    long x=-1;
    std::ifstream(path)>>x;
    return x;
}
struct alignas(64) Worker {
    LongPmu::Sample pmu{};
    std::vector<float> scratch;
};
struct alignas(64) Task {
    float query[448], out[448];
};
// Keep all 64 FP32 loads alive with independent NEON adds. Same layout,
// traversal and number of K/V bytes as one call to the attention kernel.
static void scan(const View& src, int l,int n,int h,float* out) {
    auto a=vdupq_n_f32(0),b=a,c=a,d=a;
    for (int v=0;v<2;++v) for (int t=0;t<n;++t) {
        float tmp[64];
        const float* x=src.read(l,t,h,v,tmp);
        for (int j=0;j<64;j+=16) {
            a=vaddq_f32(a,vld1q_f32(x+j));
            b=vaddq_f32(b,vld1q_f32(x+j+4));
            c=vaddq_f32(c,vld1q_f32(x+j+8));
            d=vaddq_f32(d,vld1q_f32(x+j+12));
        }
    }
    out[0]=vaddvq_f32(vaddq_f32(vaddq_f32(a,b),vaddq_f32(c,d)));
}

struct Lab {
    kv::Cache cache{layers,limit,kv::Type::F32,true,true};
    LongLoad load;
    Task tasks[2*layers]{};
    Worker work[4];
    Lab() {
        cache.ensure(limit);
        for(int l=0;l<layers;++l) for(int t=0;t<limit;++t) {
            float k[128],v[128];
            for(int d=0;d<128;++d) {
                k[d]=((l*11+(t%16)*31+d*37)%71-35)*.012f;
                v[d]=((l*17+(t%16)*13+d*43)%89-44)*.013f;
            }
            cache.write(l,t,k,v);
        }
        for(int j=0;j<2*layers;++j)
            for(int d=0;d<448;++d) tasks[j].query[d]=((d*47+11*j)%101-50)*.012f;
        for(auto& w:work) w.scratch.resize(limit*7);
    }
    void measure(int n, int threads, int group, int hot, int pressure, int rep, bool separate=false) {
        const int loops=std::max(1,(group==7 ? 16384 : group==1 ? 32768 : 65536)/n);
        const View view{cache,hot?15:limit-1};
        Clock::time_point begin,end;
        uint64_t load_a=0,load_b=0;
#pragma omp parallel num_threads(threads)
        {
            const int tid=omp_get_thread_num();
            if(omp_get_num_threads()!=threads || sched_getcpu()<4 || sched_getcpu()>7) std::abort();
            LongPmu pmu;
            auto run=[&](){
                asm volatile("" ::: "memory");
                for(int j=tid;j<2*layers;j+=threads) {
                    auto& task=tasks[j];
                    if(!group) scan(view,j/2,n,j%2,task.out);
                    else if(separate) {
                        // Same seven Q heads, but visit K and V once per Q.
                        for(int i=0;i<7;++i)
                            kv::attention_detail::run<1,true,false>(view,j/2,n-1,j%2,
                                task.query+64*i,task.out+64*i,work[tid].scratch.data());
                    } else if(group==1)
                        kv::attention_detail::run<1,true,false>(view,j/2,n-1,j%2,task.query,task.out,work[tid].scratch.data());
                    else kv::attention_detail::run<7,true,false>(view,j/2,n-1,j%2,task.query,task.out,work[tid].scratch.data());
                }
                asm volatile("" ::: "memory");
            };
            run();
#pragma omp barrier
#pragma omp master
            {
                load_a=load.bytes();
                begin=Clock::now();
            }
#pragma omp barrier
            pmu.start();
            for(int iter=0;iter<loops;++iter) run();
            work[tid].pmu=pmu.stop();
#pragma omp barrier
#pragma omp master
            {
                end=Clock::now();
                load_b=load.bytes();
            }
        }
        const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(end-begin).count();
        uint64_t sum=14695981039346656037ULL;
        for(auto& task:tasks) for(int i=0;i<(group?64*group:1);++i) {
            uint32_t u;
            std::memcpy(&u,&task.out[i],4);
            sum=(sum^u)*1099511628211ULL;
        }
        std::cout<<"{\"length\":"<<n<<",\"threads\":"<<threads<<",\"group\":"<<group
                 <<",\"hot\":"<<hot<<",\"mode\":"<<pressure<<",\"rep\":"<<rep
                 <<",\"passes\":"<<(separate?7:1)
                 <<",\"loops\":"<<loops<<",\"ns\":"<<ns<<",\"kv_bytes\":"<<uint64_t(layers)*1024*n*loops
                 <<",\"load_bytes\":"<<load_b-load_a<<",\"checksum\":\""<<sum<<"\""
                 <<",\"cpu_khz\":"<<metric("/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq")
                 <<",\"ddr_clk\":"<<metric("/sys/kernel/debug/clk/scmi_clk_ddr/clk_rate")
                 <<",\"temp\":"<<metric("/sys/class/thermal/thermal_zone0/temp")<<",\"pmu\":[";
        for(int t=0;t<threads;++t) {
            std::cout<<(t?",[":"[");
            for(int i=0;i<7;++i) std::cout<<(i?",":"")<<work[t].pmu[i];
            std::cout<<"]";
        }
        std::cout<<"]}\n"<<std::flush;
    }
};

int main(int argc,char** argv) {
    omp_set_dynamic(0);
    const std::string suite=argc>1?argv[1]:"probe";
    Lab lab;
    if (suite=="reuse") {
        for(int rep=0;rep<5;++rep) for(int k=0;k<3;++k) {
            const int mode=(k+rep)%3;
            lab.load.set(mode);
            for(int n : {128,512,2048,8192,32768})
                for(int j=0;j<4;++j) {
                    int order=(rep+j)%4;
                    lab.measure(n,2,7,order/2,mode,rep,order%2);
                }
            std::fprintf(stderr,"reuse rep=%d mode=%d\n",rep,mode);
        }
        return 0;
    }
    if (suite=="probe") {
        for(int h : {0,1}) lab.measure(1024,2,7,h,0,0);
        return 0;
    }
    if (suite!="full" && suite!="clock") return 2;
    const bool full=suite=="full";
    for(int rep=0;rep<3;++rep) {
        for(int k=0;k<(full?3:1);++k) {
            int mode=full?(rep+k)%3:0;
            lab.load.set(mode);
            for(int index=0;index<9;++index) {
                int n=128<<(rep%2?8-index:index);
                if(!full && n!=128 && n!=8192 && n!=32768) continue;
                if(mode && n!=128 && n!=2048 && n!=8192 && n!=32768) continue;
                for(int group : {0,1,7}) {
                    for(int h=0;h<2;++h) lab.measure(n,2,group,(rep+h)%2,mode,rep);
                    if(n==128 || n==8192 || n==32768) {
                        lab.measure(n,1,group,0,mode,rep);
                        lab.measure(n,4,group,0,mode,rep);
                    }
                }
            }
            std::fprintf(stderr,"rep=%d pressure=%d finished\n",rep,mode);
        }
    }
}
