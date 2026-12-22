#pragma once
#include "../model/kv_cache.hpp"
#include "../base/profiling.hpp"
#include "rknn_matmul_api.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace attn_npu {
struct Metrics {
    uint64_t qk=0,pv=0;
    uint64_t packed_rows=0,migrated_bytes=0,synced_bytes=0;
    double pack_ms=0,run_ms=0,softmax_ms=0;
    void add(const Metrics& b) {
        qk+=b.qk; pv+=b.pv;
        packed_rows+=b.packed_rows;
        migrated_bytes+=b.migrated_bytes;
        synced_bytes+=b.synced_bytes;
        pack_ms+=b.pack_ms; run_ms+=b.run_ms; softmax_ms+=b.softmax_ms;
    }
};

#if defined(__aarch64__)
inline void checked(int rc,const char* what) {
    if (rc) throw std::runtime_error(std::string("attention ")+what+" failed: "+std::to_string(rc));
}

// These buffers outlive individual M/W matmul contexts, including LRU eviction.
struct Native {
    rknn_tensor_mem* mem;
    explicit Native(size_t bytes)
        :mem(rknn_create_mem2(0,bytes,RKNN_MEM_FLAG_ALLOC_NO_CONTEXT)) {
        if (!mem) throw std::runtime_error("resident KV allocation failed");
        std::memset(mem->virt_addr,0,bytes);
    }
    Native(const Native&)=delete;
    Native& operator=(const Native&)=delete;
    ~Native() { rknn_destroy_mem(0,mem); }
    float16_t* data() const { return static_cast<float16_t*>(mem->virt_addr); }
};
struct Tile {
    std::shared_ptr<Native> k,v;
    int width=0, written=0;
    // Width changes move packed bytes without decoding the source KV again.
    // K has a width-independent stride. V has four width-dependent groups.
    void resize(int w,int keep,Metrics& stats) {
        if (width==w) return;
        auto keys=std::make_shared<Native>(w*128);
        auto values=std::make_shared<Native>(w*128);
        if (keep) {
            int copy=std::min(w,width);
            std::memcpy(keys->data(),k->data(),copy*128);
            for (int g=0;g<4;++g)
                std::memcpy(values->data()+g*w*16,v->data()+g*width*16,copy*32);
            stats.migrated_bytes+=copy*256;
        }
        k=std::move(keys);
        v=std::move(values);
        width=w;
        written=keep?std::min(written,w):0;
    }
    // A shorter replay can leave nonzero or even overflowing FP16 values
    // behind the new causal end. Masking P alone cannot suppress 0 * Inf.
    void truncate(int used) {
        for(int t=used;t<written;++t) {
            auto* key=k->data()+(t/16)*1024+(t%16)*32;
            std::fill_n(key,32,float16_t(0));
            std::fill_n(key+512,32,float16_t(0));
            auto* base=v->data()+(t/32)*512+t%32;
            for(int d=0;d<64;++d)
                base[(d/16)*width*16+(d%16)*32]=float16_t(0);
        }
        written=used;
    }
};
struct History {
    int valid=0;
    std::vector<Tile> tiles[2];
};

// Each instance belongs to one core and one static shape, A/C row-major.
// RK3576 FP16 native B = [N/16,K/32,16,32]. Avoid runtime layout conversion.
struct Matmul {
    rknn_matmul_ctx ctx{};
    rknn_tensor_mem *a=nullptr,*b=nullptr,*c=nullptr;
    bool ready=false;
    rknn_matmul_tensor_attr attr_b{};
    std::shared_ptr<Native> bound;
    Matmul()=default;
    Matmul(const Matmul&)=delete;
    Matmul& operator=(const Matmul&)=delete;
    ~Matmul() {
        if (!ready) return;
        for (auto* mem:{a,b,c}) if (mem) rknn_destroy_mem(ctx,mem);
        rknn_matmul_destroy(ctx);
    }
    void init(int m,int k,int n,int head,bool resident) {
        rknn_matmul_info info{};
        info.M=m; info.K=k; info.N=n;
        info.type=RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
        info.B_layout=RKNN_MM_LAYOUT_NATIVE;
        rknn_matmul_io_attr io{};
        checked(rknn_matmul_create(&ctx,&info,&io),"create");
        ready=true;
        if (io.A.size<size_t(2*m*k) || io.C.size<size_t(4*m*n) ||
            io.B.size!=size_t(2*k*n) || io.B.n_dims!=4 ||
            io.B.dims[2]!=16 || io.B.dims[3]!=32)
            throw std::runtime_error("unexpected RK3576 FP16 matmul layout");
        checked(rknn_matmul_set_core_mask(ctx,head?RKNN_NPU_CORE_1:RKNN_NPU_CORE_0),"core mask");
        a=rknn_create_mem(ctx,io.A.size);
        attr_b=io.B;
        if(!resident) b=rknn_create_mem(ctx,io.B.size);
        c=rknn_create_mem(ctx,io.C.size);
        if (!a || (!resident && !b) || !c) throw std::runtime_error("attention buffers unavailable");
        checked(rknn_matmul_set_io_mem(ctx,a,&io.A),"bind A");
        if(b) checked(rknn_matmul_set_io_mem(ctx,b,&io.B),"bind B");
        checked(rknn_matmul_set_io_mem(ctx,c,&io.C),"bind C");
    }
    float16_t* A() { return static_cast<float16_t*>(a->virt_addr); }
    float16_t* B() { return static_cast<float16_t*>(b->virt_addr); }
    void bind(const std::shared_ptr<Native>& buffer) {
        if (buffer==bound) return;
        checked(rknn_matmul_set_io_mem(ctx,buffer->mem,&attr_b),"bind resident KV");
        bound=buffer;
    }
    const float* execute(bool dirty) {
        checked(rknn_mem_sync(ctx,a,RKNN_MEMORY_SYNC_TO_DEVICE),"sync A");
        if(dirty) checked(rknn_mem_sync(ctx,b?b:bound->mem,RKNN_MEMORY_SYNC_TO_DEVICE),"sync B");
        checked(rknn_matmul_run(ctx),"matmul");
        checked(rknn_mem_sync(ctx,c,RKNN_MEMORY_SYNC_FROM_DEVICE),"sync C");
        return static_cast<const float*>(c->virt_addr);
    }
};
struct Pair {
    Matmul qk,pv;
    uint64_t last_used=0;
};

// The softmax argument is nonpositive. Reduce x = k*ln(2) + r with
// |r| <= ln(2)/2, use the degree-7 Taylor series, then apply 2^k.
// Values below -80 contribute less than 8e-31 in a 32768-token row.
inline float32x4_t exp_neg(float32x4_t x) {
    x=vmaxq_f32(x,vdupq_n_f32(-80.f));
    const auto k=vrndnq_f32(vmulq_n_f32(x,1.44269504089f));
    auto r=vfmsq_n_f32(x,k,0.693145751953125f);
    r=vfmsq_n_f32(r,k,1.42860676533e-6f);
    auto p=vdupq_n_f32(1.f/5040);
    for(float c : {1.f/720,1.f/120,1.f/24,1.f/6,0.5f,1.f,1.f})
        p=vfmaq_f32(vdupq_n_f32(c),r,p);
    const auto bits=vshlq_n_s32(vaddq_s32(vcvtq_s32_f32(k),vdupq_n_s32(127)),23);
    return vmulq_f32(p,vreinterpretq_f32_s32(bits));
}

inline float row_max(const float* src,int n) {
    int t=0;
    auto v=vdupq_n_f32(-std::numeric_limits<float>::infinity());
    for(;t+4<=n;t+=4) v=vmaxq_f32(v,vld1q_f32(src+t));
    float hi=vmaxvq_f32(v);
    for(;t<n;++t) hi=std::max(hi,src[t]);
    return hi*0.125f;
}

inline float weights(const float* src,int n,float peak,float16_t* dst) {
    int t=0;
    auto acc=vdupq_n_f32(0.f);
    for(;t+4<=n;t+=4) {
        const auto w=exp_neg(vfmaq_n_f32(vdupq_n_f32(-peak),vld1q_f32(src+t),0.125f));
        acc=vaddq_f32(acc,w);
        vst1_f16(dst+t,vcvt_f16_f32(w));
    }
    float total=vaddvq_f32(acc);
    for(;t<n;++t) {
        const float w=std::exp(src[t]*0.125f-peak);
        total+=w;
        dst[t]=float16_t(w);
    }
    return total;
}

inline void half32(float16_t* dst,const float* src) {
    for(int i=0;i<32;i+=4) vst1_f16(dst+i,vcvt_f16_f32(vld1q_f32(src+i)));
}

// Transpose four [1,64] V rows while converting to native FP16 packed B.
inline void pack_v(float16_t* dst,const float* const* rows,int width,int t) {
    for(int d=0;d<64;d+=4) {
        const auto x=vtrnq_f32(vld1q_f32(rows[0]+d),vld1q_f32(rows[1]+d));
        const auto y=vtrnq_f32(vld1q_f32(rows[2]+d),vld1q_f32(rows[3]+d));
        auto* b=dst+(d/16)*width*16+(t/32)*512+(d%16)*32+t%32;
        for(int j=0;j<2;++j) {
            vst1_f16(b+j*32,vcvt_f16_f32(vcombine_f32(vget_low_f32(x.val[j]),vget_low_f32(y.val[j]))));
            vst1_f16(b+(j+2)*32,vcvt_f16_f32(vcombine_f32(vget_high_f32(x.val[j]),vget_high_f32(y.val[j]))));
        }
    }
}

inline void append_rows(Tile& tile,const kv::Cache& cache,int layer,int head,int offset,
                        int begin,int end) {
    float scratch[4][64];
    for(int t=begin;t<end;) {
        // A single new row must never overwrite its three neighbours.
        int count=(t%4==0 && t+4<=end)?4:1;
        const float* values[4];
        for(int j=0;j<count;++j) {
            int s=t+j;
            const auto* key=cache.read(layer,offset+s,head,false,scratch[j]);
            auto* b=tile.k->data()+(s/16)*1024+(s%16)*32;
            half32(b,key);
            half32(b+512,key+32);
            values[j]=cache.read(layer,offset+s,head,true,scratch[j]);
        }
        if(count==4) pack_v(tile.v->data(),values,tile.width,t);
        else {
            auto* base=tile.v->data()+(t/32)*512+t%32;
            for(int d=0;d<64;++d)
                base[(d/16)*tile.width*16+(d%16)*32]=float16_t(values[0][d]);
        }
        t+=count;
    }
}
#endif

class Engine {
    Metrics totals_;
    bool resident_;
#if defined(__aarch64__)
    using Ticket=std::weak_ptr<kv::Cache::Changes>;
    std::map<Ticket,std::vector<History>,std::owner_less<Ticket>> requests_;
    // Per-head working buffers, independent of layer, request and prefix. Limit
    // the number of live shapes for clients with variable prefill lengths.
    std::map<std::pair<int,int>,std::unique_ptr<Pair>> pool_[2];
    uint64_t clock_[2]{};
    Pair& get(int head,int m,int width) {
        auto& pool=pool_[head];
        auto key=std::make_pair(m,width);
        auto it=pool.find(key);
        if(it!=pool.end()) {
            it->second->last_used=++clock_[head];
            return *it->second;
        }
        if(pool.size()>=6)
            pool.erase(std::min_element(pool.begin(),pool.end(),[](const auto& x,const auto& y) {
                return x.second->last_used < y.second->last_used;
            }));
        auto entry=std::make_unique<Pair>();
        entry->last_used=++clock_[head];
        entry->qk.init(m,64,width,head,resident_);
        entry->pv.init(m,width,64,head,resident_);
        return *pool.emplace(key,std::move(entry)).first->second;
    }
    void attend(const kv::Cache& cache,int layer,int pos,int m,const float* q,float* out,
                int head,Metrics& metrics,History* history) {
        const int rows=m*7, length=pos+m;
        std::vector<float> peak(rows,-std::numeric_limits<float>::infinity()),sum(rows,0);
        for(int r=0;r<m;++r) std::fill_n(out+r*896+head*448,448,0.f);
        // Exact causal online softmax across tiles; partial numerators use
        // FP16 unnormalized probabilities to reduce underflow for long contexts.
        for(int offset=0;offset<length;offset+=4096) {
            int used=std::min(4096,length-offset),width=64;
            while(width<used) width*=2;
            auto& pair=get(head,rows,width);
            Stopwatch sw;
            for(int i=0;i<rows;++i) {
                const float* src=q+(i/7)*896+head*448+(i%7)*64;
                half32(pair.qk.A()+i*64,src);
                half32(pair.qk.A()+i*64+32,src+32);
            }
            bool dirty=true;
            if(history) {
                auto& tile=history->tiles[head][offset/4096];
                const int keep=std::clamp(history->valid-offset,0,used);
                dirty=tile.width!=width || keep<used || used<tile.written;
                tile.resize(width,keep,metrics);
                tile.truncate(used);
                append_rows(tile,cache,layer,head,offset,keep,used);
                pair.qk.bind(tile.k);
                pair.pv.bind(tile.v);
                metrics.packed_rows+=used-keep;
            } else {
                float zero[64]{},tmp[4][64];
                for(int t=0;t<width;t+=4) {
                    const float* v[4];
                    for(int j=0;j<4;++j) {
                        float* scratch=tmp[j];
                        int s=t+j;
                        const float* k=s<used?cache.read(layer,offset+s,head,false,scratch):zero;
                        float16_t* b=pair.qk.B()+(s/16)*1024+(s%16)*32;
                        half32(b,k); half32(b+512,k+32);
                        v[j]=s<used?cache.read(layer,offset+s,head,true,scratch):zero;
                    }
                    pack_v(pair.pv.B(),v,width,t);
                }
                metrics.packed_rows+=used;
            }
            if(dirty) metrics.synced_bytes+=width*256;
            metrics.pack_ms+=sw.reset();
            const float* scores=pair.qk.execute(dirty);
            ++metrics.qk;
            metrics.run_ms+=sw.reset();
            for(int i=0;i<rows;++i) {
                const int n=std::clamp(pos+i/7+1-offset,0,used);
                auto* dst=pair.pv.A()+i*width;
                const float* src=scores+i*width;
                std::fill(dst+n,dst+width,float16_t(0));
                if(!n) continue;
                const float next=std::max(peak[i],row_max(src,n));
                if(!std::isfinite(next)) throw std::runtime_error("nonfinite attention score");
                if(offset && next>peak[i]) {
                    const float factor=std::exp(peak[i]-next);
                    sum[i]*=factor;
                    float* y=out+(i/7)*896+head*448+(i%7)*64;
                    for(int d=0;d<64;++d) y[d]*=factor;
                }
                peak[i]=next;
                sum[i]+=weights(src,n,next,dst);
                if(!(sum[i]>0) || !std::isfinite(sum[i]))
                    throw std::runtime_error("invalid attention denominator");
            }
            metrics.softmax_ms+=sw.reset();
            const float* partial=pair.pv.execute(dirty);
            ++metrics.pv;
            metrics.run_ms+=sw.reset();
            for(int i=0;i<rows;++i) {
                float* y=out+(i/7)*896+head*448+(i%7)*64;
                const float norm=offset+used==length ? 1.f/sum[i] : 1.f;
                for(int d=0;d<64;++d) y[d]=(y[d]+partial[i*64+d])*norm;
            }
            metrics.softmax_ms+=sw.elapsed_ms();
        }
    }
#endif
public:
    explicit Engine(bool resident=false):resident_(resident) {}
    bool resident() const { return resident_; }
    // Include the last buffers still held by cached matmul contexts, even
    // after a width promotion or request reset. Count each allocation once.
    size_t allocated_bytes() const {
        size_t bytes=0;
#if defined(__aarch64__)
        std::set<const Native*> seen;
        auto count=[&](const std::shared_ptr<Native>& n) {
            if(n && seen.insert(n.get()).second) bytes+=n->mem->size;
        };
        for(const auto& entry:requests_) for(const auto& layer:entry.second)
            for(const auto& head:layer.tiles) for(const auto& tile:head) {
                count(tile.k);
                count(tile.v);
            }
        for(const auto& pool:pool_) for(const auto& entry:pool) {
            count(entry.second->qk.bound);
            count(entry.second->pv.bound);
        }
#endif
        return bytes;
    }
    size_t resident_bytes() const {
        size_t bytes=0;
#if defined(__aarch64__)
        for (const auto& entry:requests_) for (const auto& layer:entry.second)
            for (const auto& head:layer.tiles) for (const auto& tile:head)
                bytes+=tile.width*256;
#endif
        return bytes;
    }
    Metrics metrics() const { return totals_; }
    void reset_metrics() { totals_=Metrics{}; }
    void run(const kv::Cache& cache,int layer,int pos,int m,const float* q,float* out) {
#if defined(__aarch64__)
        if(m<1 || m>64 || pos<0) throw std::invalid_argument("invalid attention shape");
        History* history=nullptr;
        if(resident_) {
            auto changes=cache.observe(this);
            for(auto it=requests_.begin();it!=requests_.end();)
                if(it->first.expired()) it=requests_.erase(it);
                else ++it;
            auto& table=requests_[Ticket(changes)];
            if(table.empty()) table.resize(changes->first.size());
            history=&table.at(layer);
            auto& first=changes->first[layer];
            history->valid=std::min(history->valid,first.exchange(std::numeric_limits<int>::max()));
            for(auto& tiles:history->tiles) tiles.resize((pos+m+4095)/4096);
        }
        std::exception_ptr errors[2];
        Metrics local[2];
#ifdef _OPENMP
#pragma omp parallel for num_threads(2) schedule(static)
#endif
        for(int h=0;h<2;++h) {
            try { attend(cache,layer,pos,m,q,out,h,local[h],history); }
            catch(...) { errors[h]=std::current_exception(); }
        }
        for(auto& err:errors) if(err) {
            if(history) history->valid=0;
            std::rethrow_exception(err);
        }
        if(history) history->valid=pos+m;
        for(auto& x:local) totals_.add(x);
#else
        throw std::runtime_error("NPU attention requires RK3576 AArch64");
#endif
    }
};
} // namespace attn_npu
