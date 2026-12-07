#pragma once
#include "decoder.hpp"
#include <cstdlib>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef __aarch64__
#include <arm_neon.h>
#endif

namespace qwen {
inline int compute_threads() {
    const char *env=std::getenv("QWEN_COMPUTE_THREADS");
    if (!env) return 0;
    for (int n : {0,1,2,4,8}) if (std::to_string(n)==env) return n;
    throw std::runtime_error("QWEN_COMPUTE_THREADS must be 0, 1, 2, 4 or 8");
}

#ifdef __aarch64__
// Two queries share each K load; each dot retains the reference's four
// partial sums. The odd seventh head is the P=1 specialization.
template<int P>
inline void gqa_heads(const float *q, float *out, const Layer &layer, size_t upto, int h,
                      float *scratch) {
    static_assert(dim==64 && heads/kv_heads==7, "kernel specializes the Qwen 0.5B GQA shape");
    const int koff=h/7*dim;
    for (size_t t=0;t<upto;++t) {
        const float *k=layer.cache[t].first.fp.data()+koff;
        float32x4_t acc[P];
        for (int j=0;j<P;++j) acc[j]=vdupq_n_f32(0);
        for (int d=0;d<dim;d+=4) {
            auto key=vld1q_f32(k+d);
            for (int j=0;j<P;++j)
                acc[j]=vaddq_f32(acc[j],vmulq_f32(key,vld1q_f32(q+(h+j)*dim+d)));
        }
        for (int j=0;j<P;++j) {
            float v[4]; vst1q_f32(v,acc[j]);
            scratch[j*upto+t]=(v[0]+v[1]+v[2]+v[3])*(1.f/8.f);
        }
    }
    for (int j=0;j<P;++j) {
        float *s=scratch+j*upto;
        float peak=*std::max_element(s,s+upto), sum=0;
        for (size_t t=0;t<upto;++t) { s[t]=std::exp(s[t]-peak); sum+=s[t]; }
        const float inv=1.f/sum;
        for (size_t t=0;t<upto;++t) s[t]*=inv;
    }
    // Accumulate 16 output channels in registers before writing them once.
    for (int d=0;d<dim;d+=16) {
        float32x4_t acc[P][4];
        for (auto &row:acc) for (auto &v:row) v=vdupq_n_f32(0);
        for (size_t t=0;t<upto;++t) {
            const float *v=layer.cache[t].second.fp.data()+koff+d;
            for (int i=0;i<4;++i) {
                auto value=vld1q_f32(v+4*i);
                for (int j=0;j<P;++j)
                    acc[j][i]=vaddq_f32(acc[j][i],vmulq_n_f32(value,scratch[j*upto+t]));
            }
        }
        for (int j=0;j<P;++j) for (int i=0;i<4;++i)
            vst1q_f32(out+(h+j)*dim+d+4*i,acc[j][i]);
    }
}
inline void gqa_rows(const Vec &q, Vec &out, const Layer &layer, size_t base, int m, int threads) {
    // Static cyclic ownership balances causal prefixes without a work queue.
    std::vector<float> scratch(size_t(threads)*2*(base+m));
#ifdef _OPENMP
#pragma omp parallel for schedule(static,1) num_threads(threads) if(threads>1 && m>=4)
#endif
    for (int r=0;r<m;++r) {
        int lane=0;
#ifdef _OPENMP
        lane=omp_get_thread_num();
#endif
        auto *s=scratch.data()+size_t(lane)*2*(base+m);
        for (int k=0;k<kv_heads;++k) {
            for (int j=0;j<6;j+=2)
                gqa_heads<2>(&q[size_t(r)*hidden], &out[size_t(r)*hidden],layer,base+r+1,k*7+j,s);
            gqa_heads<1>(&q[size_t(r)*hidden], &out[size_t(r)*hidden],layer,base+r+1,k*7+6,s);
        }
    }
}
#endif

inline Linear::Input silu_pack(float *gate, const float *up, int m, int padded, int threads) {
    (void)threads;
    Linear::Input a{Vec(size_t(padded),1.f),std::vector<int8_t>(size_t(padded)*inner)};
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads>1 && m>=4)
#endif
    for (int r=0;r<m;++r) {
        const size_t off=size_t(r)*inner;
        float peak=0;
        for (int i=0;i<inner;++i) {
            const float g=std::clamp(gate[off+i],-80.f,80.f);
            const float y=g/(1.f+std::exp(-g))*up[off+i];
            gate[off+i]=y; peak=std::max(peak,std::abs(y));
        }
        const float s=peak==0 ? 1.f : peak/127.f;
        a.scales[r]=s;
        for (int i=0;i<inner;++i) a.codes[off+i]=code(gate[off+i],s,127);
    }
    return a;
}
} // namespace qwen
