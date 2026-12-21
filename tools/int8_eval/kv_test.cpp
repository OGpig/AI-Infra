// CPU-only correctness checks. Build with -std=c++17 -O3 -Isrc/cpp.
#include "model/kv_attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
constexpr int D = 64, H = 2, L = 2, T = 129;
using Row = std::array<float, D>;
using History = std::array<Row, T>;

// Each page, layer and head receives different contents. At t=32 a new
// dominant key tests rescaling a previous block after the maximum changes.
float feature(int l, int t, int h, bool value, int d) {
    if (t == 15) return 0.f;
    if (!value && (t == 31 || t == 32)) return t == 31 ? -16.f : 16.f;
    int n = 11 + 91*l + (value ? 123 : 0) + 37*h + 73*t + 29*d + 7*t*d;
    return float((n % 251) - 125) * (h ? .0021f : .0083f);
}

void load(kv::Cache& cache, kv::Type type, bool paged) {
    const size_t stride = type == kv::Type::F32 ? 256 : type == kv::Type::F16 ? 128 : 68;
    auto check_bytes = [&](int length) {
        const size_t slots = paged ? (length + 15) / 16 * 16 : T;
        if (cache.bytes() != slots * L * 2 * H * stride)
            throw std::runtime_error("incorrect KV allocation");
    };
    check_bytes(0);
    int first = 0;
    for (int end : {1, 16, 17, 64, 103, 126, T}) {
        cache.ensure(end);
        check_bytes(end);
        for (int l = 0; l < L; ++l)
            for (int t = first; t < end; ++t) {
                float k[H*D], v[H*D];
                for (int i = 0; i < H*D; ++i) {
                    k[i] = feature(l,t,i/D,false,i%D);
                    v[i] = feature(l,t,i/D,true,i%D);
                }
                cache.write(l,t,k,v);
            }
        first = end;
    }
    cache.ensure(1);
    check_bytes(T);
    try {
        cache.ensure(T+1);
        throw std::runtime_error("over-capacity request accepted");
    } catch (const std::out_of_range&) {}
}

// Check the stored vectors before comparing the arithmetic kernels. Only
// rounding of the storage type is allowed in this part of the test.
void read_back(const kv::Cache& cache, kv::Type type, int l, int h, bool value,
               History& data, double& max_error) {
    for (int t = 0; t < T; ++t) {
        float tmp[D];
        const float* p = cache.read(l,t,h,value,tmp);
        float peak = 0.f;
        for (int d = 0; d < D; ++d)
            peak = std::max(peak,std::abs(feature(l,t,h,value,d)));
        for (int d = 0; d < D; ++d) {
            const float expected = feature(l,t,h,value,d);
            const double err = std::abs(double(p[d]) - expected);
            double limit = 0;
            if (type == kv::Type::F16) limit = std::abs(expected) / 2048.0 + 3e-8;
            if (type == kv::Type::I8) limit = peak / 254.0 + 2e-6;
            if (!(err <= limit) || (peak == 0.f && p[d] != 0.f)) {
                std::fprintf(stderr, "KV mismatch l=%d t=%d h=%d v=%d d=%d got=%g expected=%g\n",
                             l,t,h,int(value),d,p[d],expected);
                throw std::runtime_error("KV storage error");
            }
            data[t][d] = p[d];
            max_error = std::max(max_error,err);
        }
    }
}

// Independent two-pass double-precision softmax on the decoded inputs.
// All T rows are already in cache, but the reference uses only [0,len).
std::array<double,D> reference(const History& k, const History& v,
                               const float* q, int len) {
    std::array<double,T> weights{};
    for (int t = 0; t < len; ++t)
        for (int d = 0; d < D; ++d)
            weights[t] += double(k[t][d])*q[d]/8.;
    const double max = *std::max_element(weights.begin(), weights.begin()+len);
    double sum = 0;
    std::array<double,D> result{};
    for (int t = 0; t < len; ++t) {
        const double w = std::exp(weights[t]-max);
        sum += w;
        for (int d = 0; d < D; ++d) result[d] += w*v[t][d];
    }
    for (double& x : result) x /= sum;
    return result;
}
} // namespace

int main() {
    constexpr int group = 7;
    std::array<float,group*D> q{};
    for (int i = 0; i < group*D; ++i)
        q[i] = i < D ? 1.f : (i < 2*D ? 0.f : ((19*i)%113-56)*.011f);
    int checks = 0;
    for (auto type : {kv::Type::F32, kv::Type::F16, kv::Type::I8}) {
        double max_storage = 0, max_attention = 0;
        for (bool paged : {false,true}) for (bool head_first : {false,true}) {
            kv::Cache cache(L,T,type,head_first,paged);
            load(cache,type,paged);
            for (int l = 0; l < L; ++l) for (int h = 0; h < H; ++h) {
                History k{}, v{};
                read_back(cache,type,l,h,false,k,max_storage);
                read_back(cache,type,l,h,true,v,max_storage);
                for (int len : {1,15,16,17,31,32,33,63,64,65,103,126,128,T}) {
                    std::array<std::array<double,D>,group> ref;
                    for (int j = 0; j < group; ++j)
                        ref[j] = reference(k,v,q.data()+j*D,len);
                    for (bool neon : {false,true}) for (bool online : {false,true})
                        for (int count : {1,group}) {
                            int start = count == 1 ? 3 : 0;
                            const float guard = 12345.25f;
                            std::vector<float> out(count*D+2,guard);
                            std::fill(out.begin()+1,out.end()-1,std::numeric_limits<float>::quiet_NaN());
                            std::vector<float> tmp(count*(online?32:len)+2,guard);
                            kv::attend(cache,l,len-1,h,q.data()+start*D,out.data()+1,
                                       count,neon,online,tmp.data()+1);
                            if (out.front()!=guard || out.back()!=guard ||
                                tmp.front()!=guard || tmp.back()!=guard)
                                throw std::runtime_error("output or scratch overwrite");
                            for (int i = 0; i < count*D; ++i) {
                                const double err = std::abs(out[1+i]-ref[start+i/D][i%D]);
                                if (!(err <= 3e-5)) {
                                    std::fprintf(stderr, "attention error=%g len=%d layer=%d head=%d "
                                        "count=%d neon=%d online=%d paged=%d head_first=%d dim=%d\n",
                                        err,len,l,h,count,int(neon),int(online),int(paged),int(head_first),i);
                                    return 1;
                                }
                                max_attention = std::max(max_attention,err);
                            }
                            ++checks;
                        }
                }
            }
        }
        std::printf("%s max_storage_abs=%.9g max_kernel_abs=%.9g\n",
                    type==kv::Type::F32 ? "fp32" : type==kv::Type::F16 ? "fp16" : "int8",
                    max_storage,max_attention);
    }
    std::printf("PASS %d attention checks\n",checks);
}
