// 数值探针：同一份 INT4 权重，对比 type 11 (INT8×INT4→INT32) 与 type 7 (FP16×INT4→FP32)。
// 目的：在接入 P5 FP16 激活之前，先证明两条路径的原始累加一致。
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#include <cstdlib>
#include "rknn_matmul_api.h"

static std::vector<uint8_t> read_bytes(const std::string &p, size_t n) {
    std::ifstream f(p, std::ios::binary);
    std::vector<uint8_t> v(n);
    if (!f.read(reinterpret_cast<char *>(v.data()), n)) {
        throw std::runtime_error("read failed: " + p);
    }
    return v;
}
static std::vector<float> read_floats(const std::string &p, size_t n) {
    auto b = read_bytes(p, n * sizeof(float));
    std::vector<float> v(n);
    std::memcpy(v.data(), b.data(), b.size());
    return v;
}

struct Ctx {
    rknn_matmul_ctx ctx{};
    rknn_tensor_mem *a = nullptr, *b = nullptr, *c = nullptr;
    rknn_matmul_io_attr io{};
    void init(int m, int k, int n, rknn_matmul_type type, int ac_layout = 0) {
        rknn_matmul_info info{};
        info.M = m; info.K = k; info.N = n; info.type = type;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        info.AC_layout = ac_layout;
        if (rknn_matmul_create(&ctx, &info, &io) != 0) throw std::runtime_error("create");
        a = rknn_create_mem(ctx, io.A.size);
        b = rknn_create_mem(ctx, io.B.size);
        c = rknn_create_mem(ctx, io.C.size);
        std::memset(a->virt_addr, 0, io.A.size);
        rknn_matmul_set_io_mem(ctx, a, &io.A);
        rknn_matmul_set_io_mem(ctx, b, &io.B);
        rknn_matmul_set_io_mem(ctx, c, &io.C);
    }
    void upload_b(const std::vector<uint8_t> &w) {
        std::memcpy(b->virt_addr, w.data(), w.size());
        rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
    }
    void run() {
        rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
        rknn_matmul_run(ctx);
        rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    }
    ~Ctx() {
        if (c) rknn_destroy_mem(ctx, c);
        if (b) rknn_destroy_mem(ctx, b);
        if (a) rknn_destroy_mem(ctx, a);
        if (ctx) rknn_matmul_destroy(ctx);
    }
};

int main(int argc, char **argv) {
    std::string dir = argc > 1 ? argv[1] : "/userdata/ai-infra/research/direct-matmul-dec06/cpp/pkg9";
    constexpr int M = 1, K = 896, N = 896;
    auto w = read_bytes(dir + "/model.layers.0.self_attn.q_proj.0.0.w4", size_t(K) * N / 2);
    auto ws = read_floats(dir + "/model.layers.0.self_attn.q_proj.scale", N);
    Ctx i8, f16, f16n;
    i8.init(M, K, N, RKNN_INT8_MM_INT4_TO_INT32);
    f16.init(M, K, N, RKNN_FLOAT16_MM_INT4_TO_FLOAT32);
    f16n.init(M, K, N, RKNN_FLOAT16_MM_INT4_TO_FLOAT32, RKNN_MM_LAYOUT_NATIVE);
    i8.upload_b(w);
    f16.upload_b(w);
    f16n.upload_b(w);
    std::vector<float> x(size_t(M) * K);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = std::sin(double(i) * 0.017) * 0.8 + std::cos(double(i) * 0.0031) * 0.4;
    }
    // 覆盖为 export.cpp 的确定性参考输入，用 .ref 文件做权威真值
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K; ++k) {
            x[size_t(r) * K + k] = float((k * 117 + 19) % 255 - 127);
        }
    }
    float peak = 0;
    for (float v : x) peak = std::max(peak, std::abs(v));
    const float s = std::getenv("RAW") ? 1.0f : peak / 127.f;
    std::vector<int8_t> q(x.size());
    for (size_t i = 0; i < x.size(); ++i) q[i] = std::max(-127.f, std::min(127.f, std::round(x[i] / s)));
    std::memcpy(i8.a->virt_addr, q.data(), q.size());
    std::vector<__fp16> h(x.size());
    const bool emulate_int8 = std::getenv("EMULATE_INT8") != nullptr;
    const float inv = std::getenv("INV_SCALE") ? 1.0f / float(std::atof(std::getenv("INV_SCALE"))) : 1.0f;
    for (size_t i = 0; i < x.size(); ++i) {
        h[i] = static_cast<__fp16>((emulate_int8 ? float(q[i]) * s : x[i]) * inv);
    }
    std::memcpy(f16.a->virt_addr, h.data(), h.size() * sizeof(__fp16));
    // RK3576 F16 native A 布局：(K/8, M, 8)
    std::vector<__fp16> hn(h.size());
    for (int kb = 0; kb < K / 8; ++kb) {
        for (int r = 0; r < M; ++r) {
            for (int c = 0; c < 8; ++c) {
                hn[(size_t(kb) * M + r) * 8 + c] = h[size_t(r) * K + size_t(kb) * 8 + c];
            }
        }
    }
    std::memcpy(f16n.a->virt_addr, hn.data(), hn.size() * sizeof(__fp16));
    i8.run();
    f16.run();
    f16n.run();
    const auto *ci = static_cast<const int32_t *>(i8.c->virt_addr);
    const auto *cf = static_cast<const float *>(f16.c->virt_addr);
    const auto *cn = static_cast<const float *>(f16n.c->virt_addr);
    { FILE *f=fopen("/tmp/f16c.txt","w"); for(int j=0;j<N;++j) fprintf(f,"%g\n",cf[j]); fclose(f);
      f=fopen("/tmp/i8c.txt","w"); for(int j=0;j<N;++j) fprintf(f,"%d\n",ci[j]); fclose(f); }
    double se = 0, sq = 0, maxd = 0, maxrel = 0;
    for (int r = 0; r < M; ++r) {
        for (int j = 0; j < N; ++j) {
            const double a = double(ci[size_t(r) * N + j]) * s;
            const double b = cf[size_t(r) * N + j];
            const double d = std::abs(a - b);
            se += d * d;
            sq += a * a;
            maxd = std::max(maxd, d);
            maxrel = std::max(maxrel, d / std::max(1.0, std::abs(a)));
        }
    }
    printf("M=%d K=%d N=%d  A_scale=%.6g inv=%.4f h0=%.4f cf0=%.3f\n", M, K, N, s, inv, double(h[0]), cf[0]);
    printf("max_abs_diff=%.3f  max_rel=%.3g  rel_L2=%.5g\n", maxd, maxrel, std::sqrt(se / sq));
    // CPU 整数参考：按 [nb][kb] 的 32x32 native 布局逐块解码，验证到底哪条路径错了。
    std::vector<double> ref(N, 0.0);
    for (int j = 0; j < N; ++j) {
        const int nb = j / 32, i = j % 32;
        double acc = 0;
        for (int kb = 0; kb < K; kb += 32) {
            const size_t base = (size_t(nb) * (K / 32) + kb / 32) * 32 * 16 + size_t(i) * 16;
            for (int c = 0; c < 32; c += 2) {
                const auto packed = w[base + c / 2];
                const int lo = ((packed & 15) ^ 8) - 8;
                const int hi = ((packed >> 4) ^ 8) - 8;
                acc += lo * q[kb + c] + hi * q[kb + c + 1];
            }
        }
        ref[j] = acc * s * ws[j];
    }
    printf("first row sample (cpu_ref / int8-dequant / f16):\n");
    double se_ref_i8 = 0, se_ref_f16 = 0, sq_ref = 0;
    for (int j = 0; j < N; ++j) {
        const double a = double(ci[j]) * s, b = cf[j] / double(inv), r = ref[j];
        se_ref_i8 += (a - r) * (a - r);
        se_ref_f16 += (b - r) * (b - r);
        sq_ref += r * r;
        if (j < 8) printf("  j=%d  %10.3f  %10.3f  %10.3f\n", j, r, a, b);
    }
    printf("vs CPU ref: int8 rel_L2=%.5g   f16 rel_L2=%.5g\n",
           std::sqrt(se_ref_i8 / sq_ref), std::sqrt(se_ref_f16 / sq_ref));
    // 权威真值：export.cpp 用同样输入写出的 .ref（原始 int32 累加）
    auto rb = read_bytes(dir + "/model.layers.0.self_attn.q_proj.ref", size_t(N) * sizeof(int32_t));
    std::vector<int32_t> ref_i32(N);
    std::memcpy(ref_i32.data(), rb.data(), rb.size());
    double se8 = 0, sef = 0, sqr = 0, max8 = 0, maxf = 0;
    for (int j = 0; j < N; ++j) {
        const double r = ref_i32[j];
        const double a = ci[j];
        const double b = cf[j] / double(inv);
        se8 += (a - r) * (a - r);
        sef += (b - r) * (b - r);
        sqr += r * r;
        max8 = std::max(max8, std::abs(a - r));
        maxf = std::max(maxf, std::abs(b - r));
    }
    printf("vs export .ref (row 0): int8 max_abs=%.0f rel_L2=%.3g | f16 max_abs=%.1f rel_L2=%.3g\n",
           max8, std::sqrt(se8 / sqr), maxf, std::sqrt(sef / sqr));
    double sen = 0, sqn = 0, maxn = 0;
    for (int j = 0; j < N; ++j) {
        const double r = ref_i32[j], b = cn[j] / double(inv);
        sen += (b - r) * (b - r);
        sqn += r * r;
        maxn = std::max(maxn, std::abs(b - r));
    }
    printf("vs export .ref (row 0): f16-native max_abs=%.1f rel_L2=%.3g\n",
           maxn, std::sqrt(sen / sqn));
    printf("ref sample:");
    for (int j = 0; j < 8; ++j) printf(" %d", ref_i32[j]);
    printf("\n");
    printf("i8  sample:");
    for (int j = 0; j < 8; ++j) printf(" %g", double(ci[j]));
    printf("\nf16 sample:");
    for (int j = 0; j < 8; ++j) printf(" %g", cf[j]);
    printf("\nratio f16/ref:");
    for (int j = 0; j < 8; ++j) printf(" %.3f", cf[j] / double(ref_i32[j]));
    printf("\n");
    return 0;
}
