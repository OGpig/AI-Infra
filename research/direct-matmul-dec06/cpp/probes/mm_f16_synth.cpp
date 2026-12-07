// 最小合成探针：B 全为 1，A 全为 1，检查 type 7 的 C 语义。
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "rknn_matmul_api.h"

static void one(rknn_matmul_type type, uint8_t pat, const char *name) {
    constexpr int M = 1, K = 896, N = 4864;
    rknn_matmul_info info{};
    info.M = M; info.K = K; info.N = N; info.type = type;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_ctx ctx{};
    rknn_matmul_io_attr io{};
    if (rknn_matmul_create(&ctx, &info, &io) != 0) { printf("%s create fail\n", name); return; }
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    std::memset(b->virt_addr, pat, io.B.size);
    std::memset(a->virt_addr, 0, io.A.size);
    std::vector<__fp16> h(size_t(M) * K, __fp16(1.0f));
    std::vector<int8_t> q(size_t(M) * K, 1);
    if (type == RKNN_FLOAT16_MM_INT4_TO_FLOAT32) {
        std::memcpy(a->virt_addr, h.data(), h.size() * sizeof(__fp16));
    } else {
        std::memcpy(a->virt_addr, q.data(), q.size());
    }
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_matmul_run(ctx);
    rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    if (type == RKNN_FLOAT16_MM_INT4_TO_FLOAT32) {
        auto *p = static_cast<const float *>(c->virt_addr);
        printf("%s pat=%02x  C[0..3]=%g %g %g %g  (expect 896 if code=1)\n", name, pat,
               p[0], p[1], p[2], p[3]);
    } else {
        auto *p = static_cast<const int32_t *>(c->virt_addr);
        printf("%s pat=%02x  C[0..3]=%d %d %d %d  (expect 896 if code=1)\n", name, pat,
               p[0], p[1], p[2], p[3]);
    }
    rknn_destroy_mem(ctx, a);
    rknn_destroy_mem(ctx, b);
    rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
}

static void rows(int ac_layout) {
    constexpr int M = 4, K = 896, N = 128;
    rknn_matmul_info info{};
    info.M = M; info.K = K; info.N = N;
    info.type = RKNN_FLOAT16_MM_INT4_TO_FLOAT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    info.AC_layout = ac_layout;
    rknn_matmul_ctx ctx{};
    rknn_matmul_io_attr io{};
    if (rknn_matmul_create(&ctx, &info, &io) != 0) { printf("rows create fail\n"); return; }
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    std::memset(b->virt_addr, 0x11, io.B.size);
    std::memset(a->virt_addr, 0, io.A.size);
    std::vector<__fp16> h(size_t(M) * K);
    for (int r = 0; r < M; ++r) {
        for (int k = 0; k < K; ++k) h[size_t(r) * K + k] = __fp16(float(r + 1));
    }
    if (ac_layout == 0) {
        std::memcpy(a->virt_addr, h.data(), h.size() * sizeof(__fp16));
    } else {
        std::vector<__fp16> hn(h.size());
        for (int kb = 0; kb < K / 8; ++kb)
            for (int r = 0; r < M; ++r)
                for (int c = 0; c < 8; ++c)
                    hn[(size_t(kb) * M + r) * 8 + c] = h[size_t(r) * K + size_t(kb) * 8 + c];
        std::memcpy(a->virt_addr, hn.data(), hn.size() * sizeof(__fp16));
    }
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_matmul_run(ctx);
    rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    auto *p = static_cast<const float *>(c->virt_addr);
    printf("f16 rows AC_layout=%d C[0..3]=%g %g %g %g (expect 896 1792 2688 3584)\n",
           ac_layout, p[0], p[N], p[2 * N], p[3 * N]);
    rknn_destroy_mem(ctx, a);
    rknn_destroy_mem(ctx, b);
    rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
}

static void onehot(rknn_matmul_type type, const char *name, int hot = 0) {
    constexpr int M = 1, K = 896, N = 4864;
    rknn_matmul_info info{};
    info.M = M; info.K = K; info.N = N; info.type = type;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_ctx ctx{};
    rknn_matmul_io_attr io{};
    rknn_matmul_create(&ctx, &info, &io);
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    auto *bp = static_cast<uint8_t *>(b->virt_addr);
    for (size_t i = 0; i < io.B.size; ++i) bp[i] = uint8_t((i * 7 + 3) & 255);
    std::memset(a->virt_addr, 0, io.A.size);
    if (type == RKNN_FLOAT16_MM_INT4_TO_FLOAT32) {
        auto *ap = static_cast<__fp16 *>(a->virt_addr);
        ap[hot] = __fp16(1.0f);
    } else {
        auto *ap = static_cast<int8_t *>(a->virt_addr);
        ap[hot] = 1;
    }
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_matmul_run(ctx);
    rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    printf("%s onehot k=%d:", name, hot);
    if (type == RKNN_FLOAT16_MM_INT4_TO_FLOAT32) {
        auto *p = static_cast<const float *>(c->virt_addr);
        for (int j = 0; j < 12; ++j) printf(" %g", p[j]);
    } else {
        auto *p = static_cast<const int32_t *>(c->virt_addr);
        for (int j = 0; j < 12; ++j) printf(" %d", p[j]);
    }
    printf("\n");
    rknn_destroy_mem(ctx, a); rknn_destroy_mem(ctx, b); rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
}


static void full(rknn_matmul_type type, float inv, const char *name) {
    constexpr int M = 1, K = 896, N = 4864;
    rknn_matmul_info info{};
    info.M = M; info.K = K; info.N = N; info.type = type;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_ctx ctx{};
    rknn_matmul_io_attr io{};
    rknn_matmul_create(&ctx, &info, &io);
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    auto *bp = static_cast<uint8_t *>(b->virt_addr);
    for (size_t i = 0; i < io.B.size; ++i) bp[i] = uint8_t((i * 7 + 3) & 255);
    std::memset(a->virt_addr, 0, io.A.size);
    if (type == RKNN_FLOAT16_MM_INT4_TO_FLOAT32) {
        auto *ap = static_cast<__fp16 *>(a->virt_addr);
        for (int k = 0; k < K; ++k) ap[k] = __fp16(float((k * 117 + 19) % 255 - 127) * inv);
    } else {
        auto *ap = static_cast<int8_t *>(a->virt_addr);
        for (int k = 0; k < K; ++k) ap[k] = int8_t((k * 117 + 19) % 255 - 127);
    }
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
    rknn_matmul_run(ctx);
    rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    printf("%s inv=%g:", name, inv);
    if (type == RKNN_FLOAT16_MM_INT4_TO_FLOAT32) {
        auto *p = static_cast<const float *>(c->virt_addr);
        for (int j = 0; j < 8; ++j) printf(" %.1f", p[j] / inv);
    } else {
        auto *p = static_cast<const int32_t *>(c->virt_addr);
        for (int j = 0; j < 8; ++j) printf(" %d", p[j]);
    }
    printf("\n");
    rknn_destroy_mem(ctx, a); rknn_destroy_mem(ctx, b); rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
}

int main() {
    one(RKNN_INT8_MM_INT4_TO_INT32, 0x11, "i8xi4");
    one(RKNN_FLOAT16_MM_INT4_TO_FLOAT32, 0x11, "f16xi4");
    one(RKNN_FLOAT16_MM_INT4_TO_FLOAT32, 0x88, "f16xi4");
    rows(0);
    rows(RKNN_MM_LAYOUT_NATIVE);
    full(RKNN_INT8_MM_INT4_TO_INT32, 1.0f, "i8xi4");
    for (float inv : {1.0f, 1.f/16, 1.f/64}) full(RKNN_FLOAT16_MM_INT4_TO_FLOAT32, inv, "f16xi4");
    return 0;
}
