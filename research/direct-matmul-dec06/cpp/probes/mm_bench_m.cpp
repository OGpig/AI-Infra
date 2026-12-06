// 探针：rknn_matmul 是否支持 M>1（批处理），以及单次调用能摊薄多少
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "rknn_matmul_api.h"

static void probe(int k, int n, int bits, int m, int iters) {
    rknn_matmul_info info{};
    info.M = m; info.K = k; info.N = n;
    info.type = bits == 4 ? RKNN_INT8_MM_INT4_TO_INT32 : RKNN_INT8_MM_INT8_TO_INT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_ctx ctx = 0;
    rknn_matmul_io_attr io{};
    int rc = rknn_matmul_create(&ctx, &info, &io);
    if (rc != 0) { printf("  M=%2d k=%d n=%d bits=%d  create rc=%d\n", m, k, n, bits, rc); return; }
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    std::memset(b->virt_addr, 1, io.B.size);
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
        rknn_matmul_run(ctx);
        rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    printf("  M=%2d k=%4d n=%4d bits=%d  %8.1f us/次  %6.1f us/token  A=%u KB C=%u KB\n",
           m, k, n, bits, us, us / m, io.A.size / 1024, io.C.size / 1024);
    rknn_destroy_mem(ctx, a); rknn_destroy_mem(ctx, b); rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
}

int main() {
    printf("批处理探针（同一 B，不同 M）\n");
    for (int m : {1, 8, 32}) probe(896, 4864, 4, m, 200);
    for (int m : {1, 8, 32}) probe(896, 896, 4, m, 200);
    return 0;
}
