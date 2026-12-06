// 探针：F16×INT4（type 7）在本平台是否可用，M=1 与 M=32 的速度
#include <chrono>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include "rknn_matmul_api.h"

static void probe(int k, int n, int m, rknn_matmul_type type, const char *name, int iters) {
    rknn_matmul_info info{};
    info.M = m; info.K = k; info.N = n; info.type = type;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_ctx ctx = 0;
    rknn_matmul_io_attr io{};
    int rc = rknn_matmul_create(&ctx, &info, &io);
    if (rc != 0) { printf("  %-8s M=%2d k=%4d n=%4d  create rc=%d\n", name, m, k, n, rc); return; }
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    std::memset(a->virt_addr, 0, io.A.size);
    std::memset(b->virt_addr, 1, io.B.size);
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
        rknn_matmul_run(ctx);
        rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    printf("  %-8s M=%2d k=%4d n=%4d  %8.1f us/次  %6.1f us/token  A=%uB C=%uB\n",
           name, m, k, n, us, us / m, io.A.size, io.C.size);
    rknn_destroy_mem(ctx, a); rknn_destroy_mem(ctx, b); rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
}

int main() {
    printf("F16 激活 vs INT8 激活\n");
    for (int m : {1, 32}) {
        probe(896, 4864, m, RKNN_FLOAT16_MM_INT4_TO_FLOAT32, "f16xi4", 200);
        probe(896, 4864, m, RKNN_INT8_MM_INT4_TO_INT32, "i8xi4", 200);
        probe(896, 896, m, RKNN_FLOAT16_MM_INT4_TO_FLOAT32, "f16xi4", 200);
        probe(896, 896, m, RKNN_INT8_MM_INT4_TO_INT32, "i8xi4", 200);
    }
    return 0;
}
