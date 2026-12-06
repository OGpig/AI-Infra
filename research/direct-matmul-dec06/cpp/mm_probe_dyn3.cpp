// 16.3 第三版：每档独立 A/C，只共享 B；测两档运行速度 + 切换是否可用
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "rknn_matmul_api.h"

static double us() {
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now().time_since_epoch()).count();
}

int main() {
    const int K = 896, N = 4864;
    rknn_matmul_info info{};
    info.K = K; info.N = N; info.type = RKNN_INT8_MM_INT4_TO_INT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_shape sh[2] = {{1, K, N}, {64, K, N}};
    rknn_matmul_io_attr io[2]{};
    rknn_matmul_ctx ctx = 0;
    if (rknn_matmul_create_dynamic_shape(&ctx, &info, 2, sh, io)) return 1;

    auto *b = rknn_create_mem(ctx, io[0].B.size);              // 共享权重
    rknn_tensor_mem *a[2], *c[2];
    for (int i = 0; i < 2; ++i) {
        a[i] = rknn_create_mem(ctx, io[i].A.size);             // 每档自己的 A/C
        c[i] = rknn_create_mem(ctx, io[i].C.size);
        std::memset(b->virt_addr, 1, io[0].B.size);
        try { rknn_matmul_set_dynamic_shape(ctx, &sh[i]); } catch (...) {}
        printf("  bind[%d] a=%d b=%d c=%d\n", i,
               rknn_matmul_set_io_mem(ctx, a[i], &io[i].A),
               rknn_matmul_set_io_mem(ctx, b, &io[i].B),
               rknn_matmul_set_io_mem(ctx, c[i], &io[i].C));
    }
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);

    const int iters = 200;
    for (int i = 0; i < 2; ++i) {
        int sr = -1;
        try { sr = rknn_matmul_set_dynamic_shape(ctx, &sh[i]); }
        catch (const std::exception &e) { printf("  switch[%d] 抛异常 %s\n", i, e.what()); }
        double t = us();
        for (int it = 0; it < iters; ++it) {
            rknn_mem_sync(ctx, a[i], RKNN_MEMORY_SYNC_TO_DEVICE);
            rknn_matmul_run(ctx);
            rknn_mem_sync(ctx, c[i], RKNN_MEMORY_SYNC_FROM_DEVICE);
        }
        double per = (us() - t) / iters;
        printf("  M=%2d switch rc=%d  稳态 %7.1f us/次 (%5.1f us/token)\n",
               sh[i].M, sr, per, per / sh[i].M);
    }
    for (int i = 0; i < 2; ++i) { rknn_destroy_mem(ctx, a[i]); rknn_destroy_mem(ctx, c[i]); }
    rknn_destroy_mem(ctx, b);
    rknn_matmul_destroy(ctx);
    return 0;
}
