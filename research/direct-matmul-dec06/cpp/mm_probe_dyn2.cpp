// 16.3 实测（续）：共享 B 后，M=1/M=64 的运行与切换开销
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
    int rc = rknn_matmul_create_dynamic_shape(&ctx, &info, 2, sh, io);
    printf("create rc=%d  A0=%u A1=%u B=%u C0=%u C1=%u\n", rc,
           io[0].A.size, io[1].A.size, io[0].B.size, io[0].C.size, io[1].C.size);
    if (rc) return 1;

    auto *b = rknn_create_mem(ctx, io[0].B.size);          // 一份权重，两档共用
    auto *a = rknn_create_mem(ctx, io[1].A.size);          // 按最大 A 分配
    auto *c = rknn_create_mem(ctx, io[1].C.size);
    std::memset(b->virt_addr, 1, io[0].B.size);
    for (int i = 0; i < 2; ++i) {
        int sr0 = -1;
        try { sr0 = rknn_matmul_set_dynamic_shape(ctx, &sh[i]); } catch (const std::exception &e) {
            printf("  set_shape[%d] 抛异常: %s\n", i, e.what());
        }
        printf("  set_shape[%d]=%d\n", i, sr0);
        printf("  bind[%d] a=%d b=%d c=%d\n", i,
               rknn_matmul_set_io_mem(ctx, a, &io[i].A),
               rknn_matmul_set_io_mem(ctx, b, &io[i].B),
               rknn_matmul_set_io_mem(ctx, c, &io[i].C));
    }
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);

    const int iters = 200;
    for (int i = 0; i < 2; ++i) {
        int sr = -1;
        double t = us();
        for (int it = 0; it < iters; ++it) {
            rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
            rknn_matmul_run(ctx);
            rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
        }
        double per = (us() - t) / iters;
        printf("  M=%2d set_shape rc=%d  稳态 %7.1f us/次 (%5.1f us/token)\n",
               sh[i].M, sr, per, per / sh[i].M);
    }
    // 只测切换本身
    double t = us();
    for (int it = 0; it < iters; ++it) {
        try { rknn_matmul_set_dynamic_shape(ctx, &sh[it & 1]); } catch (...) { }
    }
    printf("  仅 set_dynamic_shape：%.1f us/次\n", (us() - t) / iters);

    rknn_destroy_mem(ctx, a); rknn_destroy_mem(ctx, b); rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
    return 0;
}
