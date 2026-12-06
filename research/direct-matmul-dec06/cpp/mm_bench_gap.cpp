// 验证假设：调用之间有间隙（CPU 忙）时，NPU 是否降频导致单次调用变慢
#include <chrono>
#include <cstdio>
#include <cstring>
#include <thread>
#include "rknn_matmul_api.h"

static void run(int k, int n, int m, int gap_us, int iters) {
    rknn_matmul_info info{};
    info.M = m; info.K = k; info.N = n; info.type = RKNN_INT8_MM_INT4_TO_INT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_ctx ctx = 0; rknn_matmul_io_attr io{};
    if (rknn_matmul_create(&ctx, &info, &io) != 0) { printf("create failed\n"); return; }
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    std::memset(b->virt_addr, 1, io.B.size);
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        if (gap_us) std::this_thread::sleep_for(std::chrono::microseconds(gap_us));
        rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
        rknn_matmul_run(ctx);
        rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    }
    auto t1 = std::chrono::steady_clock::now();
    double total = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
    printf("  M=%d k=%4d n=%4d gap=%3dus -> %7.1f us/次（含 gap %.0f）\n",
           m, k, n, gap_us, total, gap_us);
    rknn_destroy_mem(ctx, a); rknn_destroy_mem(ctx, b); rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
}

int main() {
    printf("NPU 调用间隙对单次耗时的影响\n");
    for (int gap : {0, 200, 1000}) run(896, 4864, 8, gap, 200);
    for (int gap : {0, 200, 1000}) run(896, 896, 8, gap, 200);
    return 0;
}
