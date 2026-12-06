// mm_bench.cpp —— 微基准：一次 rknn_matmul 调用（写 A + sync + run + sync C）到底花多久
// 构建： make mm_bench  /  aarch64-linux-gnu-g++ -O2 mm_bench.cpp -I../../../third_party/rknn/include \
//        -L../../../third_party/rknn/lib/aarch64 -lrknnrt -o mm_bench
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#include "rknn_matmul_api.h"

static double bench(int k, int n, int bits, int iters) {
    rknn_matmul_info info{};
    info.M = 1;
    info.K = k;
    info.N = n;
    info.type = bits == 4 ? RKNN_INT8_MM_INT4_TO_INT32 : RKNN_INT8_MM_INT8_TO_INT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_ctx ctx = 0;
    rknn_matmul_io_attr io{};
    if (rknn_matmul_create(&ctx, &info, &io) != 0) {
        printf("create failed k=%d n=%d bits=%d\n", k, n, bits);
        return -1;
    }
    auto *a = rknn_create_mem(ctx, io.A.size);
    auto *b = rknn_create_mem(ctx, io.B.size);
    auto *c = rknn_create_mem(ctx, io.C.size);
    std::memset(b->virt_addr, 1, io.B.size);
    rknn_matmul_set_io_mem(ctx, a, &io.A);
    rknn_matmul_set_io_mem(ctx, b, &io.B);
    rknn_matmul_set_io_mem(ctx, c, &io.C);
    rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE);

    std::vector<int8_t> x(k, 1);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        std::memcpy(a->virt_addr, x.data(), k);
        rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE);
        rknn_matmul_run(ctx);
        rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    }
    auto t1 = std::chrono::steady_clock::now();
    double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;

    // 再测"只 run，不同步 A"的下界
    auto t2 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        rknn_matmul_run(ctx);
    }
    auto t3 = std::chrono::steady_clock::now();
    double us_run = std::chrono::duration<double, std::micro>(t3 - t2).count() / iters;

    printf("  k=%4d n=%4d bits=%d  完整调用 %7.1f us   仅 run %7.1f us   B=%zu KB\n",
           k, n, bits, us, us_run, io.B.size / 1024);
    rknn_destroy_mem(ctx, a);
    rknn_destroy_mem(ctx, b);
    rknn_destroy_mem(ctx, c);
    rknn_matmul_destroy(ctx);
    return us;
}

int main() {
    printf("microbench: 一次 matmul 调用的开销\n");
    const int iters = 500;
    bench(896, 896, 4, iters);      // q_proj
    bench(896, 128, 4, iters);      // k/v_proj
    bench(896, 4864, 4, iters);     // gate/up 单 tile
    bench(4096, 896, 4, iters);     // down 的 K 分段
    bench(896, 4096, 8, iters);     // 词表头一个 tile
    return 0;
}
