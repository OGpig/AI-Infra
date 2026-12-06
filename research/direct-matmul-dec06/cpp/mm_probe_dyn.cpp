// 16.3 实测：create_dynamic_shape 的可行配置（库内部可能抛 C++ 异常）
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include "rknn_matmul_api.h"

static void try_cfg(int k, int n, const int *ms, int cnt) {
    rknn_matmul_info info{};
    info.K = k; info.N = n; info.type = RKNN_INT8_MM_INT4_TO_INT32;
    info.B_layout = RKNN_MM_LAYOUT_NATIVE;
    rknn_matmul_shape sh[4]{};
    for (int i = 0; i < cnt; ++i) { sh[i].M = ms[i]; sh[i].K = k; sh[i].N = n; }
    rknn_matmul_io_attr io[4]{};
    rknn_matmul_ctx ctx = 0;
    int rc = -999;
    try {
        rc = rknn_matmul_create_dynamic_shape(&ctx, &info, cnt, sh, io);
    } catch (const std::exception &e) {
        printf("  k=%d n=%d cnt=%d -> 抛异常: %s\n", k, n, cnt, e.what());
        return;
    }
    printf("  k=%d n=%d cnt=%d -> rc=%d", k, n, cnt, rc);
    if (rc == 0) {
        printf("  B:", 0);
        for (int i = 0; i < cnt; ++i) printf(" [M=%d A=%u B=%u C=%u]", sh[i].M, io[i].A.size, io[i].B.size, io[i].C.size);
        bool share = true;
        for (int i = 1; i < cnt; ++i) share &= (io[i].B.size == io[0].B.size);
        printf("  共享B=%s", share ? "是" : "否");
        rknn_matmul_destroy(ctx);
    }
    printf("\n");
}

int main() {
    const int a2[] = {1, 64}, a3[] = {1, 8, 64}, a1[] = {1};
    printf("create_dynamic_shape 配置探测\n");
    try_cfg(896, 4864, a2, 2);
    try_cfg(896, 4864, a3, 3);
    try_cfg(896, 4864, a1, 1);
    try_cfg(896, 896, a2, 2);
    return 0;
}
