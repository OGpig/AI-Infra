#include <cstdio>
#include "rknn_matmul_api.h"
int main() {
    rknn_matmul_info_t info{};
    info.M = 1; info.K = 896; info.N = 896;
    info.type = RKNN_FLOAT16_MM_INT4_TO_FLOAT16;              // W4A16
    info.B_layout = 1;                                        // NATIVE
    info.B_quant_type = RKNN_QUANT_TYPE_PER_GROUP_SYM;        // 分组 4bit
    rknn_matmul_ctx ctx = 0;
    int r = rknn_matmul_create(&ctx, &info, nullptr);
    rknn_matmul_run(ctx);
    rknn_matmul_destroy(ctx);
    printf("create ret=%d\n", r);
    return 0;
}
