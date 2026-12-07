#include "rknn_matmul_api.h"
#include <initializer_list>
#include <cstdio>
#include <cstring>

int main() {
    for (auto mask : {RKNN_NPU_CORE_0, RKNN_NPU_CORE_1, RKNN_NPU_CORE_0_1}) {
        rknn_matmul_info shape{};
        shape.M=32; shape.K=896; shape.N=4864;
        shape.type=RKNN_INT8_MM_INT4_TO_INT32;
        shape.B_layout=RKNN_MM_LAYOUT_NATIVE;
        rknn_matmul_ctx ctx{};
        rknn_matmul_io_attr io{};
        if (rknn_matmul_create(&ctx,&shape,&io)) return 1;
        int rc=rknn_matmul_set_core_mask(ctx,mask);
        std::printf("mask=%d set_rc=%d",int(mask),rc);
        if (rc==0) {
            auto *a=rknn_create_mem(ctx,io.A.size), *b=rknn_create_mem(ctx,io.B.size),
                 *c=rknn_create_mem(ctx,io.C.size);
            if (!a || !b || !c) return 2;
            std::memset(a->virt_addr,1,io.A.size);
            std::memset(b->virt_addr,0x11,io.B.size);
            if (rknn_matmul_set_io_mem(ctx,a,&io.A) || rknn_matmul_set_io_mem(ctx,b,&io.B) ||
                rknn_matmul_set_io_mem(ctx,c,&io.C) || rknn_mem_sync(ctx,a,RKNN_MEMORY_SYNC_TO_DEVICE)
                || rknn_mem_sync(ctx,b,RKNN_MEMORY_SYNC_TO_DEVICE)) return 3;
            for (int i=0;i<8;++i) if (rknn_matmul_run(ctx)) return 4;
            if (rknn_mem_sync(ctx,c,RKNN_MEMORY_SYNC_FROM_DEVICE)) return 5;
            auto out=static_cast<const int*>(c->virt_addr);
            for (int i=0;i<32*4864;++i) if(out[i]!=896) return 6;
            std::printf(" jobs=8 full_int32=ok");
            rknn_destroy_mem(ctx,a); rknn_destroy_mem(ctx,b); rknn_destroy_mem(ctx,c);
        }
        std::puts(""); rknn_matmul_destroy(ctx);
    }
}
