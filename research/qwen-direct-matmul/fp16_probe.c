/* Small independent layout control: read a normal-layout FP16 B and select K rows. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rknn_matmul_api.h"

int main(void) {
    const int k=896, n=128;
    const int cols[] = {0,1,31,32,63,64,127,128,895};
    int rc=1;
    rknn_matmul_ctx ctx=0;
    rknn_matmul_info info={.M=1,.K=k,.N=n,.type=RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32};
    rknn_matmul_io_attr io={0};
    if (rknn_matmul_create(&ctx,&info,&io)) return 1;
    rknn_tensor_mem *a=rknn_create_mem(ctx,io.A.size), *b=rknn_create_mem(ctx,io.B.size),
                    *c=rknn_create_mem(ctx,io.C.size);
    if (!a || !b || !c || io.B.size != (size_t)k*n*2 ||
        io.A.size < (size_t)k*2 || io.C.size < (size_t)n*4) goto done;
    if (fread(b->virt_addr,1,io.B.size,stdin) != io.B.size ||
        rknn_matmul_set_io_mem(ctx,a,&io.A) || rknn_matmul_set_io_mem(ctx,b,&io.B) ||
        rknn_matmul_set_io_mem(ctx,c,&io.C) ||
        rknn_mem_sync(ctx,b,RKNN_MEMORY_SYNC_TO_DEVICE)) goto done;
    for (size_t j=0;j<sizeof(cols)/sizeof(cols[0]);++j) {
        memset(a->virt_addr,0,io.A.size);
        ((uint16_t *)a->virt_addr)[cols[j]]=0x3c00;
        if (rknn_mem_sync(ctx,a,RKNN_MEMORY_SYNC_TO_DEVICE) || rknn_matmul_run(ctx) ||
            rknn_mem_sync(ctx,c,RKNN_MEMORY_SYNC_FROM_DEVICE) ||
            fwrite(c->virt_addr,4,n,stdout)!=(size_t)n) goto done;
    }
    rc=0;
done:
    if (c) rknn_destroy_mem(ctx,c);
    if (b) rknn_destroy_mem(ctx,b);
    if (a) rknn_destroy_mem(ctx,a);
    rknn_matmul_destroy(ctx);
    return rc;
}
