#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "rknn_matmul_api.h"

typedef struct {
    rknn_matmul_ctx ctx;
    rknn_tensor_mem *a, *b, *c;
    int k, n, ready;
} op;

void mm_close(op *p) {
    if (!p) return;
    if (p->a) rknn_destroy_mem(p->ctx, p->a);
    if (p->b) rknn_destroy_mem(p->ctx, p->b);
    if (p->c) rknn_destroy_mem(p->ctx, p->c);
    if (p->ready) rknn_matmul_destroy(p->ctx);
    free(p);
}

op *mm_open(int k, int n, const void *packed, size_t bytes) {
    if (k <= 0 || k > 4096 || k % 32 || n <= 0 || n % 64 ||
        bytes != (size_t)n*k/2) return NULL;
    op *p = calloc(1, sizeof(*p));
    if (!p) return NULL;
    p->k = k; p->n = n;
    rknn_matmul_info info = {.M=1, .K=k, .N=n, .type=RKNN_INT8_MM_INT4_TO_INT32,
                             .B_layout=RKNN_MM_LAYOUT_NATIVE};
    rknn_matmul_io_attr io = {0};
    int ret = rknn_matmul_create(&p->ctx, &info, &io);
    if (ret) goto fail;
    p->ready = 1;
    if (io.B.size != bytes || io.A.size < (size_t)k || io.C.size < (size_t)n*4) {
        fprintf(stderr, "unexpected sizes: %u %u %u\n", io.A.size, io.B.size, io.C.size);
        goto fail;
    }
    p->a = rknn_create_mem(p->ctx, io.A.size);
    p->b = rknn_create_mem(p->ctx, io.B.size);
    p->c = rknn_create_mem(p->ctx, io.C.size);
    if (!p->a || !p->b || !p->c) goto fail;
    memset(p->a->virt_addr, 0, io.A.size);
    memcpy(p->b->virt_addr, packed, bytes);
    if ((ret = rknn_matmul_set_io_mem(p->ctx, p->a, &io.A)) ||
        (ret = rknn_matmul_set_io_mem(p->ctx, p->b, &io.B)) ||
        (ret = rknn_matmul_set_io_mem(p->ctx, p->c, &io.C)) ||
        (ret = rknn_mem_sync(p->ctx, p->b, RKNN_MEMORY_SYNC_TO_DEVICE))) goto fail;
    return p;
fail:
    fprintf(stderr, "mm_open K=%d N=%d ret=%d\n", k, n, ret);
    mm_close(p); return NULL;
}

int mm_bind(op *p, const void *b, size_t bytes) {
    if (bytes != (size_t)p->k*p->n/2) return -1;
    memcpy(p->b->virt_addr, b, bytes);
    return rknn_mem_sync(p->ctx, p->b, RKNN_MEMORY_SYNC_TO_DEVICE);
}

int mm_run(op *p, const int8_t *x, int32_t *y) {
    memcpy(p->a->virt_addr, x, p->k);
    int rc = rknn_mem_sync(p->ctx, p->a, RKNN_MEMORY_SYNC_TO_DEVICE);
    if (!rc) rc = rknn_matmul_run(p->ctx);
    if (!rc) rc = rknn_mem_sync(p->ctx, p->c, RKNN_MEMORY_SYNC_FROM_DEVICE);
    if (!rc) memcpy(y, p->c->virt_addr, (size_t)p->n*4);
    return rc;
}
