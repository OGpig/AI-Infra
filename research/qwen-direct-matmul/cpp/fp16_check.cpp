#include "model.hpp"
#include "rknn_matmul_api.h"
#include <iostream>
#include <memory>

namespace qwen {
struct Probe {
    rknn_matmul_ctx ctx{};
    rknn_matmul_io_attr io{};
    rknn_tensor_mem *a = nullptr, *b = nullptr, *c = nullptr;
    Probe() {
        rknn_matmul_info info{};
        info.M = 1;
        info.K = 896;
        info.N = 128;
        info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
        require(!rknn_matmul_create(&ctx, &info, &io), "create FP16 probe");
    }
    ~Probe() {
        if (a) {
            rknn_destroy_mem(ctx, a);
        }
        if (b) {
            rknn_destroy_mem(ctx, b);
        }
        if (c) {
            rknn_destroy_mem(ctx, c);
        }
        rknn_matmul_destroy(ctx);
    }
    void check(const fs::path &fixture) {
        auto w = read_array<uint16_t>(fixture, 128 * 896);
        require(io.A.size >= 896 * 2 && io.B.size == 128 * 896 * 2 && io.C.size >= 128 * 4,
                "bad FP16 IO sizes");
        a = rknn_create_mem(ctx, io.A.size);
        b = rknn_create_mem(ctx, io.B.size);
        c = rknn_create_mem(ctx, io.C.size);
        require(a && b && c, "allocate FP16 buffers");
        auto *matrix = static_cast<__fp16 *>(b->virt_addr);
        for (int n = 0; n < 128; ++n) {
            for (int k = 0; k < 896; ++k) {
                matrix[k * 128 + n] = bf16(w[n * 896 + k]);
            }
        }
        require(!rknn_matmul_set_io_mem(ctx, a, &io.A) && !rknn_matmul_set_io_mem(ctx, b, &io.B) &&
                    !rknn_matmul_set_io_mem(ctx, c, &io.C) &&
                    !rknn_mem_sync(ctx, b, RKNN_MEMORY_SYNC_TO_DEVICE),
                "bind FP16 buffers");
        for (int k : {0, 1, 31, 32, 63, 64, 127, 128, 895}) {
            std::memset(a->virt_addr, 0, io.A.size);
            static_cast<__fp16 *>(a->virt_addr)[k] = 1;
            require(!rknn_mem_sync(ctx, a, RKNN_MEMORY_SYNC_TO_DEVICE) && !rknn_matmul_run(ctx) &&
                        !rknn_mem_sync(ctx, c, RKNN_MEMORY_SYNC_FROM_DEVICE),
                    "FP16 execution");
            for (int n = 0; n < 128; ++n) {
                require(static_cast<float *>(c->virt_addr)[n] ==
                            float(static_cast<__fp16>(bf16(w[n * 896 + k]))),
                        "FP16 one-hot mismatch");
            }
        }
    }
};
} // namespace qwen
int main(int argc, char **argv) {
    try {
        qwen::require(argc == 2, "usage: qwen-fp16 K_PROJ_BF16_FIXTURE");
        qwen::Probe().check(argv[1]);
        std::cout << "1152/1152 exact FP16 one-hot outputs\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
