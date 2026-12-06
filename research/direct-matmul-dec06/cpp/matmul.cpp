#include "matmul.hpp"
#ifndef QWEN_CPU
#include "rknn_matmul_api.h"
#endif

namespace qwen {
#ifndef QWEN_CPU
static void checked(int rc, const char *name) {
    require(rc == 0, std::string(name) + ": " + std::to_string(rc));
}
struct Backend::Context {
    rknn_matmul_ctx ctx{};
    bool ready = false;
    rknn_tensor_mem *a = nullptr, *b = nullptr, *c = nullptr;
    void init(int k, int n) {
        rknn_matmul_info info{};
        info.M = 1;
        info.K = k;
        info.N = n;
        info.type = RKNN_INT8_MM_INT4_TO_INT32;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        rknn_matmul_io_attr io{};
        checked(rknn_matmul_create(&ctx, &info, &io), "create");
        ready = true;
        require(io.B.size == size_t(k) * n / 2 && io.A.size >= size_t(k) && io.C.size >= size_t(n) * 4,
                "unexpected RKNN tensor size");
        a = rknn_create_mem(ctx, io.A.size);
        b = rknn_create_mem(ctx, io.B.size);
        c = rknn_create_mem(ctx, io.C.size);
        require(a && b && c, "RKNN allocation failed");
        std::memset(a->virt_addr, 0, io.A.size);
        checked(rknn_matmul_set_io_mem(ctx, a, &io.A), "bind A");
        checked(rknn_matmul_set_io_mem(ctx, b, &io.B), "bind B");
        checked(rknn_matmul_set_io_mem(ctx, c, &io.C), "bind C");
    }
    ~Context() {
        if (c) {
            rknn_destroy_mem(ctx, c);
        }
        if (b) {
            rknn_destroy_mem(ctx, b);
        }
        if (a) {
            rknn_destroy_mem(ctx, a);
        }
        if (ready) {
            rknn_matmul_destroy(ctx);
        }
    }
};
#else
struct Backend::Context {};
#endif
Backend::Backend() = default;
Backend::~Backend() = default;

void Backend::multiply(const Tile &t, const std::vector<uint8_t> &w, const int8_t *x, int32_t *y) {
#ifndef QWEN_CPU
    auto &op = shapes[{t.k, t.n}];
    if (!op) {
        op = std::make_unique<Context>();
        op->init(t.k, t.n);
    }
    std::memcpy(op->a->virt_addr, x, t.k);
    std::memcpy(op->b->virt_addr, w.data(), w.size());
    checked(rknn_mem_sync(op->ctx, op->a, RKNN_MEMORY_SYNC_TO_DEVICE), "sync A");
    checked(rknn_mem_sync(op->ctx, op->b, RKNN_MEMORY_SYNC_TO_DEVICE), "sync B");
    checked(rknn_matmul_run(op->ctx), "run");
    checked(rknn_mem_sync(op->ctx, op->c, RKNN_MEMORY_SYNC_FROM_DEVICE), "sync C");
    const auto *out = static_cast<const int32_t *>(op->c->virt_addr);
    for (int r = 0; r < t.n; ++r) {
        y[r] += out[r];
    }
#else
    size_t b = 0;
    for (int nb = 0; nb < t.n; nb += 32) {
        for (int kb = 0; kb < t.k; kb += 32) {
            for (int r = 0; r < 32; ++r) {
                for (int c = 0; c < 32; c += 2) {
                    auto packed = w[b++];
                    int lo = (packed & 15) ^ 8, hi = (packed >> 4) ^ 8;
                    y[nb + r] += (lo - 8) * x[kb + c] + (hi - 8) * x[kb + c + 1];
                }
            }
        }
    }
#endif
    ++calls;
}
Linear::Linear(const fs::path &dir, const std::string &key, const Projection &p) : n(p.n), k(p.k) {
    scales = read_array<float>(dir / (key + ".scale"), n);
    if (p.bias) {
        bias = read_array<float>(dir / (key + ".bias.f32"), n);
    }
    for (auto t : tiles(n, k)) {
        blocks.push_back({t, read_array<uint8_t>(dir / tile_name(key, t), t.n * t.k / 2)});
    }
}
std::vector<int32_t> Linear::integer(Backend &backend, const std::vector<int8_t> &x) const {
    require(x.size() == size_t(k), "linear input shape mismatch");
    std::vector<int32_t> y(n);
    for (auto &b : blocks) {
        backend.multiply(b.tile, b.bytes, x.data() + b.tile.col, y.data() + b.tile.row);
    }
    return y;
}
Vec Linear::forward(Backend &backend, const Vec &x) const {
    require(x.size() == size_t(k), "linear input shape mismatch");
    float s = activation_scale(x.data(), k);
    std::vector<int8_t> q(k);
    for (int j = 0; j < k; ++j) {
        q[j] = code(x[j], s, 127);
    }
    auto accum = integer(backend, q);
    Vec y(n);
    for (int i = 0; i < n; ++i) {
        y[i] = float(accum[i]) * s * scales[i] + (bias.empty() ? 0.f : bias[i]);
    }
    return y;
}
} // namespace qwen
