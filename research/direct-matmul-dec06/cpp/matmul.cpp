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
    size_t bbytes = 0;
    rknn_tensor_mem *a = nullptr, *b = nullptr, *c = nullptr;
    void init(int k, int n, int bits) {
        rknn_matmul_info info{};
        info.M = 1;
        info.K = k;
        info.N = n;
        info.type = bits == 4 ? RKNN_INT8_MM_INT4_TO_INT32 : RKNN_INT8_MM_INT8_TO_INT32;
        info.B_layout = RKNN_MM_LAYOUT_NATIVE;
        rknn_matmul_io_attr io{};
        checked(rknn_matmul_create(&ctx, &info, &io), "create");
        ready = true;
        const size_t expect_b = size_t(k) * n * bits / 8;
        require(io.B.size == expect_b && io.A.size >= size_t(k) && io.C.size >= size_t(n) * 4,
                "unexpected RKNN tensor size");
        bbytes = io.B.size;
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

static uint32_t next_block_id() {
    static uint32_t counter = 0;
    return ++counter;
}

void Backend::upload(uint32_t id, const Tile &t, const void *w, size_t wbytes, int bits) {
#ifndef QWEN_CPU
    auto it = resident.find(id);
    require(it == resident.end(), "duplicate block id");
    auto op = std::make_unique<Context>();
    op->init(t.k, t.n, bits);
    require(wbytes <= op->bbytes, "weight buffer too small");
    std::memcpy(op->b->virt_addr, w, wbytes);
    checked(rknn_mem_sync(op->ctx, op->b, RKNN_MEMORY_SYNC_TO_DEVICE), "sync B");
    uploaded += wbytes;
    resident.emplace(id, std::move(op));
#else
    (void)id; (void)t; (void)w; (void)wbytes; (void)bits;
#endif
}

void Backend::multiply(uint32_t id, const Tile &t, const void *w, size_t wbytes, int bits,
                       const int8_t *x, int32_t *y) {
#ifndef QWEN_CPU
    // 权重在 upload() 时已常驻设备；这里只写 A、跑、读 C
    (void)w; (void)wbytes; (void)bits;
    auto it = resident.find(id);
    require(it != resident.end(), "block not resident");
    Context *op = it->second.get();
    std::memcpy(op->a->virt_addr, x, t.k);
    checked(rknn_mem_sync(op->ctx, op->a, RKNN_MEMORY_SYNC_TO_DEVICE), "sync A");
    checked(rknn_matmul_run(op->ctx), "run");
    checked(rknn_mem_sync(op->ctx, op->c, RKNN_MEMORY_SYNC_FROM_DEVICE), "sync C");
    const auto *out = static_cast<const int32_t *>(op->c->virt_addr);
    for (int r = 0; r < t.n; ++r) {
        y[r] += out[r];
    }
#else
    (void)id;
    (void)wbytes;
    const auto *q = static_cast<const uint8_t *>(w);
    const auto *qs = static_cast<const int8_t *>(w);
    size_t b = 0;
    for (int nb = 0; nb < t.n; nb += 32) {
        for (int kb = 0; kb < t.k; kb += 32) {
            const int rows = std::min(32, t.n - nb), cols = std::min(32, t.k - kb);
            for (int r = 0; r < rows; ++r) {
                int32_t acc = 0;
                if (bits == 4) {
                    for (int c = 0; c < cols; c += 2) {
                        const auto packed = q[b++];
                        const int lo = ((packed & 15) ^ 8) - 8, hi = ((packed >> 4) ^ 8) - 8;
                        acc += lo * x[kb + c];
                        if (c + 1 < cols) {
                            acc += hi * x[kb + c + 1];
                        }
                    }
                } else {
                    for (int c = 0; c < cols; ++c) {
                        acc += int32_t(qs[b++]) * x[kb + c];
                    }
                }
                y[nb + r] += acc;
            }
        }
    }
#endif
    ++calls;
}

Linear::Linear(const fs::path &dir, const std::string &key, const Projection &p, Backend &backend)
    : n(p.n), k(p.k) {
    scales = read_array<float>(dir / (key + ".scale"), n);
    if (p.bias) {
        bias = read_array<float>(dir / (key + ".bias.f32"), n);
    }
    for (auto t : tiles(n, k)) {
        Block b{t, next_block_id(), read_array<uint8_t>(dir / tile_name(key, t), t.n * t.k / 2)};
        backend.upload(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4);
#ifndef QWEN_CPU
        b.bytes.clear();          // 常驻设备后释放 host 副本（容量保留，避免反复分配）
        b.bytes.shrink_to_fit();
#endif
        blocks.push_back(std::move(b));
    }
}
std::vector<int32_t> Linear::integer(Backend &backend, const std::vector<int8_t> &x) const {
    require(x.size() == size_t(k), "linear input shape mismatch");
    std::vector<int32_t> y(n);
    for (auto &b : blocks) {
        backend.multiply(b.id, b.tile, b.bytes.data(), b.bytes.size(), 4, x.data() + b.tile.col,
                         y.data() + b.tile.row);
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

Head::Head(const std::vector<uint16_t> &table, int vocab_size, int hidden_size, int head_bits,
           Backend &backend)
    : n(vocab_size), k(hidden_size), bits(head_bits) {
    require(table.size() == size_t(n) * k, "vocabulary table size mismatch");
    for (int i = 0; i < n; i += rows_per_tile) {
        Block b;
        b.tile = {i, 0, std::min(rows_per_tile, n - i), k};
        b.id = next_block_id();
        b.scales.resize(b.tile.n);
        for (int r = 0; r < b.tile.n; ++r) {
            const uint16_t *row = table.data() + size_t(i + r) * k;
            float peak = 0;
            for (int c = 0; c < k; ++c) {
                peak = std::max(peak, std::abs(bf16(row[c])));
            }
            b.scales[r] = peak == 0 ? 1.f : peak / float(bits == 4 ? 7 : 127);
        }
        // NPU 的 B 是 NATIVE 布局：按 32x32 块顺序（[nb][kb] → 块内行优先）打包。
        // bits=8 每元素 1 字节；bits=4 每字节压两列（低半字节 = 偶列），与 4bit 投影同构。
        const int limit = bits == 4 ? 7 : 127;
        b.codes.assign(size_t(b.tile.n) * k * bits / 8, 0);
        size_t pos = 0;
        for (int nb = 0; nb < b.tile.n; nb += 32) {
            for (int kb = 0; kb < k; kb += 32) {
                const int rows = std::min(32, b.tile.n - nb), cols = std::min(32, k - kb);
                for (int r = 0; r < rows; ++r) {
                    const uint16_t *row = table.data() + size_t(i + nb + r) * k + kb;
                    const float s = b.scales[nb + r];
                    if (bits == 4) {
                        for (int c = 0; c < cols; c += 2) {
                            const auto lo = uint8_t(code(bf16(row[c]), s, limit) & 15);
                            const auto hi = uint8_t(code(bf16(row[c + 1]), s, limit) & 15);
                            b.codes[pos++] = uint8_t(lo | (hi << 4));
                        }
                    } else {
                        for (int c = 0; c < cols; ++c) {
                            b.codes[pos++] = uint8_t(code(bf16(row[c]), s, limit) & 0xFF);
                        }
                    }
                }
            }
        }
        backend.upload(b.id, b.tile, b.codes.data(), b.codes.size(), bits);
#ifndef QWEN_CPU
        b.codes.clear();
        b.codes.shrink_to_fit();
#endif
        blocks.push_back(std::move(b));
    }
}
Vec Head::forward(Backend &backend, const Vec &x) const {
    require(x.size() == size_t(k), "head input shape mismatch");
    const float s = activation_scale(x.data(), k);
    std::vector<int8_t> q(k);
    for (int j = 0; j < k; ++j) {
        q[j] = code(x[j], s, 127);
    }
    std::vector<int32_t> accum(n);
    for (auto &b : blocks) {
        backend.multiply(b.id, b.tile, b.codes.data(), b.codes.size(), bits, q.data(),
                         accum.data() + b.tile.row);
    }
    Vec y(n);
    for (int i = 0; i < n; ++i) {
        y[i] = float(accum[i]) * s * blocks[size_t(i) / rows_per_tile].scales[i % rows_per_tile];
    }
    return y;
}
size_t Head::bytes() const {
    size_t total = 0;
    for (auto &b : blocks) {
        total += b.codes.size() + b.scales.size() * sizeof(float);
    }
    return total;
}
} // namespace qwen
