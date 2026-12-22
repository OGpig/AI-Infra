// RK3576 differential test. Both paths use the same FP16 matmuls and softmax.
#include "npu/attention.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace {
constexpr int H = 14 * 64;

void write(kv::Cache& table, int layer, int pos, int count, int seed) {
    table.prepare(pos, count);
    for (int t = pos; t < pos + count; ++t) {
        float k[128], v[128];
        for (int d = 0; d < 128; ++d) {
            k[d] = ((31*t + 43*d + 19*seed + 7*layer + (t%13)*d) % 127 - 63) * .0253f;
            v[d] = ((13*t + 17*d + 31*seed + 3*layer + (t%17)*d) % 113 - 56) * .0157f;
        }
        table.write(layer, t, k, v);
    }
}

struct Lab {
    attn_npu::Engine resident{true}, reference;
    int cases = 0, appends = 0;
    size_t values = 0;

    void compare(const kv::Cache& table, int l, int pos, int m, bool append = false) {
        ++cases;
        std::vector<float> q(m*H), expected(m*H), actual(m*H);
        for (int i = 0; i < m*H; ++i)
            q[i] = ((i*37 + 17*cases + (i%31)*cases) % 109 - 54) * .0223f;
        reference.run(table, l, pos, m, q.data(), expected.data());
        resident.reset_metrics();
        resident.run(table, l, pos, m, q.data(), actual.data());
        const auto stats = resident.metrics();
        const uint64_t calls = 2 * ((pos + m + 4095) / 4096);
        if (stats.qk != calls || stats.pv != calls)
            throw std::runtime_error("missing NPU attention calls");
        if (append && stats.packed_rows != uint64_t(2*m)) {
            std::fprintf(stderr, "case=%d layer=%d pos=%d m=%d packed=%llu expected=%d\n",
                         cases, l, pos, m, (unsigned long long)stats.packed_rows, 2*m);
            throw std::runtime_error("unexpected history repack");
        }
        for (size_t i = 0; i < actual.size(); ++i) {
            if (!std::isfinite(actual[i]) || std::memcmp(&expected[i], &actual[i], sizeof(float))) {
                std::fprintf(stderr, "case=%d layer=%d pos=%d m=%d i=%zu got=%a expected=%a\n",
                             cases, l, pos, m, i, double(actual[i]), double(expected[i]));
                throw std::runtime_error("resident output differs from full repack");
            }
        }
        appends += append;
        values += actual.size();
    }

    void growth(kv::Type type) {
        kv::Cache table(2, 8208, type, true, true);
        int pos = 0;
        // Includes an unaligned append, a 64+39 sequence, crossing W=128
        // and revisiting each layer after the other layer has run.
        for (int m : {64, 39, 1, 23, 5, 1}) {
            for (int l = 0; l < 2; ++l) {
                write(table, l, pos, m, 1);
                compare(table, l, pos, m, pos != 0);
            }
            pos += m;
        }
        // Skip intermediate forward calls. The first read must pack the gap.
        for (int end : {256, 512, 1024, 2048, 4095, 8192}) {
            write(table, 0, pos, end - pos, 2);
            compare(table, 0, end - 1, 1);
            write(table, 0, end, 3, 3);
            compare(table, 0, end, 3, true);
            pos = end + 3;
        }
        // Mutate a sealed tile without rewinding the query.
        write(table, 0, 15, 2, 9);
        write(table, 0, pos, 1, 4);
        compare(table, 0, pos, 1);
        // Rewind across tile boundaries, then expose the previously hidden suffix.
        write(table, 0, 23, 8, 5);
        compare(table, 0, 23, 8);
        write(table, 0, 31, 1, 6);
        compare(table, 0, 31, 1);
        compare(table, 0, pos, 1);
        write(table, 0, pos, 1, 7);
        compare(table, 0, pos, 1);
    }

    void forks() {
        kv::Cache::Pool pool(1, kv::Type::F32, 16, 6);
        for (int seed : {11, 22}) {
            kv::Cache src(1, 64, kv::Type::F32, true, true, 16, &pool);
            write(src, 0, 0, 31, seed);
            compare(src, 0, 30, 1);
            kv::Cache child(1, 64, kv::Type::F32, true, true, 16, &pool);
            child.fork_prefix(src, 31);
            write(child, 0, 31, 2, seed+1); // COW the partial page
            write(src, 0, 31, 2, seed+2);
            compare(child, 0, 31, 2);
            compare(src, 0, 31, 2);
            compare(child, 0, 32, 1);
            compare(src, 0, 32, 1);
        }
        if (pool.live() != 0 || pool.allocated() != 5)
            throw std::runtime_error("unexpected KV pool retention or recycling");
    }

    void rewind_padding() {
        kv::Cache table(1,128,kv::Type::F32,true,true);
        write(table,0,0,128,18);
        float k[128]{},v[128]{};
        v[0]=v[64]=100000.f; // finite FP32, overflows FP16
        table.write(0,55,k,v);
        std::vector<float> q(H,0),out(H);
        resident.run(table,0,127,1,q.data(),out.data());
        compare(table,0,31,1);  // shrink W=128 to 64
        resident.run(table,0,63,1,q.data(),out.data());
        compare(table,0,31,1);  // shrink with unchanged W
        write(table,0,32,1,7);
        compare(table,0,32,1,true);
    }
};
} // namespace

int main() try {
    Lab lab;
    for (auto type : {kv::Type::F32, kv::Type::F16, kv::Type::I8}) lab.growth(type);
    lab.forks();
    lab.rewind_padding();
    std::printf("PASS cases=%d append_checks=%d bitwise_values=%zu\n",
                lab.cases, lab.appends, lab.values);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "resident_test: %s\n", e.what());
    return 1;
}
