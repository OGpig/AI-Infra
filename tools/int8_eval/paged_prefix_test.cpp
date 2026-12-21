// Build with -std=c++17 -Isrc/cpp. No RKNN runtime required.
#include "model/kv_cache.hpp"

#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace {
using kv::Cache;
using kv::Type;
constexpr int layers = 2;

void check(bool ok) {
    if (!ok) throw std::runtime_error("incorrect shared KV data or page count");
}

template<class F> void rejects(F f) {
    try { f(); } catch (const std::exception&) { return; }
    throw std::runtime_error("invalid KV operation accepted");
}

// Constant magnitude per vector keeps test values representable in all three formats.
void token(Cache& c, int pos, int branch, bool write) {
    for (int l = 0; l < layers; ++l) {
        float k[128], v[128], scratch[64];
        for (int d = 0; d < 128; ++d) {
            k[d] = (1 + pos + 64*branch + 256*l + 512*(d/64)) * (d%2 ? -1.f : 1.f);
            v[d] = -k[d];
        }
        if (write) c.write(l, pos, k, v);
        else for (int h : {0, 1}) for (bool value : {false, true}) {
            const float* x = c.read(l, pos, h, value, scratch);
            for (int d = 0; d < 64; ++d)
                check(std::abs(x[d] - (value ? v : k)[64*h+d]) < 0.001f);
        }
    }
}

void run(Type type, bool head_first) {
    const size_t page = 16 * layers * 2 * 2 *
                        (type == Type::F32 ? 256 : type == Type::F16 ? 128 : 68);
    Cache a(layers, 64, type, head_first, true);
    {
        Cache b(layers, 64, type, head_first, true);
        {
            Cache src(layers, 64, type, head_first, true);
            src.ensure(32);
            for (int p = 0; p < 32; ++p) token(src, p, 0, true);
            rejects([&]{ a.share_prefix(src, 31); });
            rejects([&]{ a.share_prefix(src, 48); });
            rejects([&]{ Cache(2, 16, type, head_first, true).share_prefix(src, 32); });
            rejects([&]{ Cache(2, 64, type, head_first, false).share_prefix(src, 32); });
            rejects([&]{ Cache(1, 64, type, head_first, true).share_prefix(src, 32); });
            rejects([&]{ Cache(2, 64, type, !head_first, true).share_prefix(src, 32); });
            const Type other = type == Type::F32 ? Type::I8 : Type::F32;
            rejects([&]{ Cache(2, 64, other, head_first, true).share_prefix(src, 32); });
            a.share_prefix(src, 32);
            b.share_prefix(src, 32);
            rejects([&]{ a.share_prefix(src, 16); });
            rejects([&]{ token(src, 0, 1, true); });
            rejects([&]{ token(b, 31, 2, true); });
            check(Cache::unique_bytes({&src, &a, &b}) == 2*page);
            src.ensure(33);
            token(src, 32, 0, true);
            check(Cache::unique_bytes({&src, &a, &b}) == 3*page);
        }
        check(Cache::unique_bytes({&a, &b}) == 2*page);
        a.ensure(33);
        b.ensure(49);
        token(a, 32, 1, true);
        for (int p = 32; p < 49; ++p) token(b, p, 2, true);
        check(Cache::unique_bytes({&a, &b}) == 5*page);
        token(a, 32, 1, false);
        for (int p = 0; p < 49; ++p) token(b, p, p < 32 ? 0 : 2, false);
    }
    check(Cache::unique_bytes({&a}) == 3*page);
    for (int p = 0; p < 33; ++p) token(a, p, p < 32 ? 0 : 1, false);
}
} // namespace

int main() {
    for (auto type : {Type::F32, Type::F16, Type::I8})
        for (bool head_first : {false, true}) run(type, head_first);
    std::puts("PASS shared KV prefix lifecycle (3 formats x 2 layouts)");
}
