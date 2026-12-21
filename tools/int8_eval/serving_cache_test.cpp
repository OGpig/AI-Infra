// No RKNN dependency. Run on the build host and the target.
#include "model/kv_cache.hpp"

#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>

namespace {
using kv::Cache;
using kv::Type;

void check(bool ok) {
    if (!ok) throw std::runtime_error("KV serving test failed");
}

template<class Error = std::exception, class F>
void rejects(F op) {
    try { op(); } catch (const Error&) { return; }
    throw std::runtime_error("invalid KV operation succeeded");
}

void fill(Cache& c, int pos, int value) {
    float x[128], y[128];
    std::fill_n(x, 128, float(value));
    std::fill_n(y, 128, -float(value));
    c.write(0, pos, x, y);
}

void verify(const Cache& c, int pos, int value) {
    float scratch[64];
    for (int h : {0,1}) for (bool v : {false,true}) {
        const auto* x = c.read(0, pos, h, v, scratch);
        for (int d = 0; d < 64; ++d)
            check(std::abs(x[d] - float(v ? -value : value)) < 0.001f);
    }
}

void branch(int s, Type t) {
    Cache::Pool pool(1, t, s, 4);
    const auto table = [&] { return std::make_unique<Cache>(1, 4*s, t, true, true, s, &pool); };
    auto parent = table(), a = table(), b = table();
    check(pool.allocated() == 0);
    const int n = 2*s - 1;
    parent->prepare(0, n);
    for (int i = 0; i < n; ++i) fill(*parent, i, i);
    rejects([&]{ a->share_prefix(*parent, n); });
    a->fork_prefix(*parent, n);
    b->fork_prefix(*parent, n);
    check(pool.live() == 2 && Cache::unique_bytes({a.get(),b.get(),parent.get()}) == parent->bytes());
    rejects([&]{ parent->prepare(n-1,1); });
    rejects([&]{ fill(*b, n, 4); }); // tail is still shared
    a->prepare(n, 1);
    fill(*a, n, 5);
    check(pool.live() == 3);
    // Must reserve a detached tail AND another page. Failure leaves both untouched.
    rejects<std::length_error>([&]{ parent->prepare(n, 2); });
    check(pool.live() == 3);
    parent->prepare(n, 1);
    fill(*parent, n, 6);
    check(pool.live() == 4);
    b->prepare(n, 1); // final holder can append in place
    fill(*b, n, 7);
    verify(*parent, n, 6);
    verify(*a, n, 5);
    verify(*b, n, 7);
    for (int i = 0; i < n; ++i) {
        verify(*parent, i, i);
        verify(*a, i, i);
        verify(*b, i, i);
    }
    rejects<std::length_error>([&]{ b->prepare(n+1, 1); });
    a.reset(); // cancellation immediately frees the private tail
    check(pool.live() == 3);
    b->prepare(n+1, 1);
    fill(*b, n+1, 8);
    verify(*b, n+1, 8);
    check(pool.peak() == 4 && pool.allocated() == 4);
    parent.reset();
    b.reset();
    check(pool.live() == 0);

    auto src = table(), copy = table();
    src->prepare(0, n);
    for (int i = 0; i < n; ++i) fill(*src, i, i);
    copy->copy_prefix(*src, n);
    check(pool.live() == 4 && pool.allocated() == 4);
    fill(*src, 0, 91);
    verify(*copy, 0, 0);
    copy->prepare(n, 1);
    fill(*copy, n, 9);
    verify(*copy, n, 9);
}
} // namespace

int main() {
    for (int s : {8,16,32,64})
        for (auto t : {Type::F32, Type::F16, Type::I8}) branch(s,t);
    std::unique_ptr<Cache> survivor;
    {
        Cache::Pool pool(1, Type::F32, 8, 2);
        rejects([&]{ Cache(1, 16, Type::F32, true, true, 16, &pool); });
        survivor = std::make_unique<Cache>(1, 16, Type::F32, true, true, 8, &pool);
        survivor->prepare(0, 1);
        fill(*survivor, 0, 7);
    }
    survivor->prepare(1, 8);
    verify(*survivor, 0, 7);
    std::puts("PASS KV slab reuse, COW, deep copy, exhaustion and cancellation (4 page sizes x 3 formats)");
}
