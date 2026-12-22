// RK3576 board test. Compare every head of every row to a full causal FP64 reduction.
#include "model/kv_cache.hpp"
#include "npu/attention.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

namespace {
constexpr int D = 64, H = 14 * D, KV = 2 * D, layer = 1;
constexpr double tolerance = 0.003;

const char* name(kv::Type t) {
    return t == kv::Type::F32 ? "f32" : t == kv::Type::F16 ? "f16" : "i8";
}

double test(attn_npu::Engine& engine, kv::Type type, int pos0, int m) {
    const int end = pos0 + m, capacity = end + 32;
    kv::Cache cache(2, capacity, type, true, true);
    cache.prepare(0, capacity);
    std::vector<float> keys(capacity * KV), values(capacity * KV), q(m * H);
    // I8 fixtures give each vector an exact, nonzero dyadic scale so storage
    // rounding cannot conceal a kernel error. FP32/FP16 use non-dyadic inputs.
    for (int t = 0; t < capacity; ++t) {
        for (int h = 0; h < 2; ++h) {
            const bool peak = t == 3 + h || t == 4096 || t == 8192 || t >= end;
            const float ks = peak ? 1.f/64 : 1.f/256;
            const float vs = h ? 1.f/256 : 1.f/512;
            for (int d = 0; d < D; ++d) {
                const int i = t * KV + h * D + d;
                const int k = d == 0 ? 127 : peak ? 105 + (t + d) % 22
                            : (17*t + 43*d + 7*t*d + 59*h) % 239 - 119;
                const int v = d == D-1 ? (t%2 ? -127 : 127)
                            : (19*t + 29*d + 3*t*d + 61*h) % 251 - 125;
                keys[i] = ks * k * (type == kv::Type::I8 ? 1.f : 0.9973f);
                values[i] = vs * v * (type == kv::Type::I8 ? 1.f : 0.9981f);
            }
        }
        cache.write(layer, t, keys.data() + t * KV, values.data() + t * KV);
    }
    for (int r = 0; r < m; ++r)
        for (int h = 0; h < 14; ++h)
            for (int d = 0; d < D; ++d)
                q[r*H+h*D+d] = 0.21f + 0.063f*h + ((31*r + 13*h + 37*d + h*d)%97 - 48)*0.009f;

    constexpr float guard = 1234.5f;
    std::vector<float> buf(m * H + 2, std::numeric_limits<float>::quiet_NaN());
    buf.front() = buf.back() = guard;
    float* out = buf.data() + 1;
    engine.run(cache, layer, pos0, m, q.data(), out);
    if (buf.front() != guard || buf.back() != guard)
        throw std::runtime_error("attention output buffer overrun");

    // Deliberately ignore all future rows, even those sharing a tile with this row.
    std::vector<double> scores(end);
    double worst = 0;
    for (int r = 0; r < m; ++r) for (int h = 0; h < 14; ++h) {
        const int len = pos0 + r + 1, off = r*H + h*D, head = (h/7)*D;
        for (int t = 0; t < len; ++t) {
            double dot = 0;
            for (int d = 0; d < D; ++d)
                dot += double(q[off+d]) * keys[t*KV+head+d];
            scores[t] = dot / 8.;
        }
        const double max_score = *std::max_element(scores.begin(), scores.begin()+len);
        std::array<double, D> weighted{};
        double sum = 0;
        for (int t = 0; t < len; ++t) {
            const double w = std::exp(scores[t] - max_score);
            sum += w;
            for (int d = 0; d < D; ++d)
                weighted[d] += w * values[t*KV+head+d];
        }
        for (int d = 0; d < D; ++d) {
            const double ref = weighted[d] / sum;
            const double err = std::abs(out[off+d] - ref);
            if (!(err <= tolerance)) {
                std::fprintf(stderr, "FAIL %s pos=%d m=%d row=%d head=%d dim=%d got=%.8g ref=%.8g\n",
                             name(type), pos0, m, r, h, d, out[off+d], ref);
                throw std::runtime_error("attention error exceeds 0.003");
            }
            worst = std::max(worst, err);
        }
    }
    std::printf("%s pos=%d m=%d max_abs=%.8g\n", name(type), pos0, m, worst);
    return worst;
}
} // namespace

int main() try {
    attn_npu::Engine engine;
    double worst = 0;
    constexpr int cases[][2] = {{0,1}, {0,64}, {64,39}, {128,1}, {510,6}, {4090,10}, {8192,1}};
    for (const auto& c : cases)
        worst = std::max(worst, test(engine, kv::Type::F32, c[0], c[1]));
    for (auto type : {kv::Type::F16, kv::Type::I8})
        worst = std::max(worst, test(engine, type, 510, 6));
    std::printf("PASS 9 attention cases max_abs=%.8g\n", worst);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
