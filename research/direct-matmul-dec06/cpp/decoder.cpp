#include "decoder.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
struct Profile {
    double norm = 0, qkv = 0, attn = 0, proj = 0, mlp = 0, head = 0;
    size_t steps = 0, heads = 0;
    ~Profile() {
        if (!std::getenv("QWEN_PROFILE") || steps == 0) {
            return;
        }
        std::fprintf(stderr,
                     "[profile] steps=%zu per-step(ms): norm=%.2f qkv=%.2f attn=%.2f "
                     "o_proj=%.2f mlp=%.2f head=%.2f\n",
                     steps, norm / steps, qkv / steps, attn / steps, proj / steps,
                     mlp / steps, head / steps);
    }
};
Profile prof;
inline double since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}
} // namespace

namespace qwen {
CachedTensor::CachedTensor(Vec x, bool int8) {
    if (!int8) {
        fp = std::move(x);
        return;
    }
    codes.resize(x.size());
    for (size_t h = 0; h < x.size(); h += dim) {
        float s = activation_scale(x.data() + h, dim);
        scales.push_back(s);
        for (int i = 0; i < dim; ++i) {
            codes[h + i] = code(x[h + i], s, 127);
        }
    }
}
float CachedTensor::at(int i) const { return codes.empty() ? fp[i] : codes[i] * scales[i / dim]; }
size_t CachedTensor::bytes() const { return (fp.size() + scales.size()) * sizeof(float) + codes.size(); }

Decoder::Decoder(const fs::path &dir, bool int8, int bits) : kv8(int8), head_bits(bits) {
    auto c = json_file(dir / "manifest.json");
    validate_config(c);
    require(c.at("format") == "qwen-w4a8-cpp-v1", "unknown package");
    epsilon = c.at("rms_norm_eps");
    theta = c.at("rope_theta");
    limit = c.at("max_position_embeddings");
    embed = read_array<uint16_t>(dir / "embedding.bf16", size_t(vocab) * hidden);
    final_norm = read_array<float>(dir / "model.norm.weight.f32", hidden);
    if (head_bits > 0) {
        // 把 BF16 词表按行量化成 INT8/INT4，交给 NPU 做 GEMV（一次性，约 1.4 亿次量化）
        head = std::make_unique<Head>(embed, vocab, hidden, head_bits, backend);
    }
    for (int l = 0; l < layers; ++l) {
        Layer b;
        auto base = prefix(l);
        b.attention_norm = read_array<float>(dir / (base + "input_layernorm.weight.f32"), hidden);
        b.mlp_norm = read_array<float>(dir / (base + "post_attention_layernorm.weight.f32"), hidden);
        for (auto &p : projections) {
            b.linear.emplace_back(dir, base + p.suffix, p, backend);
        }
        blocks.push_back(std::move(b));
    }
}
Vec Decoder::norm(const Vec &x, const Vec &w) const {
    float sum = 0;
    for (float f : x) {
        sum += f * f;
    }
    float rms = std::sqrt(sum / x.size() + epsilon);
    Vec out(x.size());
    for (size_t i = 0; i < x.size(); ++i) {
        out[i] = x[i] / rms * w[i];
    }
    return out;
}
static void rotate(Vec &x, const Vec &cs, const Vec &sn) {
    for (size_t h = 0; h < x.size(); h += dim) {
        for (int d = 0; d < dim / 2; ++d) {
            float a = x[h + d], b = x[h + d + dim / 2];
            x[h + d] = a * cs[d] - b * sn[d];
            x[h + d + dim / 2] = b * cs[d] + a * sn[d];
        }
    }
}
static Vec attend(const Vec &q, const Layer &layer) {
    Vec out(hidden), scores(layer.cache.size());
    for (int h = 0; h < heads; ++h) {
        int qoff = h * dim, koff = h / (heads / kv_heads) * dim;
        for (size_t t = 0; t < scores.size(); ++t) {
            float dot = 0;
            for (int d = 0; d < dim; ++d) {
                dot += q[qoff + d] * layer.cache[t].first.at(koff + d);
            }
            scores[t] = dot / std::sqrt(float(dim));
        }
        float peak = *std::max_element(scores.begin(), scores.end()), total = 0;
        for (float &s : scores) {
            s = std::exp(s - peak);
            total += s;
        }
        for (size_t t = 0; t < scores.size(); ++t) {
            float prob = scores[t] / total;
            for (int d = 0; d < dim; ++d) {
                out[qoff + d] += prob * layer.cache[t].second.at(koff + d);
            }
        }
    }
    return out;
}
Vec Decoder::step(int id) {
    require(id >= 0 && id < vocab && positions() < size_t(limit),
            "invalid token or context limit reached");
    Vec x(hidden), cs(dim / 2), sn(dim / 2);
    for (int i = 0; i < hidden; ++i) {
        x[i] = bf16(embed[id * hidden + i]);
    }
    for (int i = 0; i < dim / 2; ++i) {
        float angle = float(positions()) * std::pow(theta, -2.f * i / dim);
        cs[i] = std::cos(angle);
        sn[i] = std::sin(angle);
    }
    for (auto &layer : blocks) {
        auto project = [&](int i, const Vec &v) { return layer.linear[i].forward(backend, v); };
        auto t0 = std::chrono::steady_clock::now();
        Vec h = norm(x, layer.attention_norm);
        prof.norm += since(t0);
        t0 = std::chrono::steady_clock::now();
        Vec q = project(Query, h), k = project(Key, h), v = project(Value, h);
        prof.qkv += since(t0);
        rotate(q, cs, sn);
        rotate(k, cs, sn);
        layer.cache.emplace_back(CachedTensor(std::move(k), kv8), CachedTensor(std::move(v), kv8));
        t0 = std::chrono::steady_clock::now();
        Vec att = attend(q, layer);
        prof.attn += since(t0);
        t0 = std::chrono::steady_clock::now();
        Vec proj = project(AttentionOutput, att);
        prof.proj += since(t0);
        for (int i = 0; i < hidden; ++i) {
            x[i] += proj[i];
        }
        t0 = std::chrono::steady_clock::now();
        h = norm(x, layer.mlp_norm);
        prof.norm += since(t0);
        t0 = std::chrono::steady_clock::now();
        Vec gate = project(Gate, h), up = project(Up, h);
        prof.mlp += since(t0);
        for (int i = 0; i < inner; ++i) {
            gate[i] = gate[i] / (1.f + std::exp(-std::clamp(gate[i], -80.f, 80.f))) * up[i];
        }
        t0 = std::chrono::steady_clock::now();
        Vec down = project(Down, gate);
        prof.mlp += since(t0);
        for (int i = 0; i < hidden; ++i) {
            x[i] += down[i];
        }
    }
    ++prof.steps;
    auto t5 = std::chrono::steady_clock::now();
    Vec out = norm(x, final_norm);
    prof.norm += since(t5);
    return out;
}
Vec Decoder::logits(const Vec &x) {
    if (head) {
        auto t0 = std::chrono::steady_clock::now();
        Vec out = head->forward(backend, x);
        prof.head += since(t0);
        return out;
    }
    Vec out(vocab);
    for (int id = 0; id < vocab; ++id) {
        for (int d = 0; d < hidden; ++d) {
            out[id] += bf16(embed[id * hidden + d]) * x[d];
        }
    }
    return out;
}
size_t Decoder::cache_bytes() const {
    size_t bytes = 0;
    for (auto &l : blocks) {
        for (auto &kv : l.cache) {
            bytes += kv.first.bytes() + kv.second.bytes();
        }
    }
    return bytes;
}
Json check_projections(const fs::path &dir) {
    Backend backend;
    size_t count = 0;
    for (int l = 0; l < layers; ++l) {
        for (auto &p : projections) {
            auto key = prefix(l) + p.suffix;
            Linear linear(dir, key, p, backend);
            std::vector<int8_t> x(p.k);
            for (int j = 0; j < p.k; ++j) {
                x[j] = (j * 117 + 19) % 255 - 127;
            }
            require(linear.integer(backend, x) == read_array<int32_t>(dir / (key + ".ref"), p.n),
                    "integer reference mismatch: " + key);
            count += p.n;
        }
    }
    return {{"exact_projections", layers * 7}, {"exact_values", count}, {"tile_calls", backend.calls}};
}
} // namespace qwen
