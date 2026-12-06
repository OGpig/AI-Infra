#include "decoder.hpp"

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

Decoder::Decoder(const fs::path &dir, bool int8, bool head_on_npu) : kv8(int8), head_npu(head_on_npu) {
    auto c = json_file(dir / "manifest.json");
    validate_config(c);
    require(c.at("format") == "qwen-w4a8-cpp-v1", "unknown package");
    epsilon = c.at("rms_norm_eps");
    theta = c.at("rope_theta");
    limit = c.at("max_position_embeddings");
    embed = read_array<uint16_t>(dir / "embedding.bf16", size_t(vocab) * hidden);
    final_norm = read_array<float>(dir / "model.norm.weight.f32", hidden);
    if (head_npu) {
        // 把 BF16 词表按行量化成 INT8，交给 NPU 做 GEMV（一次性，约 1.4 亿次量化）
        head = std::make_unique<Head>(embed, vocab, hidden, backend);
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
        Vec h = norm(x, layer.attention_norm);
        Vec q = project(Query, h), k = project(Key, h), v = project(Value, h);
        rotate(q, cs, sn);
        rotate(k, cs, sn);
        layer.cache.emplace_back(CachedTensor(std::move(k), kv8), CachedTensor(std::move(v), kv8));
        Vec att = project(AttentionOutput, attend(q, layer));
        for (int i = 0; i < hidden; ++i) {
            x[i] += att[i];
        }
        h = norm(x, layer.mlp_norm);
        Vec gate = project(Gate, h), up = project(Up, h);
        for (int i = 0; i < inner; ++i) {
            gate[i] = gate[i] / (1.f + std::exp(-std::clamp(gate[i], -80.f, 80.f))) * up[i];
        }
        Vec down = project(Down, gate);
        for (int i = 0; i < hidden; ++i) {
            x[i] += down[i];
        }
    }
    return norm(x, final_norm);
}
Vec Decoder::logits(const Vec &x) {
    if (head) {
        return head->forward(backend, x);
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
