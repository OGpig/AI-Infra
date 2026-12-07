#include "decoder.hpp"
#include "gate_pipeline.hpp"
#include "prefill_compute.hpp"
#ifdef QWEN_PREFILL_PMU
#include "prefill_pmu.hpp"
#endif
#include "../../../tools/ttft_phase.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {
struct Profile {
    double norm = 0, qkv = 0, attn = 0, proj = 0, mlp = 0, head = 0;
    double pf_norm = 0, pf_qkv = 0, pf_rope = 0, pf_attn = 0, pf_proj = 0, pf_mlp = 0;
    double pf_silu = 0;
    size_t steps = 0, heads = 0, pf_chunks = 0, pf_tokens = 0, pf_calls = 0;
    ~Profile() {
        if (!std::getenv("QWEN_PROFILE")) {
            return;
        }
        if (steps == 0 && pf_chunks == 0) {
            return;
        }
        if (steps > 0) std::fprintf(stderr,
                     "[profile] steps=%zu per-step(ms): norm=%.2f qkv=%.2f attn=%.2f "
                     "o_proj=%.2f mlp=%.2f head=%.2f\n",
                     steps, norm / steps, qkv / steps, attn / steps, proj / steps,
                     mlp / steps, head / steps);
        if (pf_chunks > 0) {
            std::fprintf(stderr,
                         "[prefill] chunks=%zu tokens=%zu per-chunk(ms): norm=%.2f qkv=%.2f "
                         "rope=%.2f attn=%.2f o_proj=%.2f mlp=%.2f (其中 silu %.2f) => %.2f ms/token\n",
                         pf_chunks, pf_tokens, pf_norm / pf_chunks, pf_qkv / pf_chunks,
                         pf_rope / pf_chunks, pf_attn / pf_chunks, pf_proj / pf_chunks,
                         pf_mlp / pf_chunks, pf_silu / pf_chunks,
                         (pf_norm + pf_qkv + pf_rope + pf_attn + pf_proj + pf_mlp) / pf_tokens);
        }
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

Decoder::Decoder(const fs::path &dir, bool int8, int bits, int rows)
    : backend(rows), kv8(int8), head_bits(bits) {
    auto c = json_file(dir / "manifest.json");
    validate_config(c);
    require(c.at("format") == "qwen-w4a8-cpp-v1", "unknown package");
    epsilon = c.at("rms_norm_eps");
    theta = c.at("rope_theta");
    limit = c.at("max_position_embeddings");
    embed_map.open(dir / "embedding.bf16", size_t(vocab) * hidden * sizeof(uint16_t));
    embed = static_cast<const uint16_t *>(embed_map.ptr);
    final_norm = read_array<float>(dir / "model.norm.weight.f32", hidden);
    if (head_bits > 0) {
        // 把 BF16 词表按行量化成 INT8/INT4，交给 NPU 做 GEMV（一次性，约 1.4 亿次量化）
        if (fs::exists(dir / "head.0.w8")) {
            head = std::make_unique<Head>(dir, vocab, hidden, head_bits, backend);
        } else {
            head = std::make_unique<Head>(embed, vocab, hidden, head_bits, backend);
        }
    }
    for (int l = 0; l < layers; ++l) {
        Layer b;
        auto base = prefix(l);
        b.attention_norm = read_array<float>(dir / (base + "input_layernorm.weight.f32"), hidden);
        b.mlp_norm = read_array<float>(dir / (base + "post_attention_layernorm.weight.f32"), hidden);
        b.qkv = std::make_unique<Fused>(
            dir, std::vector<std::pair<std::string, Projection>>{
                     {base + "self_attn.q_proj", projections[Query]},
                     {base + "self_attn.k_proj", projections[Key]},
                     {base + "self_attn.v_proj", projections[Value]}},
            backend);
        b.linear.emplace_back(dir, base + "self_attn.o_proj", projections[AttentionOutput], backend);
        b.linear.emplace_back(dir, base + "mlp.gate_proj", projections[Gate], backend);
        b.linear.emplace_back(dir, base + "mlp.up_proj", projections[Up], backend);
        if (backend.lanes != "off") {
            b.linear[1].pin_batch(backend, 0);
            b.linear[2].pin_batch(backend, backend.lanes == "dual" || backend.lanes=="hybrid" ? 1 : 0);
        }
        b.linear.emplace_back(dir, base + "mlp.down_proj", projections[Down], backend);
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
template<bool DirectFP>
static Vec attend_heads(const Vec &q, const Layer &layer, int threads) {
    const size_t n = layer.cache.size();
    Vec out(hidden), scratch(size_t(threads) * n);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(threads) if(threads > 1)
#endif
    for (int h = 0; h < heads; ++h) {
        int lane = 0;
#ifdef _OPENMP
        lane = omp_get_thread_num();
#endif
        float *scores = scratch.data() + size_t(lane) * n;
        int qoff = h * dim, koff = h / (heads / kv_heads) * dim;
        for (size_t t = 0; t < n; ++t) {
            float dot = 0;
            const auto &key = layer.cache[t].first;
            for (int d = 0; d < dim; ++d) {
                dot += q[qoff + d] * (DirectFP ? key.fp[koff + d] : key.at(koff + d));
            }
            scores[t] = dot / std::sqrt(float(dim));
        }
        float peak = *std::max_element(scores, scores + n), total = 0;
        for (size_t t = 0; t < n; ++t) {
            scores[t] = std::exp(scores[t] - peak);
            total += scores[t];
        }
        for (size_t t = 0; t < n; ++t) {
            float prob = scores[t] / total;
            const auto &value = layer.cache[t].second;
            for (int d = 0; d < dim; ++d) {
                out[qoff + d] += prob * (DirectFP ? value.fp[koff + d] : value.at(koff + d));
            }
        }
    }
    return out;
}
static void norm_rows(float *x, int m, const Vec &w, float eps) {
    const int n = int(w.size());
    for (int r = 0; r < m; ++r) {
        float *row = x + size_t(r) * n;
        float sum = 0;
        for (int i = 0; i < n; ++i) {
            sum += row[i] * row[i];
        }
        const float rms = std::sqrt(sum / n + eps);
        for (int i = 0; i < n; ++i) {
            row[i] = row[i] / rms * w[i];
        }
    }
}

static Vec attend_upto(const Vec &q, const Layer &layer, size_t upto) {
    Vec out(hidden), scores(upto);
    const float inv = 1.f / std::sqrt(float(dim));
    // FP32 KV 走裸指针快路径，让编译器按 NEON 4 宽向量化；INT8 KV 才回到逐元素反量化。
    const bool f32kv = !layer.cache.empty() && !layer.cache[0].first.fp.empty();
    for (int h = 0; h < heads; ++h) {
        const int qoff = h * dim, koff = h / (heads / kv_heads) * dim;
        const float *qp = q.data() + qoff;
        if (f32kv) {
            for (size_t t = 0; t < upto; ++t) {
                const float *kp = layer.cache[t].first.fp.data() + koff;
                float acc[4] = {0, 0, 0, 0};
                for (int d = 0; d < dim; d += 4) {
                    acc[0] += qp[d] * kp[d];
                    acc[1] += qp[d + 1] * kp[d + 1];
                    acc[2] += qp[d + 2] * kp[d + 2];
                    acc[3] += qp[d + 3] * kp[d + 3];
                }
                scores[t] = (acc[0] + acc[1] + acc[2] + acc[3]) * inv;
            }
        } else {
            for (size_t t = 0; t < upto; ++t) {
                float dot = 0;
                for (int d = 0; d < dim; ++d) {
                    dot += qp[d] * layer.cache[t].first.at(koff + d);
                }
                scores[t] = dot * inv;
            }
        }
        const float peak = *std::max_element(scores.begin(), scores.end());
        float total = 0;
        for (float &s : scores) {
            s = std::exp(s - peak);
            total += s;
        }
        const float nrm = 1.f / total;
        float *op = out.data() + qoff;
        if (f32kv) {
            for (size_t t = 0; t < upto; ++t) {
                const float pr = scores[t] * nrm;
                const float *vp = layer.cache[t].second.fp.data() + koff;
                for (int d = 0; d < dim; ++d) {
                    op[d] += pr * vp[d];
                }
            }
        } else {
            for (size_t t = 0; t < upto; ++t) {
                const float pr = scores[t] * nrm;
                for (int d = 0; d < dim; ++d) {
                    op[d] += pr * layer.cache[t].second.at(koff + d);
                }
            }
        }
    }
    return out;
}

void Decoder::prefill(const std::vector<int> &ids) {
#ifdef QWEN_PREFILL_PMU
    PrefillPmu pmu;
#endif
    const int threads=compute_threads();
    const size_t kv_width = size_t(kv_heads) * dim;
    std::vector<float> x(size_t(kBatch) * hidden, 0.f), h(size_t(kBatch) * hidden);
    std::vector<float> q(size_t(kBatch) * hidden), k(size_t(kBatch) * kv_width),
        v(size_t(kBatch) * kv_width), att(size_t(kBatch) * hidden), tmp(size_t(kBatch) * inner),
        up(size_t(kBatch) * inner);
    std::vector<float> fused_buf;
    PrefillSpan span("prefill");
    GatePipeline schedule;
    size_t done = 0;
    int last_rows = 0;
    while (done < ids.size()) {
        const int m = int(std::min<size_t>(backend.batch_rows, ids.size() - done));
        if (ids.size() <= 32) backend.begin_last_chunk();
        ++prof.pf_chunks;
        prof.pf_tokens += size_t(m);
        std::fill(x.begin(), x.end(), 0.f);
        for (int r = 0; r < m; ++r) {
            for (int d = 0; d < hidden; ++d) {
                x[size_t(r) * hidden + d] = bf16(embed[size_t(ids[done + r]) * hidden + d]);
            }
        }
        for (auto &layer : blocks) {
            auto tp = std::chrono::steady_clock::now();
            std::copy(x.begin(), x.end(), h.begin());
            norm_rows(h.data(), m, layer.attention_norm, epsilon);
            prof.pf_norm += since(tp);
            tp = std::chrono::steady_clock::now();
            std::fill(q.begin(), q.end(), 0.f);
            std::fill(k.begin(), k.end(), 0.f);
            std::fill(v.begin(), v.end(), 0.f);
            layer.qkv->forward(backend, h.data(), m, fused_buf);
            for (int r = 0; r < m; ++r) {
                const float *src = fused_buf.data() + size_t(r) * (hidden + 2 * kv_width);
                std::copy(src, src + hidden, q.begin() + size_t(r) * hidden);
                std::copy(src + hidden, src + hidden + kv_width, k.begin() + size_t(r) * kv_width);
                std::copy(src + hidden + kv_width, src + hidden + 2 * kv_width,
                          v.begin() + size_t(r) * kv_width);
            }
            prof.pf_qkv += since(tp);
            const size_t base = layer.cache.size();
            tp = std::chrono::steady_clock::now();
            for (int r = 0; r < m; ++r) {
                Vec cs(dim / 2), sn(dim / 2);
                const double pos = double(base + size_t(r));
                for (int i = 0; i < dim / 2; ++i) {
                    const double angle = pos * std::pow(theta, -2.0 * i / dim);
                    cs[i] = std::cos(angle);
                    sn[i] = std::sin(angle);
                }
                Vec qrow(q.begin() + size_t(r) * hidden, q.begin() + size_t(r + 1) * hidden);
                Vec krow(k.begin() + size_t(r) * kv_width, k.begin() + size_t(r + 1) * kv_width);
                rotate(qrow, cs, sn);
                rotate(krow, cs, sn);
                std::copy(qrow.begin(), qrow.end(), q.begin() + size_t(r) * hidden);
                std::copy(krow.begin(), krow.end(), k.begin() + size_t(r) * kv_width);
                Vec vr(v.begin() + size_t(r) * kv_width, v.begin() + size_t(r + 1) * kv_width);
                layer.cache.emplace_back(CachedTensor(std::move(krow), kv8),
                                         CachedTensor(std::move(vr), kv8));
            }
            prof.pf_rope += since(tp);
            tp = std::chrono::steady_clock::now();
            std::fill(att.begin(), att.end(), 0.f);
#ifdef __aarch64__
            if (threads && !kv8) {
                gqa_rows(q,att,layer,base,m,threads);
            } else
#endif
            {
#ifdef _OPENMP
            // KV is complete for this chunk. Each row reads only its causal prefix
            // and writes a disjoint output; no floating-point reduction is reordered.
#pragma omp parallel for schedule(static) num_threads(4) if(base + size_t(m) >= 96 && m >= 8)
#endif
                for (int r = 0; r < m; ++r) {
                    Vec qrow(q.begin() + size_t(r) * hidden, q.begin() + size_t(r + 1) * hidden);
                    Vec a = attend_upto(qrow, layer, base + size_t(r) + 1);
                    std::copy(a.begin(), a.end(), att.begin() + size_t(r) * hidden);
                }
            }
            prof.pf_attn += since(tp);
            tp = std::chrono::steady_clock::now();
            layer.linear[0].forward_batch(backend, att.data(), m, h.data());
            prof.pf_proj += since(tp);
            tp = std::chrono::steady_clock::now();
            for (size_t i = 0; i < size_t(m) * hidden; ++i) {
                x[i] += h[i];
            }
            std::copy(x.begin(), x.end(), h.begin());
            norm_rows(h.data(), m, layer.mlp_norm, epsilon);
            if (backend.lanes == "off")
                schedule.run(backend, layer.linear[1], layer.linear[2], h.data(), m, tmp.data(), up.data());
            else
                layer.linear[1].paired(backend, layer.linear[2], h.data(), m, tmp.data(), up.data());
            auto ts = std::chrono::steady_clock::now();
            if (threads) {
                auto a=silu_pack(tmp.data(),up.data(),m,backend.batch_rows,threads);
                prof.pf_silu += since(ts);
                layer.linear[3].run_batch(backend,a,m,h.data());
            } else {
                for (size_t i = 0; i < size_t(m) * inner; ++i) {
                    const float g = std::clamp(tmp[i], -80.f, 80.f);
                    tmp[i] = g / (1.f + std::exp(-g)) * up[i];
                }
                prof.pf_silu += since(ts);
                layer.linear[3].forward_batch(backend, tmp.data(), m, h.data());
            }
            for (size_t i = 0; i < size_t(m) * hidden; ++i) {
                x[i] += h[i];
            }
            prof.pf_mlp += since(tp);
        }
        done += size_t(m);
        last_rows = m;
    }
    // 预填结束后保存最后一个 token 的最终状态（注意最后一个 chunk 可能不满 kBatch）
    {
        require(last_rows > 0, "empty prefill");
        Vec row(x.begin() + size_t(last_rows - 1) * hidden,
                x.begin() + size_t(last_rows) * hidden);
        last_state = norm(row, final_norm);
    }
    ttft_phase("prefill_math_done");
    backend.drop_batches();
    ttft_phase("cleanup_done");
}

Vec Decoder::step(int id) {
    require(id >= 0 && id < vocab && positions() < size_t(limit),
            "invalid token or context limit reached");
    Vec x(hidden), cs(dim / 2), sn(dim / 2);
    const size_t kv_width = size_t(kv_heads) * dim;
    std::vector<float> fused;
    for (int i = 0; i < hidden; ++i) {
        x[i] = bf16(embed[id * hidden + i]);
    }
    for (int i = 0; i < dim / 2; ++i) {
        float angle = float(positions()) * std::pow(theta, -2.f * i / dim);
        cs[i] = std::cos(angle);
        sn[i] = std::sin(angle);
    }
    for (auto &layer : blocks) {
        auto t0 = std::chrono::steady_clock::now();
        Vec h = norm(x, layer.attention_norm);
        prof.norm += since(t0);
        t0 = std::chrono::steady_clock::now();
        layer.qkv->forward(backend, h.data(), 1, fused);
        Vec q(fused.begin(), fused.begin() + hidden);
        Vec k(fused.begin() + hidden, fused.begin() + hidden + kv_width);
        Vec v(fused.begin() + hidden + kv_width, fused.end());
        prof.qkv += since(t0);
        rotate(q, cs, sn);
        rotate(k, cs, sn);
        layer.cache.emplace_back(CachedTensor(std::move(k), kv8), CachedTensor(std::move(v), kv8));
        t0 = std::chrono::steady_clock::now();
        const int threads = compute_threads();
        // Keep each head's FP order; short contexts do not need a worker team.
        Vec att = (!kv8 && threads) ? attend_heads<true>(q, layer, layer.cache.size() >= 64 ? threads : 1)
                                    : attend_heads<false>(q, layer, 1);
        prof.attn += since(t0);
        t0 = std::chrono::steady_clock::now();
        Vec proj = layer.linear[0].forward(backend, att);
        prof.proj += since(t0);
        for (int i = 0; i < hidden; ++i) {
            x[i] += proj[i];
        }
        t0 = std::chrono::steady_clock::now();
        h = norm(x, layer.mlp_norm);
        prof.norm += since(t0);
        t0 = std::chrono::steady_clock::now();
        Vec gate, up;
        if (backend.decode_pair) {
            gate.resize(inner); up.resize(inner);
            layer.linear[1].paired(backend, layer.linear[2], h.data(), 1, gate.data(), up.data(), true);
        } else {
            gate=layer.linear[1].forward(backend,h); up=layer.linear[2].forward(backend,h);
        }
        prof.mlp += since(t0);
        for (int i = 0; i < inner; ++i) {
            gate[i] = gate[i] / (1.f + std::exp(-std::clamp(gate[i], -80.f, 80.f))) * up[i];
        }
        t0 = std::chrono::steady_clock::now();
        Vec down = layer.linear[3].forward(backend, gate);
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
int Decoder::greedy(const Vec &x, bool tiled, Vec *dump) {
    if (tiled && head) {
        auto t0 = std::chrono::steady_clock::now();
        const int id = head->greedy_tiles(backend, x, dump);
        prof.head += since(t0);
        return id;
    }
    auto row = logits(x);
    const int id = std::max_element(row.begin(), row.end()) - row.begin();
    if (dump) *dump = std::move(row);
    return id;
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
    return {{"exact_projections", layers * 7}, {"exact_values", count}, {"tile_calls", backend.calls.load()}};
}
} // namespace qwen
