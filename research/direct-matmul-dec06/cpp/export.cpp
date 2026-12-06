#include "model.hpp"
#include <iostream>

namespace qwen {

// A safetensors offset is relative to the end of the JSON header, not to the file.
class SafeTensors {
    std::ifstream in;
    Json tensors;
    uint64_t base = 0, size;

  public:
    explicit SafeTensors(const fs::path &p) : in(p, std::ios::binary), size(fs::file_size(p)) {
        uint64_t len{};
        require(size >= 8 && bool(in.read(reinterpret_cast<char *>(&len), 8)) && len <= size - 8 &&
                    len <= 100000000,
                "invalid safetensors header");
        std::string header(len, '\0');
        require(bool(in.read(header.data(), len)), "incomplete safetensors header");
        tensors = Json::parse(header);
        base = 8 + len;
    }
    std::vector<uint16_t> read(const std::string &key, std::vector<int> shape) {
        const auto &t = tensors.at(key);
        require(t.at("dtype") == "BF16" && t.at("shape") == shape, "unexpected tensor: " + key);
        const auto offsets = t.at("data_offsets").get<std::vector<uint64_t>>();
        size_t num = 1;
        for (int d : shape) {
            num *= d;
        }
        require(offsets.size() == 2 && offsets[0] <= offsets[1] && offsets[1] <= size - base &&
                    offsets[1] - offsets[0] == num * 2,
                "invalid offsets: " + key);
        std::vector<uint16_t> data(num);
        in.seekg(base + offsets[0]);
        require(bool(in.read(reinterpret_cast<char *>(data.data()), num * 2)), "truncated " + key);
        return data;
    }
};

void export_linear(SafeTensors &hf, const fs::path &out, const std::string &key, int n, int k,
                   float clip) {
    auto w = hf.read(key + ".weight", {n, k});
    Vec scales(n);
    std::vector<int8_t> q(size_t(n) * k);
    std::vector<int32_t> expected(n);
    // One deterministic dense input. Reference uses logical HF rows, before any tiling.
    for (int i = 0; i < n; ++i) {
        float peak = 0;
        for (int j = 0; j < k; ++j) {
            peak = std::max(peak, std::abs(bf16(w[i * k + j])));
        }
        scales[i] = std::max(peak * (clip / 7.f), std::numeric_limits<float>::min());
        for (int j = 0; j < k; ++j) {
            auto v = code(bf16(w[i * k + j]), scales[i], 7);
            q[i * k + j] = v;
            expected[i] += int(v) * ((j * 117 + 19) % 255 - 127);
        }
    }
    save(out / (key + ".scale"), scales);
    save(out / (key + ".ref"), expected);
    for (auto t : tiles(n, k)) {
        std::vector<uint8_t> packed;
        packed.reserve(t.n * t.k / 2);
        for (int nb = 0; nb < t.n; nb += 32) {
            for (int kb = 0; kb < t.k; kb += 32) {
                for (int r = 0; r < 32; ++r) {
                    for (int c = 0; c < 32; c += 2) {
                        size_t at = (t.row + nb + r) * k + t.col + kb + c;
                        packed.push_back((uint8_t(q[at]) & 15) | ((uint8_t(q[at + 1]) & 15) << 4));
                    }
                }
            }
        }
        save(out / tile_name(key, t), packed);
    }
}
void export_model(const fs::path &model, const fs::path &out, float clip) {
    require(clip > 0 && clip <= 1, "clip must be in (0,1]");
    auto config = json_file(model / "config.json");
    validate_config(config);
    SafeTensors hf(model / "model.safetensors");
    require(fs::create_directory(out), "output directory already exists");
    auto vector = [&](const std::string &key, int n) {
        auto w = hf.read(key, {n});
        Vec f(n);
        std::transform(w.begin(), w.end(), f.begin(), bf16);
        save(out / (key + ".f32"), f);
    };
    auto table = hf.read("model.embed_tokens.weight", {vocab, hidden});
    save(out / "embedding.bf16", table);
    // 词表头预量化（int8，每 4096 行一个 tile）：省掉每次启动 ~1.5s 的重新量化
    {
        constexpr int rows_per_tile = 4096;
        for (int i = 0; i < vocab; i += rows_per_tile) {
            const int rows = std::min(rows_per_tile, vocab - i);
            std::vector<int8_t> codes(size_t(rows) * hidden);
            std::vector<float> scales(size_t(rows), 0.f);
            for (int r = 0; r < rows; ++r) {
                const uint16_t *row = table.data() + size_t(i + r) * hidden;
                float peak = 0;
                for (int c = 0; c < hidden; ++c) {
                    peak = std::max(peak, std::abs(bf16(row[c])));
                }
                scales[size_t(r)] = peak == 0 ? 1.f : peak / 127.f;
            }
            // 必须按 NPU 的 NATIVE 布局打包：[nb][kb] 的 32x32 块、块内行优先
            size_t pos = 0;
            for (int nb = 0; nb < rows; nb += 32) {
                for (int kb = 0; kb < hidden; kb += 32) {
                    const int rr = std::min(32, rows - nb), cc = std::min(32, hidden - kb);
                    for (int r = 0; r < rr; ++r) {
                        const uint16_t *row = table.data() + size_t(i + nb + r) * hidden + kb;
                        const float sc = scales[size_t(nb + r)];
                        for (int c = 0; c < cc; ++c) {
                            codes[pos++] = static_cast<int8_t>(
                                std::clamp(std::nearbyint(bf16(row[c]) / sc), -127.f, 127.f));
                        }
                    }
                }
            }
            save(out / ("head." + std::to_string(i) + ".w8"), codes);
            save(out / ("head." + std::to_string(i) + ".scale"), scales);
        }
    }
    for (int l = 0; l < layers; ++l) {
        auto base = prefix(l);
        vector(base + "input_layernorm.weight", hidden);
        vector(base + "post_attention_layernorm.weight", hidden);
        for (auto &p : projections) {
            export_linear(hf, out, base + p.suffix, p.n, p.k, clip);
            if (p.bias) {
                vector(base + p.suffix + ".bias", p.n);
            }
        }
    }
    vector("model.norm.weight", hidden);
    for (auto name : {"tokenizer.json", "tokenizer_config.json"}) {
        fs::copy_file(model / name, out / name);
    }
    config["format"] = "qwen-w4a8-cpp-v1";
    config["clip"] = clip;
    std::ofstream manifest(out / "manifest.json");
    manifest << config.dump(2);
    manifest.close();
    require(bool(manifest), "manifest write failed");
}
} // namespace qwen
int main(int argc, char **argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "--fp16-fixture") {
            qwen::require(!qwen::fs::exists(argv[3]), "fixture already exists");
            qwen::SafeTensors hf(qwen::fs::path(argv[2]) / "model.safetensors");
            qwen::save(argv[3], hf.read("model.layers.0.self_attn.k_proj.weight", {128, 896}));
            return 0;
        }
        qwen::require(argc == 3 || argc == 4, "usage: qwen-export HF_DIRECTORY NEW_PACKAGE [clip]");
        qwen::export_model(argv[1], argv[2], argc == 4 ? std::stof(argv[3]) : 1.f);
        std::cout << "Exported 168 W4A8 projections.\n";
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
