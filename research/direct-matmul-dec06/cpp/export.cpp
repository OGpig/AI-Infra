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
    save(out / "embedding.bf16", hf.read("model.embed_tokens.weight", {vocab, hidden}));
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
