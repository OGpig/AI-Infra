#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace qwen {
namespace fs = std::filesystem;
using Json = nlohmann::json;
using Vec = std::vector<float>;
constexpr int hidden = 896, inner = 4864, layers = 24, heads = 14, kv_heads = 2, dim = 64,
              vocab = 151936;
// tile 上限：实测 K=4864 单 tile 会被 NPU 拒绝（integer 校验不一致），N 方向放大也无收益
constexpr int max_rows = 8192, max_cols = 4096;
// 只读映射：272 MB 的 BF16 词表不再整块读进匿名内存（降低 RSS，加快启动）
struct Mapped {
    int fd = -1;
    void *ptr = nullptr;
    size_t bytes = 0;
    Mapped() = default;
    Mapped(const Mapped &) = delete;
    Mapped &operator=(const Mapped &) = delete;
    void open(const fs::path &p, size_t expect) {
        fd = ::open(p.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("cannot open " + p.string());
        bytes = expect;
        ptr = ::mmap(nullptr, bytes, PROT_READ, MAP_PRIVATE, fd, 0);
        if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed: " + p.string());
    }
    ~Mapped() {
        if (ptr) ::munmap(ptr, bytes);
        if (fd >= 0) ::close(fd);
    }
};

inline void require(bool ok, const std::string &message) {
    if (!ok) {
        throw std::runtime_error(message);
    }
}
inline Json json_file(const fs::path &p) {
    std::ifstream in(p);
    require(bool(in), "cannot open " + p.string());
    return Json::parse(in);
}
inline void validate_config(const Json &c) {
    require(c.at("model_type") == "qwen2" && c.at("hidden_size") == hidden &&
                c.at("intermediate_size") == inner && c.at("num_hidden_layers") == layers &&
                c.at("num_attention_heads") == heads && c.at("num_key_value_heads") == kv_heads &&
                c.at("vocab_size") == vocab && c.at("tie_word_embeddings") == true &&
                c.at("hidden_act") == "silu" && !c.value("use_sliding_window", false),
            "expected Qwen2.5-0.5B-Instruct, tied head, full attention");
}
inline float bf16(uint16_t bits) {
    uint32_t wide = uint32_t(bits) << 16;
    float f;
    std::memcpy(&f, &wide, sizeof(f));
    return f;
}
template <class T> std::vector<T> read_array(const fs::path &p, size_t count) {
    require(fs::file_size(p) == count * sizeof(T), "bad byte count: " + p.string());
    std::vector<T> v(count);
    std::ifstream in(p, std::ios::binary);
    require(bool(in.read(reinterpret_cast<char *>(v.data()), count * sizeof(T))),
            "read failed: " + p.string());
    return v;
}
template <class T> void save(const fs::path &p, const std::vector<T> &v) {
    std::ofstream out(p, std::ios::binary);
    out.write(reinterpret_cast<const char *>(v.data()), v.size() * sizeof(T));
    out.close();
    require(bool(out), "write failed: " + p.string());
}
struct Tile {
    int row, col, n, k;
};
inline std::vector<Tile> tiles(int n, int k) {
    std::vector<Tile> out;
    for (int i = 0; i < n; i += max_rows) {
        for (int j = 0; j < k; j += max_cols) {
            out.push_back({i, j, std::min(max_rows, n - i), std::min(max_cols, k - j)});
        }
    }
    return out;
}
inline std::string tile_name(const std::string &key, const Tile &t) {
    return key + "." + std::to_string(t.row) + "." + std::to_string(t.col) + ".w4";
}
struct Projection {
    std::string suffix;
    int n, k;
    bool bias;
};
enum ProjectionId { Query, Key, Value, AttentionOutput, Gate, Up, Down };
inline const std::array<Projection, 7> projections{{{"self_attn.q_proj", hidden, hidden, true},
                                                    {"self_attn.k_proj", kv_heads *dim, hidden, true},
                                                    {"self_attn.v_proj", kv_heads *dim, hidden, true},
                                                    {"self_attn.o_proj", hidden, hidden, false},
                                                    {"mlp.gate_proj", inner, hidden, false},
                                                    {"mlp.up_proj", inner, hidden, false},
                                                    {"mlp.down_proj", hidden, inner, false}}};
inline std::string prefix(int layer) { return "model.layers." + std::to_string(layer) + "."; }
inline int8_t code(float x, float s, int limit) {
    return static_cast<int8_t>(std::clamp(std::nearbyint(x / s), float(-limit), float(limit)));
}
inline float activation_scale(const float *p, int n) {
    float peak = 0;
    for (int i = 0; i < n; ++i) {
        peak = std::max(peak, std::abs(p[i]));
    }
    return peak == 0 ? 1.f : peak / 127.f;
}
} // namespace qwen
