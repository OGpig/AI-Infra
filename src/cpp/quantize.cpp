// =============================================================================
// quantize.cpp —— 离线量化器（HF safetensors → 量化包）
//
// 目的：把运行时那 8.35 s 的权重量化开销搬到离线，运行时只做 memcpy。
//
// 产物：单文件量化包（格式见 npu/pack_format.hpp）
//   - 按「运行时实际切片」预生成段：L3.q / L0.gate.nseg0 / L0.down.kseg0 ...
//   - 每段含 INT8/INT4 NATIVE 打包数据 + per-row scale
//
// 用法：./quantize <model_dir> <out.pack> [--bits 8|4] [--affine-w | --weight-sums | --mix-policy file.tsv]
//   三个校正选项均限 INT8，词表头沿用对称量化，其余段附带零点和中心化行和。
//
// 当前旧版 Pack 的切块规则必须与运行时 gemv() 完全一致（顺序也一致）：
//   n > 4096 → nseg0(4096) / nseg1(余)，子块行偏移 = idx*4096
//   k > 4096 → kseg0(4096) / kseg1(余)，子块列偏移 = idx*4096
// Gate/Up 的 N=4864 单次方案已通过板测，新的 Pack 段表需要移除这两个投影的 nseg。
// =============================================================================
#include "base/common.hpp"
#include "base/quant.hpp"
#include "io/json.hpp"
#include "io/safetensors.hpp"
#include "npu/pack_format.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

static constexpr int K_LIMIT = 4096;   // 与运行时一致

using MixPolicy = std::map<std::string, uint8_t>;

// 无表头，每行两个字段，例如 L0.qkv wa。只接受完整的 24 层 × 5 个投影。
static MixPolicy read_mix_policy(const std::string &path) {
    std::ifstream file(path);
    require(file.is_open(), "cannot open mix policy: " + path);
    const MixPolicy modes{{"sym", 0}, {"wa", kPackAffineWeights}, {"aa", kPackAffineActivations},
                          {"both", kPackAffineWeights | kPackAffineActivations}};
    std::set<std::string> required;
    for (int l = 0; l < 24; ++l)
        for (const char *op : {"qkv", "o", "gate", "up", "down"})
            required.insert("L" + std::to_string(l) + "." + op);
    MixPolicy policy;
    std::string line;
    int line_no = 0;
    while (std::getline(file, line)) {
        ++line_no;
        std::istringstream row(line);
        std::string key, mode, extra;
        require((row >> key >> mode) && !(row >> extra),
                "expected two fields in mix policy line " + std::to_string(line_no));
        require(!policy.count(key), "duplicate mix policy key: " + key);
        require(required.erase(key) == 1, "unknown mix policy key: " + key);
        require(modes.count(mode), "invalid mix policy mode for " + key + ": " + mode);
        policy.emplace(key, modes.at(mode));
    }
    require(file.eof() && !file.bad(), "cannot read mix policy: " + path);
    if (!required.empty()) throw std::runtime_error("missing mix policy key: " + *required.begin());
    return policy;
}

// 一个待量化段：源权重指针 + 段内行列偏移 + 段形状 + 运行时 key
struct SegSpec {
    std::string key;
    int n = 0, k = 0;        // 段形状
    int row0 = 0;            // 在原始权重中的行偏移
    int col0 = 0;            // 在原始权重中的列偏移
    int col_step = 0;        // 原始权重的行跨度（= 原始 K）
};

// 按运行时 gemv() 的规则切段：先 N 后 K，顺序与递归调用一致
static void split_segments(const std::string &name, int n, int k,
                           std::vector<SegSpec> &out) {
    if (n > K_LIMIT) {
        int done = 0, seg = 0;
        while (done < n) {
            int nn = std::min(K_LIMIT, n - done);
            std::string key = name + ".nseg" + std::to_string(seg++);
            if (k > K_LIMIT) {
                int kdone = 0, kseg = 0;
                while (kdone < k) {
                    int kk = std::min(K_LIMIT, k - kdone);
                    out.push_back({key + ".kseg" + std::to_string(kseg++), nn, kk, done, kdone, k});
                    kdone += kk;
                }
            } else {
                out.push_back({key, nn, k, done, 0, k});
            }
            done += nn;
        }
        return;
    }
    if (k > K_LIMIT) {
        int done = 0, seg = 0;
        while (done < k) {
            int kk = std::min(K_LIMIT, k - done);
            out.push_back({name + ".kseg" + std::to_string(seg++), n, kk, 0, done, k});
            done += kk;
        }
        return;
    }
    out.push_back({name, n, k, 0, 0, k});
}

int main(int argc, char **argv) {
    try {
        require(argc >= 3, "usage: quantize <model_dir> <out.pack> [--bits 8|4] [--affine-w | --weight-sums | --mix-policy file.tsv]");
        const fs::path dir = argv[1];
        const fs::path out = argv[2];
        int bits = 8;
        bool affine = false, weight_sums = false;
        std::string mix_path;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--bits") {
                require(i + 1 < argc, "missing value for --bits");
                bits = std::stoi(argv[++i]);
            } else if (flag == "--affine-w") {
                affine = true;
            } else if (flag == "--weight-sums") {
                weight_sums = true;
            } else if (flag == "--mix-policy") {
                require(mix_path.empty() && i + 1 < argc && argv[i + 1][0],
                        "--mix-policy requires a single file path");
                mix_path = argv[++i];
            } else {
                throw std::runtime_error("unknown option: " + flag);
            }
        }
        require(bits == 4 || bits == 8, "--bits must be 4 or 8");
        const bool mixed = !mix_path.empty();
        require(affine + weight_sums + mixed <= 1, "choose one of --affine-w, --weight-sums, --mix-policy");
        const bool correction = affine || weight_sums || mixed;
        require(!correction || bits == 8, "correction modes require --bits 8");
        const MixPolicy policy = mixed ? read_mix_policy(mix_path) : MixPolicy{};

        // ---- 读配置 ----
        J cfg = load_json(dir / "config.json");
        const int H = int(cfg.at("hidden_size").as_int());
        const int I = int(cfg.at("intermediate_size").as_int());
        const int L = int(cfg.at("num_hidden_layers").as_int());
        const int KVH = int(cfg.at("num_key_value_heads").as_int());
        const int HEADS = int(cfg.at("num_attention_heads").as_int());
        const int vocab = int(cfg.at("vocab_size").as_int());
        require(H == 896 && I == 4864 && L == 24, "expects Qwen2.5-0.5B-Instruct");
        require(HEADS > 0 && (!mixed || (HEADS == 14 && KVH == 2 && vocab == 151936)),
                "invalid attention or vocabulary dimensions");
        const int KV = KVH * (H / HEADS);   // 2 * 64 = 128

        SafeTensors st(dir / "model.safetensors");
        auto weights = [&](const std::string &name, int n, int k) {
            require(st.has(name), "missing tensor: " + name);
            if (mixed) require(st.shape(name) == std::vector<long>{n, k}, "incorrect shape: " + name);
            return st.bf16(name);
        };

        // 投影：（运行时短名, safetensors 后缀, n, k）
        //   注意：q/k/v 不在这里——它们由下面「融合 qkv」一段统一提供。
        //   gate/up 保持独立：实测融合成 N=9728 后尾段只有 1536，效率下降，prefill 反而 +25%（见 exp-20261209-fuse-qkv）。
        struct Proj { const char *short_name, *suffix; int n, k; };
        const Proj projs[] = {
            {"o",    "self_attn.o_proj", H,  H},
            {"gate", "mlp.gate_proj",    I,  H},
            {"up",   "mlp.up_proj",      I,  H},
            {"down", "mlp.down_proj",    H,  I},
        };

        // ---- 收集所有段（保持与运行时的遍历顺序一致）----
        struct Item { SegSpec seg; const uint16_t *w; uint8_t mask; };
        std::vector<Item> items;
        auto mask_for = [&](const std::string &key) -> uint8_t {
            return mixed ? policy.at(key) : (affine ? kPackAffineWeights : 0);
        };
        for (int l = 0; l < L; ++l) {
            const std::string prefix = "model.layers." + std::to_string(l) + ".";
            const std::string lname = "L" + std::to_string(l) + ".";
            for (const Proj &p : projs) {
                const std::string full = prefix + p.suffix + ".weight";
                const auto *w = weights(full, p.n, p.k);
                const std::string key = lname + p.short_name;
                const uint8_t mask = mask_for(key);
                std::vector<SegSpec> segs;
                split_segments(key, p.n, p.k, segs);
                for (const SegSpec &s : segs) items.push_back({s, w, mask});
            }
        }

        // ---- 词表头（lm_head = tied embed_tokens）：按 4096 行切 tile ----
        //   N=151936，每 tile 4096 行（最后一块 151936 - 37*4096 = 384 行），
        //   K=896。key 形如 "head.t0" … "head.t37"。
        const uint16_t *emb = weights("model.embed_tokens.weight", vocab, H);
        int head_tiles = 0;
        for (int v0 = 0; v0 < vocab; v0 += K_LIMIT) {
            const int n = std::min(K_LIMIT, vocab - v0);
            SegSpec s;
            s.key = "head.t" + std::to_string(head_tiles++);
            s.n = n;
            s.k = H;
            s.row0 = v0;
            s.col0 = 0;
            s.col_step = H;
            items.push_back({s, emb, 0});
        }

        // ---- 融合投影 q/k/v：同层三者共用输入 x，合并成一次 [1152, 896] 的 GEMM ----
        //   目的：消除 N=128 的 k/v 两次小调用（profile 显示每次约 300 μs 固定开销）。
        //   权重按 q‖k‖v 顺序拼到临时 buffer（[896+128+128, 896]），再整块量化。
        //   key 形如 "L0.qkv"，runtime 按列拆回 q/k/v。
        std::vector<std::vector<uint16_t>> qkv_bufs;   // 保持到量化阶段（生命周期）
        qkv_bufs.reserve(size_t(L));
        const int qkv_n = H + 2 * KV;
        for (int l = 0; l < L; ++l) {
            const std::string prefix = "model.layers." + std::to_string(l) + ".";
            const uint16_t *wq = weights(prefix + "self_attn.q_proj.weight", H, H);
            const uint16_t *wk = weights(prefix + "self_attn.k_proj.weight", KV, H);
            const uint16_t *wv = weights(prefix + "self_attn.v_proj.weight", KV, H);
            std::vector<uint16_t> buf(size_t(qkv_n) * H);
            std::memcpy(buf.data(), wq, size_t(H) * H * sizeof(uint16_t));
            std::memcpy(buf.data() + size_t(H) * H, wk, size_t(KV) * H * sizeof(uint16_t));
            std::memcpy(buf.data() + size_t(H + KV) * H, wv, size_t(KV) * H * sizeof(uint16_t));
            qkv_bufs.push_back(std::move(buf));
            SegSpec s;
            s.key = "L" + std::to_string(l) + ".qkv";
            s.n = qkv_n;
            s.k = H;
            s.row0 = 0;
            s.col0 = 0;
            s.col_step = H;
            items.push_back({s, qkv_bufs.back().data(), mask_for(s.key)});
        }
        require(!mixed || items.size() == kPackMixedSegments, "invalid v3 segment count");

        std::fprintf(stderr,
                     "[quantize] %zu segments (%d head tiles + %d fused qkv), bits=%d, H=%d I=%d L=%d KV=%d\n",
                     items.size(), head_tiles, L, bits, H, I, L, KV);

        // ---- gate/up 不融合 ----
        //   实测把 gate‖up 合成 N=9728 后，切段变成 4096+4096+1536，
        //   尾段 1536 效率明显低于原来的 4096+768，prefill 反而从 3138 → 3929ms。
        //   结论：保留 gate/up 各自独立切片（见 results/exp-20261209-fuse-qkv.json）。

        // ---- 逐段量化 ----
        struct Out {
            PackDesc desc;
            std::vector<uint8_t> data;
            std::vector<float> scales;
            WeightCorrection corr;
        };
        std::vector<Out> outs;
        outs.reserve(items.size());
        uint64_t data_cursor = 0, scale_cursor = 0;

        for (const Item &it : items) {
            const SegSpec &s = it.seg;
            // 源指针：行偏移 → row0*col_step，列偏移交给 to_quant_native 的 col0
            const uint16_t *w = it.w + size_t(s.row0) * s.col_step;

            Out o;
            std::memset(&o.desc, 0, sizeof(o.desc));
            std::snprintf(o.desc.name, kPackNameMax, "%s", s.key.c_str());
            o.desc.n = s.n;
            o.desc.k = s.k;
            o.desc.bits = bits;
            o.desc.scale_n = s.n;

            const bool correct_seg = correction && !pack_is_head(s.key);
            o.data = to_quant_native(w, s.n, s.k, s.col0, s.col_step, o.scales, bits,
                                     correct_seg ? &o.corr : nullptr, (it.mask & kPackAffineWeights) != 0);
            require(o.data.size() == size_t(s.n) * s.k * bits / 8,
                    "data size mismatch: " + s.key);

            o.desc.data_off = pack_align_up(data_cursor, kPackAlign);
            o.desc.data_bytes = o.data.size();
            data_cursor = o.desc.data_off + o.data.size();

            o.desc.scale_off = pack_align_up(scale_cursor, kPackAlign);
            scale_cursor = o.desc.scale_off + pack_scale_bytes(s.n, correct_seg);

            outs.push_back(std::move(o));
        }

        // ---- 计算布局 ----
        PackHeader hdr{};
        std::memcpy(hdr.magic, kPackMagic, 4);
        hdr.version = mixed ? kPackMixedVersion : (correction ? kPackCorrectionVersion : kPackVersion);
        hdr.reserved = affine ? kPackAffineWeights : 0;
        hdr.n_desc = uint32_t(outs.size());
        const size_t desc_end = sizeof(PackHeader) + outs.size() * sizeof(PackDesc);
        hdr.data_off = pack_align_up(desc_end + (mixed ? items.size() : 0), kPackAlign);
        hdr.data_bytes = data_cursor;
        hdr.scale_off = pack_align_up(hdr.data_off + data_cursor, kPackAlign);
        hdr.scale_bytes = scale_cursor;
        const uint64_t file_size = hdr.scale_off + scale_cursor;

        // ---- 一次性顺序写出（先算偏移，再按偏移写，中间用 0 填充）----
        std::FILE *fp = std::fopen(out.c_str(), "wb");
        require(fp != nullptr, "cannot create " + out.string());

        // 用 pwrite 语义更直观：先 ftruncate 出文件大小，再按偏移写各块
        std::fclose(fp);
        {
            int fd = ::open(out.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
            require(fd >= 0, "cannot create " + out.string());
            require(::ftruncate(fd, off_t(file_size)) == 0, "ftruncate failed");
            void *map = ::mmap(nullptr, size_t(file_size), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
            require(map != MAP_FAILED, "mmap out failed");
            auto *base = static_cast<uint8_t *>(map);
            std::memset(base, 0, size_t(file_size));   // padding 全 0

            std::memcpy(base, &hdr, sizeof(hdr));
            for (size_t i = 0; i < outs.size(); ++i) {
                std::memcpy(base + sizeof(PackHeader) + i * sizeof(PackDesc),
                            &outs[i].desc, sizeof(PackDesc));
                if (mixed) base[desc_end + i] = items[i].mask;
            }
            for (const Out &o : outs) {
                std::memcpy(base + hdr.data_off + o.desc.data_off, o.data.data(), o.data.size());
                auto *meta = base + hdr.scale_off + o.desc.scale_off;
                const size_t scale_bytes = o.scales.size() * sizeof(float);
                std::memcpy(meta, o.scales.data(), scale_bytes);
                if (!o.corr.zeros.empty()) {
                    const size_t bytes = o.scales.size() * sizeof(int32_t);
                    std::memcpy(meta + scale_bytes, o.corr.zeros.data(), bytes);
                    std::memcpy(meta + scale_bytes + bytes, o.corr.centered_sums.data(), bytes);
                }
            }
            require(::msync(map, size_t(file_size), MS_SYNC) == 0, "msync failed");
            ::munmap(map, size_t(file_size));
            ::close(fd);
        }

        std::fprintf(stderr,
                     "[quantize] wrote %s: %zu segs | data %.1f MiB | scale %.2f MiB | total %.1f MiB\n",
                     out.string().c_str(), outs.size(),
                     double(hdr.data_bytes) / 1048576.0, double(hdr.scale_bytes) / 1048576.0,
                     double(file_size) / 1048576.0);
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[quantize] ERROR: %s\n", e.what());
        return 1;
    }
}
