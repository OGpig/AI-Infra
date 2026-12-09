// =============================================================================
// quantize.cpp —— 离线量化器（HF safetensors → 量化包）
//
// 目的：把运行时那 8.35 s 的权重量化开销搬到离线，运行时只做 memcpy。
//
// 产物：单文件量化包（格式见 qwen_pack.hpp）
//   - 按「运行时实际切片」预生成段：L3.q / L0.gate.nseg0 / L0.down.kseg0 ...
//   - 每段含 INT8/INT4 NATIVE 打包数据 + per-row scale
//
// 用法：./quantize <model_dir> <out.pack> [--bits 8|4]
//
// 切块规则必须与运行时 gemv() 完全一致（顺序也一致）：
//   n > 4096 → nseg0(4096) / nseg1(余)，子块行偏移 = idx*4096
//   k > 4096 → kseg0(4096) / kseg1(余)，子块列偏移 = idx*4096
// =============================================================================
#include "qwen_pack.hpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static constexpr int K_LIMIT = 4096;   // 与运行时一致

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
        require(argc >= 3, "usage: quantize <model_dir> <out.pack> [--bits 8|4]");
        const fs::path dir = argv[1];
        const fs::path out = argv[2];
        int bits = 8;
        for (int i = 3; i < argc; ++i) {
            const std::string flag = argv[i];
            if (flag == "--bits") {
                require(i + 1 < argc, "missing value for --bits");
                bits = std::stoi(argv[++i]);
            } else {
                throw std::runtime_error("unknown option: " + flag);
            }
        }
        require(bits == 4 || bits == 8, "--bits must be 4 or 8");

        // ---- 读配置 ----
        J cfg = load_json(dir / "config.json");
        const int H = int(cfg.at("hidden_size").as_int());
        const int I = int(cfg.at("intermediate_size").as_int());
        const int L = int(cfg.at("num_hidden_layers").as_int());
        const int KVH = int(cfg.at("num_key_value_heads").as_int());
        const int HEADS = int(cfg.at("num_attention_heads").as_int());
        const int KV = KVH * (H / HEADS);   // 2 * 64 = 128
        require(H == 896 && I == 4864 && L == 24, "expects Qwen2.5-0.5B-Instruct");

        SafeTensors st(dir / "model.safetensors");

        // 7 类投影：(运行时短名, safetensors 后缀, n, k)
        struct Proj { const char *short_name, *suffix; int n, k; };
        const Proj projs[] = {
            {"q",    "self_attn.q_proj", H,  H},
            {"k",    "self_attn.k_proj", KV, H},
            {"v",    "self_attn.v_proj", KV, H},
            {"o",    "self_attn.o_proj", H,  H},
            {"gate", "mlp.gate_proj",    I,  H},
            {"up",   "mlp.up_proj",      I,  H},
            {"down", "mlp.down_proj",    H,  I},
        };

        // ---- 收集所有段（保持与运行时的遍历顺序一致）----
        struct Item { SegSpec seg; const uint16_t *w; };
        std::vector<Item> items;
        for (int l = 0; l < L; ++l) {
            const std::string prefix = "model.layers." + std::to_string(l) + ".";
            const std::string lname = "L" + std::to_string(l) + ".";
            for (const Proj &p : projs) {
                const std::string full = prefix + p.suffix + ".weight";
                require(st.has(full), "missing tensor: " + full);
                std::vector<SegSpec> segs;
                split_segments(lname + p.short_name, p.n, p.k, segs);
                for (const SegSpec &s : segs) items.push_back({s, st.bf16(full)});
            }
        }

        // ---- 词表头（lm_head = tied embed_tokens）：按 4096 行切 tile ----
        //   N=151936，每 tile 4096 行（最后一块 151936 - 37*4096 = 384 行），
        //   K=896。key 形如 "head.t0" … "head.t37"。
        const int vocab = int(cfg.at("vocab_size").as_int());
        const uint16_t *emb = st.bf16("model.embed_tokens.weight");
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
            items.push_back({s, emb});
        }

        std::fprintf(stderr,
                     "[quantize] %zu segments (%d head tiles), bits=%d, H=%d I=%d L=%d KV=%d\n",
                     items.size(), head_tiles, bits, H, I, L, KV);

        // ---- 逐段量化 ----
        struct Out { PackDesc desc; std::vector<uint8_t> data; std::vector<float> scales; };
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

            o.data = to_quant_native(w, s.n, s.k, s.col0, s.col_step, o.scales, bits);
            require(o.data.size() == size_t(s.n) * s.k * bits / 8,
                    "data size mismatch: " + s.key);

            o.desc.data_off = pack_align_up(data_cursor, kPackAlign);
            o.desc.data_bytes = o.data.size();
            data_cursor = o.desc.data_off + o.data.size();

            o.desc.scale_off = pack_align_up(scale_cursor, kPackAlign);
            scale_cursor = o.desc.scale_off + o.scales.size() * sizeof(float);

            outs.push_back(std::move(o));
        }

        // ---- 计算布局 ----
        PackHeader hdr{};
        std::memcpy(hdr.magic, kPackMagic, 4);
        hdr.version = kPackVersion;
        hdr.n_desc = uint32_t(outs.size());
        hdr.data_off = pack_align_up(sizeof(PackHeader) + outs.size() * sizeof(PackDesc), kPackAlign);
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
            for (size_t i = 0; i < outs.size(); ++i)
                std::memcpy(base + sizeof(PackHeader) + i * sizeof(PackDesc),
                            &outs[i].desc, sizeof(PackDesc));
            for (const Out &o : outs) {
                std::memcpy(base + hdr.data_off + o.desc.data_off, o.data.data(), o.data.size());
                std::memcpy(base + hdr.scale_off + o.desc.scale_off, o.scales.data(),
                            o.scales.size() * sizeof(float));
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
