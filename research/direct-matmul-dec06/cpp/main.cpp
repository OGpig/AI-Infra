#include "decoder.hpp"
#include "../../../tools/ttft_phase.hpp"
#include "tokenizer.hpp"
#include <chrono>
#include <iostream>
#include <optional>
#include <sstream>
#include <sys/resource.h>

namespace qwen {
// 每个常驻 tile 的 A/B/C 设备缓冲各占一个 fd；230 个 tile 会超过默认 1024 上限。
void raise_fd_limit() {
    rlimit r{};
    if (getrlimit(RLIMIT_NOFILE, &r) != 0) {
        return;
    }
    // 只抬软限到硬限（本机硬限 4096，足够容纳 ~700 个设备缓冲 fd）；
    // 不要试图改硬限——某些 buildroot 会返回 EINVAL。
    const rlim_t want = 8192;
    if (r.rlim_cur < r.rlim_max) {
        r.rlim_cur = r.rlim_max < want ? r.rlim_max : want;
        setrlimit(RLIMIT_NOFILE, &r);
    }
}
struct Options {
    bool raw = false, kv8 = false;
    int head_bits = 8;   // 0=cpu(bf16), 4, 8
    bool batch_prefill = true;
    int steps = 4;
    std::optional<int> prefill_rows;
    bool tiled_greedy = false;
    std::string prompt;
    std::optional<std::vector<int>> override_ids;
    fs::path output, dump;
};
static Options options(int argc, char **argv) {
    Options o;
    bool prompt = false;
    for (int i = 3; i < argc; ++i) {
        std::string flag = argv[i];
        if (flag == "--raw") {
            o.raw = true;
            continue;
        }
        require(i + 1 < argc, "missing argument for " + flag);
        std::string v = argv[++i];
        if (flag == "--prompt") {
            o.prompt = v;
            prompt = true;
        } else if (flag == "--steps") {
            o.steps = std::stoi(v);
            require(o.steps > 0, "steps must be positive");
        } else if (flag == "--prefill") {
            require(v == "batch" || v == "token", "prefill must be batch|token");
            o.batch_prefill = v == "batch";
        } else if (flag == "--prefill-rows") {
            require(v == "32" || v == "64", "prefill rows must be 32 or 64");
            o.prefill_rows = std::stoi(v);
        } else if (flag == "--greedy-head") {
            require(v == "full" || v == "tile", "greedy head must be full or tile");
            o.tiled_greedy = v == "tile";
        } else if (flag == "--head") {
            if (v == "cpu") {
                o.head_bits = 0;
            } else {
                require(v == "w4" || v == "w8", "head must be cpu|w4|w8");
                o.head_bits = v == "w4" ? 4 : 8;
            }
        } else if (flag == "--kv") {
            require(v == "int8" || v == "fp32", "unknown KV type");
            o.kv8 = v == "int8";
        } else if (flag == "--out") {
            o.output = v;
        } else if (flag == "--dump") {
            o.dump = v;
        } else if (flag == "--ids") {
            std::istringstream stream(v);
            std::string part;
            o.override_ids.emplace();
            while (std::getline(stream, part, ',')) {
                o.override_ids->push_back(std::stoi(part));
            }
        } else {
            throw std::runtime_error("unknown option: " + flag);
        }
    }
    require(!prompt || !o.override_ids, "choose --ids or --prompt, not both");
    return o;
}
// NPY v1 output lets independent reference runners compare the entire vocabulary.
static void dump_logits(fs::path prefix, int step, const Vec &row) {
    std::string header =
        "{'descr': '<f4', 'fortran_order': False, 'shape': (" + std::to_string(row.size()) + ",), }";
    header.append((64 - (10 + header.size() + 1) % 64) % 64, ' ');
    header += '\n';
    std::ofstream f(prefix.string() + ".step" + std::to_string(step) + ".npy", std::ios::binary);
    uint16_t n = header.size();
    f.write("\x93NUMPY\x01\x00", 8).write(reinterpret_cast<char *>(&n), 2);
    f.write(header.data(), header.size())
        .write(reinterpret_cast<const char *>(row.data()), 4 * row.size());
    f.close();
    require(bool(f), "failed to write logits");
}
Json run(const std::string &cmd, const fs::path &dir, const Options &o) {
    if (cmd == "check") {
        return check_projections(dir);
    }
    Tokenizer tok(dir);
    if (cmd == "tokenize-batch") {
        Json result = Json::array();
        for (const auto &s : Json::parse(std::cin).get<std::vector<std::string>>()) {
            auto ids = tok.encode(s, o.raw);
            result.push_back({{"ids", ids}, {"decoded", tok.decode(ids)}});
        }
        return result;
    }
    auto ids = o.override_ids ? *o.override_ids : tok.encode(o.prompt, o.raw);
    if (cmd == "tokenize") {
        return {{"ids", ids}, {"decoded", tok.decode(ids)}};
    }
    require(cmd == "generate" && !ids.empty(), "unknown command or empty model input");
    auto c = json_file(dir / "manifest.json");
    const int rows = o.prefill_rows.value_or(ids.size() <= 32 ? 32 : kBatch);
    Decoder model(dir, o.kv8, o.head_bits, rows);
    ttft_phase("ready");
    Vec hidden_state;
    std::vector<int> generated;
    auto start = std::chrono::steady_clock::now();
    if (o.batch_prefill) {
        model.prefill(ids);             // 批量 prefill（M=kBatch）
        hidden_state = model.final_state();
    } else {
        for (int id : ids) {
            hidden_state = model.step(id);
        }
    }
    for (int i = 0; i < o.steps; ++i) {
        Vec row;
        const int next = model.greedy(hidden_state, o.tiled_greedy, o.dump.empty() ? nullptr : &row);
        if (!o.dump.empty()) {
            dump_logits(o.dump, i, row);
        }
        generated.push_back(next);
        if (i == 0) ttft_phase("first");
        ttft_token(next);
        if (next == c.at("eos_token_id").get<int>() || i + 1 == o.steps) {
            break;
        }
        hidden_state = model.step(next);
    }
    Json result = {
        {"prompt_ids", ids},
        {"generated", generated},
        {"text", tok.decode(generated)},
        {"tile_calls", model.calls()},
        {"kv", o.kv8 ? "int8" : "fp32"},
        {"head", o.head_bits == 0 ? "cpu_bf16" : (o.head_bits == 4 ? "npu_int4" : "npu_int8")},
        {"prefill", o.batch_prefill ? "batch" : "token"},
        {"head_payload_bytes", model.head_bytes()},
        {"kv_payload_bytes", model.cache_bytes()},
        {"cached_positions", model.positions()},
        {"seconds", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()}};
    if (!o.override_ids && !o.raw) {
        result["prompt"] = o.prompt;
    }
    if (o.prefill_rows) result["prefill_rows"] = rows;
    return result;
}
} // namespace qwen
int main(int argc, char **argv) {
    ttft_phase("main");
    qwen::raise_fd_limit();
    try {
        qwen::require(argc >= 3,
                      "usage: qwen-run generate|tokenize|tokenize-batch|check PACKAGE [--prompt TEXT | "
                      "--ids 1,2] [--raw] [--steps N] [--kv fp32|int8] [--greedy-head full|tile] [--out JSON] [--dump PREFIX]");
        auto opts = qwen::options(argc, argv);
        auto result = qwen::run(argv[1], argv[2], opts).dump(2);
        if (!opts.output.empty()) {
            std::ofstream f(opts.output);
            f << result << '\n';
            f.close();
            qwen::require(bool(f), "failed to write output");
        }
        std::cout << result << '\n';
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
