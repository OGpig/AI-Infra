#include "tokenizer.hpp"

namespace qwen {
static uint64_t pair_id(uint32_t a, uint32_t b) { return (uint64_t(a) << 32) | b; }

Tokenizer::Tokenizer(const fs::path &dir) : decoded(vocab) {
    const auto cfg = json_file(dir / "tokenizer_config.json");
    std::string tpl = cfg.at("chat_template");
    std::unique_ptr<gchar, decltype(&g_free)> sha(
        g_compute_checksum_for_string(G_CHECKSUM_SHA256, tpl.data(), tpl.size()), g_free);
    require(std::string(sha.get()) == "cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f",
            "unknown chat template; single-turn renderer needs adaptation");
    const auto j = json_file(dir / "tokenizer.json");
    const auto &model = j.at("model"), &pre = j.at("pre_tokenizer").at("pretokenizers");
    require(model.at("type") == "BPE" && j.at("normalizer").at("type") == "NFC" &&
                pre.at(0).at("type") == "Split" && pre.at(1).at("type") == "ByteLevel" &&
                pre.at(1).at("add_prefix_space") == false,
            "unsupported tokenizer pipeline");
    std::string pattern = pre.at(0).at("pattern").at("Regex");
    regex.reset(g_regex_new(pattern.c_str(), G_REGEX_OPTIMIZE, GRegexMatchFlags(0), nullptr));
    require(bool(regex), "invalid tokenizer regex");

    auto dict = model.at("vocab").get<std::unordered_map<std::string, int>>();
    std::unordered_map<gunichar, char> to_byte;
    int extra = 256;
    for (int b = 0; b < 256; ++b) {
        bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        gunichar u = printable ? b : extra++;
        char utf[8]{};
        int n = g_unichar_to_utf8(u, utf);
        byte_id[b] = dict.at(std::string(utf, n));
        to_byte.emplace(u, char(b));
    }
    for (auto &[word, id] : dict) {
        auto &s = decoded.at(id);
        for (auto at = word.data(); at != word.data() + word.size(); at = g_utf8_next_char(at)) {
            s.push_back(to_byte.at(g_utf8_get_char(at)));
        }
    }
    int rank = 0;
    for (const auto &item : model.at("merges")) {
        const auto &s = item.get_ref<const std::string &>();
        auto split = s.find(' ');
        require(split != s.npos, "invalid BPE pair");
        auto a = s.substr(0, split), b = s.substr(split + 1);
        merges.emplace(pair_id(dict.at(a), dict.at(b)), Merge{rank++, dict.at(a + b)});
    }
    for (const auto &a : j.at("added_tokens")) {
        require(!a.at("lstrip").get<bool>() && !a.at("rstrip").get<bool>() &&
                    !a.at("single_word").get<bool>(),
                "unsupported added token");
        added.push_back({a.at("content"), a.at("id"), a.at("special")});
        decoded.at(added.back().id) = added.back().special ? "" : added.back().text;
    }
}

void Tokenizer::encode_piece(const std::string &s, std::vector<int> &ids) const {
    std::vector<int> symbols;
    for (unsigned char b : s) {
        symbols.push_back(byte_id[b]);
    }
    while (symbols.size() > 1) {
        int best = std::numeric_limits<int>::max(), merged = 0;
        size_t at = 0;
        for (size_t i = 1; i < symbols.size(); ++i) {
            auto it = merges.find(pair_id(symbols[i - 1], symbols[i]));
            if (it != merges.end() && it->second.rank < best) {
                best = it->second.rank;
                merged = it->second.id;
                at = i - 1;
            }
        }
        if (best == std::numeric_limits<int>::max()) {
            break;
        }
        symbols[at] = merged;
        symbols.erase(symbols.begin() + at + 1);
    }
    ids.insert(ids.end(), symbols.begin(), symbols.end());
}
void Tokenizer::encode_normal(const std::string &s, std::vector<int> &ids) const {
    if (s.empty()) {
        return;
    }
    require(g_utf8_validate(s.data(), s.size(), nullptr), "invalid UTF-8 input");
    std::unique_ptr<gchar, decltype(&g_free)> norm(g_utf8_normalize(s.data(), s.size(), G_NORMALIZE_NFC),
                                                   g_free);
    GMatchInfo *raw = nullptr;
    g_regex_match(regex.get(), norm.get(), GRegexMatchFlags(0), &raw);
    std::unique_ptr<GMatchInfo, decltype(&g_match_info_free)> matches(raw, g_match_info_free);
    int consumed = 0;
    while (g_match_info_matches(raw)) {
        int a, b;
        g_match_info_fetch_pos(raw, 0, &a, &b);
        require(a == consumed && b > a, "non-covering tokenizer split");
        encode_piece(std::string(norm.get() + a, b - a), ids);
        consumed = b;
        g_match_info_next(raw, nullptr);
    }
    require(size_t(consumed) == std::strlen(norm.get()), "incomplete tokenizer split");
}
std::vector<int> Tokenizer::encode(std::string text, bool raw) const {
    if (!raw) {
        text = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
               "assistant.<|im_end|>\n<|im_start|>user\n" +
               text + "<|im_end|>\n<|im_start|>assistant\n";
    }
    std::vector<int> ids;
    size_t pos = 0;
    while (pos < text.size()) {
        size_t earliest = text.size();
        const Added *match = nullptr;
        for (auto &a : added) {
            size_t p = text.find(a.text, pos);
            if (p < earliest || (p == earliest && match && a.text.size() > match->text.size())) {
                earliest = p;
                match = &a;
            }
        }
        encode_normal(text.substr(pos, earliest - pos), ids);
        if (!match) {
            break;
        }
        ids.push_back(match->id);
        pos = earliest + match->text.size();
    }
    return ids;
}
std::string Tokenizer::decode(const std::vector<int> &ids) const {
    std::string bytes;
    for (int id : ids) {
        bytes += decoded.at(id);
    }
    if (g_utf8_validate(bytes.data(), bytes.size(), nullptr)) {
        return bytes;
    }
    std::unique_ptr<gchar, decltype(&g_free)> valid(g_utf8_make_valid(bytes.data(), bytes.size()),
                                                    g_free);
    return valid.get();
}
} // namespace qwen
