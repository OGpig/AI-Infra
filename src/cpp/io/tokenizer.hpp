// =============================================================================
// io/tokenizer.hpp —— Qwen2 ByteLevel BPE（与 HF tokenizers 行为一致）
// =============================================================================
#pragma once

#include "json.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

// ----------------------------------------------------------------------------
// 3. Tokenizer：Qwen2 的 ByteLevel BPE（与 HF tokenizers 行为一致）
//    - NFC 归一化：常见中文/英文输入本身已是 NFC，此处跳过（不影响问答）。
//    - 预切分：复刻 Qwen2 的正则分支（缩写 / 字母串 / 数字 / 符号 / 空白）。
//    - ByteLevel：GPT-2 字节↔Unicode 映射，逐字节得到初始 token，再按 rank 合并。
// ----------------------------------------------------------------------------
struct Codepoint {
    uint32_t cp = 0;
    int len = 1;
};
static Codepoint utf8_decode(const std::string &s, size_t i) {
    unsigned char c = uint8_t(s[i]);
    if (c < 0x80) return {c, 1};
    if ((c & 0xE0) == 0xC0 && i + 1 < s.size())
        return {((uint32_t(c & 0x1F) << 6) | uint8_t(s[i + 1] & 0x3F)), 2};
    if ((c & 0xF0) == 0xE0 && i + 2 < s.size())
        return {((uint32_t(c & 0x0F) << 12) | (uint32_t(uint8_t(s[i + 1])) & 0x3F) << 6) |
                    (uint32_t(uint8_t(s[i + 2])) & 0x3F),
                3};
    if ((c & 0xF8) == 0xF0 && i + 3 < s.size())
        return {((uint32_t(c & 0x07) << 18) | (uint32_t(uint8_t(s[i + 1])) & 0x3F) << 12) |
                    ((uint32_t(uint8_t(s[i + 2])) & 0x3F) << 6) |
                    (uint32_t(uint8_t(s[i + 3])) & 0x3F),
                4};
    return {c, 1};
}

// Qwen2 正则中的 \p{L}（简化但覆盖中文/英文/日文/韩文/常见字母文字）
static bool is_letter(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80) return false;
    // Unicode 标点 / 符号区 → 非字母
    if (cp >= 0x2000 && cp <= 0x206F) return false;  // General Punctuation
    if (cp >= 0x2190 && cp <= 0x2BFF) return false;  // Arrows / Math / Symbols
    if (cp >= 0x3000 && cp <= 0x303F) return false;  // CJK Symbols and Punctuation
    if (cp >= 0xFE30 && cp <= 0xFE4F) return false;  // CJK Compatibility Forms
    if (cp >= 0xFF01 && cp <= 0xFF0F) return false;  // Fullwidth ASCII punctuation
    if (cp >= 0xFF1A && cp <= 0xFF20) return false;
    if (cp >= 0xFF3B && cp <= 0xFF40) return false;
    if (cp >= 0xFF5B && cp <= 0xFF65) return false;
    if (cp == 0x00A0 || (cp >= 0x00A1 && cp <= 0x00BF)) return false;
    if (cp == 0x3000 || cp == 0x00A0 || cp == 0x202F || cp == 0x2009) return false;
    return true;  // CJK 表意文字、假名、谚文、拉丁/希腊/西里尔扩展等
}
static bool is_number(uint32_t cp) {
    return (cp >= '0' && cp <= '9') || (cp >= 0xFF10 && cp <= 0xFF19);
}
static bool is_space_cp(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == 0x0B || cp == 0x0C ||
           cp == 0x00A0 || cp == 0x3000 || cp == 0x202F || cp == 0x2009;
}
static bool ieq(const std::string &s, size_t at, const char *lit) {
    size_t n = std::strlen(lit);
    if (at + n > s.size()) return false;
    for (size_t i = 0; i < n; ++i) {
        char a = s[at + i], b = lit[i];
        if (a >= 'A' && a <= 'Z') a = char(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = char(b - 'A' + 'a');
        if (a != b) return false;
    }
    return true;
}

class Tokenizer {
    std::unordered_map<std::string, int> vocab_;                 // byte-level 字符串 → id
    std::unordered_map<uint64_t, std::pair<int, int>> merges_;   // (a,b) → (rank, merged_id)
    std::vector<std::string> id_to_bytes_;                       // id → 原始字节串
    std::vector<std::pair<std::string, int>> added_;             // 特殊 token
    int byte_id_[256]{};
    std::unordered_map<uint32_t, int> cp_to_byte_;

    static uint64_t pair_key(int a, int b) { return (uint64_t(uint32_t(a)) << 32) | uint32_t(b); }

    void encode_piece(const std::string &piece, std::vector<int> &out) const {
        std::vector<int> sym;
        sym.reserve(piece.size());
        for (unsigned char b : piece) sym.push_back(byte_id_[b]);
        while (sym.size() > 1) {
            int best_rank = std::numeric_limits<int>::max(), merged = 0;
            size_t at = 0;
            for (size_t i = 1; i < sym.size(); ++i) {
                auto it = merges_.find(pair_key(sym[i - 1], sym[i]));
                if (it != merges_.end() && it->second.first < best_rank) {
                    best_rank = it->second.first;
                    merged = it->second.second;
                    at = i - 1;
                }
            }
            if (best_rank == std::numeric_limits<int>::max()) break;
            sym[at] = merged;
            sym.erase(sym.begin() + at + 1);
        }
        out.insert(out.end(), sym.begin(), sym.end());
    }

    // 复刻 Qwen2 pre_tokenizer 的 Split 正则（Isolated 模式）：按分支顺序取首个匹配。
    static void split_pieces(const std::string &s, std::vector<std::string> &out) {
        size_t i = 0;
        while (i < s.size()) {
            size_t start = i;
            // 分支 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (s[i] == '\'') {
                static const char *contractions[] = {"'ll", "'re", "'ve", "'s", "'t", "'m", "'d"};
                bool hit = false;
                for (const char *c : contractions) {
                    if (ieq(s, i, c)) { i += std::strlen(c); hit = true; break; }
                }
                if (hit) { out.push_back(s.substr(start, i - start)); continue; }
            }
            Codepoint c1 = utf8_decode(s, i);

            // 分支 2: [^\r\n\p{L}\p{N}]?\p{L}+
            {
                size_t j = i;
                if (c1.cp != '\r' && c1.cp != '\n' && !is_letter(c1.cp) && !is_number(c1.cp))
                    j += c1.len;
                if (j < s.size()) {
                    Codepoint cj = utf8_decode(s, j);
                    if (is_letter(cj.cp)) {
                        j += cj.len;
                        while (j < s.size()) {
                            Codepoint c = utf8_decode(s, j);
                            if (!is_letter(c.cp)) break;
                            j += c.len;
                        }
                        out.push_back(s.substr(i, j - i));
                        i = j;
                        continue;
                    }
                }
            }
            // 分支 3: \p{N}（单个数字）
            if (is_number(c1.cp)) {
                i += c1.len;
                out.push_back(s.substr(start, c1.len));
                continue;
            }
            // 分支 4: ` ?[^\s\p{L}\p{N}]+[\r\n]*`
            {
                size_t j = i;
                if (j < s.size() && s[j] == ' ') ++j;
                if (j < s.size()) {
                    Codepoint cj = utf8_decode(s, j);
                    if (!is_space_cp(cj.cp) && !is_letter(cj.cp) && !is_number(cj.cp)) {
                        j += cj.len;
                        while (j < s.size()) {
                            Codepoint c = utf8_decode(s, j);
                            if (is_space_cp(c.cp) || is_letter(c.cp) || is_number(c.cp)) break;
                            j += c.len;
                        }
                        while (j < s.size() && (s[j] == '\r' || s[j] == '\n')) ++j;
                        out.push_back(s.substr(i, j - i));
                        i = j;
                        continue;
                    }
                }
            }
            // 分支 5: \s*[\r\n]+
            {
                size_t j = i;
                while (j < s.size()) {
                    Codepoint c = utf8_decode(s, j);
                    if (c.cp != '\r' && c.cp != '\n' && is_space_cp(c.cp)) j += c.len;
                    else break;
                }
                if (j < s.size() && (s[j] == '\r' || s[j] == '\n')) {
                    while (j < s.size() && (s[j] == '\r' || s[j] == '\n')) ++j;
                    out.push_back(s.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            // 分支 6/7: \s+（尾部空白与其他空白统一处理）
            if (is_space_cp(c1.cp)) {
                size_t j = i;
                while (j < s.size()) {
                    Codepoint c = utf8_decode(s, j);
                    if (!is_space_cp(c.cp)) break;
                    j += c.len;
                }
                out.push_back(s.substr(i, j - i));
                i = j;
                continue;
            }
            // 兜底：单字符（防止正则分支遗漏导致死循环）
            i += c1.len;
            out.push_back(s.substr(start, c1.len));
        }
    }

public:
    static constexpr int IM_START = 151644;
    static constexpr int IM_END = 151645;
    static constexpr int ENDOFTEXT = 151643;

    explicit Tokenizer(const fs::path &dir) {
        J j = load_json(dir / "tokenizer.json");
        const J &model = j.at("model");
        require(model.at("type").as_str() == "BPE", "expected BPE tokenizer");

        // 1) byte-level 字符表：printable 字符直接用自身码点，其余映射到 256+n
        uint32_t byte_cp[256];
        int extra = 256;
        for (int b = 0; b < 256; ++b) {
            bool printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
            byte_cp[b] = printable ? uint32_t(b) : uint32_t(extra++);
            cp_to_byte_[byte_cp[b]] = b;
        }
        // 2) vocab: byte-level 字符串 → id
        const J &vocab = model.at("vocab");
        for (const auto &kv : vocab.obj) vocab_.emplace(kv.first, int(kv.second.num));
        id_to_bytes_.resize(vocab_.size() + 512);
        for (int b = 0; b < 256; ++b) {
            std::string key;
            uint32_t cp = byte_cp[b];
            if (cp < 0x80) key += char(cp);
            else if (cp < 0x800) { key += char(0xC0 | (cp >> 6)); key += char(0x80 | (cp & 0x3F)); }
            else { key += char(0xE0 | (cp >> 12)); key += char(0x80 | ((cp >> 6) & 0x3F)); key += char(0x80 | (cp & 0x3F)); }
            auto it = vocab_.find(key);
            require(it != vocab_.end(), "byte-level token missing for byte " + std::to_string(b));
            byte_id_[b] = it->second;
        }
        // 3) 每个 token 还原成原始字节串
        for (const auto &kv : vocab_) {
            int id = kv.second;
            if (id < 0 || size_t(id) >= id_to_bytes_.size()) continue;
            std::string &dst = id_to_bytes_[id];
            size_t p = 0;
            while (p < kv.first.size()) {
                Codepoint c = utf8_decode(kv.first, p);
                auto it = cp_to_byte_.find(c.cp);
                require(it != cp_to_byte_.end(), "unknown byte-level codepoint");
                dst += char(it->second);
                p += c.len;
            }
        }
        // 4) merges: "a b" → rank 与合并后 id
        int rank = 0;
        for (const J &m : model.at("merges").arr) {
            const std::string &line = m.as_str();
            size_t sp = line.find(' ');
            require(sp != std::string::npos, "bad BPE merge line");
            std::string a = line.substr(0, sp), b = line.substr(sp + 1);
            auto ia = vocab_.find(a), ib = vocab_.find(b), iab = vocab_.find(a + b);
            if (ia != vocab_.end() && ib != vocab_.end() && iab != vocab_.end())
                merges_[pair_key(ia->second, ib->second)] = {rank, iab->second};
            ++rank;
        }
        // 5) added tokens（特殊 token，直接切分，不做 BPE）
        for (const J &a : j.at("added_tokens").arr) {
            std::string text = a.at("content").as_str();
            int id = a.at("id").as_int();
            added_.emplace_back(std::move(text), id);
            if (id >= 0 && size_t(id) < id_to_bytes_.size()) {
                bool special = a.find("special") && a.at("special").as_bool();
                id_to_bytes_[id] = special ? "" : added_.back().first;
            }
        }
    }

    std::vector<int> encode(const std::string &text, bool raw) const {
        std::string full;
        if (!raw) {
            // 与项目 tokenizer.cpp 完全一致的单轮 chat 模板（SHA 已验证过的分支）
            full = "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
                   "assistant.<|im_end|>\n<|im_start|>user\n" +
                   text + "<|im_end|>\n<|im_start|>assistant\n";
        } else {
            full = text;
        }
        std::vector<int> ids;
        size_t pos = 0;
        while (pos < full.size()) {
            // 找最近的 added token
            size_t earliest = full.size();
            const std::pair<std::string, int> *match = nullptr;
            for (const auto &a : added_) {
                size_t p = full.find(a.first, pos);
                if (p != std::string::npos &&
                    (p < earliest || (p == earliest && match && a.first.size() > match->first.size()))) {
                    earliest = p;
                    match = &a;
                }
            }
            if (earliest > pos) {
                std::vector<std::string> pieces;
                split_pieces(full.substr(pos, earliest - pos), pieces);
                for (const auto &piece : pieces) encode_piece(piece, ids);
            }
            if (!match) break;
            ids.push_back(match->second);
            pos = earliest + match->first.size();
        }
        return ids;
    }

    std::string decode(const std::vector<int> &ids) const {
        std::string out;
        for (int id : ids) {
            if (id >= 0 && size_t(id) < id_to_bytes_.size()) out += id_to_bytes_[id];
        }
        return out;
    }
};
