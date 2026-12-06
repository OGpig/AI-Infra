#pragma once
#include "model.hpp"
#include <glib.h>
#include <memory>
#include <unordered_map>

namespace qwen {
class Tokenizer {
    struct Merge {
        int rank, id;
    };
    struct Added {
        std::string text;
        int id;
        bool special;
    };
    std::array<int, 256> byte_id{};
    std::vector<std::string> decoded;
    std::vector<Added> added;
    std::unordered_map<uint64_t, Merge> merges;
    std::unique_ptr<GRegex, decltype(&g_regex_unref)> regex{nullptr, g_regex_unref};
    void encode_piece(const std::string &s, std::vector<int> &ids) const;
    void encode_normal(const std::string &s, std::vector<int> &ids) const;

  public:
    explicit Tokenizer(const fs::path &dir);
    std::vector<int> encode(std::string text, bool raw) const;
    std::string decode(const std::vector<int> &ids) const;
};
} // namespace qwen
