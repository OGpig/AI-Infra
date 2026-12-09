// =============================================================================
// io/json.hpp —— 极简 JSON 解析器（config.json / tokenizer.json / safetensors header）
// =============================================================================
#pragma once

#include "../base/common.hpp"

#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <utility>
#include <vector>

// ----------------------------------------------------------------------------
// 1. 极简 JSON 解析器（无第三方依赖，仅覆盖本程序需要的语法）
//    支持：object / array / string / number / bool / null，含 \uXXXX 与代理对。
// ----------------------------------------------------------------------------
struct J {
    enum Kind { NUL, BOOL, NUM, STR, ARR, OBJ } kind = NUL;
    bool b = false;
    double num = 0;
    std::string str;
    std::vector<J> arr;
    std::vector<std::pair<std::string, J>> obj;

    const J *find(const std::string &key) const {
        if (kind != OBJ) return nullptr;
        for (const auto &kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }
    const J &at(const std::string &key) const {
        const J *p = find(key);
        require(p != nullptr, "JSON key not found: " + key);
        return *p;
    }
    int as_int() const { return int(num); }
    double as_double() const { return num; }
    bool as_bool() const { return b; }
    const std::string &as_str() const { return str; }
};

class JsonParser {
    const std::string &s_;
    size_t p_ = 0;

    void ws() {
        while (p_ < s_.size() && (s_[p_] == ' ' || s_[p_] == '\t' || s_[p_] == '\n' || s_[p_] == '\r')) ++p_;
    }
    [[noreturn]] void fail(const std::string &msg) const {
        throw std::runtime_error("JSON parse error at " + std::to_string(p_) + ": " + msg);
    }
    void expect(char c) {
        ws();
        if (p_ >= s_.size() || s_[p_] != c) fail(std::string("expected '") + c + "'");
        ++p_;
    }
    static void append_utf8(std::string &out, uint32_t cp) {
        if (cp < 0x80) out += char(cp);
        else if (cp < 0x800) {
            out += char(0xC0 | (cp >> 6));
            out += char(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += char(0xE0 | (cp >> 12));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        } else {
            out += char(0xF0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 0x3F));
            out += char(0x80 | ((cp >> 6) & 0x3F));
            out += char(0x80 | (cp & 0x3F));
        }
    }
    uint32_t hex4() {
        if (p_ + 4 > s_.size()) fail("short \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = s_[p_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
            else fail("bad hex digit");
        }
        return v;
    }
    std::string parse_string() {
        expect('"');
        std::string out;
        while (p_ < s_.size()) {
            char c = s_[p_++];
            if (c == '"') return out;
            if (c != '\\') { out += c; continue; }
            if (p_ >= s_.size()) fail("dangling escape");
            char e = s_[p_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xD800 && cp <= 0xDBFF && p_ + 2 <= s_.size() &&
                        s_[p_] == '\\' && s_[p_ + 1] == 'u') {
                        p_ += 2;
                        uint32_t lo = hex4();
                        if (lo >= 0xDC00 && lo <= 0xDFFF)
                            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }
    J parse_value() {
        ws();
        if (p_ >= s_.size()) fail("EOF");
        char c = s_[p_];
        J v;
        if (c == '{') {
            v.kind = J::OBJ;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == '}') { ++p_; return v; }
            while (true) {
                ws();
                std::string k = parse_string();
                expect(':');
                v.obj.emplace_back(std::move(k), parse_value());
                ws();
                if (p_ >= s_.size()) fail("unterminated object");
                if (s_[p_] == ',') { ++p_; continue; }
                if (s_[p_] == '}') { ++p_; break; }
                fail("expected , or }");
            }
        } else if (c == '[') {
            v.kind = J::ARR;
            ++p_;
            ws();
            if (p_ < s_.size() && s_[p_] == ']') { ++p_; return v; }
            while (true) {
                v.arr.push_back(parse_value());
                ws();
                if (p_ >= s_.size()) fail("unterminated array");
                if (s_[p_] == ',') { ++p_; continue; }
                if (s_[p_] == ']') { ++p_; break; }
                fail("expected , or ]");
            }
        } else if (c == '"') {
            v.kind = J::STR;
            v.str = parse_string();
        } else if (c == 't' || c == 'f') {
            v.kind = J::BOOL;
            if (s_.compare(p_, 4, "true") == 0) { v.b = true; p_ += 4; }
            else if (s_.compare(p_, 5, "false") == 0) { v.b = false; p_ += 5; }
            else fail("bad boolean");
        } else if (c == 'n') {
            if (s_.compare(p_, 4, "null") != 0) fail("bad null");
            p_ += 4;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            v.kind = J::NUM;
            size_t start = p_;
            if (c == '-') ++p_;
            while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            if (p_ < s_.size() && s_[p_] == '.') {
                ++p_;
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            }
            if (p_ < s_.size() && (s_[p_] == 'e' || s_[p_] == 'E')) {
                ++p_;
                if (p_ < s_.size() && (s_[p_] == '+' || s_[p_] == '-')) ++p_;
                while (p_ < s_.size() && s_[p_] >= '0' && s_[p_] <= '9') ++p_;
            }
            v.num = std::strtod(s_.substr(start, p_ - start).c_str(), nullptr);
        } else {
            fail("unexpected character");
        }
        return v;
    }

public:
    explicit JsonParser(const std::string &text) : s_(text) {}
    J parse() {
        J v = parse_value();
        ws();
        return v;
    }
};

static std::string read_text(const fs::path &p) {
    std::ifstream in(p, std::ios::binary);
    require(bool(in), "cannot open " + p.string());
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

static J load_json(const fs::path &p) {
    std::string text = read_text(p);
    return JsonParser(text).parse();
}
