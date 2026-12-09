// =============================================================================
// io/safetensors.hpp —— SafeTensors 读取（mmap + 按名取 BF16 指针）
// =============================================================================
#pragma once

#include "json.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <map>
#include <string>
#include <vector>

// ----------------------------------------------------------------------------
// 2. SafeTensors 读取（mmap 整个文件，按张量名给出 BF16 数据指针）
// ----------------------------------------------------------------------------
struct TensorView {
    std::vector<long> shape;
    long begin = 0, end = 0;
    long count() const {
        long n = 1;
        for (long d : shape) n *= d;
        return n;
    }
};

class SafeTensors {
    int fd_ = -1;
    void *base_ = nullptr;
    size_t size_ = 0;
    size_t data_start_ = 0;
    std::map<std::string, TensorView> tensors_;

public:
    explicit SafeTensors(const fs::path &path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        require(fd_ >= 0, "cannot open " + path.string());
        struct stat st{};
        require(::fstat(fd_, &st) == 0, "fstat failed");
        size_ = size_t(st.st_size);
        base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        require(base_ != MAP_FAILED, "mmap failed");
        const uint8_t *p = static_cast<const uint8_t *>(base_);
        uint64_t hlen = 0;
        std::memcpy(&hlen, p, sizeof(hlen));
        require(hlen + 8 <= size_, "bad safetensors header length");
        std::string header(reinterpret_cast<const char *>(p + 8), size_t(hlen));
        data_start_ = size_t(hlen) + 8;
        J root = JsonParser(header).parse();
        for (const auto &kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            TensorView tv;
            for (const J &d : kv.second.at("shape").arr) tv.shape.push_back(d.as_int());
            tv.begin = kv.second.at("data_offsets").arr[0].as_int();
            tv.end = kv.second.at("data_offsets").arr[1].as_int();
            require(kv.second.at("dtype").as_str() == "BF16",
                    "expected BF16 weights, got " + kv.second.at("dtype").as_str());
            tensors_.emplace(kv.first, std::move(tv));
        }
        // 顺序扫描提示内核这些页会被依次访问（只是 hint，不影响数值）。
        ::madvise(base_, size_, MADV_SEQUENTIAL);
    }
    ~SafeTensors() {
        if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
        if (fd_ >= 0) ::close(fd_);
    }
    SafeTensors(const SafeTensors &) = delete;
    SafeTensors &operator=(const SafeTensors &) = delete;

    bool has(const std::string &name) const { return tensors_.count(name) != 0; }

    const uint16_t *bf16(const std::string &name) const {
        auto it = tensors_.find(name);
        require(it != tensors_.end(), "tensor not found: " + name);
        require(size_t(it->second.end) <= size_ - data_start_, "tensor out of range: " + name);
        return reinterpret_cast<const uint16_t *>(static_cast<const uint8_t *>(base_) + data_start_ + it->second.begin);
    }
    std::vector<long> shape(const std::string &name) const {
        auto it = tensors_.find(name);
        require(it != tensors_.end(), "tensor not found: " + name);
        return it->second.shape;
    }
};
