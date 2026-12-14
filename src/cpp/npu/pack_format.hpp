// =============================================================================
// qwen_pack_format.hpp —— 量化包的格式定义与只读访问（无外部依赖）
//
// 单独拆出来，是为了让运行时（qwen_cpu.cpp）和离线量化器（quantize.cpp）
// 共享同一份格式定义，同时避免与运行时已有的 require/SafeTensors 重复定义。
//
// 因此本头文件只依赖标准库，不引用项目内的任何工具函数。
// =============================================================================
#pragma once

#include <cstdint>
#include <cstring>
#include <cstdio>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

// 包格式常量
static constexpr char kPackMagic[4] = {'Q', 'W', 'P', 'K'};
static constexpr uint32_t kPackVersion = 1;
static constexpr size_t kPackNameMax = 48;
static constexpr size_t kPackAlign = 64;

static inline size_t pack_align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// 文件头（32 B，含 padding 到 40 B）
struct PackHeader {
    char magic[4];        // "QWPK"
    uint32_t version;     // 1
    uint32_t n_desc;      // 段数
    uint32_t reserved;
    uint64_t data_off;    // 数据区相对文件起点
    uint64_t data_bytes;
    uint64_t scale_off;   // scale 区相对文件起点
    uint64_t scale_bytes;
};

// 段描述
struct PackDesc {
    char name[kPackNameMax];   // 运行时 key，如 "L3.gate" / "L0.down.kseg0"
    int32_t n;                 // 段输出行数
    int32_t k;                 // 段输入列数
    int32_t bits;              // 4 或 8
    int32_t scale_n;           // = n（每行一个 scale）
    uint64_t data_off;         // 相对数据区起点
    uint64_t data_bytes;
    uint64_t scale_off;        // 相对 scale 区起点
};

// 运行时只读访问：mmap 整个包，按 key 取段
class PackReader {
    int fd_ = -1;
    void *base_ = nullptr;
    size_t size_ = 0;
    PackHeader hdr_{};
    std::vector<PackDesc> descs_;
    std::map<std::string, size_t> index_;

public:
    explicit PackReader(const std::string &path) {
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) throw std::runtime_error("cannot open pack: " + path);
        struct stat st{};
        if (::fstat(fd_, &st) != 0) throw std::runtime_error("fstat pack failed");
        size_ = size_t(st.st_size);
        base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (base_ == MAP_FAILED) throw std::runtime_error("mmap pack failed");
        if (size_ < sizeof(PackHeader)) throw std::runtime_error("pack too small");
        std::memcpy(&hdr_, base_, sizeof(hdr_));
        if (std::memcmp(hdr_.magic, kPackMagic, 4) != 0) throw std::runtime_error("bad pack magic");
        if (hdr_.version != kPackVersion) throw std::runtime_error("unsupported pack version");
        const size_t need = sizeof(PackHeader) + size_t(hdr_.n_desc) * sizeof(PackDesc);
        if (size_ < need) throw std::runtime_error("pack desc overflow");
        descs_.resize(hdr_.n_desc);
        std::memcpy(descs_.data(), static_cast<const uint8_t *>(base_) + sizeof(PackHeader),
                    size_t(hdr_.n_desc) * sizeof(PackDesc));
        for (size_t i = 0; i < descs_.size(); ++i) index_[std::string(descs_[i].name)] = i;
        ::madvise(base_, size_, MADV_SEQUENTIAL);
    }
    ~PackReader() {
        if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
        if (fd_ >= 0) ::close(fd_);
    }
    PackReader(const PackReader &) = delete;
    PackReader &operator=(const PackReader &) = delete;

    bool has(const std::string &name) const { return index_.count(name) != 0; }
    size_t count() const { return descs_.size(); }
    uint64_t bytes() const { return size_; }
    void discard_uploads() const {
        if (::madvise(base_, size_, MADV_DONTNEED) != 0) std::perror("madvise pack");
    }

    // 取段的 INT4/INT8 数据指针与 per-row scale 指针；找不到返回 false
    bool get(const std::string &name, const uint8_t **data, const float **scales,
             int *n, int *k, int *bits) const {
        auto it = index_.find(name);
        if (it == index_.end()) return false;
        const PackDesc &d = descs_[it->second];
        *data = static_cast<const uint8_t *>(base_) + hdr_.data_off + d.data_off;
        *scales = reinterpret_cast<const float *>(
            static_cast<const uint8_t *>(base_) + hdr_.scale_off + d.scale_off);
        *n = d.n;
        *k = d.k;
        *bits = d.bits;
        return true;
    }
};
