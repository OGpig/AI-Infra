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
static constexpr uint32_t kPackCorrectionVersion = 2;
static constexpr uint32_t kPackAffineWeights = 1;
static constexpr size_t kPackNameMax = 48;
static constexpr size_t kPackAlign = 64;

static inline size_t pack_align_up(size_t x, size_t a) { return (x + a - 1) / a * a; }

// v2 非词表段的记录为 float[n] scales、int32[n] zeros、int32[n] Σ(q_w - z_w)。
// v1 以及两个版本的词表头只有 float[n] scales。
static inline bool pack_is_head(const std::string &key) { return key.compare(0, 6, "head.t") == 0; }
static inline size_t pack_scale_bytes(size_t n, bool correction) {
    return n * (sizeof(float) + (correction ? 2 * sizeof(int32_t) : 0));
}

// 文件头（48 B）
struct PackHeader {
    char magic[4];        // "QWPK"
    uint32_t version;     // 1 或 2
    uint32_t n_desc;      // 段数
    uint32_t reserved;    // v2 bit 0: 主干权重为仿射 INT8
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

    // 只检查段表和量化参数，不重复读一遍完整权重。
    void validate_v2() const {
        if (hdr_.reserved & ~kPackAffineWeights)
            throw std::runtime_error("unknown v2 weight flags");
        const uint64_t desc_end = sizeof(PackHeader) + descs_.size() * sizeof(PackDesc);
        if (hdr_.data_off != pack_align_up(desc_end, kPackAlign) ||
            hdr_.data_off > size_ || hdr_.data_bytes > size_ - hdr_.data_off ||
            hdr_.scale_off != pack_align_up(hdr_.data_off + hdr_.data_bytes, kPackAlign) ||
            hdr_.scale_off > size_ || hdr_.scale_bytes != size_ - hdr_.scale_off)
            throw std::runtime_error("invalid v2 pack layout");

        uint64_t data_end = 0, scale_end = 0;
        for (const PackDesc &d : descs_) {
            const bool corrected = !pack_is_head(d.name);
            if (d.bits != 8 || d.n <= 0 || d.n > 4096 || d.n % 32 ||
                d.k <= 0 || d.k > 4096 || d.k % 32 || d.scale_n != d.n ||
                d.data_bytes != uint64_t(d.n) * d.k ||
                d.data_off != pack_align_up(data_end, kPackAlign) ||
                d.scale_off != pack_align_up(scale_end, kPackAlign))
                throw std::runtime_error(std::string("invalid v2 descriptor: ") + d.name);
            data_end = d.data_off + d.data_bytes;
            scale_end = d.scale_off + pack_scale_bytes(d.n, corrected);
            if (data_end > hdr_.data_bytes || scale_end > hdr_.scale_bytes)
                throw std::runtime_error("v2 segment outside pack");

            const auto *meta = static_cast<const uint8_t *>(base_) + hdr_.scale_off + d.scale_off;
            const auto *zeros = meta + d.n * sizeof(float);
            for (int r = 0; r < d.n; ++r) {
                uint32_t raw;
                std::memcpy(&raw, meta + r * sizeof(float), sizeof(raw));
                // 按 IEEE 754 位模式检查有限正值，兼容 -ffast-math 构建。
                if (raw == 0 || raw >= 0x7f800000u)
                    throw std::runtime_error(std::string("invalid v2 scale: ") + d.name);
                if (!corrected) continue;
                int32_t z, sum;
                std::memcpy(&z, zeros + r * sizeof(z), sizeof(z));
                std::memcpy(&sum, zeros + (d.n + r) * sizeof(sum), sizeof(sum));
                const int qmin = affine_weights() ? -128 : -127;
                if (z < -128 || z > 127 || (!affine_weights() && z != 0) ||
                    sum < (qmin - z) * d.k || sum > (127 - z) * d.k)
                    throw std::runtime_error(std::string("invalid v2 correction: ") + d.name);
            }
        }
        if (data_end != hdr_.data_bytes || scale_end != hdr_.scale_bytes)
            throw std::runtime_error("v2 segment sizes do not match header");
    }

    PackReader() = default;

public:
    // 委托构造确保校验抛异常时也会析构并释放 mmap 和 fd。
    explicit PackReader(const std::string &path) : PackReader() {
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
        if (hdr_.version != kPackVersion && !has_correction())
            throw std::runtime_error("unsupported pack version");
        const size_t need = sizeof(PackHeader) + size_t(hdr_.n_desc) * sizeof(PackDesc);
        if (!hdr_.n_desc || size_ < need) throw std::runtime_error("invalid pack desc count");
        descs_.resize(hdr_.n_desc);
        std::memcpy(descs_.data(), static_cast<const uint8_t *>(base_) + sizeof(PackHeader),
                    size_t(hdr_.n_desc) * sizeof(PackDesc));
        for (size_t i = 0; i < descs_.size(); ++i) {
            const auto &d = descs_[i];
            if (!d.name[0] || !std::memchr(d.name, 0, kPackNameMax) || !index_.emplace(d.name, i).second)
                throw std::runtime_error("invalid or duplicate pack segment name");
        }
        if (has_correction()) validate_v2();
        ::madvise(base_, size_, MADV_SEQUENTIAL);
    }
    ~PackReader() {
        if (base_ && base_ != MAP_FAILED) ::munmap(base_, size_);
        if (fd_ >= 0) ::close(fd_);
    }
    PackReader(const PackReader &) = delete;
    PackReader &operator=(const PackReader &) = delete;

    bool has(const std::string &name) const { return index_.count(name) != 0; }
    bool has_correction() const { return hdr_.version == kPackCorrectionVersion; }
    bool affine_weights() const { return has_correction() && (hdr_.reserved & kPackAffineWeights); }
    void correction(const std::string &key, int n, std::vector<int32_t> &zeros,
                    std::vector<int32_t> &centered_sums) const {
        const auto it = index_.find(key);
        if (!has_correction() || pack_is_head(key) || it == index_.end() || descs_[it->second].n != n)
            throw std::runtime_error("missing or incompatible weight correction: " + key);
        const auto &d = descs_[it->second];
        const auto *src = static_cast<const uint8_t *>(base_) + hdr_.scale_off + d.scale_off
                          + size_t(n) * sizeof(float);
        zeros.resize(n);
        centered_sums.resize(n);
        const size_t bytes = size_t(n) * sizeof(int32_t);
        std::memcpy(zeros.data(), src, bytes);
        std::memcpy(centered_sums.data(), src + bytes, bytes);
    }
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
