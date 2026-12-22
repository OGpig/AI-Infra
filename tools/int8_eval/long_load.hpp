#pragma once

#include <arm_neon.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <thread>
#include <vector>

// Use from one controlling thread. Logical bytes include reads served by caches.
class LongLoad {
    static constexpr int workers = 4;
    static constexpr size_t block = 4096, span = 8 * 1024 * 1024;
    struct alignas(64) State {
        std::atomic<int> mode{-1};
        std::atomic<uint64_t> count{0};
    };
    State states_[workers];
    alignas(64) std::atomic<int> target_{0};
    std::thread threads_[workers];

    // Identical arithmetic for both loads. Force actual loads on each invocation.
    static void scan(const uint8_t* p) {
        auto a = vdupq_n_u32(0), b = a, c = a, d = a;
        asm volatile("" : : : "memory");
        for (size_t i = 0; i < block; i += 64) {
            a = vaddq_u32(a, vreinterpretq_u32_u8(vld1q_u8(p+i)));
            b = vaddq_u32(b, vreinterpretq_u32_u8(vld1q_u8(p+i+16)));
            c = vaddq_u32(c, vreinterpretq_u32_u8(vld1q_u8(p+i+32)));
            d = vaddq_u32(d, vreinterpretq_u32_u8(vld1q_u8(p+i+48)));
        }
        asm volatile("" : : "w"(a), "w"(b), "w"(c), "w"(d) : "memory");
    }

    void worker(int cpu) noexcept {
        auto& state = states_[cpu];
        try {
            cpu_set_t mask;
            CPU_ZERO(&mask);
            CPU_SET(cpu, &mask);
            if (pthread_setaffinity_np(pthread_self(), sizeof(mask), &mask) ||
                sched_getcpu() != cpu)
                throw std::runtime_error("affinity");
            std::vector<uint8_t> data(span, uint8_t(cpu+1));
            size_t offset = 0;
            uint64_t total = 0;
            for (;;) {
                const int mode = target_.load(std::memory_order_acquire);
                if (mode < 0) return;
                offset = 0;
                state.mode.store(mode, std::memory_order_release);
                const size_t limit = mode == 2 ? span : block;
                while (mode == target_.load(std::memory_order_relaxed)) {
                    if (mode == 0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(2));
                        continue;
                    }
                    scan(data.data()+offset);
                    offset = (offset + block) & (limit-1);
                    total += block;
                    state.count.store(total, std::memory_order_relaxed);
                }
            }
        } catch (...) {
            state.mode.store(-2, std::memory_order_release);
        }
    }

    void finish() {
        target_.store(-1);
        for (auto& t : threads_) if (t.joinable()) t.join();
    }

public:
    LongLoad() {
        try {
            for (int i = 0; i < workers; ++i)
                threads_[i] = std::thread(&LongLoad::worker, this, i);
            set(0);
        } catch (...) {
            finish();
            throw;
        }
    }
    ~LongLoad() { finish(); }
    LongLoad(const LongLoad&) = delete;
    LongLoad& operator=(const LongLoad&) = delete;

    void set(int mode) {
        if (mode < 0 || mode > 2) throw std::invalid_argument("LongLoad mode");
        target_.store(mode, std::memory_order_release);
        for (auto& state : states_) {
            for (;;) {
                const int current = state.mode.load(std::memory_order_acquire);
                if (current == mode) break;
                if (current == -2) throw std::runtime_error("LongLoad CPU affinity or allocation failed");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
    }
    uint64_t bytes() const {
        uint64_t total = 0;
        for (const auto& state : states_) total += state.count.load(std::memory_order_relaxed);
        return total;
    }
};
