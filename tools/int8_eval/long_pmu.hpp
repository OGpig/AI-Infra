#pragma once

#include <array>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

// Construct one instance on each worker after pinning it to the A72 cluster.
// Counts user-space activity of this thread only. L2 refills and bus accesses
// are PMU event counts, not external DRAM bytes. Never sum overlapping times
// to infer wall time.
class LongPmu {
public:
    // Raw cycles, instructions, L1D refills, L2D refills, bus accesses,
    // elapsed enabled ns, elapsed running ns. For multiplexed samples, scale
    // each worker's counts by enabled/running before summing across workers.
    // An all-zero sample denotes unavailable counters.
    using Sample = std::array<uint64_t, 7>;

    LongPmu() {
        FILE* f = std::fopen("/sys/bus/event_source/devices/armv8_cortex_a72/type", "r");
        if (!f) { fail("open PMU type", errno); return; }
        unsigned type = 0;
        const int parsed = std::fscanf(f, "%u", &type);
        std::fclose(f);
        if (parsed != 1) { fail("parse PMU type", EINVAL); return; }
        constexpr unsigned events[] = {0x11, 0x08, 0x03, 0x17, 0x19};
        for (size_t i = 0; i < fds_.size(); ++i) {
            perf_event_attr attr{};
            attr.size = sizeof(attr);
            attr.type = type;
            attr.config = events[i];
            attr.disabled = (i == 0);
            attr.exclude_kernel = 1;
            attr.exclude_hv = 1;
            attr.read_format = PERF_FORMAT_GROUP | PERF_FORMAT_TOTAL_TIME_ENABLED |
                               PERF_FORMAT_TOTAL_TIME_RUNNING;
            fds_[i] = int(::syscall(SYS_perf_event_open, &attr, 0, -1, fds_[0],
                                    PERF_FLAG_FD_CLOEXEC));
            if (fds_[i] < 0) { fail("perf_event_open", errno); return; }
        }
    }

    ~LongPmu() { close_all(); }
    LongPmu(const LongPmu&) = delete;
    LongPmu& operator=(const LongPmu&) = delete;

    void start() {
        if (fds_[0] < 0) return;
        if (active_) { fail("nested start", EINVAL); return; }
        // PERF_EVENT_IOC_RESET does not reset the time fields. Subtract two
        // snapshots of the disabled group for both counts and timing instead.
        if (!snapshot(before_)) return;
        if (ioctl(fds_[0], PERF_EVENT_IOC_ENABLE, PERF_IOC_FLAG_GROUP) < 0) {
            fail("enable", errno);
            return;
        }
        active_ = true;
    }

    Sample stop() {
        if (!active_) return {};
        active_ = false;
        if (ioctl(fds_[0], PERF_EVENT_IOC_DISABLE, PERF_IOC_FLAG_GROUP) < 0) {
            fail("disable", errno);
            return {};
        }
        Sample delta{};
        if (!snapshot(delta)) return {};
        for (size_t i = 0; i < delta.size(); ++i) delta[i] -= before_[i];
        if (!delta[6] || delta[6] > delta[5]) {
            warn_once("group not scheduled or invalid timing", EAGAIN);
            return {};
        }
        return delta;
    }

private:
    std::array<int, 5> fds_{{-1, -1, -1, -1, -1}};
    Sample before_{};
    bool active_ = false;

    bool snapshot(Sample& s) {
        // group ABI: nr, time_enabled, time_running, five values in open order
        uint64_t buf[8]{};
        ssize_t n;
        do { n = ::read(fds_[0], buf, sizeof(buf)); } while (n < 0 && errno == EINTR);
        if (n != ssize_t(sizeof(buf)) || buf[0] != fds_.size()) {
            fail("read group", n < 0 ? errno : EIO);
            return false;
        }
        s = {buf[3], buf[4], buf[5], buf[6], buf[7], buf[1], buf[2]};
        return true;
    }

    static void warn_once(const char* where, int error) {
        static std::atomic_flag warned = ATOMIC_FLAG_INIT;
        if (!warned.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "A72 PMU unavailable (%s: %s), zero samples are invalid\n",
                         where, std::strerror(error));
    }

    void close_all() {
        for (auto i = fds_.rbegin(); i != fds_.rend(); ++i) {
            if (*i >= 0) ::close(*i);
            *i = -1;
        }
        active_ = false;
    }

    void fail(const char* where, int error) {
        warn_once(where, error);
        close_all();
    }
};
