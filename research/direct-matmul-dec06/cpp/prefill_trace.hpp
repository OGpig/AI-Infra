#pragma once
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <unistd.h>

// A private tracefs instance supplies both user markers and kernel timestamps.
inline int prefill_marker_fd() {
    static const int fd = [] {
        const char *p = std::getenv("QWEN_TRACE_MARKER");
        if (!p) return -1;
        int f = ::open(p, O_WRONLY | O_CLOEXEC);
        if (f < 0) throw std::runtime_error("cannot open QWEN_TRACE_MARKER");
        return f;
    }();
    return fd;
}
struct PrefillSpan {
    int fd;
    const char *name;
    explicit PrefillSpan(const char *s) : fd(prefill_marker_fd()), name(s) {
        if (fd >= 0 && ::write(fd, name, std::strlen(name)) < 0) std::abort();
    }
    ~PrefillSpan() { if (fd >= 0 && ::write(fd, "end", 3) < 0) std::abort(); }
};
