#pragma once
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <sys/resource.h>

// CLOCK_MONOTONIC aligns with the external Linux sampler. Only enabled for diagnostics.
inline void ttft_phase(const char *name) {
    if (!std::getenv("TTFT_PHASES")) return;
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    rusage u{};
    getrusage(RUSAGE_SELF, &u);
    auto ms = [](timeval t){return t.tv_sec * 1000. + t.tv_usec / 1000.;};
    std::ifstream io("/proc/self/io");
    std::string key;
    long bytes=-1, v;
    while (io >> key >> v) if (key=="read_bytes:") bytes=v;
    std::fprintf(stderr,"TTFT_PHASE %s %lld %.3f %.3f %ld %ld %ld %ld\n",name,
        (long long)ns,ms(u.ru_utime),ms(u.ru_stime),u.ru_minflt,u.ru_majflt,bytes,u.ru_maxrss);
}

inline void ttft_token(int id, bool waiting = false) {
    if (!std::getenv("TTFT_TOKENS")) return;
    const auto tag = std::string(waiting ? "waiting_" : "token_") + std::to_string(id);
    ttft_phase(tag.c_str());
}
