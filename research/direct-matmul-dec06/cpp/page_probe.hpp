#pragma once
#include <cstdint>
#include <cstdio>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

#ifdef QWEN_COPY_AUDIT
#include <omp.h>
#include <sched.h>
struct PageWorkers {
    struct Slot { int first=-1,last=-1,cpu=-1; };
    Slot slots[4];
    void record(size_t page) {
        auto &s=slots[omp_get_thread_num()];
        if(s.first<0) { s.first=int(page); s.cpu=sched_getcpu(); }
        s.last=int(page);
    }
    void report(const char *phase) const {
        for(int i=0;i<4;++i) if(slots[i].first>=0)
            std::fprintf(stderr,"WORKER %s %d %d %d %d\n",phase,i,slots[i].cpu,slots[i].first,slots[i].last);
    }
};
#endif

// Optional diagnostic: export only aggregate residency and adjacency, never PFNs.
inline void page_sample(const char *name, int lane, const void *ptr, size_t len, size_t ps) {
    const uintptr_t va = reinterpret_cast<uintptr_t>(ptr);
    const size_t count = ((va % ps) + len + ps-1)/ps;
    std::vector<uint64_t> entries(count, 0);
    int fd = ::open("/proc/self/pagemap", O_RDONLY | O_CLOEXEC);
    bool ok = fd>=0 && ::pread(fd, entries.data(), count*8, off_t(va/ps)*8)==ssize_t(count*8);
    if (fd>=0) ::close(fd);
    size_t present=0, visible=0, adjacent=0, comparable=0;
    uint64_t prev=0;
    for (uint64_t e: entries) {
        bool resident = e>>63;
        uint64_t pfn = resident ? e & ((uint64_t(1)<<55)-1) : 0;
        present+=resident; visible+=pfn!=0;
        if (pfn && prev) { ++comparable; adjacent+=pfn==prev+1; }
        prev=pfn;
    }
    std::fprintf(stderr,"PAGE %s %d %zu %zu %zu %zu %d %zu %zu %zu %zu\n",
                 name,lane,ps,len,va%ps,count,int(ok),present,visible,adjacent,comparable);
}
