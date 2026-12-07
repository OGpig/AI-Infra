#pragma once
// Diagnostic build only. Call with OMP_THREAD_LIMIT=1 on a pinned big core.
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <cerrno>
#include <cstdio>
#include <cstdint>
#include <fstream>
#include <cstring>

struct PrefillPmu {
    int fds[3]={-1,-1,-1};
    bool running=false;
    PrefillPmu() {
        int type=0;
        if (!(std::ifstream("/sys/bus/event_source/devices/armv8_cortex_a72/type")>>type)) return;
        const int codes[]={0x11,0x08,0x17}; // CPU_CYCLES, INST_RETIRED, L2D_CACHE_REFILL
        for (int i=0;i<3;++i) {
            perf_event_attr a{}; a.size=sizeof(a); a.type=type; a.config=codes[i];
            a.disabled=!i; a.exclude_kernel=1; a.exclude_hv=1;
            a.read_format=PERF_FORMAT_GROUP|PERF_FORMAT_TOTAL_TIME_ENABLED|PERF_FORMAT_TOTAL_TIME_RUNNING;
            fds[i]=int(syscall(__NR_perf_event_open,&a,0,-1,i ? fds[0] : -1,PERF_FLAG_FD_CLOEXEC));
            if (fds[i]<0) {std::fprintf(stderr,"PMU unavailable: %s\n",std::strerror(errno));return;}
        }
        running=ioctl(fds[0],PERF_EVENT_IOC_ENABLE,PERF_IOC_FLAG_GROUP)==0;
    }
    ~PrefillPmu() {
        uint64_t v[6]={};
        if (running && ioctl(fds[0],PERF_EVENT_IOC_DISABLE,PERF_IOC_FLAG_GROUP)==0 &&
            ::read(fds[0],v,sizeof(v))==ssize_t(sizeof(v)) && v[0]==3)
            std::fprintf(stderr,"PMU %llu %llu %llu %llu %llu\n",(unsigned long long)v[1],
                (unsigned long long)v[2],(unsigned long long)v[3],(unsigned long long)v[4],
                (unsigned long long)v[5]);
        for (int fd : fds) if(fd>=0) ::close(fd);
    }
};
