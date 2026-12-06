/*
 * hello_env.c —— 三端环境冒烟测试（pipeline smoke test）
 *
 * 作用：验证 WIN -> VM(交叉编译) -> BOARD(运行) 这条链路是否打通。
 * 编译：aarch64-linux-gnu-gcc -O2 -static -o hello_env hello_env.c
 * 运行：开发板 /userdata/ai-infra/bin/hello_env
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static void print_arch(void) {
#if defined(__aarch64__)
    printf("arch        : aarch64 (ARM64)  <- 交叉编译目标正确\n");
#elif defined(__x86_64__)
    printf("arch        : x86_64  <- 注意：这不是板端程序\n");
#else
    printf("arch        : unknown\n");
#endif
    printf("pointer size: %zu bytes\n", sizeof(void *));
}

int main(void) {
    char host[128] = {0};
    if (gethostname(host, sizeof(host) - 1) != 0) {
        strcpy(host, "unknown");
    }

    time_t now = time(NULL);
    struct tm tm_now;
    localtime_r(&now, &tm_now);

    printf("=== AI-Infra environment smoke test ===\n");
    printf("hostname    : %s\n", host);
    printf("time        : %04d-%02d-%02d %02d:%02d:%02d\n",
           tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
           tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);
    print_arch();
    printf("compiler    : %s\n", __VERSION__);

    /* 简单计时循环，用于确认 CPU 可用性并给出一个可比的耗时基线 */
    const long N = 20000000L;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    volatile double acc = 0.0;
    for (long i = 0; i < N; ++i) {
        acc += (double)i * 0.5;
    }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double ms = (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6;
    printf("loop        : %ld iters in %.1f ms (acc=%.0f)\n", N, ms, (double)acc);

    printf("=== smoke test OK ===\n");
    return 0;
}
