# RK3576 运行与测试终版命令卡

这份命令卡只保留可复跑主链，按 Windows、Linux 虚拟机和 RK3576 开发板排列。

仓库中有两条 C++ 路径，先区分清楚。

| 路径 | 运行目录 | 权重格式 | 适用场景 |
|---|---|---|---|
| 独立 `qwen-run` | `/userdata/ai-infra/research/direct-matmul-dec06/cpp` | `pkg`、`pkg75`、`pkg9` | 分词、导出、逐元素检查、CPU/NPU 对拍 |
| 最新 W8A8 常驻版 | `/userdata/ai-infra/research/resident-vs-rk8` | `w60.pack` | W8A8、原生 KV、NPU Attention、性能对比 |

两个目录的包格式不同，命令中的 package 和 pack 不能交叉替换。

## 0. 环境约定

Windows 端使用 Git Bash 执行 `bash`、`ssh`、`scp` 命令。PowerShell 可以执行远程命令，但本地同步脚本依赖 Git Bash。

```text
VM       vm-ai   192.168.31.17    /home/tronlong/Desktop/AI Infra
BOARD    rk3576  192.168.31.153   /userdata/ai-infra
```

Windows 先进入仓库根目录。固定主工作树可以直接执行下面这一组命令。

```bash
cd "/f/ToolsForFuture/AI Infra"
git status --short --branch
```

如果使用 Codex 工作树，则执行：

```bash
cd "/c/Users/ADMIN/.codex/worktrees/qwen-notebook-trace/AI Infra"
git status --short --branch
```

进入仓库后，也可以用下面的命令确认根目录。这个命令不能从 `~` 家目录直接开始执行。

```bash
git rev-parse --show-toplevel
```

## 1. 三端自检

### Windows 发起

```bash
ssh vm-ai 'uname -m; command -v aarch64-linux-gnu-g++; aarch64-linux-gnu-g++ --version | head -1'
ssh rk3576 'uname -m; cat /sys/kernel/debug/rknpu/version; ls -l /usr/lib/librknnrt.so'
```

期望看到 VM 为 `x86_64`，开发板为 `aarch64`，RKNPU 驱动为 `v0.9.8`。

### 检查仓库与远端目录

```bash
ssh vm-ai "test -d '/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp' && echo VM_OK"
ssh rk3576 'test -d /userdata/ai-infra && echo BOARD_OK'
ssh rk3576 'free -m; df -h /userdata; ulimit -n'
```

## 2. 独立 qwen-run 主链

这一条路径适合先做功能验证。源码在 `research/direct-matmul-dec06/cpp`，同步脚本会处理源码、交叉编译、部署和基础检查。

### 一键同步、编译、部署和检查

下面的一键命令要求 VM 的 `research/direct-matmul-dec06` 目录中已经存在 `pkg` 等 package。脚本不会自动导出 package，缺少 package 时最后的检查会失败。

```bash
bash scripts/sync/sync_direct_npu.sh all
```

已有 package 时可以按下面的分步命令执行。

```bash
bash scripts/sync/sync_direct_npu.sh push
bash scripts/sync/sync_direct_npu.sh build
bash scripts/sync/sync_direct_npu.sh deploy
bash scripts/sync/sync_direct_npu.sh check
```

脚本在 VM 中执行：

```bash
cd '/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp'
make -j2 all qwen-board-cpu
```

### 如果 VM 上还没有 package

下面命令在 VM 中使用已经编译好的 `qwen-export` 生成包。模型目录要求包含 `model.safetensors`、`config.json`、`tokenizer.json` 和 `tokenizer_config.json`。

```bash
ssh vm-ai "cd '/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp' && \
  ./qwen-export '../../../models/Qwen2.5-0.5B-Instruct' pkg 1.0 && \
  ./qwen-export '../../../models/Qwen2.5-0.5B-Instruct' pkg75 0.75 && \
  ./qwen-export '../../../models/Qwen2.5-0.5B-Instruct' pkg9 1.0"
```

生成后重新部署 package。

```bash
bash scripts/sync/sync_direct_npu.sh deploy
```

### 查看开发板上的包和程序

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  ls -lh qwen-run qwen-board-cpu && \
  for p in pkg pkg75 pkg8n pkg9; do [ -d "$p" ] && du -sh "$p"; done'
```

### 结构和数值检查

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  mkdir -p results && \
  ./qwen-run check pkg --out results/check-pkg.json && \
  ./qwen-run check pkg75 --out results/check-pkg75.json && \
  ./qwen-run tokenize pkg --prompt "你好"'
```

`check` 会执行导出权重与板端 MatMul 的整数结果对照。检查通过后再做生成测试。

### 文本生成

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  RUN=results/manual-$(date +%Y%m%d-%H%M%S) && mkdir -p "$RUN" && \
  ./qwen-run generate pkg --prompt "你好，请介绍一下边缘计算" --steps 6 --kv fp32 \
    --out "$RUN/chat.json" --dump "$RUN/chat"'
```

### 固定 Token ID 的可复现实验

固定 ID 可以减少 tokenizer 和模板差异。下面的序列只用于复现实验，数值范围必须在词表范围内。

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  IDS="151644,8948,198,872,198,108386" && \
  RUN=results/ids-$(date +%Y%m%d-%H%M%S) && mkdir -p "$RUN" && \
  ./qwen-run generate pkg --ids "$IDS" --steps 6 --kv fp32 \
    --out "$RUN/npu.json" --dump "$RUN/npu"'
```

### KV 精度消融

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  IDS="151644,8948,198,872,198,108386" && \
  RUN=results/kv-$(date +%Y%m%d-%H%M%S) && mkdir -p "$RUN" && \
  ./qwen-run generate pkg --ids "$IDS" --steps 6 --kv fp32 --out "$RUN/fp32.json" && \
  ./qwen-run generate pkg --ids "$IDS" --steps 6 --kv int8 --out "$RUN/int8.json"'
```

### CPU 与 NPU 逐元素对拍

先生成 NPU logits，再生成板端 CPU 参考 logits。

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  RUN=results/cpu-npu-$(date +%Y%m%d-%H%M%S) && mkdir -p "$RUN" && \
  IDS="151644,8948,198,872,198,108386" && \
  ./qwen-run generate pkg --ids "$IDS" --steps 6 --kv fp32 \
    --out "$RUN/npu.json" --dump "$RUN/npu" && \
  ./qwen-board-cpu generate pkg --ids "$IDS" --steps 6 --kv fp32 \
    --out "$RUN/cpu.json" --dump "$RUN/cpu" && \
  for i in 0 1 2 3 4 5; do \
    cmp "$RUN/npu.step$i.npy" "$RUN/cpu.step$i.npy" || exit 1; \
  done && echo CPU_NPU_LOGITS_IDENTICAL'
```

### 词表头和 Prefill 消融

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  IDS="151644,8948,198,872,198,108386" && \
  for head in cpu w4 w8; do \
    ./qwen-run generate pkg --ids "$IDS" --steps 6 --head "$head" --kv fp32 \
      --out "results/head-$head.json"; \
  done && \
  for prefill in batch token; do \
    ./qwen-run generate pkg --ids "$IDS" --steps 6 --prefill "$prefill" --kv fp32 \
      --out "results/prefill-$prefill.json"; \
  done'
```

## 3. 最新 W8A8 常驻路径

这一条路径对应 `src/cpp` 的自定义 W8A8、原生 KV、NPU Attention 和 `w60.pack`。

开发板目录为：

```text
/userdata/ai-infra/research/resident-vs-rk8
```

### 检查已有二进制和 Pack

```bash
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  ls -lh infer rk ../int8-mixed/w60.pack ../../models/qwen2.5-0.5b_w8a8.rkllm && \
  sha256sum infer rk ../int8-mixed/w60.pack'
```

### 从 Windows 同步源码到 VM

```bash
tar -czf /tmp/ai-infra-w8a8-src.tar.gz src/cpp tools/int8_eval
scp /tmp/ai-infra-w8a8-src.tar.gz \
  "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/"
ssh vm-ai "cd '/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8' && \
  tar xzf ai-infra-w8a8-src.tar.gz"
```

### VM 交叉编译 W8A8 推理程序

```bash
ssh vm-ai "cd '/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8' && \
  /usr/bin/aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread \
  -Isrc/cpp src/cpp/main.cpp \
  -I../../third_party/rknn/include \
  -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer"
```

### 部署 W8A8 二进制

```bash
scp "vm-ai:/home/tronlong/Desktop/AI Infra/research/resident-vs-rk8/infer" \
  rk3576:/userdata/ai-infra/research/resident-vs-rk8/infer.new
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  chmod +x infer.new && mv infer.new infer && sha256sum infer'
```

### W8A8 功能检查

```bash
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  IDS="151644,8948,198,872,198,108386" && \
  INT8_EVAL=1 QWEN_PROFILE=1 taskset -c 4-7 ./infer \
    ../../models/Qwen2.5-0.5B-Instruct \
    --steps 6 --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all \
    --kbatch 64 --head-threads 4 --drop-pack-pages --reuse-workers \
    --split-cores --threads 4 --decode-m1 \
    --kv-mode gqa+neon+head+paged --attention-threads 2 \
    --attention npu-resident --ids "$IDS"'
```

### W8A8 关闭预读的对照

```bash
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  IDS="151644,8948,198,872,198,108386" && \
  INT8_EVAL=1 QWEN_PROFILE=1 taskset -c 4-7 ./infer \
    ../../models/Qwen2.5-0.5B-Instruct \
    --steps 6 --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all \
    --kbatch 64 --head-threads 4 --drop-pack-pages --reuse-workers \
    --split-cores --threads 4 --decode-m1 --no-prefetch-embed \
    --kv-mode gqa+neon+head+paged --attention-threads 2 \
    --attention npu-resident --ids "$IDS"'
```

这组对照用于观察词表页预读和锁页的启动代价。两次运行需要保持相同的 ID、steps、CPU 绑核和温度条件。

## 4. 性能、内存和 NPU 采样

### 使用仓库采样器

先把采样脚本部署到开发板。

```bash
scp tools/bench_external.py rk3576:/userdata/ai-infra/bench_external.py
```

对独立 `qwen-run` 采样。

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && \
  python3 /userdata/ai-infra/bench_external.py --repeats 1,6,12 -- \
  ./qwen-run generate pkg --ids "151644,8948,198,872,198,108386" \
  --steps {n} --kv fp32'
```

对 W8A8 常驻版采样。

```bash
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  python3 /userdata/ai-infra/bench_external.py --repeats 1,6,12 -- \
  taskset -c 4-7 ./infer ../../models/Qwen2.5-0.5B-Instruct \
  --steps {n} --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all \
  --kbatch 64 --head-threads 4 --drop-pack-pages --reuse-workers \
  --split-cores --threads 4 --decode-m1 \
  --kv-mode gqa+neon+head+paged --attention-threads 2 \
  --attention npu-resident --ids "151644,8948,198,872,198,108386"'
```

采样器会输出：

- 总耗时和程序内部耗时
- RSS 和 HWM
- NPU 频率和平均负载
- SoC 温度
- 生成 Token 数和 KV payload

### 应用内分阶段计时

```bash
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  QWEN_PROFILE=1 taskset -c 4-7 ./infer \
  ../../models/Qwen2.5-0.5B-Instruct --steps 6 \
  --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all \
  --kbatch 64 --head-threads 4 --drop-pack-pages --reuse-workers \
  --split-cores --threads 4 --decode-m1 \
  --kv-mode gqa+neon+head+paged --attention-threads 2 \
  --attention npu-resident --ids "151644,8948,198,872,198,108386"'
```

### 手工观察 NPU 负载和进程内存

```bash
ssh rk3576 'cat /sys/kernel/debug/rknpu/load; \
  cat /sys/class/devfreq/27700000.npu/cur_freq; \
  free -m; df -h /userdata'
```

## 5. 缺页和 I/O 诊断

下面命令只用于诊断运行。`strace` 会改变调度时序，不能把跟踪结果当作性能主表。

### 进程级 fault 和 RSS

```bash
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  (QWEN_PROFILE=1 ./infer ../../models/Qwen2.5-0.5B-Instruct \
    --steps 6 --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all \
    --kbatch 64 --head-threads 4 --drop-pack-pages --reuse-workers \
    --split-cores --threads 4 --decode-m1 \
    --kv-mode gqa+neon+head+paged --attention-threads 2 \
    --attention npu-resident --ids "151644,8948,198,872,198,108386" \
    > /tmp/qwen.out 2> /tmp/qwen.err) & \
  PID=$!; \
  while kill -0 "$PID" 2>/dev/null; do \
    date +%s%3N; \
    grep -E "VmRSS|VmHWM|VmLck|RssFile|RssAnon" /proc/$PID/status; \
    awk "{print \"minflt=\"\$10, \"majflt=\"\$12}" /proc/$PID/stat; \
    cat /sys/kernel/debug/rknpu/load; \
    sleep 0.05; \
  done; wait "$PID"; cat /tmp/qwen.err'
```

### 分区读取量

先记下初始值，再运行一次推理，再读取结束值。

```bash
ssh rk3576 'grep mmcblk0p8 /proc/diskstats; \
  cat /sys/block/mmcblk0/mmcblk0p8/stat'
```

### 系统调用、设备提交和线程等待

```bash
ssh rk3576 'cd /userdata/ai-infra/research/resident-vs-rk8 && \
  strace -f -ttT \
    -e trace=mmap,madvise,mlock,read,pread64,openat,ioctl,futex,munmap,close \
    -o /tmp/qwen.strace \
    ./infer ../../models/Qwen2.5-0.5B-Instruct --steps 2 \
    --pack ../int8-mixed/w60.pack --bits 8 --mode npu-all \
    --kbatch 64 --head-threads 4 --drop-pack-pages --reuse-workers \
    --split-cores --threads 4 --decode-m1 \
    --kv-mode gqa+neon+head+paged --attention-threads 2 \
    --attention npu-resident --ids "151644,8948,198,872,198,108386"; \
  grep -E "mmap|madvise|mlock|read|pread64|ioctl|futex|munmap|close" /tmp/qwen.strace | tail -80'
```

### 进程映射和详细 RSS

```bash
ssh rk3576 'PID=$(pidof infer | awk "{print \$1}"); \
  test -n "$PID" && \
  grep -E "safetensors|pack|w60|dma_buf|rknpu" /proc/$PID/maps && \
  cat /proc/$PID/smaps_rollup'
```

## 6. 结果回收

### 回收独立 qwen-run 结果

```bash
mkdir -p results/direct-board
scp -r rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/results/* \
  results/direct-board/
```

### 回收 W8A8 常驻结果

```bash
mkdir -p results/resident-board
scp -r rk3576:/userdata/ai-infra/research/resident-vs-rk8/results/* \
  results/resident-board/ 2>/dev/null || true
```

如果使用仓库已有的统一结果脚本，可执行：

```bash
bash scripts/sync/fetch_results.sh
```

该脚本只回收 `/userdata/ai-infra/results` 和 `/userdata/ai-infra/logs`，不会自动回收两个 research 子目录。

## 7. 每轮实验的固定口径

每次只改变一个变量，并保留以下内容。

```bash
git rev-parse HEAD
git status --short --branch
ssh rk3576 'uname -a; cat /sys/kernel/debug/rknpu/version; free -m'
```

实验至少记录：

- 二进制 SHA-256
- Pack SHA-256
- 模型目录和 tokenizer 版本
- 完整命令行
- 固定 Token ID 或原始 prompt
- steps、KV 精度、head 模式、prefill 模式
- CPU 绑核、线程数和 NPU core mask
- 冷启动还是紧接重跑
- RSS、HWM、NPU 负载、温度、fault 和分区读取

推荐的最小实验顺序是：

```text
环境自检
→ qwen-run check
→ tokenize
→ 单次 generate
→ CPU/NPU logits 对拍
→ KV fp32/int8 对照
→ prefill batch/token 对照
→ QWEN_PROFILE 分阶段计时
→ bench_external 资源采样
→ fault、smaps、strace 诊断
→ 回收结果并写入 docs/commands.md
```

## 8. 注意事项

- `pkg`、`pkg75`、`pkg9` 是独立 `qwen-run` 包，`w60.pack` 是 W8A8 常驻版 Pack。
- `--dump` 会保存完整词表 logits，每个生成步约 0.6 MB，长实验要单独建立结果目录。
- 开发板不编译 C++，所有交叉编译在 VM 完成。
- 大文件放在 `/userdata`，不要写入开发板根分区。
- `mlock`、`madvise` 和 `drop-pack-pages` 的效果要结合 major/minor fault、RSS 和分区读取一起判断。
- `strace` 只能用于定位系统调用和等待关系，不能用于正式吞吐对比。
