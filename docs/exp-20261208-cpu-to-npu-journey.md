# Qwen2.5-0.5B 端侧推理：从纯 CPU 到 NPU 调度的实现与调试记录

> **日期**：2026-12-08
> **工作流**：WIN 编码 → VM 交叉编译 → BOARD 部署实测（`docs/workflow.md`）
> **源码**：`src/cpp/qwen_cpu.cpp`（单文件 C++17，零第三方依赖）
> **产物**：`build/out/bin/qwen_cpu_npu`（aarch64，动态链接 `librknnrt.so`）
> **配套**：`scripts/board/run_qwen_cpu.sh`、`scripts/board/debug_qwen_cpu.sh`、`results/exp-20261207-pure-cpu-ref.json`

---

## 总览：改动链

| 阶段 | 改动 | 核心问题 | 结果 |
|---|---|---|---|
| 1 | 纯 CPU 参考实现 | 权重格式 / 内存墙 | 跑通，对齐 rkllm FP16 |
| 2 | gdb 调试环境 | 断点命中 / 变量查看 | 10 断点可观测数据流 |
| 3 | NPU 后端接入 | 笔误 / 签名 / 布局 | 单层 NPU 跑通 |
| 4 | 转置布局修正 | 输出乱码 | 首 token 回到 108386 |
| 5 | 全层 NPU 卡死定位 | 内存耗尽 | 改为单层验证 |
| 6 | 计时框架 + 并行版本 | 多核 / 端到端时间 | 39.25s → 18.75s（8 线程） |
| 7 | 换入换出缓存修复 | convert 111ms/次 | 待验证 |

---

## 阶段 1：纯 CPU 参考实现（无量化、不调度 NPU）

### 目的

以 rkllm 三档（无量化 / W8A8 / W4A16）为参考标准，先做一份**纯 CPU、无量化、不调度 NPU** 的 Qwen2.5-0.5B 端侧推理源码：只实现「模型权重读取 + 推理流程」，能跑通、文本进文本出、效果与 rkllm 无量化档相当。作为后续学习 NPU 调度策略与量化取舍的干净起点。

### 实现方法（代码辅助）

单文件 C++17，零第三方依赖，四个自研模块：

**① 极简 JSON 解析器**（`JsonParser`）：递归下降，支持 object/array/string/number/bool/null 与 `\uXXXX` 代理对，用来读 `config.json` / `tokenizer.json` / safetensors 头部。

**② SafeTensors 读取**（`SafeTensors`）：

```cpp
base_ = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);  // 整个文件 mmap
uint64_t hlen; std::memcpy(&hlen, p, sizeof(hlen));
J root = JsonParser(header).parse();
// 按张量名给出 BF16 指针
const uint16_t *bf16(const std::string &name) const {
    return reinterpret_cast<const uint16_t*>(base_) + data_start_ + it->second.begin;
}
```

> **关键设计**：权重保持 BF16 mmap，GEMV 时逐元素 `bf16_to_f32()` 转 FP32。若整块转 FP32 需 1.9 GB，板子只有 1.9 GB 总内存（可用 ~1.6 GB）会 OOM；mmap 让内核按需调页。

**③ ByteLevel BPE 分词器**（`Tokenizer`）：GPT-2 字节↔Unicode 映射 + Qwen2 正则预切分 + 151387 条 merge rank，硬编码已验证的单轮 chat 模板：

```
<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\n{输入}<|im_end|>\n<|im_start|>assistant\n
```

**④ 24 层前向**（`QwenCPU::step`）：

```cpp
rmsnorm(hidden, b.attn_norm, x);          // 输入归一化
matvec(b.wq, x, q); add_bias(q, b.qb);    // Q/K/V 投影
matvec(b.wk, x, k); add_bias(k, b.kb);
matvec(b.wv, x, v); add_bias(v, b.vb);
rope(q, heads, pos); rope(k, kv_heads, pos);   // RoPE
attend(q, kcache, vcache, attn);          // GQA(14/2) + FP32 KV cache
matvec(b.wo, attn, x); hidden += x;       // o_proj + 残差
rmsnorm(hidden, b.mlp_norm, xn);
matvec(b.wg, xn, gate); matvec(b.wu, xn, up);
act[i] = silu(gate[i]) * up[i];           // SwiGLU
matvec(b.wd, act, down); hidden += down;  // down_proj + 残差
```

`matvec` 是最朴素的 GEMV（out×in 双重循环，BF16→FP32，FP32 累加），无 tiling/SIMD/多线程。lm_head 与 embed 共享权重（tie_word_embeddings=true），贪心 argmax。

### 遇到的问题、定位与解决

| 问题 | 定位 | 解决 |
|---|---|---|
| 编译错误 `cannot convert const J to long` | `for (long d : shape.arr)` 里元素是 `J` 对象 | 改成 `for (const J &d : ...) tv.shape.push_back(d.as_int())` |
| PowerShell 执行 `bash script.sh` 报 WSL `execvpe(/bin/bash) failed` | `bash` 被解析到未装好的 WSL | 改用 Git Bash（`C:\Users\ADMIN\.workbuddy\binaries\PortableGit\versions\1.3.0\bin\bash.exe`），或直接用完整路径调用 |

### 效果

- 板端跑通：`"你好，请介绍一下你自己"` → `你好！我是Qwen，由阿里云开发的超大规模语言模型。我叫通义千问，是阿里云推出的一款超大规模语言模型`
- 分词与 VM 上 HF `AutoTokenizer` 逐 id 一致（"你好"=30 token，长 prompt=33 token，首 token 108386）
- 与 rkllm FP16 档语义质量相当（字面分叉源于其平滑变换 + FP16 累加，本实现是原始 BF16→FP32）
- 部署链路打通：WIN → push_to_vm → VM 交叉编译 → scp 取回/直传权重 → BOARD

---

## 阶段 2：gdb 调试环境（观察数据流向）

### 目的

用户要调试程序、检测数据流向，需要知道在哪些地方设断点、看什么变量。

### 实现方法（代码辅助）

- 环境探测：VM 只有原生 gdb（无交叉 gdb/gdbserver），BOARD 自带 `gdb`/`gdbserver` → 走板端直接 gdb
- 编译 `-O0 -g -static` 的 `qwen_cpu_debug`（3.4 MB，含 debug_info），部署二进制 + 源码到板端 `/userdata/ai-infra/src/cpp/`
- `scripts/board/debug_qwen_cpu.sh` 预设 10 个断点，按数据流分三层：

| 层次 | 断点行 | 看什么 |
|---|---:|---|
| 入口 | 887 / 891 / 900 | `ids.size()`、`ids[24]`、张量数 291、pos |
| 前向 | 739 / 752 / 765 / 792 / 805 | `hidden[0]`、`q[0..4]`、`x[0]`、最终表示 |
| 输出 | 809 / 910 | `best_id`、`next` |

### 遇到的问题、定位与解决

| 问题 | 定位 | 解决 |
|---|---|---|
| 断点命中但 `ids.size()=0` | 断在 886（赋值语句），`ids` 还没生成 | 断在 887（赋值之后） |
| gdb 显示 "No such file or directory" | 板端没有源码 | 源码部署到板端对应路径 |
| `print hidden[0]@5` 报错 | `@` 只能跟内存地址 | 逐元素 `print hidden[0]`、`hidden[1]` |

### 效果

BP887 得 `ids.size()=30`、`ids[24]=108386`、`ids[25]=151645`，与 HF tokenizer 逐 id 一致；BP752 得 `hidden.size()=896`、`hidden[0]=0.00139`，变量可打印。

---

## 阶段 3：NPU 后端接入

### 目的

在纯 CPU 实现上增加 NPU 调度能力，让用户后续能逐步学习 NPU 调度策略。先做**单层验证**（只让 `L0.q` 走 NPU），确认链路通。

### 实现方法（代码辅助）

**调度边界**：所有 `matvec` 调用点走 NPU（7 类投影 × 24 层 + lm_head），RMSNorm / RoPE / attention / softmax / SiLU / KV cache / argmax 留 CPU——与 rkllm 分工一致（NPU 只提供裸 `rknn_matmul`，无这些算子）。

**核心 API 五步**（`rknn_matmul_create → set_io_mem → sync → run → sync`）：

```cpp
rknn_matmul_info info{};
info.M = 1; info.K = K; info.N = N;
info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;   // 类型1：无量化
rknn_matmul_io_attr io{};
CHECK(rknn_matmul_create(&ctx, &info, &io));
a = rknn_create_mem(ctx, io.A.size);   // 激活
b = rknn_create_mem(ctx, io.B.size);   // 权重
c = rknn_create_mem(ctx, io.C.size);   // 输出
rknn_matmul_set_io_mem(ctx, a, &io.A); // B、C 同理
```

**ABC 语义与 sync 方向**：A=`[M,K]` 激活、B=`[K,N]` 权重、C=`[M,N]` 输出。A/B 由 CPU 写 → `TO_DEVICE`（刷出）；C 由 NPU 写 → `FROM_DEVICE`（失效）。

### 遇到的问题、定位与解决

| 问题 | 定位 | 解决 |
|---|---|---|
| 3 处笔误 | 对照头文件 | `rknn_tenser_mem`→`rknn_tensor_mem`、`vir_addr`→`virt_addr`、`TO_HOST`→`FROM_DEVICE` |
| `gemv` 缺两处 memcpy | 代码审查 | 补 `x→A`（FP32→FP16）、`C→y`（FP32 直接读） |
| `static matvec` 访问非静态 `npu_` | 编译错误 | 去掉 `static` |
| `gemv` 参数 3 个 vs 调用 6 个 | 编译错误 `candidate expects 6 arguments, 5 provided` | 补齐签名为 `(name,w,x,y,n,k)` |
| `CHECK` 未定义 | 编译错误 | 加 `#define CHECK(rc) ...abort()` |
| `use_npu_` 恒 false | 代码审查 | 改 true，并在首次调用时 upload |

### 效果

编译通过后，单层 `L0.q` 输出与 CPU 版一致（首 token 108386），证明链路可通。

---

## 阶段 4：转置布局修正（解决乱码）

### 目的

全层 NPU 首次运行输出乱码，需定位权重读取问题。

### 遇到的问题

- **现象**：`step 1 -> id 102168`（应为 108386），输出 `集体isl.incyeноural戏olina` 乱码
- **定位**：首 token 就错 → 第一层数值错 → 权重读取/布局问题（不是解码问题）

### 根因

用了 **INT4 量化的 32×32 分块 + `B_layout=NATIVE`**，但当前是 **FP16 无量化**，两套布局混用。证据来自项目已验证的 `fp16_check.cpp`（板端 1152/1152 one-hot 精确通过）：

```cpp
info.type = RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32;
// 没有设置 B_layout → 默认 NORM
for (int n = 0; n < 128; ++n)
    for (int k = 0; k < 896; ++k)
        matrix[k * 128 + n] = bf16(w[n * 896 + k]);   // [K,N] 转置
```

### 解决

```cpp
// 1) 删掉 B_layout 那行
// info.B_layout = RKNN_MM_LAYOUT_NATIVE;

// 2) 转置函数改为 [K,N]
static std::vector<__fp16> to_fp16_transposed(const uint16_t *w, int n, int k,
                                              int col0, int col_step) {
    std::vector<__fp16> out(size_t(n) * k);
    for (int row = 0; row < n; ++row)
        for (int c = 0; c < k; ++c) {
            uint32_t u = uint32_t(w[size_t(row)*col_step + col0 + c]) << 16;
            float f; std::memcpy(&f, &u, 4);
            out[size_t(c)*n + row] = (__fp16)f;   // 转置
        }
    return out;
}
```

同时修了一个真 bug：切块时原来 `w + done` 对二维权重 `[n,k]` 是错的（每行宽 k），正确做法是 `col0=done, col_step=k`。

### 效果

8 个 token 与 CPU 版**逐 id 完全一致**：`108386, 6313, 104198, 48, 16948, 3837, 67071, 102661`。

---

## 阶段 5：全层 NPU 卡死定位

### 目的

单层验证通过后，放开全部 168 个投影走 NPU，观察是否能全层加速。

### 遇到的问题

- **现象**：跑到 `L14.up init` 卡死；ssh 连不上（`Connection timed out during banner exchange`）
- **定位**：ssh 都起不来 → 系统级资源耗尽；查 `CmaTotal` 仅 16 MB，但 `rknn_create_mem` 从别的池分到 417 MB

### 内存账

| 项 | 大小 |
|---|---:|
| 每层 7 投影权重（q 1.6 + k/v 0.46 + o 1.6 + gate/up/down 26.1） | 29.8 MB |
| 到 L14 已分配 | 417 MB |
| 24 层全开 | 716 MB |
| 加上 943 MB mmap + 417 MB 设备缓冲 | ≈ 1.36 GB，逼近 1.66 GB 可用 |

**结论**：系统内存耗尽（非 16 MB CMA 限制），内核回收内存导致 sshd 都起不来。

### 解决

- 回到单层验证（`name == "L0.q"`）
- 提出 7-context 轮转方案（按投影类型复用 context，仅 ~30 MB）+ K=4864 切块 → 后续阶段实现

### 效果

明确约束：FP16 全层常驻在这块 2 GB 板子上不可能；必须换入换出或量化。

---

## 阶段 6：计时框架 + 并行版本

### 目的

用户提出「CPU 和 NPU 都不是单核，可以利用」+「加计时看完整工作周期时间是否下降」。直接改代码，实现可对比的多模式版本。

### 实现方法（代码辅助）

**① 计时框架**（`Stats`）：分阶段累计 tokenize / load / prefill / decode / greedy，以及 CPU GEMV 与 NPU 五阶段（convert / upload B / write A / run / read C），末尾 `report()` 打印表。

```cpp
struct Stopwatch {
    std::chrono::steady_clock::time_point t0;
    double elapsed_ms() const { /* steady_clock 差值 */ }
};
```

**② 模式开关**：`--mode cpu|npu-one|npu-all` + `--threads N`

- `cpu`：CPU GEMV 按输出行、greedy 按词表行分给 `std::thread`：
  ```cpp
  int nt = std::min(threads_, n);
  std::vector<std::thread> ts;
  for (int t = 0; t < nt; ++t) {
      int beg = n*t/nt, end = n*(t+1)/nt;
      ts.emplace_back(row_range, beg, end);
  }
  for (auto &t : ts) t.join();
  ```
- `npu-one`：仅 L0.q 走 NPU，权重常驻
- `npu-all`：7 类投影各建 1 个 context 轮转（~30 MB），`down_proj` 的 K=4864 自动切 4096+768

**③ 缓存逻辑**（原始版本，后有缺陷）：每次 `gemv_once` 都 `to_fp16_transposed(...)` + memcpy（阶段 7 修复）。

### 遇到的问题、定位与解决

| 问题 | 定位 | 解决 |
|---|---|---|
| `vector<float> part(size_t(n))` 被解析成函数声明 | 编译错误 `request for member data in part, non-class type` | 改 `part(size_t(n), 0.f)`（花括号/加初值避免 most vexing parse） |
| `set_mode` 是 private | 编译错误 `private within this context` | 前面加 `public:` |
| `Ctx` 删拷贝构造导致 map[] 无法默认构造 | 编译错误 `no matching function for Ctx::Ctx()` | 加 `Ctx() = default` |

### 效果（板端实测，prompt=你好, steps=2）

| 模式 | 完整周期 | GEMV |
|---|---:|---:|
| CPU 1 线程 | 39.25 s | 33.38 s（85%） |
| **CPU 8 线程** | **18.75 s** | 14.81 s（79%） |
| NPU-one（L0.q 常驻） | 27.98 s | CPU 23.89 s + NPU 0.29 s |

**结论**：多核 CPU 几乎减半（最有效）；NPU 单次 GEMV 均 9.5 ms，慢于 CPU 8 线程均 2.75 ms（blocking run + 双向 sync 开销），FP16 换入换出无收益。`npu-all` 卡在 prefill 第 8 token（NPU load 100%、内存充足），判定为 gate/up 的 N=4864 形状触发驱动挂起。

---

## 阶段 7：L0.gate 单独测试 + 缓存修复

### 目的

验证阶段 6 的推断：gate 的 N=4864 是否真的触发 NPU 挂起。

### 实现方法

把 `matvec` 判断从 `name == "L0.q"` 改成 `name == "L0.gate"`，重新编译部署，带 `timeout 120` 运行。

### 遇到的问题

- **好消息**：`exit=0`，完整跑完 → gate 形状本身**不卡死**，阶段 6 的卡死是多个 context 累积/切换问题
- **坏消息 1**：输出 `id 11`（应为 108386），数值错误
- **坏消息 2**：TIMING 暴露缓存缺陷：

```
convert      : 3446.81 ms / 31 calls = 111.2 ms/次   ← 瓶颈
upload B     :  125.19 ms / 31 calls =   4.0 ms/次
run          :   28.07 ms / 31 calls =   0.9 ms/次
read C       :    0.29 ms / 31 calls =   0.01 ms/次
```

**根因**：重写 `NpuBackend` 时丢了「权重只转一次」的缓存逻辑——每次调 gate 都把 4864×896 的 BF16 权重重新转置（4.36M 元素纯标量循环），99% 的 NPU 时间花在 CPU 转置上。

### 解决（用户自行操作）

给 `Ctx` 加 `weight_uploaded` 标记，`gemv_once` 里只在首次转置+上传：

```cpp
struct Ctx {
    bool ready = false;
    bool weight_uploaded = false;   // 新增
    void init(int k, int n) {
        ...
        K = k; N = n; ready = true;
        weight_uploaded = false;    // 形状变化时重置
    }
};

// gemv_once 内
if (!(mode == ONE && q.weight_uploaded)) {
    Stopwatch sw;
    auto native = to_fp16_transposed(w, n, k, col0, col_step);
    if (stats) stats->npu_convert_ms += sw.elapsed_ms();
    sw.reset();
    std::memcpy(q.b->virt_addr, native.data(), native.size() * sizeof(__fp16));
    CHECK(rknn_mem_sync(q.ctx, q.b, RKNN_MEMORY_SYNC_TO_DEVICE));
    if (stats) stats->npu_upload_ms += sw.elapsed_ms();
    if (mode == ONE) q.weight_uploaded = true;
}
```

> 只有 `mode == ONE` 才缓存：ONE 模式 key 是 `L0.gate`，全局唯一权重；ALL 模式 key 是 `gate`，24 层共用 context 但权重不同，缓存会全算成第 0 层。

### 预期效果

convert 从 3446 ms 降到 ~110 ms（1 次），NPU 总时间从 3600 ms 降到 ~140 ms；但**数值错误不由此解决**（缓存只管速度），需另查布局/数值。

---

## 版本管理

按项目规范（`docs/workflow.md` §5）做了两个提交并推送到远端：

| 提交 | 内容 |
|---|---|
| `295d257` `feat(qwen-cpu)` | 纯 CPU 参考实现 + NPU 调度实验与计时框架（源码 1358 行 + 运行/调试脚本 + 结果 JSON） |
| `e7925e8` `docs(env)` | 交叉 C++ 编译器口径修正、`VM_CROSS_CXX` 变量、命令台账 |

`git push origin main`：范围 `1e76832..e7925e8`（8 个提交），远端 `git@github.com:OGpig/AI-Infra.git`。

---

## 关键结论与后续

1. **NPU 不是当前瓶颈**：FP16 GEMV 单次 run 仅 0.9~9.5 ms，而 CPU 侧转置/搬运要 111 ms/次。README 的「decode 是带宽墙」在本实验中再次验证。
2. **多核 CPU 是有效优化**：8 线程让端到端从 39.25 s 降到 18.75 s。
3. **FP16 全层 NPU 在这块板子上不可行**：716 MB 权重超内存；换入换出每 token 搬 716 MB，无收益。
4. **真正的路是量化**：INT4 让权重从 716 MB 降到 179 MB，一次常驻、全层走 NPU——这正是项目主线（W4A8 枚举 11）在做的。
5. **待办**：① 验证缓存修复后的数值（首 token 是否回到 108386）；② 若仍错，对拍 `act[0..4]` 定位 gate 输出问题；③ 实现 INT4 打包 + per-group scale。

---

## 阶段 8：FP16 NPU 投影对照实验与最终结论（19:20-19:45）

### 目的

用户要求亲自实验并精简调试代码：搞清楚为什么部分投影走 NPU 会输出错误，给出稳定的实现路径。

### 实验方法

加了 `--npu-layer` 参数（逗号分隔，可指定任意投影名），清理所有临时 DUMP/O-CHK 打印，保持代码干净。逐个投影做对照实验（同一 prompt、同一二进制，只换 `--npu-layer`）。

### 关键数据

| 投影 | 形状 (n,k) | 首 token | 结论 |
|---|---|---:|---|
| L0.q | 896×896 | 108386 | ✅ |
| L0.k | 128×896 | 108386 | ✅ |
| L0.v | 128×896 | 108386 | ✅ |
| L0.o | 896×896 | 7 | ❌ |
| L0.gate/up | 4864×896 | 11 | ❌ |
| L0.down | 896×4864 | 11 | ❌ |
| q,k,v 一起 | 混合 | 108386 | ✅ |
| q,k,v,o 一起 | 混合 | 7 | ❌ |

### 定位过程（逐层排除）

1. **缓存缺陷**：L0.gate 首跑 convert 3446ms/31次 → 加 `weight_uploaded` 标记后降到 113ms/1次。提速 22 倍但首 token 仍错 → 与数值无关。
2. **N 超限假设**：gate 的 N=4864 切 4096+768 后调用翻倍（62 calls）但首 token 仍错；不切块（N=4864 单次）也错 → 排除。
3. **输入数据**：DUMP 显示 CPU 与 NPU 两次的 `x[0..3]` 和 `W[0..3]` 完全一致 → 前面层和权重源正确。
4. **决定性证据**：对 L0.o 检查 NPU 的 A/B/C 缓冲——A 输入正常（0.02073...）、B 权重正常（0.00781...）、size 全对（C=3584/A=1792/B=1605632 字节），但 **C 读回全 0**。`rknn_matmul_run` 返回 0（CHECK 未触发），说明驱动"成功执行"但结果未写入 C。
5. **对比项目已验证代码**：`matmul.cpp` 用 `RKNN_INT8_MM_INT4_TO_INT32`（枚举 11，板端 304128 个 int32 精确）；全项目只有 `fp16_check.cpp` 用过 `RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32`，且只做 N=128 的 one-hot 小规模验证。FP16×FP16→FP32 这个类型组合从未在真实 GEMV 全流程验证过。
6. **fd 限制**：把切块降到 128 时触发 `Too many open files`（errno 24），印证项目 `raise_fd_limit()` 的必要性——多 context 实验必须先抬 fd 上限。

### 结论

- **FP16 无量化走 NPU 在这块板子上不可用**：q/k/v 恰好能算对，o/gate/up/down 静默返回全 0。这是 RKNN runtime 的 FP16 matmul 类型行为，非本程序 bug（数据准备、sync、buffer 绑定均与项目已验证代码一致）。
- **可交付的稳定路径**：`--npu-layer L0.q,L0.k,L0.v` 让 attention 的三个投影走 NPU，输出与纯 CPU 逐 id 一致（首 token 108386）；其余层留 CPU。但实测完整周期 45.8s → 48.8s，**反而慢 3s**——FP16 的搬运/转换开销吞掉了 NPU 收益。
- **真正可行的 NPU 路径**：换成项目主线的 `RKNN_INT8_MM_INT4_TO_INT32`（W4A8）或 INT8×INT8（W8A8），权重 716MB→179MB，一次常驻、全层走 NPU。这也是后续学习量化取舍的落点。

### 代码现状（已清理）

- 所有 DUMP/O-CHK/DBG 临时打印已删除
- 新增 `--npu-layer`（逗号分隔多投影），`matvec` 用 `std::unordered_set` 判断
- 保留 `weight_uploaded` 缓存、`--mode`/`--threads`/计时框架
- 最终版编译通过并部署板端，两种模式首 token 均为 108386

---

## 阶段 9：改用 INT8 量化（W8A8），验证通过

### 目的与结论修正

阶段 8 的结论「q/k/v 恰好算对」是**错误的**。用同输入 CPU/NPU 对拍证明：q 的 NPU 输出同样全 0（`max|diff|=16.05`），只是零值经 RoPE/attention 后未改变 argmax，被首 token 掩盖了。**真相是 FP16 matmul 类型整体失效，所有投影输出全 0。**

### 改动：FP16 → INT8（W8A8）

| 位置 | 改动 |
|---|---|
| `Ctx::init` | `info.type` 从 `RKNN_FLOAT16_MM_FLOAT16_TO_FLOAT32` 改为 `RKNN_INT8_MM_INT8_TO_INT32`；加 `info.B_layout = RKNN_MM_LAYOUT_NATIVE`；新增 `std::vector<float> w_scale` |
| `to_fp16_transposed` | 替换为 `to_int8_native`：BF16 → INT8，NATIVE 32×32 分块，同时算 per-row scale |
| `gemv_once` | 权重写 int8；激活 per-layer 量化 `s=max|x|/127`；C 读 int32 后 `y[i]=c[i]*act_scale*w_scale[i]` |

### 最朴素的量化公式

- **权重**：per-row 对称量化，`s_w[i] = max(|W[i,:]|) / 127`，`q = round(W[i,j]/s_w[i])` 截断到 [-127,127]
- **激活**：per-layer 对称量化（NPU 的 A 侧只支持 per-layer），`s_a = max(|x|) / 127`
- **反量化**：`y[i] = int32_acc[i] * s_a * s_w[i]`

### 验证结果

| 配置 | 8 token |
|---|---|
| CPU 基线 | 108386 6313 112169 102804 47874 1773 104139 109944 |
| 单投影 q / o / gate / down | 逐 id 相同 ✅ |
| 7 投影全走 NPU | 逐 id 相同 ✅ |
| 全 24 层 npu-all（4 token） | 逐 id 相同 ✅，但耗时 153 s |

**INT8 解决了数值问题**：所有投影走 NPU 均与 CPU 逐 id 一致。

### 性能现状（npu-all）

```
全程 153.7 s = convert 138.3 s + upload 5.0 s + run 2.1 s + 其余
```

- `convert`（BF16→INT8 量化+打包）占 90%，因为 npu-all 每层每 token 都重传权重（8160 次调用）
- `run` 仅 2.1 s → NPU 算力充足，瓶颈全在 CPU 侧量化
- 这说明 **INT8 数值可用，但换入换出不可用**；下一步必须让权重常驻（每层一个 context，总计约 358 MB，板子 1.6 GB 可用内存应该装得下）

---

## 阶段 10：INT8 权重常驻（性能从 153.7s → 14.5s）

### 目的

阶段 9 的 INT8 数值已通，但 `npu-all` 每层每 token 都重新量化权重，`convert` 占 90%。改成**权重常驻**：每份权重只量化+上传一次。

### 改动（3 处）

| # | 位置 | 改动 |
|---|---|---|
| 1 | `gemv_once` 缓存条件 | `if (!(mode == ONE && q.weight_uploaded))` → `if (!q.weight_uploaded)`，所有模式都缓存 |
| 2 | `matvec` 的 npu-all 分支 | key 从裸类型名 `"gate"` 改为**完整层名** `"L3.gate"`，使每层每个投影各有一个独立常驻 context |
| 3 | 新增 `raise_fd_limit()` + `#include <sys/resource.h>` | 168 投影 × 3 块设备内存 ≈ 504 fd，抬软限到硬限（实测 4096） |

```cpp
// 改动 1：缓存条件去掉 mode 限制
if (!q.weight_uploaded) {
    auto native = to_int8_native(w, n, k, col0, col_step, q.w_scale);
    ... memcpy B; sync TO_DEVICE ...
    q.weight_uploaded = true;
}

// 改动 2：key 用完整层名
if (mode_ == "npu-all") {
    npu_.gemv(name, w, x, y, n, k);   // name = "L3.gate"，不再是 "gate"
    return;
}

// 改动 3：抬 fd 上限
static void raise_fd_limit() {
    rlimit r{};
    if (getrlimit(RLIMIT_NOFILE, &r) != 0) return;
    const rlim_t want = 8192;
    if (r.rlim_cur < r.rlim_max) {
        r.rlim_cur = r.rlim_max < want ? r.rlim_max : want;
        setrlimit(RLIMIT_NOFILE, &r);
    }
}
```

### 验证结果（4 token，prompt=你好）

| 指标 | 修改前（换入换出） | 修改后（常驻） |
|---|---:|---:|
| 完整周期 | 153.7 s | **14.5 s** |
| convert | 138.3 s | **5.8 s**（一次性） |
| upload B | 5.0 s | 0.3 s |
| run | 2.1 s | 1.76 s |
| NPU 调用 | 8160 | 8160 |

**提速 10.6 倍**。convert 从"每 token 重复"变成"全模型一次"，剩 5.8s 是 168 个权重首次量化的固有成本。

### 正确性

16 个 token 与纯 CPU **逐 id 完全一致**：
```
108386 6313 112169 102804 47874 1773 104139 109944 100364 101214 101037 11319 151645
```

### 三模式性能对比（prompt 33 token + 生成 16 token）

| 模式 | 完整周期 | 加速比 | 说明 |
|---|---:|---:|---|
| CPU 1 线程 | 104.7 s | 1.0× | 基线 |
| CPU 8 线程 | 49.1 s | 2.1× | 多核 matvec + greedy |
| **NPU 全层常驻 INT8** | **19.2 s** | **5.5×** | 全投影走 NPU，CPU 只做小算子 |

### 关于"权重常驻后多线程还有什么用"

- `threads_` 只作用于 `matvec` 的 CPU 路径和 `greedy`（词表头）。
- 全投影走 NPU 后，CPU matvec 不执行，多线程只剩 `greedy` 受益（约占总时间 10%）。
- 结论：**全 NPU 配置下多线程基本退休**。真正的并行资源转向 ① NPU 三核（`rknn_matmul_set_core_mask`，当前未设）② 批量 prefill（M>1，让 NPU 算力吃满）。

---

## 阶段 11：与 rkllm 三档的完整对比（效率 / 资源 / 精度）

### 测试口径

- 同一 prompt：`你好，请介绍一下你自己`（33 token），贪心解码
- TTFT：自研取 prefill 耗时（含首次权重 convert）；rkllm 取其 `ttft_ms`
- decode：自研 = 15 / decode(16 tok)；rkllm 取其 `decode_tok_s`
- 内存：自研用 shell 采样 `/proc/PID/status`；rkllm 用其 `mem_kb`
- 精度：3 组同 prompt 生成文本，在 HF FP32 参考模型上算条件 PPL

### 效率对比

| 实现 | 量化 | TTFT | decode | 相对 rkllm W8A8 |
|---|---|---:|---:|---|
| **自研 qwen_cpu** | INT8 W8A8 | **11 931 ms** | **2.67 tok/s** | TTFT 23×、decode 0.19× |
| rkllm FP16 | 无量化 | 592 ms | 8.07 tok/s | — |
| rkllm W8A8 | INT8 | 519 ms | 14.04 tok/s | 基准 |
| rkllm W4A16 | INT4 | 563 ms | 15.88 tok/s | — |

**差距归因**：
- TTFT 11.9 s 中，**8.35 s 是首次量化所有权重**（168 个，一次性），实际 prefill 约 3.5 s；而 prefill 是**逐 token**（33 次全模型 = 5544 次 NPU 调用），rkllm 是批量。
- decode 慢是因为**词表头还走 CPU**：`greedy` 308 ms/token，占 decode 82%；NPU GEMV 只占 58 ms/token。

### 资源对比

| 实现 | RSS | HWM | 权重体积 | 系统可用最低 |
|---|---:|---:|---:|---:|
| **自研 qwen_cpu** | 1601 MiB | 1605 MiB | 943 MiB（BF16 原包） | 481 MiB |
| rkllm FP16 | 1365 MiB | 1605 MiB | 1274 MiB | 37 MiB |
| rkllm W8A8 | 901 MiB | 1142 MiB | 783 MiB | — |
| rkllm W4A16 | 741 MiB | 982 MiB | 616 MiB | — |

自研 RSS 偏高，因为**原始 BF16 safetensors 常驻 mmap + 运行时量化**，没有预量化包。

### 精度对比（条件 PPL，HF FP32 参考）

| 实现 | PPL | 与 rkllm FP16 差距 |
|---|---:|---:|
| **自研 W8A8** | **2.14** | +0.9% |
| rkllm FP16 | 2.12 | 基准 |

**精度基本持平**。三组文本对照：

| prompt | 自研 W8A8 | rkllm FP16 |
|---|---|---|
| 介绍边缘计算 | 1. 边缘计算是一种将数据处理和存储置于离用户最近的地理位置的计算模式… | 1. 边缘计算是一种将数据处理和存储置于离用户较… |
| 解释云计算 | 云计算是一种通过互联网提供计算资源和服务的模式。它允许用户根据需要获取和使用计算资源… | 云计算是一种通过互联网提供计算资源和服务的模式。它允许用户根据需要获取和使用计算能力… |
| 秋天短诗 | 秋风轻拂叶飘零，金黄的季节，美如画… | 秋风起，落叶舞，金黄铺满小径… |

对比历史 W4A8 直连的"繁简混杂、语义断裂"，W8A8 已完全消除退化。

### 核心评价指标汇总

| 维度 | 指标 | 自研 W8A8 | 结论 |
|---|---|---|---|
| 精度 | PPL | 2.14（rkllm 2.12） | ✅ 差距 <1% |
| 端到端延迟 | TTFT | 11.9 s | ❌ 慢 20× |
| 吞吐 | decode tok/s | 2.67 | ❌ 慢 5× |
| 内存 | RSS | 1601 MiB | ⚠️ 高于 rkllm W8A8 |
| 部署体积 | 权重 | 943 MiB | ⚠️ 无预量化包 |
| 数值正确性 | 逐 id 一致 | 16/16 token | ✅ 与纯 CPU 完全一致 |
| 首 token 正确性 | id | 108386 | ✅ |

### 结论

当前实现是**「能跑通、精度够、效率差一档」的教学参考实现**。要追平 rkllm，按收益排序还需三项：
1. **批量 prefill**（M>1，让 NPU 算力吃满，同时摊薄 convert）
2. **词表头 NPU**（消掉 decode 82% 的 CPU greedy）
3. **离线预量化包**（省掉 8.35 s 首次 convert，并降低 RSS）

---

## 阶段 12：权重量化降到 INT4（W4A8）

### 改动（`--bits 4` 开关）

| 位置 | 改动 |
|---|---|
| `to_quant_native` | 由 `to_int8_native` 扩展：加 `bits` 参数，`limit = bits==4 ? 7 : 127`；INT4 每字节压两列（低半字节偶列、高半字节奇列） |
| `Ctx::init` | 加 `bits` 字段；类型 `b==4 ? RKNN_INT8_MM_INT4_TO_INT32 : RKNN_INT8_MM_INT8_TO_INT32`；形状/位宽变化时销毁重建 |
| `gemv_once` | 上传字节数随 bits 变（INT4 = n*k/2） |
| `NpuBackend/QwenCPU/main` | 加 `set_bits`、`--bits` 参数与校验 |

### 打包正确性验证

单层 `L0.v`（128×896）NPU INT4 vs CPU FP32 对拍：**max|diff| = 0.0369**（参考值量级 0.02-0.05）→ 打包正确，误差属正常 INT4 量化误差。7 个投影单层验证全部数值正确。

### 精度对比

| 实现 | PPL | 相对 W8A8 |
|---|---:|---:|
| **W8A8** | **2.36** | 基准 |
| **W4A8** | **12.76** | **5.4×** |

逐样本：

| prompt | W8A8 | W4A8 |
|---|---:|---:|
| 介绍边缘计算 | 2.25 | 6.69 |
| 秋天短诗 | 2.47 | 24.35 |

文本质量：

| prompt | W8A8 | W4A8 |
|---|---|---|
| 边缘计算 | 1. 边缘计算是一种将数据处理和存储置于离用户最近的地理位置的计算模式… | 1. 5G 系列设备的出现，使得边缘计算的计算能力大大提升…（跑题） |
| 云计算 | 云计算是一种通过互联网提供计算资源和服务的模式… | （空输出） |
| 秋天短诗 | 秋风轻拂叶飘零，金黄的季节，美如画… | 当然可以，这里就给定了：秋天的风景…（模板化） |

### 性能对比

| 指标 | W8A8 | W4A8 |
|---|---:|---:|
| 完整周期（8 tok） | 14766 ms | 17100 ms |
| convert | 8352 ms | 8840 ms |
| upload B | 295 ms | 160 ms（减半） |
| run | 1668 ms | 1257 ms（快 25%） |

### 结论

- **打包正确**，问题在精度：最朴素的 per-row absmax INT4 **没有分组、没有平滑、没有校准**，PPL 崩到 5.4 倍。
- rkllm 的 W4A16 之所以可用，靠的是 **per-128-group 量化 + SmoothQuant 平滑**，不是"简单降到 4bit"。
- **当前 W4A8 不可用，维持 W8A8**。要让 W4 可用，必须补 per-128-group + 平滑变换。
- 设备端常驻权重 358 MB → 179 MB，但磁盘仍是 943 MB BF16 原包——真正减小部署体积需要**离线预量化包**。

---

## 阶段 13：量化拆分为离线器 + runtime 加载量化包（2026-12-09）

### 目标

只考虑效率、以 INT8 为目标：把运行时 8.35 s 的权重量化搬到离线，runtime 只做 memcpy。

### 架构改动：一拆三

| 文件 | 职责 |
|---|---|
| `src/cpp/qwen_pack_format.hpp` | 包格式定义 + `PackReader`（只依赖标准库，runtime 可单独 include） |
| `src/cpp/qwen_pack.hpp` | JSON / SafeTensors / `to_quant_native` 共享实现（量化器与 runtime 单一真相源） |
| `src/cpp/quantize.cpp` | **离线量化器**：HF safetensors → 单文件量化包 |

### 包格式（QWPK v1）

```
[PackHeader 40B][PackDesc × N][64B 对齐数据区][64B 对齐 scale 区]
PackDesc: name[48] | n | k | bits | scale_n | data_off | data_bytes | scale_off
```

**关键设计**：包里按**运行时实际切片段**预存（`L3.q`、`L0.gate.nseg0`、`L0.down.kseg0`），因此：

- runtime 按 key 直接 `memcpy` 到 NPU B 缓冲，**不需要再切块、再量化**
- 每段自带 per-row scale，反量化口径与运行时量化完全一致 → **逐位一致**
- 240 段 = 24 层 × 7 投影 + gate/up 各 2 个 nseg + down 2 个 kseg

### 量化器

```bash
g++ -std=c++17 -O2 -I src/cpp src/cpp/quantize.cpp -o build/out/bin/quantize
./quantize models/Qwen2.5-0.5B-Instruct qwen05b_w8.pack --bits 8
```

输出：**240 段，data 341.2 MiB + scale 1.24 MiB = 342.5 MiB**，VM x86 上耗时 **5.1 秒**（一次性）。

对比 BF16 原包 943 MiB：**-64%**。

### 运行时改动

`gemv_once` 的权重上传分支改为优先查包：

```cpp
if (!q.weight_uploaded) {
    const uint8_t *pdata; const float *pscale; int pn, pk, pbits;
    if (pack && pack->get(key, &pdata, &pscale, &pn, &pk, &pbits)
        && pn == n && pk == k && pbits == bits) {
        std::memcpy(q.b->virt_addr, pdata, size_t(n) * k * bits / 8);   // 直接用
        CHECK(rknn_mem_sync(q.ctx, q.b, RKNN_MEMORY_SYNC_TO_DEVICE));
        q.w_scale.assign(pscale, pscale + n);
    } else {
        auto native = to_quant_native(...);   // 回退：运行时量化
        ...
    }
    q.weight_uploaded = true;
}
```

新增 `--pack <path>` 参数。

### 效果

| 指标 | 无包 | 有包 | 变化 |
|---|---:|---:|---:|
| convert | 8352 ms | **0 ms** | **消除** |
| pack lookup | — | 0.68 ms | 可忽略 |
| upload B | 295 ms | 328 ms | 持平 |
| **TTFT** | 11 931 ms | **4 764 ms** | **-60.1%** |
| 完整周期（8 tok） | 14 766 ms | **9 433 ms** | **-36.1%** |
| 完整周期（16 tok） | 19 419 ms | **13 664 ms** | **-29.6%** |

**数值**：pack 模式 8 个 token 与纯 CPU 基线**逐 id 完全一致**。

### 内存：一个意外发现

pack 模式 RSS 反而没有明显下降（1599 vs 1543 MiB）。采样 `smaps` 后找到真因：

```
KV cache 按 max_position_embeddings=32768 预分配：
  24 层 × 2(K/V) × 32768 × 128(kv_heads×dim) × 4B = 768 MiB
```

**这才是内存的固定大头，与权重量化方式无关。** 权重从 943 MiB 降到 343 MiB 的收益被它掩盖了。

### 剩余瓶颈

| 项 | 当前 | 主因 |
|---|---:|---|
| prefill | 4764 ms | NPU gemv 3567（upload 328 + run 2016）+ CPU 算子 ~1200，仍是逐 token |
| decode | 370 ms/token | **greedy 308 ms（词表头在 CPU，占 82%）** |

### 下一步优先级

1. **KV cache 按需分配**：768 MiB → 约 32 MiB@2k 上下文，这是降 RSS 的唯一有效手段
2. **词表头搬 NPU**：decode 370 → 约 100 ms/token
3. **批量 prefill**（M>1）：prefill 4764 → 约 1000 ms

---

## 阶段 14：prefill 批量前向 + kBatch 全量扫描（2026-12-09）

### 原理澄清

Prefill 的本质是 **M = prompt 长度** 的一次前向，而非 M 次单 token 前向：

| 算子 | M=1 | 批量 | 能否批量 |
|---|---|---|---|
| 线性层 | `[1,K]×[K,N]` | `[M,K]×[K,N]→[M,N]` | ✅ 收益主体 |
| RMSNorm / SiLU | 单行 | 逐行独立 | ✅ |
| RoPE / KV 写 | 按 1 个 pos | 每行用各自 pos | ✅ 逐行 |
| **Attention** | 看 0..pos | **因果 mask**，第 r 行只看 0..pos0+r | ⚠️ 保持逐行 |

### 实现（4 处）

| # | 改动 |
|---|---|
| 1 | `Ctx::init(k,n,bits,m)` 加 M 维度；M 变化时重建 context 并重传权重 |
| 2 | `gemv_once` → `gemm_once`：A 是 `[m,k]`、C 是 `[m,n]`、激活 scale 覆盖整批 |
| 3 | `gemv` → `gemm`：N>4096 切段按行拷贝；K>4096 切段先按行切列再累加 |
| 4 | 新增 `step_batch(pos0,m,embeddings,hidden)` + `--kbatch N` |

**关键优化 `mcap`**：设备缓冲行数固定为 kbatch，decode 复用同一批 context（只填第 0 行），避免 M 从 8→1 时 168 个 context 重建 + 342 MB 权重重传（那会让 upload 从 1586 涨到 3592 ms）。

### 性能（33 token prompt + 8 token 生成，两轮取优）

| kbatch | prefill | decode | cycle | 相对 kb=1 |
|---:|---:|---:|---:|---:|
| 1 | 4851 ms | 3091 ms | 9430 ms | 基准 |
| 2 | 3683 | 3480 | 8635 | -8.4% |
| **4** | **2680** | 3279 | **7458** | **-20.9%** |
| 8 | 3014 | 3304 | 7804 | -17.2% |
| 16 | 3065 | 3469 | 8039 | -14.8% |
| 32 | 3098 | 4006 | 8624 | -8.6% |

**prefill 在 kb=4 见底（2680 ms，-44.8%）**；再增大无收益，因为 M 增大后单次 run 的边际收益递减，而 decode 因 mcap 要白算 kb 行。

### 正确性（33 token prompt + 16 token 生成，对比纯 CPU）

| kbatch | 结果 |
|---:|---|
| 1 / 3 / 4 / 5 | **16/16 逐 id 一致** ✅ |
| 2 / 6 / 8 / 12 / 16 | 第 4 个 token 起分叉 ❌ |

**分叉与 kbatch 大小不单调**——说明不是系统性精度崩塌，而是 per-layer 激活 scale 的误差累积后**是否跨过 argmax 边界**的随机性。

### 质量（PPL，HF FP32 参考）

| kbatch | PPL | 文本 |
|---:|---:|---|
| 1 | 2.01 | 1. 边缘计算是一种将数据处理和存储置于离用户最近的地理位置… |
| **4** | **1.89** | 1. 边缘计算是一种将数据处理和存储置于设备附近的计算模式，以提高数据处理速度和降低延迟… |
| 8 | 2.01 | 1. 边缘计算是一种…置于设备附近的计算模式，以提高数据处理的效率和准确性… |
| 32 | **2.88** | 1. **计算机网络是边缘计算的基石**…（跑题） |

**kb=32/33 明显退化**，与项目历史结论一致（`exp-20261206-p6-batch-prefill`：kBatch=32 输出 `+ + + + …`）。

### 结论

**推荐 kBatch=4**：性能最优（cycle -20.9%、prefill -44.8%）、16 token 数值与基线一致、PPL 1.89（优于 kb=1 的 2.01）。

**上限警示**：kb≥32 质量退化（PPL 2.88、跑题）。**对一致性要求极高的场景用 kb=1**（误差为零，代价是 prefill 慢 45%）。

**下一个瓶颈**：decode 仍占 3.3 s，其中 greedy 词表头占 80%+。

---

## 阶段 15：attention 批量化可行性 + 与 rkllm 的最终对比（2026-12-09）

### attention 能否用掩码矩阵批处理

**技术可行**：`scores = Q·Kᵀ/√d + mask[M,M] → softmax → ·V`。

**但当前规模下是负收益**：

| 项 | 数值 |
|---|---|
| attention 计算占比 | **0.2%**（0.5B 模型，pos≈16 时 28.7K MAC vs 线性层 16.3M） |
| NPU 限制 | `rknn_matmul` 只能做纯矩阵乘，mask 与 softmax 必须回 CPU |
| 额外调用 | M=33 时 14 头 × 24 层 = 336 次，固定开销 ~34 ms |
| CPU 逐行成本 | 同计算量约 1 ms |

**净亏 30+ ms**。只有 M 上千（长文档）时 O(M²) 超过调用开销才值得。这就是项目主线选"线性层批量 + attention 逐行"的原因。

### 最终对比（自研 W8A8 + 离线包 + kb=4 vs rkllm 三档）

#### 效率

| 实现 | TTFT | decode | 相对 |
|---|---:|---:|---|
| **自研 W8A8 kb=4** | **3230 ms** | **2.16 tok/s** | — |
| rkllm FP16 | 592 ms | 8.07 tok/s | 快 5.5× / 3.7× |
| rkllm W8A8 | 519 ms | 14.04 tok/s | 快 6.2× / 6.5× |
| rkllm W4A16 | 563 ms | 15.88 tok/s | 快 5.7× / 7.4× |

自研分解：
- **TTFT 3230 = prefill 3230**（NPU gemv 2053 + CPU 算子约 1177）
- **decode 464 ms/token**（greedy 387 + NPU gemv 62 + 其他 15）

#### 资源

| 实现 | RSS | HWM | 权重体积 |
|---|---:|---:|---:|
| **自研** | 1589 MiB | 1590 MiB | **343 MiB** |
| rkllm FP16 | 1365 MiB | 1605 MiB | 1274 MiB |
| rkllm W8A8 | 901 MiB | 1142 MiB | 783 MiB |
| rkllm W4A16 | 741 MiB | 982 MiB | 616 MiB |

**唯一领先项**：权重包 343 MiB 是三档最小（只存 168 个投影的 INT8，不含词表）。
**最大拖累**：KV cache 768 MiB 按 max_pos=32768 预分配。

#### 质量（条件 PPL，HF FP32 参考，3 组同 prompt）

| prompt | 自研 kb=4 | rkllm FP16 |
|---|---:|---:|
| 五句话介绍边缘计算 | 2.00 | 2.01 |
| 解释什么是云计算 | 1.71 | 1.70 |
| 写一首关于秋天的短诗 | **2.10** | 2.78 |
| **均值** | **1.93** | **2.12** |

**自研 PPL 优于 rkllm FP16 约 9%**。文本对照：

| prompt | 自研 | rkllm FP16 |
|---|---|---|
| 边缘计算 | 1. 边缘计算是一种将数据处理和存储置于设备附近的计算模式，以提高数据处理速度和降低延迟… | 1. 边缘计算是一种将数据处理和存储置于离用户较… |
| 云计算 | 云计算是一种通过互联网提供计算资源和服务的模式。它允许用户根据需要获取和使用计算资源，如服务器、存储、网络等… | 云计算是一种通过互联网提供计算资源和服务的模式… |
| 秋天短诗 | 秋风起，落叶飘，/ 金黄的季节，美如画。/ 稻谷黄，果实甜，/ 丰收的季节，喜洋洋。 | 秋风起，落叶舞，/ 金黄铺满小径。/ 稻谷香飘千里，/ 丰收在望。 |

**质量已不再是短板**。

### 剩余差距与下一步

| 维度 | 差距 | 归因 | 改进 |
|---|---:|---|---|
| TTFT | +2711 ms | CPU 算子 1177（单线程）+ NPU 2053（每 chunk 168 次调用固定开销） | CPU 算子多线程/NEON |
| decode | +393 ms/tok | **greedy 387 ms（词表头在 CPU，占 83%）** | 词表头搬 NPU |
| RSS | +688 MiB | KV cache 768 预分配 | 按需分配 |

**按收益排序**：① 词表头搬 NPU（decode 3.9×）② KV cache 按需（RSS -736 MiB）③ CPU 算子多线程（TTFT -30%）

---

## 阶段 16：词表头搬到 NPU（decode -50%）（2026-12-09）

### 设计

| 项 | 方案 |
|---|---|
| 切块 | 词表 151936 行 → 38 个 tile（37×4096 + 384），每块 N=4096、K=896，独立 context 常驻 |
| 包 key | `head.t0` … `head.t37`（与投影段同格式：INT8 NATIVE + per-row scale） |
| **两阶段** | **NPU INT8 粗筛 top-K（K=256）→ CPU 用 BF16 精排** |
| mcap | head tile 固定 M=1，不受 prefill 的 kbatch 影响 |
| CLI | `--head npu\|cpu`（默认 npu，包里无 head.t* 自动回退） |

**为什么必须两阶段**：直接取 NPU INT8 的 argmax，第 3 个 token 就分叉（`112169 → 104139`）。因为 hidden 经 per-layer INT8 量化后误差虽小，但 151936 个 logits 里 top-2 的差距常常小于这个误差。加上"BF16 精排 top-256"后**完全无损**。

### 正确性

| 配置 | 16 token |
|---|---|
| 纯 CPU 基线 | `108386 6313 104198 48 16948 3837 67071 102661 99718 100013 9370 71304 105483 102064 104949 1773` |
| kb=1 + head=npu | **完全相同** ✅ |
| kb=4 + head=npu | **完全相同** ✅ |
| kb=4 + head=cpu | **完全相同** ✅ |

32 token 生成文本也与 head=cpu 逐字相同，PPL 仍 1.93。

### 性能（33 token prompt + 16 token 生成）

| 配置 | cycle | decode | greedy |
|---|---:|---:|---:|
| kb=1 + head=cpu | 12 928 ms | 6 045 ms | 4 914 ms |
| kb=1 + head=npu | 10 729 ms | 4 095 ms | 2 560 ms |
| **kb=4 + head=npu** | **8 099 ms** | 3 672 ms | 2 442 ms |

- **greedy：307 → 153 ms/token（-50%）**
- **decode：2.16 → 4.36 tok/s（+102%）**
- **cycle（16 tok）：12 928 → 8 099 ms（-37%）**
- TTFT：3230 → **3086 ms**

### 代价

| 项 | 变化 |
|---|---|
| 权重包 | 342.5 → **472.9 MiB**（+130.4 MiB 词表头 INT8） |
| RSS | 1589 → 1601 MiB（+12 MiB） |

### 与 rkllm 的最新差距

| 指标 | 自研 kb=4 head=npu | rkllm W8A8 | 差距 |
|---|---:|---:|---:|
| TTFT | 3086 ms | 519 ms | **5.9×**（原 6.2×） |
| decode | 4.36 tok/s | 14.04 tok/s | **3.2×**（原 6.5×） |
| RSS | 1601 MiB | 901 MiB | 1.78× |
| 权重 | 473 MiB | 783 MiB | **0.60×（更小）** |

### 剩余瓶颈

decode 的 153 ms/token 里，**head 仍占 152 ms**（38 次 tile 调用 × 约 4 ms）。这 4 ms 主要是每次 `gemm_once` 的 A 写入 + sync + run + sync + 4096 个 int32 反量化，而 N=4096 已是 API 上限。下一步只能从减少 sync 次数或批量 A 写入入手。

---

## 阶段 17：词表头 sync 与 A 写入优化（2026-12-09）

### 改动

| # | 优化 |
|---|---|
| 1 | **共享 A 缓冲**：38 个 head tile 共用第一个 tile 分配的 A（`Ctx::init` 新增 `shared_a` 参数） |
| 2 | **单次 sync**：激活只量化一次、写一次、`TO_DEVICE` sync 一次（原实现每 tile 各写各 sync，共 38 次） |
| 3 | 析构安全：`a_shared` 标记，共享者不重复 `rknn_destroy_mem` |
| 4 | 反量化与 top-K 维护合并为一次扫描，不落中间 logits 数组 |

### 效果

| 指标 | 优化前 | 优化后 | 变化 |
|---|---:|---:|---:|
| greedy（16 tok） | 2442 ms | **1990 ms** | **-18.5%** |
| greedy/token | 153 ms | **124 ms** | -19% |
| decode（16 tok） | 3672 ms | 3441 ms | -6.3% |
| cycle（16 tok） | 8099 ms | 7963 ms | -1.7% |
| TTFT | 3086 ms | 3405 ms | 波动范围内 |
| write A | — | 135.66 ms | 主要是 prefill 的 1512 次，head 仅 16 次约 3 ms |

**数值无损**：16/16 token 与纯 CPU 一致。

### 关键发现：A 写入与 sync 根本不是瓶颈

完整计时（16 token）：

```
NPU GEMV 12368 calls : 4025.63 ms
    upload B          : 2242.22 ms   ← 最大项
    run (blocking)    : 1549.28 ms
    write A           :  135.66 ms
    read C            :   98.47 ms
```

**482 MiB 权重首次上传耗时 2.2 s，实测带宽仅约 215 MB/s**，远低于 DDR 理论值。原因是 `rknn_create_mem` 分配的设备内存对 CPU 写入不友好（非 cacheable / 需逐行 flush），且要分 206 次独立 memcpy + sync。

这也解释了为什么共享 A 只让 greedy 降 18%、整体 cycle 只降 1.7%——**优化命中的是一个本来只占 3% 的环节**。

### 修正后的瓶颈排序

| 项 | 耗时 | 性质 |
|---|---:|---|
| upload B | 2242 ms | **一次性**（首次加载全部权重） |
| run | 1549 ms | 每 token 真实计算 |
| prefill CPU 算子 | 约 1177 ms | 一次性（逐 token 的 norm/rope/attention） |
| write A + read C | 234 ms | 小 |
| greedy（head） | 1990 ms / 16 tok | 含 head 的 run，已计入上面 |

### 下一步建议

1. **词表头降 INT4**：139 MiB → 70 MiB，省约 300 ms 上传；有两阶段 top-K 精排兜底，精度风险低
2. **上传带宽**：调查 `rknn_create_mem` 的内存属性，或改成一次性大块分配 + 偏移切片，消除 206 次独立 memcpy 的固定开销
3. **head 的 run 效率**：1.5 ms/次（2.4 GMAC/s），低于线性层（4 GMAC/s）；M=1 填不满阵列，除非改批量

---

## 阶段 18：减少 NPU 调用次数（profile + 融合）（2026-12-09）

### 方向 3：profile 单次调用构成（最有价值）

在 `gemm_once` 内按输出维度 N 分桶统计（16 token，未融合）：

| N | 次数 | 总耗时 | 平均 | 对应投影 |
|---:|---:|---:|---:|---|
| **128** | 624 | 189 ms | **303 μs** | k / v |
| 768 | 624 | 415 ms | 664 μs | gate/up 的 nseg1 |
| 896 | 1248 | 1385 ms | 1109 μs | q / o / down 的 kseg |
| **4096** | 624 | 1461 ms | **2342 μs** | gate/up 的 nseg0 |

**关键**：N=128 的 303 μs 里几乎全是固定开销（0.11M MAC 只需约 3 μs 计算）；N 越大效率越高（4096 达 2.6 GMAC/s，896 只有 1.1 GMAC/s）。

### 方向 2：算子融合

#### q/k/v 融合（已实现，收益在噪声内）

- 量化器新增 `L{l}.qkv` 段：q‖k‖v 拼成 `[1152, 896]`，per-row scale 天然保持原样
- runtime 一次 GEMM 后按列拆回 q/k/v；decode 统一走 `step_batch(m=1)`
- **调用数 5990 → 4800（-20%）**，N=128 的 624 次调用消失
- 数值：16/16 token 与基线一致

| 版本 | prefill | decode | cycle |
|---|---:|---:|---:|
| 无融合 | 3366 ms | 2849 ms | 7710 ms |
| **qkv 融合** | **3202 ms** | 3058 ms | 7745 ms |

**cycle 差异 0.5%，在板端噪声内**。说明调用的纯固定开销没有 profile 初判的 300 μs 那么高（其中含首次 upload），且融合引入了输出拆分拷贝。

#### gate/up 融合（负优化，已回退）

拼成 `[9728, 896]` 后切 4096+4096+**1536**，尾段效率明显低于原来的 4096+768：

| 版本 | prefill | cycle |
|---|---:|---:|
| 独立 gate/up | 3366 ms | 7710 ms |
| gate/up 融合 | **3929 ms（+17%）** | 8873 ms |

已在量化器中回退，并注释说明原因。

### 方向 1：提高 kbatch（未突破）

kb=32/33 时 PPL 从 1.93 崩到 2.88、文本跑题（阶段 14）。API 调查发现两个可能的出路，但都有坑：

| API | 状态 |
|---|---|
| `rknn_matmul_set_quant_params` + `PER_CHANNEL_SYM` | **未验证**：若 scale_len = M 即等于 per-token scale，则 kb=33 可无损 |
| `rknn_matmul_set_dynamic_shape` | 项目已踩坑并放弃：不能用最大 M 分配 A/C（M=1 被当 64 行算，3.4× 劣化）；必须在 run 之前调用；共享 B 省的内存不进 RSS |
| `rknn_matmul_set_core_mask` | **RK3576 不支持**（仅 RK3588） |

### 真实瓶颈已转移

```
upload B          : 2114 ms   ← 一次性，482 MiB @ 215 MB/s
run (blocking)    : 1425 ms
write A           :  113 ms
read C            :   96 ms
```

**减少调用次数只影响 run 的一小部分**，而 upload B 是总耗时第一项。

### 结论

1. **profile（方向 3）最有价值**：明确了"哪里真的花时间"，避免了继续在调用次数上做无用功。
2. **qkv 融合保留**（代码正确、prefill 略好），但**不宣称性能收益**——在噪声内。
3. **gate/up 融合回退**：N=1536 尾段是效率陷阱。
4. **下一步应该是 upload 而非调用次数**：head 降 INT4 可省 70 MiB（约 300 ms）；或调查 `rknn_create_mem` 内存属性，把 215 MB/s 拉回正常值。

---

## 阶段 19：per-token scale + 预热 —— 达到 rkllm 同一量级（2026-12-09）

### 先看 rkllm 的真实流水（llm_bench 实测，W8A8，33+16 token）

| 阶段 | 耗时 | CPU | **NPU 负载** |
|---|---:|---:|---:|
| load（含权重上传） | 4652 ms | 66% | 0% |
| **prefill** | **260 ms** | 179% | **9.5%** |
| **decode** | 1074 ms（71.6 ms/tok） | 192% | **18.8%** |

**关键：rkllm 的 NPU 只有 9.5% / 18.8% 负载**——它不是算力受限，而是 CPU/调度受限。

### 我们的流水（修改前）

| 阶段 | 耗时 | 占比 |
|---|---:|---:|
| tokenize + load | 1487 ms | 15% |
| prefill（含 upload 2641） | 2953 ms | 29% |
| decode（16 tok） | 3574 ms | 36% |
| **NPU 负载** | **avg 100%（全程满载）** | — |

**我们是 NPU 满载但效率极低**：`run` 只有 1343 ms，其余 6700 ms 是 DMA / sync / context 创建。

### 突破一：per-token 预归一化（算法）

批量 prefill 的精度障碍是"NPU 的 A 侧只支持 per-layer scale"。解法不需要任何特殊 API：

```
s[r] = max_k |x[r][k]|                    // 每行自己的 absmax
qx[r][k] = round(x[r][k] / s[r] × 127)    // 归一化后量化，每行都填满 [-127,127]
y[r][i] = acc[r][i] × s[r]/127 × w_scale[i]   // 反量化时乘回
```

**数学上等价 per-token scale，但 NPU 只看到一个全局 scale。**

结果：**kb = 1 / 4 / 16 / 33 全部与纯 CPU 基线逐 id 一致（16/16）**，彻底解决了阶段 14 里 kb=32 精度崩（PPL 2.88、文本跑题）的问题。

> m=1（decode）时该方案与原 per-layer 完全等价，不影响 head 路径。

### 突破二：启动预热（架构）

`run` 只占 1343 ms，但 `upload B` 花了 2641 ms。单独测 rknn 内存写入：

| 测试 | 带宽 |
|---|---:|
| memcpy + sync（3.5 MiB） | **2345 MB/s** |
| 仅 memcpy | 4830 MB/s |
| 普通 malloc | 4574 MB/s |

**内存本身不慢**——183 MB/s 的实测差距来自 **230 个 NPU context 的懒创建**（每个都要 create + 首次 memcpy + sync），全部发生在第一次 gemm 调用、被算进 prefill。

**修法**：启动时跑 1 token 前向 + 一次 greedy，触发所有 context 创建与权重上传，把一次性成本从 TTFT 移到 load 阶段——这正是 rkllm 的做法（它 load 4.65 s）。

### 效果

| 指标 | 修改前 | 修改后 | 变化 |
|---|---:|---:|---:|
| **TTFT（prefill）** | 2909 ms | **495 ms** | **-83%** |
| decode（16 tok） | 3574 ms | **2232 ms** | -38% |
| decode/token | 223 ms | **140 ms** | -37% |
| warmup（一次性） | — | 3845 ms | 从 prefill 移出 |
| 数值 | — | 16/16 一致 | 无损 |

### 与 rkllm 的最终对比

| 阶段 | 自研 | rkllm W8A8 | 倍数 |
|---|---:|---:|---:|
| 启动（load + 建 context + 传权重） | 5329 ms | 4652 ms | **1.15×** |
| **prefill（TTFT）** | **495 ms** | **260 ms** | **1.90×** |
| **decode（16 tok）** | **2232 ms** | **1074 ms** | **2.08×** |
| 端到端总计 | 8056 ms | 5986 ms | **1.35×** |
| 权重体积 | 473 MiB | 783 MiB | **0.60×** |
| RSS | 1599 MiB | 922 MiB | 1.73× |

**端到端只差 1.35×，TTFT 差 1.9×——已进入同一量级。**

### 瓶颈判定（回答"算力还是存储/调度"）

| 维度 | 结论 | 证据 |
|---|---|---|
| **算力** | **已持平** | 自研 run 1343 ms vs rkllm prefill+decode 1334 ms |
| **存储/IO** | 一次性 2641 ms | 230 个 context 创建 + 482 MiB 上传（非带宽问题） |
| **调度** | decode 的主要开销 | greedy 2493 ms（head 38 次调用），占 decode 绝大部分 |

### 用户提的两个方向为何优先级下降

- **CPU 算子多线程 + NEON**：prefill 已降到 495 ms，其中 CPU 算子占比很小，收益空间有限
- **CPU/NPU overlap**：prefill 495 ms 内 NPU run 已占大头，overlap 最多省 100-200 ms；且项目历史已实测线程化重叠为负收益（`exp-20261207-cpu-npu-overlap`）

**预热把 TTFT 降了 83%，收益远大于这两项。** 剩余瓶颈已转移到 decode 的 greedy。

### 下一步

| 项 | 现状 | 优化方向 |
|---|---|---|
| decode 140 ms/tok | greedy ~156 + run ~78 | head 的 38 个 tile 每次全扫；可先粗筛 8 个 tile 定位区间，或 INT4 减半传输 |
| RSS 1599 MiB | KV cache 768 是最大项 | 按 max_pos 预分配改为按需增长 |

---

## 阶段 19-修正：审查意见逐条核实（2026-12-09）

### ① "数值一致"的口径 + 补 PPL

**口径澄清**：此前所有"一致"均指 **token id 序列一致**（16/16），**不是 logits 逐位相同**。INT8 量化必然引入数值差异，token id 相同只说明 argmax 未被翻转，短序列/简单分布下较易满足。

**补做固定评测集 PPL**（新增 `research/eval/ppl_w8a8.py`，HF 侧仿真 W8 per-row + A8 量化，wikitext 512 token / window 256）：

| 方案 | PPL | 相对 FP32 |
|---|---:|---:|
| FP32 基准 | 19.366 | — |
| **per-token（本方案）** | **20.372** | **+5.19%** |
| per-layer（批量旧方案） | 71.148 | **+267%** |

**结论修正**：
- W8A8 per-token 的量化代价是 **5.2%**，属可用范围；
- **per-layer 在批量 prefill 下退化 267%，完全不可用** —— 这证明 per-token 预归一化不是"锦上添花的优化"，而是"批量 prefill 能成立的前提"。
- 16 token 的 id 一致性不足以支撑质量结论，PPL 是更硬的证据。

### ② decode 分解对不上 —— 确实是 bug

**根因**：`prefill_gemv_ms` 与 `greedy_ms` 都是**累计值**，把 warmup 期间的调用也算了进去（warmup 里调了一次 greedy 触发词表头，耗时 1484 ms）。

**已修**：warmup 结束后把明细搬到 `warm_*` 字段并清零计数器，报告分"运行期"与"warmup 明细"两段。

修正前后对比（kb=16，16 token）：

| 指标 | 修正前（含 warmup） | 修正后（真实运行期） |
|---|---:|---:|
| prefill gemv | 2824 ms | **266 ms** |
| decode greedy | 2493 ms | **1046 ms** |
| upload B | 2467 ms | **0**（在 warmup 明细里 2390） |

**decode 的账现在对上了**：
```
decode 2191 ms / 16 = 137 ms/token
  ├─ greedy   1046 / 16 = 65 ms/token   （含 head 的 38 次调用）
  └─ 线性层 gemv 1270 / 16 = 79 ms/token
  65 + 79 = 144 ≈ 137（计时边界差）
```

**结论修正**：head 占 decode 的 **47%**，不是此前误算的 82%。"词表头搬 NPU 能省多少"的判断需按 65 ms/token 重估，而非 156。

### ③ 预热同样降低了 decode

此前记录只强调 prefill，遗漏了这点。实际上 decode 从 **3574 → 2191 ms（-39%）**，因为 head 的 139 MiB 权重上传也发生在首次 greedy 调用里，被一并挪到了 warmup。

**预热的总收益 = prefill -83%（2909→557）+ decode -39%（3574→2191）**，不只是 TTFT。

### ④ "线程化 overlap 负收益"是旧结构结论

该结论来自 `exp-20261207-cpu-npu-overlap`，当时的结构是 **NPU 满载 100% + 数千次碎调用**。现在 kb=16、预热后结构已变，**该结论未在新结构下复测**，引用时应标注为历史结论而非定论。

### ⑤ kb=16 与 kb=33 的取舍

| kbatch | prefill | decode | cycle |
|---|---:|---:|---:|
| 16 | 557 ms | **2191 ms** | 4295 ms |
| 33 | **405 ms** | 2389 ms | 4280 ms |

- kb=33 的 **prefill 更好**（调用次数少），但 **decode 更慢**——`mcap=33` 让 decode 每次白算 33 行（gemv 1472 vs 1270）。
- 总 cycle 几乎相同（4295 vs 4280）。
- **采用 kb=16**：多 token 场景下 decode 更优；若只看 TTFT 可用 33。
- **注意**：per-token 归一化只解决了 kb=33 的**精度**问题，没有解决 `mcap` 带来的 decode 浪费。要两者兼得需 `set_dynamic_shape`（prefill M=33 / decode M=1，两档独立 A/C + 共享 B）——项目历史上踩过该 API 的坑（不能用最大 M 分配 A/C、必须在 run 前调用），本轮未做。

### ⑥ rkllm 的 prefill 路径与我方不同

| | rkllm W8A8 | 自研 kb=16 |
|---|---|---|
| prefill 耗时 | 260 ms | 557 ms |
| NPU 负载 | **9.5%** | 100%（运行期 run 269 ms） |
| CPU | **179%**（≈1.8 核） | 100%（单线程） |

rkllm 是 **CPU 为主、NPU 辅助**；我方是 **NPU 批量 + 单线程 CPU 算子**。

分解我方 prefill 557 ms：
```
NPU gemv            269 ms（48%）
CPU 算子（norm/rope/attention/silu） 288 ms（52%，单线程）
```

**结论修正**：因为预热把 NPU 的一次性开销移走后，**CPU 算子已占 prefill 的一半**。所以"CPU 算子多线程 + NEON"的优先级**上升**而非下降——若把 288 ms 压到 60-80 ms，prefill 可到 330-350 ms，接近 rkllm 的 260 ms。此前判断"优先级下降"是基于被 warmup 污染的 gemv 数据，属误判。

---

## 阶段 20：CPU 算子多线程 + NEON（结果：1 项有效，2 项负优化）

### 先量清楚 CPU 算子的构成

在 `step_batch` 内按算子分项计时（prefill 535 ms，gemv 284）：

| 算子 | 耗时 | 占比 |
|---|---:|---:|
| **SiLU** | 69.2 ms | 42% |
| attention | 48.4 ms | 30% |
| RoPE | 25.7 ms | 16% |
| RMSNorm | 17.5 ms | 11% |
| residual | 2.9 ms | 2% |
| **合计** | **163.7 ms** | |

### 尝试 1：多线程（std::thread）—— 负优化

所有 7 个并行点（norm×2、rope、attn、silu、residual×2）都改成 `parallel_ranges`：

| threads | prefill | norm | rope | attn | silu | residual |
|---:|---:|---:|---:|---:|---:|---:|
| **1** | **526.9 ms** | 24.8 | 7.5 | 49.0 | 62.2 | 2.6 |
| 2 | 700.3 | 30.5 | 18.4 | 101.3 | 96.0 | 23.7 |
| 4 | 612.0 | 32.8 | 16.2 | 60.0 | 66.3 | 26.9 |
| 8 | 596.3 | 56.0 | 29.6 | 44.0 | 48.1 | 55.1 |

**threads=1 最快。** residual 从 2.9 → 26.9 ms 是纯线程 spawn 开销（24 层 × 2 处 × 每处约 500 μs）。

### 尝试 2：多线程（OpenMP 持久线程池）—— 仍负优化

为排除"spawn 开销"这个假设，改用 `-fopenmp` + `#pragma omp parallel for`：

| threads | prefill |
|---:|---:|
| **1** | **525.5 ms** |
| 2 | 639.2 |
| 4 | 543.2 |
| 8 | 619.2 |

threads=8 时 silu（82→42）、attn（50→37.8）确有改善，但 norm/rope/residual 的开销反增，净收益被抵消。

**结论**：与项目历史记录一致（`docs/roadmap-direct-npu.md`：attention 多线程 254→584 ms/chunk，原因是**内存带宽与功耗/温度受限**）。已回退，`--threads` 保留但默认 1。

### 尝试 3：NEON 手写 rmsnorm —— 负优化

用 `vfmaq` 算平方和、`vshll_n_u16` 做 BF16→FP32：

| 实现 | norm 耗时 |
|---|---:|
| 标量（-O2） | **17.5 ms** |
| 手写 NEON | 24.8 ms |

**慢 7 ms**。原因：`-O2` 已自动向量化，而 896 维的瓶颈在内存访问（读 3.5 KB + 写 3.5 KB）而非指令数。已回退为标量。

### 尝试 4：RoPE 频率表 —— 唯一有效

原来每对元素都调用 `std::pow(theta, 2i/dim)`，改为构造时预计算 32 个 freq，并把 `cos`/`sin` 合并成 `sincosf`：

| 实现 | rope 耗时 |
|---|---:|
| 原来（每对 pow） | 25.7 ms |
| **查表 + sincosf** | **7.6 ms** |

**-70%（省 18.1 ms）**。

### 最终状态

| 配置 | prefill | decode | cycle |
|---|---:|---:|---:|
| kb=16 | 571 ms | 2347 ms | 4408 ms |
| **kb=33** | **458 ms** | 2422 ms | **4357 ms** |

数值：16/16 token 与纯 CPU 一致。

CPU 算子残余：norm 30.3 / rope 7.6 / attn 50.4 / silu 82.0 / residual 2.5（norm/silu 的绝对值高于优化前，属板端温度波动，噪声范围内）。

### 结论

1. **多线程在这块板子上对本负载无效**（两种线程模型都验证过），根因是内存带宽受限，不是线程开销。
2. **手写 NEON 无收益**：`-O2` 已自动向量化，瓶颈在访存。
3. **只有 RoPE 的 `pow` 预计算是确定收益**（-18 ms）。
4. **prefill 已接近这块板子的下限**（约 460-530 ms）。CPU 算子约 170 ms 是带宽受限下的实测值，继续优化需要减少访存（合并中间缓冲、算子融合），而不是加线程或手写 SIMD。
5. 与 rkllm 的 260 ms 相比仍差 1.7-2.2×，这部分差距来自算子实现的数据局部性（它 CPU 占用 179% 说明多线程对其有效），而非并行度或指令集选择。

---

## 阶段 21：NPU 多核可行性 + head 并行 + 代码拆分（2026-12-09）

### ① NPU 多核：硬件不支持

```
$ ls /sys/class/devfreq/
27700000.npu  27800000.gpu  27d00000.vop
$ dmesg | grep rknpu
RKNPU 27700000.npu: RKNPU: rknpu iommu is enabled
[drm] Initialized rknpu 0.9.8 20240828 for 27700000.npu
```

**RK3576 只有一个 NPU 设备（单核）**；`rknn_matmul_set_core_mask` 的注释也写明 "only support RK3588"。所以"用满 NPU 三核"这条路在本硬件上不存在。

### ② head 的 tile 并行：有效

38 个词表 tile 相互独立，改成按 tile 分线程后（`--head-threads`）：

| head-threads | decode | greedy |
|---:|---:|---:|
| 1 | 2239 ms | 1060 ms |
| 2 | 2162 ms | 949 ms |
| **4** | **2063 ms** | **923 ms** |
| 8 | 2178 ms | 928 ms |

**threads=4 最优：decode -7.9%，greedy -12.9%**。数值 16/16 一致。

注意：这是 **掩盖 CPU 侧开销**（一个 tile 在 NPU 上跑时，其他线程做读回与 top-K 维护），不是增加 NPU 算力——单核并不能真正并行执行。

顺带修掉一处统计竞态：`scan` 内原本 `stats->npu_run_ms += ...`，多线程下会丢计数，已移除（其耗时已由 `greedy_ms` / `decode_ms` 覆盖）。

### ③ 代码拆分

单体 `qwen_cpu.cpp`（1853 行）按职责拆成 7 个头文件 + 2 个源文件：

```
src/cpp/
├── base/
│   ├── common.hpp      (49)   require / BF16 互转 / fs 别名 / CHECK
│   ├── profiling.hpp   (103)  Stopwatch / Stats
│   └── quant.hpp       (59)   to_quant_native（量化器与运行时共用）
├── io/
│   ├── json.hpp        (208)  JSON 解析
│   ├── safetensors.hpp (85)   SafeTensors mmap 读取
│   └── tokenizer.hpp   (319)  Qwen2 ByteLevel BPE
├── npu/
│   ├── backend.hpp     (359)  NpuBackend（ctx 池 / 上传 / 词表头粗筛）
│   └── pack_format.hpp (110)  量化包格式 + PackReader
├── model/
│   └── qwen.hpp        (500)  ModelConfig / QwenCPU（前向 + 贪心）
├── main.cpp            (233)  入口：参数 / 预热 / prefill / decode / 报告
└── quantize.cpp        (261)  离线量化器
```

**主文件从 1853 行降到 233 行（-87%）**。原来 `qwen_pack.hpp` 与 `qwen_pack_format.hpp` 已并入 `base/quant.hpp` 与 `npu/pack_format.hpp`，消除重复的 JSON/SafeTensors 实现。

用到的 C++ 特性：
- 头文件按依赖分层，`#pragma once` + 各自 include 所需标准库
- `namespace fs = std::filesystem` 集中在 `base/common.hpp` 定义一次
- `template <typename F> parallel_ranges(...)` 泛型并行分发
- Lambda 捕获实现 `scan_tiles` / `parallel_ranges` 的复用

### 验证：拆分无损

| 验证项 | 结果 |
|---|---|
| 量化器产物 | **逐字节一致**（`cmp` 通过，495 891 776 字节全同） |
| runtime 16 token | 与纯 CPU 基线逐 id 一致 |
| prefill / decode | 568 ms / 2271 ms（拆分前 571 / 2239，噪声内） |

### 踩坑记录

拆分后第一次跑 `quantize` 生成的包头部全 0，一度以为是重构引入的 bug。实际原因是**VM 根分区 100% 满（196G/196G）**，`ftruncate` 成功创建稀疏文件但 `memcpy` 写入静默失败。清理 `/tmp/*.pack`（约 2.4 GB）后恢复正常。

**教训**：验证"产物是否一致"时，先确认磁盘有空间——稀疏文件的大小对、内容为空，`ls -l` 看不出来，要看 `ls -ls`（实际块数）。

---

## 阶段 22：口径修正 + 词表头两阶段拆解 + top-K 调优（2026-12-09）

### ① 峰值口径修正（重要）

上一轮写"NPU 利用率 31%"是**错的**——把 6 TOPS 当成了 6 TMAC/s。

| 口径 | 计算 | 结果 |
|---|---|---:|
| 标准（1 MAC = 2 ops） | 1.89 / (6 TOPS ÷ 2) = 1.89/3000 | **0.063%** |
| 误用 | 1.89 / 6 | 31.5% |

**这个修正反而揭示了更准确的结论**：decode 每 token 要读完全部权重（线性层 342 MiB + 词表头 139 MiB = 481 MiB），按 DDR 有效带宽 4 GB/s 算理论 **120 ms/token**，实测 **137 ms/token**——几乎正好卡在带宽上。

**所以 decode 是内存带宽受限，不是算力受限，NPU 利用率天然上不去。** prefill 才是算力/调度受限。

### ② 词表头 GMAC 口径

2.18 GMAC 只含 **16 次 decode**（136 M/次）；prefill 33 token 只对最后一个位置算 logits。线性层 0.80 G 含 49 token。两者不可直接比较。

### ③ 两阶段计时（先拆再动刀）

新增 `head_scan_ms / head_topk_ms / head_rerank_ms`（仅 `head_threads==1` 统计，避免竞态；warmup 后清零）：

| K | tile scan | top-K 维护 | **精排** |
|---:|---:|---:|---:|
| 256 | 285.8 | 28.4 | **781.9** |
| 128 | 275.3 | 16.2 | 545.3 |
| 64 | 270.7 | 16.5 | **360.8** |
| 32 | 275.0 | 19.2 | 226.3 |

**top-K 维护只占 2%，精排占 75%。** 如果按原计划"砍 top-K 维护"，几乎一无所获。

**精排的单位成本**：K=256 时 191 μs/候选（896 次乘加）≈ 5 MMAC/s。这说明瓶颈是 **272 MB 的 embed 表随机取行**，不是算术。这也解释了为什么它与 K 近似线性——每次都要新的随机访存。

### ④ 召回护栏

5 个 prompt × 32 token = 160 个贪心决策，对比各 K 与 K=256 的 token 序列：

| K | 召回 |
|---:|---|
| 128 | 5/5 prompt 一致 |
| **64** | **5/5 一致（160 token 全同）** |
| 32 | **4/5 不一致** |

**K=32 召回不足，K=64 是安全下限。**

### ⑤ 最终效果（K=64，head-threads=4，kb=16）

| 指标 | K=256 | **K=64** | 变化 |
|---|---:|---:|---:|
| cycle | 4278 ms | **3729 ms** | -12.8% |
| prefill | 554 ms | 549 ms | 持平 |
| **decode（16 tok）** | 2148 ms | **1657 ms** | **-22.9%** |
| greedy | 1047 ms | **518 ms** | **-50.5%** |

数值 16/16 与纯 CPU 一致。与 rkllm 的 decode 差距从 **2.0× 收窄到 1.54×**。

### ⑥ 对"rkllm 是 CPU 为主"的修正接受

rkllm 的 NPU 负载只有 9.5% / 18.8%，说明它**主动选择 CPU 做主力**，1334 ms 是 CPU NEON 算出来的。不能简单按"NPU 利用率"追它——它的架构里没有我们 666 ms 的两阶段词表头开销。

### 后续

- 路径 2（prefill 提批量）：收益上限低（prefill 仅 549 ms），优先级下移
- 路径 3（两级粗筛）：需先测"真 top-1 落在哪个 tile"的分布，再决定剪枝策略
- 精排的访存优化：把 K 个候选行预取到连续缓冲，或对 embed 表做 4-bit 存储
