# AI Infra 岗位面经

这份面经面向 C++、嵌入式、Linux 和端侧模型推理岗位。每道题都按问题、清晰回答、项目联系和追问组织，适合先理解概念，再结合 RK3576 项目复述。

也可以直接打开[单文件 HTML 版](ai-infra-interview-v2.html)，支持离线搜索、章节导航、锚点跳转和打印。

如果需要先把项目讲清楚，再进入八股题，建议先读[从 RKLLM 约束到自定义端侧推理框架](project-deep-dive.md)。这份文档按“动机 → Qwen 结构 → HF 到 Pack → 数据流 → 调度 → 实测取舍”展开，包含可直接复述的两分钟项目介绍和源码阅读顺序。

需要快速准备项目开场时，可以先看[项目工作摘要](project-story.md)。

## 四条学习主线

|章节|内容|建议关注|
|---|---|---|
|[C++ 核心](ai-infra-interview-v2-cpp.md)|生命周期、RAII、容器、并发、内存模型、性能|能否安全管理 NPU 资源和多线程缓冲区|
|[嵌入式系统](ai-infra-interview-v2-embedded.md)|ARM 启动、设备树、交叉编译、DMA、NEON、调试|能否解释 CPU、内存、驱动和设备如何协作|
|[Linux 与系统](ai-infra-interview-v2-linux.md)|进程线程、调度、虚拟内存、I/O、网络、故障定位|能否用系统接口证明瓶颈在哪里|
|[模型推理与 AI Infra](ai-infra-interview-v2-inference.md)|HF 权重、Transformer、量化、Attention、KV、NPU、指标|能否把数学、代码和板测数据连起来|

## 面试现场命令

- [跨三端的可运行命令卡](ai-infra-interview-v2-runnable-commands.md) 覆盖 Git、模型结构、Safetensors、NumPy 参考、交叉编译、Pack 校验、推理采集和系统调用诊断。
- [RK3576 板端命令卡](ai-infra-interview-v2-runnable-board.md) 覆盖 CPU、线程、RSS、缺页、NPU、磁盘、网络和 capture.py。

每张命令卡都写明运行环境、预期输出、面试解释和注意事项。没有开发板时先完成 Windows 与 VM 部分，板端命令保持只读或使用新的输出文件名。

Linux 调试命令的完整项目化说明见 [Linux 调试指令与项目实践](linux-debug-commands-project.md)。

## 推荐复习顺序

1. 先读 C++ 的 RAII、移动语义、内存模型和条件变量。
2. 再读嵌入式的交叉编译、DMA 一致性、MMIO 和 NEON。
3. 用 Linux 章节掌握 `/proc`、`mmap`、缺页、`strace`、`futex` 和 `epoll`。
4. 最后读推理章节，把 M、K、N、W8A8、GQA、KV Cache 和 TTFT、TPOT 串起来。
5. 用项目联系部分练习两分钟项目介绍，再用追问部分模拟面试官继续深挖。

## 回答项目问题的统一模板

1. 先定义概念和边界。
2. 给出一个具体形状、公式或数据流。
3. 指向项目中的源码、日志或实验。
4. 说明结果的测试条件。
5. 主动说出没有完成的部分和下一步验证方案。

## 项目事实边界

本项目已经完成 HF 权重读取、自定义 INT8 Pack、RKNN MatMul 接入、CPU 与双核 NPU 调度、原生 KV 复用和 Linux 侧性能采集。底层 NPU 驱动、固件和 RKLLM 内部转换器仍由厂商提供。多请求前缀共享、任意 HF 架构适配和完整工业服务化属于后续工作。

## 相关资料

- [RK3576 端侧推理实验手册](rk3576-lab/)
- [RK3576 端侧推理实验手册 HTML](rk3576-lab.html)
- [原有交互式面试手册](ai-infra-interview.html)
- [完整项目终端记录](rk3576-lab-commands.md)
