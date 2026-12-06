# Qwen notebook 复跑记录（2026-12-06）

Windows：在 research/direct-matmul-dec06/cpp 执行。vm-ai 是 Linux VM。没有运行开发板命令。原生 Jupyter 也可使用能读取权重的 Python 内核执行 Run All；此次 VM 用 execute_notebook.py 在同一 Python 命名空间依次执行所有代码格并回填 stdout。

```powershell
python build_walkthrough_notebook.py
scp qwen_w4a8_end_to_end_walkthrough.ipynb "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/"
scp execute_notebook.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/"
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp" && HF_HUB_OFFLINE=1 PYTHONIOENCODING=utf-8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -u execute_notebook.py'
scp "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/qwen_w4a8_end_to_end_walkthrough.executed.ipynb" qwen_w4a8_end_to_end_walkthrough.executed.ipynb
```

初次试跑发现 INT4 低半字节未屏蔽以及 Python 3.8 不支持联合类型注解；修正后两个 K 块求和断言、打包还原断言、融合 QKV 与逐行投影对照均通过。示例输出：30 个输入、生成 [108386, 3837]，INT8 KV 在 decode 后为 202368 字节。
