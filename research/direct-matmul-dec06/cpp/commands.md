# C++ 迁移实验命令

2026-12-06。从 Windows PowerShell 执行；ssh 后的命令在所标环境，VM 内的 root@192.168.31.153 是 BOARD。含探查和失败尝试（含首次依赖下载、旧 Python 无 removesuffix、格式化工具镜像超时）。源码编辑为补丁，不是 shell 命令。模型和编译产物不入 Git。

### 1. WIN

```powershell
git status --short --branch
```

### 2. WIN

```powershell
rg --files -g AGENTS.md -g '*tokeniz*' -g '*json.hpp' -g '*matmul*' -g '*qwen*' -g 'Makefile'
```

### 3. WIN

```powershell
Get-Content research/qwen-direct-matmul/export.py
```

### 4. WIN

```powershell
Get-Content research/qwen-direct-matmul/run.py
```

### 5. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 vm-ai 'ls -d /usr/include/nlohmann /usr/include/boost/property_tree /usr/include/pcre2.h /usr/include/unicode /usr/aarch64-linux-gnu/include/pcre2.h; ls /usr/aarch64-linux-gnu/lib/libpcre*; df -h /home; command -v aarch64-linux-gnu-g++'
```

### 6. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'df -h /userdata; ls /usr/lib/libpcre2-8* /usr/lib/libicuuc* /usr/lib/libjson-c* /usr/lib/libstdc++*; ls /userdata/ai-infra/research/direct-matmul-dec06'
```

### 7. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
@'
import json,pathlib
p=pathlib.Path('/home/tronlong/Desktop/AI Infra/models/Qwen2.5-0.5B-Instruct')
j=json.loads((p/'tokenizer.json').read_text());print({k:v for k,v in j.items() if k not in ('model','added_tokens')});print(j['added_tokens'][:4]);print(j['model']['merges'][:6]);print(list(j['model']))
print(json.loads((p/'tokenizer_config.json').read_text())['chat_template'])
'@ | ssh vm-ai 'python3 -'
```

### 8. WIN → BOARD

```powershell
ssh rk3576 'ls /usr/lib/libglib-2.0.so* /usr/include/glib-2.0/glib.h /usr/lib/libutf8proc*; ls -d /usr/include/*json*'
```

### 9. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'pkg-config --cflags --libs glib-2.0; apt-cache policy nlohmann-json3-dev; ls /usr/bin/clang-format*; ls /usr/include/Imath/half.h'
```

### 10. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'mkdir -p ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp/deps && cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp/deps && apt download nlohmann-json3-dev && dpkg-deb -x nlohmann-json3-dev*.deb . && scp root@192.168.31.153:/usr/lib/libglib-2.0.so.0.7600.1 libglib-2.0.so'
```

### 11. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
@'
import struct,json,collections,pathlib
p=pathlib.Path('/home/tronlong/Desktop/AI Infra/models/Qwen2.5-0.5B-Instruct')
with open(p/'model.safetensors','rb') as f:
 j=json.loads(f.read(struct.unpack('<Q',f.read(8))[0])); print(collections.Counter(v['dtype'] for k,v in j.items() if k!='__metadata__'))
import hashlib
t=json.loads((p/'tokenizer_config.json').read_text())['chat_template']; print(hashlib.sha256(t.encode()).hexdigest())
'@ | ssh vm-ai 'python3 -'
```

### 12. WIN ↔ 命令中指定的 SSH 主机

```powershell
scp research/qwen-direct-matmul/cpp/model.hpp research/qwen-direct-matmul/cpp/export.cpp "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/"
```

### 13. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && g++ -O2 -std=c++17 -Wall -Wextra -Werror -Ideps/usr/include export.cpp -o qwen-export && ./qwen-export ../../../models/Qwen2.5-0.5B-Instruct pkg && ./qwen-export ../../../models/Qwen2.5-0.5B-Instruct pkg75 0.75 && ssh root@192.168.31.153 mkdir -p /userdata/ai-infra/research/direct-matmul-dec06/cpp && tar cf - pkg pkg75 | ssh root@192.168.31.153 tar xf - -C /userdata/ai-infra/research/direct-matmul-dec06/cpp'
```

### 14. WIN

```powershell
Get-Content research/qwen-direct-matmul/bridge.c
```

### 15. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'ls /usr/share/cmake*/Modules/FindPkgConfig.cmake; grep G_REGEX_MATCH_DEFAULT /usr/include/glib-2.0/glib/gregex.h; apt-cache show libglib2.0-dev | grep Filename | head -1'
```

### 16. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && wget -q --timeout=8 -O deps/glib-arm64.deb "https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/$(apt-cache show libglib2.0-dev | sed -n \"s/^Filename: //p\" | head -1 | sed s/amd64/arm64/)"'
```

### 17. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && wget -q --timeout=10 -O deps/glib-arm64.deb https://mirrors.tuna.tsinghua.edu.cn/ubuntu-ports/pool/main/g/glib2.0/libglib2.0-dev_2.72.4-0ubuntu2.11_arm64.deb && dpkg-deb -x deps/glib-arm64.deb deps/arm'
```

### 18. WIN ↔ 命令中指定的 SSH 主机

```powershell
scp research/qwen-direct-matmul/cpp/main.cpp research/qwen-direct-matmul/cpp/decoder.cpp research/qwen-direct-matmul/cpp/decoder.hpp research/qwen-direct-matmul/cpp/matmul.cpp research/qwen-direct-matmul/cpp/matmul.hpp research/qwen-direct-matmul/cpp/tokenizer.cpp research/qwen-direct-matmul/cpp/tokenizer.hpp research/qwen-direct-matmul/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/"
```

### 19. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && make -j2 && scp qwen-run root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/cpp/'
```

### 20. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
@'
import json
from pathlib import Path
import numpy as np
for pkg in ('pkg','pkg75'):
    a=Path(pkg); b=Path('..')/pkg; m=json.loads((b/'manifest.json').read_text()); blocks=0; codes=0
    for key,(n,k,tiles) in m['linears'].items():
        base=key.removesuffix('.weight'); codes+=n*k
        assert (a/(base+'.scale')).read_bytes()==np.load(b/(key+'.scale.npy')).tobytes()
        for i,j,nt,kt,name in tiles:
            assert (a/f'{base}.{i}.{j}.w4').read_bytes()==np.load(b/name).tobytes()
            blocks+=1
    print(pkg,'exact: blocks',blocks,'projections',len(m['linears']),'int4 codes',codes)
'@ | ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -'
```

### 21. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
@'
import json
from pathlib import Path
import numpy as np
for pkg in ('pkg','pkg75'):
    a=Path(pkg); b=Path('..')/pkg; m=json.loads((b/'manifest.json').read_text()); blocks=0; codes=0
    for key,(n,k,tiles) in m['linears'].items():
        base=key[:-len('.weight')]; codes+=n*k
        assert (a/(base+'.scale')).read_bytes()==np.load(b/(key+'.scale.npy')).tobytes()
        for i,j,nt,kt,name in tiles:
            assert (a/f'{base}.{i}.{j}.w4').read_bytes()==np.load(b/name).tobytes()
            blocks+=1
    print(pkg,'exact: blocks',blocks,'projections',len(m['linears']),'int4 codes',codes)
'@ | ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -'
```

### 22. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-run check pkg --out check.json && ./qwen-run check pkg75 --out check75.json && ./qwen-run tokenize pkg --prompt 你好'
```

### 23. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-run generate pkg --prompt 你好 --steps 6 --out chat.json --dump chat && ./qwen-run generate pkg --prompt 你好 --kv int8 --steps 6 --out kv8.json --dump kv8 && ./qwen-run generate pkg75 --prompt 你好 --steps 6 --out clip75.json --dump clip75'
```

### 24. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
@'
import json,subprocess
from transformers import AutoTokenizer
hf=AutoTokenizer.from_pretrained('../../../models/Qwen2.5-0.5B-Instruct',local_files_only=True)
texts=['', ' ', 'hello', '  a\r\n9', "We'll test BPE!!!", 'e\u0301', '\u4f60\u597d', '\U0001f30d', '<|im_start|>user', '<tool_call>', '\u5317\u4eacAI2026', '\u041f\u0440\u0438\u0432\u0435\u0442','\u0627\u0644\u0633\u0644\u0627\u0645','\n\n\t', '\uac00\u1100\u1161', 'code(x=3.14);']
for raw in (True,False):
    res=json.loads(subprocess.check_output(['ssh','root@192.168.31.153','cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-run tokenize-batch pkg'+(' --raw' if raw else '')],input=json.dumps(texts).encode()))
    for s,a in zip(texts,res):
        ref=hf.encode(s,add_special_tokens=False) if raw else hf.apply_chat_template([{'role':'user','content':s}],add_generation_prompt=True)
        assert a['ids']==ref,(s,a['ids'],ref)
        assert a['decoded']==hf.decode(ref,skip_special_tokens=True,clean_up_tokenization_spaces=False)
    print('raw' if raw else 'chat',len(res),'exact IDs and decode')
'@ | ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -'
```

### 25. WIN

```powershell
Get-Command clang-format -ErrorAction SilentlyContinue | Select-Object Source
```

### 26. WIN ↔ 命令中指定的 SSH 主机

```powershell
scp research/qwen-direct-matmul/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/"
```

### 27. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && make qwen-board-cpu && scp qwen-board-cpu root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/cpp/ && ssh root@192.168.31.153 "cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-board-cpu generate pkg --prompt 你好 --steps 6 --out cpu.json --dump cpu"'
```

### 28. WIN

```powershell
python -m pip install --disable-pip-version-check --target "$env:TEMP/qwen-cpp-format19" clang-format==19.1.7
```

### 29. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && for i in 0 1 2 3 4 5; do cmp chat.step$i.npy cpu.step$i.npy || exit 1; done && sha256sum chat.step*.npy'
```

### 30. WIN

```powershell
python -m pip install --disable-pip-version-check --retries 0 --timeout 5 --index-url https://pypi.org/simple --target "$env:TEMP/qwen-clang-format" clang-format==19.1.7
```

### 31. WIN

```powershell
$fmt=(Get-ChildItem -Path "$env:TEMP/qwen-clang-format/clang_format" -Filter clang-format.exe -Recurse | Select-Object -First 1).FullName
if (!$fmt) {throw 'formatter not found'}
$paths=(Get-ChildItem -Path 'research/qwen-direct-matmul/cpp/*' -Include '*.cpp','*.hpp').FullName
& $fmt -i $paths
```

### 32. WIN ↔ 命令中指定的 SSH 主机

```powershell
scp research/qwen-direct-matmul/cpp/main.cpp research/qwen-direct-matmul/cpp/decoder.cpp research/qwen-direct-matmul/cpp/decoder.hpp research/qwen-direct-matmul/cpp/matmul.cpp research/qwen-direct-matmul/cpp/matmul.hpp research/qwen-direct-matmul/cpp/tokenizer.cpp research/qwen-direct-matmul/cpp/tokenizer.hpp research/qwen-direct-matmul/cpp/model.hpp research/qwen-direct-matmul/cpp/export.cpp research/qwen-direct-matmul/cpp/fp16_check.cpp research/qwen-direct-matmul/cpp/Makefile "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/"
```

### 33. WIN → VM（嵌套 SSH/SCP 到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06/cpp && make -j3 all qwen-board-cpu && ./qwen-export --fp16-fixture ../../../models/Qwen2.5-0.5B-Instruct k-proj.bf16 && scp qwen-run qwen-board-cpu qwen-fp16 k-proj.bf16 root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/cpp/'
```

### 34. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-fp16 k-proj.bf16 && ./qwen-run check pkg && ./qwen-run generate pkg --prompt 你好 --steps 6 --dump final && for i in 0 1 2 3 4 5; do cmp final.step$i.npy cpu.step$i.npy || exit 1; done'
```

### 35. WIN

```powershell
New-Item -ItemType Directory -Force -Path 'research/qwen-direct-matmul/cpp/build-local','research/qwen-direct-matmul/cpp/evidence' | Select-Object Name
```

### 36. WIN ↔ 命令中指定的 SSH 主机

```powershell
scp rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/check.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/check75.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/chat.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/clip75.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/kv8.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/cpp/cpu.json research/qwen-direct-matmul/cpp/evidence/
```

### 37. WIN ↔ 命令中指定的 SSH 主机

```powershell
scp "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp/qwen-*" research/qwen-direct-matmul/cpp/build-local/
```

### 38. WIN

```powershell
git add -- research/qwen-direct-matmul/README.md research/qwen-direct-matmul/cpp
```

### 39. WIN

```powershell
git diff --cached --check
```

### 40. WIN

```powershell
git diff --cached --stat
```

### 41. WIN

```powershell
git commit -m "Port Qwen W4A8 exporter, tokenizer and RK3576 decoder to C++17"
```

### 42. WIN

```powershell
git push origin experiment/qwen-direct-matmul-dec06
```

### 43. WIN

```powershell
git status --short --branch
```

---

## K. P11：CPU 准备 / NPU 计算重叠（2026-12-07，exp/cpu-npu-overlap）

> 目标：检查 `rknn_matmul_run` 同步调用期间 CPU 是否空转，尝试让 CPU 在等 NPU 时构建下一条命令。
> 结论：**负收益，已回退**。完整数字见 `results/exp-20261207-cpu-npu-overlap.json`。

### K1. WIN — 建分支与基线

```bash
git checkout -b exp/cpu-npu-overlap
bash scripts/sync/sync_direct_npu.sh push
bash scripts/sync/sync_direct_npu.sh build
bash scripts/sync/sync_direct_npu.sh deploy
scp tools/bench_external.py rk3576:/tmp/bench_external.py
```

板端基线（旧二进制，P9 时期；仅作历史对照）：

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && QWEN_PROFILE=1 ./qwen-run generate pkg9 --prompt "请用五句话介绍边缘计算" --kv fp32 --steps 6'
```

输出摘录：

```
[profile] steps=5 per-step(ms): norm=0.44 qkv=9.67 attn=5.79 o_proj=3.97 mlp=27.53 head=20.15
[prefill] chunks=1 tokens=36 per-chunk(ms): norm=4.61 qkv=41.88 rope=8.50 attn=52.72 o_proj=19.39 mlp=278.50 (其中 silu 94.42) => 11.27 ms/token
```

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && python3 /tmp/bench_external.py --repeats 1,6,12 -- ./qwen-run generate pkg9 --prompt "请用五句话介绍边缘计算" --kv fp32 --steps {n}'
```

输出：`TTFT 702.8 ms / decode 13.61 tok/s / RSS 626 MiB / NPU 700 MHz 0-4%`。
注意：`--repeats 1,6,26` 会因第 14 个 token 触发 EOS 而虚高 decode（26.98 tok/s），已弃用。

### K2. WIN/VM — E1 每 tile 一个工作线程

改 `matmul.hpp/.cpp`：`Backend` 增加工作线程与 FIFO；`m>1` 时主线程只写 A 并入队，
工作线程执行 sync A / `rknn_matmul_run` / sync C / int32 累加；
`Fused::forward`、`Linear::forward_batch` 在回乘 scale 前 `flush()`。开关 `QWEN_OVERLAP=1`。

首轮编译失败与修复：

```bash
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp" && make -j1 qwen-run 2>&1 | head -40'
# decoder.cpp:330: error: variable 'project' set but not used [-Werror=unused-but-set-variable]
# -> 删除该无用 lambda
ssh vm-ai 'cd "/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/cpp" && make -j1 qwen-cpu 2>&1 | head -40'
# matmul.hpp:51: error: '__fp16' does not name a type（x86 g++）
# -> QWEN_CPU 构建下屏蔽 multiply_f16 声明与定义
```

`bash scripts/sync/sync_direct_npu.sh deploy` 因 VM 无 `pkg/pkg75` 目录导致 `du` 返回 1 而中断
→ 脚本中该条 `du ... || true`。

自检与 A/B：

```bash
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && ./qwen-run check pkg9 --out /tmp/check_overlap.json'
# {"exact_projections":168,"exact_values":304128,"tile_calls":192}

for v in 0 1; do
  ssh rk3576 "cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && QWEN_OVERLAP=$v python3 /tmp/bench_external.py --repeats 1,6,12 -- ./qwen-run generate pkg9 --prompt '请用五句话介绍边缘计算' --kv fp32 --steps {n}"
done
```

输出（QWEN_OVERLAP=0 → 1）：`TTFT 584.9 → 670.4 ms`；`decode 17.03 → 16.75 tok/s`；
`每 token 58.73 → 59.68 ms`；RSS 622 → 622 MiB；文本逐字一致。**负收益。**

### K3. E2 合并通知（每算子只唤醒一次）

```bash
# enqueue(): wake = queue.empty(); 仅 wake 时 notify_one()
# 重新 push/build/deploy + check 后，交替 A/B 两轮：
for v in 0 1 0 1; do
  ssh rk3576 "cd /userdata/ai-infra/research/direct-matmul-dec06/cpp && QWEN_OVERLAP=$v python3 /tmp/bench_external.py --repeats 1,6,12 -- ./qwen-run generate pkg9 --prompt '请用五句话介绍边缘计算' --kv fp32 --steps {n}"
done
```

输出摘录：

```
第1轮 sync:   steps=1 prog=0.578s  steps=6 prog=0.866s  steps=12 prog=1.325s  TTFT 578.1 ms  decode 14.73 tok/s
第1轮 overlap:steps=1 prog=0.679s  steps=6 prog=0.972s  steps=12 prog=1.380s  TTFT 679.4 ms  decode 15.71 tok/s
第2轮 sync:   steps=1 prog=0.580s  steps=6 prog=0.870s  steps=12 prog=1.260s  TTFT 580.1 ms  decode 16.17 tok/s
第2轮 overlap:steps=1 prog=0.672s  steps=6 prog=1.010s  steps=12 prog=1.319s  TTFT 672.2 ms  decode 17.02 tok/s
```

两轮 TTFT 稳定倒退 92–101 ms → 开销不来自通知频率，而在跨线程执行 RKNN 调用本身。

### K4. 结论与回退

方向性判断：NPU 负载 0–3%，CPU 标量 attention 52.7 ms/chunk + SiLU 94.4 ms/chunk 合计
占 prefill 36%；**是 NPU 在等 CPU，不是 CPU 在等 NPU**。每层算子间为严格数据依赖，
没有可安全并行的独立算子；理论可隐藏的 NPU 时间约 7%，实测线程开销 15–17%。
回退线程化路径，保留三项编译/部署修复。
