# 终端命令记录

日期：2026-12-06。工作树 qwen-matmul-proof；vm-ai 为 Linux VM，rk3576 / VM 侧 root@192.168.31.153 为开发板。含调试失败记录（初始布局对拍失败、引号错误、板上没有 ldd）；最终可复现顺序见 README。Git 工作树通过桌面工具从 HEAD 建立，编辑使用补丁，不是终端命令。

### 1. WIN

```powershell
git status --short --branch
```

### 2. WIN

```powershell
rg -n "ssh |toolchain|gcc|/opt/|/root/|aarch64-.*g\+\+|board-ai" docs scripts -g "!*log*"
```

### 3. WIN → BOARD

```powershell
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 "df -h /userdata; free -m; ls /userdata/ai-infra; uname -m; ls /usr/lib/librknnrt.so"
```

### 4. WIN

```powershell
Get-Content -LiteralPath "third_party/rknn/include/rknn_matmul_api.h" | Select-Object -First 221
```

### 5. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh -o BatchMode=yes vm-ai 'ls -lh ~/Desktop/AI\ Infra/models/Qwen2.5-0.5B-Instruct; df -h /home; free -m; ls -lh ~/Desktop/AI\ Infra/third_party/rknn/lib/aarch64; command -v aarch64-linux-gnu-gcc'
```

### 6. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh -o BatchMode=yes vm-ai 'ssh -o BatchMode=yes -o ConnectTimeout=3 root@192.168.31.153 hostname'
```

### 7. WIN

```powershell
git switch -c experiment/qwen-direct-matmul-dec06
```

### 8. WIN

```powershell
Get-Content 'third_party/rknn/include/rknn_matmul_api.h' | Select-Object -Skip 290 -First 135
```

### 9. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'mkdir -p ~/Desktop/AI\ Infra/research/direct-matmul-dec06'
```

### 10. WIN → BOARD

```powershell
ssh rk3576 'mkdir -p /userdata/ai-infra/research/direct-matmul-dec06'
```

### 11. WIN ↔ 对应 SSH 主机

```powershell
scp research/qwen-direct-matmul/bridge.c research/qwen-direct-matmul/native.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/"
```

### 12. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Werror -shared -fPIC -I../../third_party/rknn/include bridge.c -L../../third_party/rknn/lib/aarch64 -lrknnrt -o bridge.so && scp bridge.so native.py root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/'
```

### 13. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && python3 native.py'
```

### 14. WIN → BOARD

```powershell
@'
import numpy as np
from native import NPU
r=np.random.default_rng(1)
q=r.integers(-7,8,(128,896),dtype=np.int8)
x=r.integers(-127,128,896,dtype=np.int8)
ref=q.astype(np.int32) @ x
for sn in [8,16,32,64]:
    for sk in [16,32,64,128]:
        l=q.reshape(128//sn,sn,896//sk,sk).transpose(0,2,1,3).ravel().view(np.uint8)
        p=NPU(896,128,(l[::2]&15)|(l[1::2]<<4))
        y=p(x)
        p.close()
        print(sn,sk,int(abs(y-ref).max()), flush=True)
'@ | ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && python3 -'
```

### 15. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && cat ../../models/Qwen2.5-0.5B-Instruct/config.json'
```

### 16. WIN ↔ 对应 SSH 主机

```powershell
scp research/qwen-direct-matmul/bridge.c research/qwen-direct-matmul/native.py research/qwen-direct-matmul/export.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/"
```

### 17. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && OMP_NUM_THREADS=2 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python export.py ../../models/Qwen2.5-0.5B-Instruct pkg && tar cf - pkg | ssh root@192.168.31.153 tar xf - -C /userdata/ai-infra/research/direct-matmul-dec06'
```

### 18. WIN ↔ 对应 SSH 主机

```powershell
scp research/qwen-direct-matmul/run.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/"
```

### 19. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Werror -shared -fPIC -I../../third_party/rknn/include bridge.c -L../../third_party/rknn/lib/aarch64 -lrknnrt -o bridge.so && scp bridge.so native.py run.py root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/'
```

### 20. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && python3 native.py && OPENBLAS_NUM_THREADS=1 python3 run.py pkg --test --out probes.json'
```

### 21. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && OPENBLAS_NUM_THREADS=1 python3 run.py pkg --steps 6 --out chat.json'
```

### 22. WIN → BOARD

```powershell
@'
import importlib.util
for name in ["tokenizers","regex","jinja2","transformers"]:
    print(name, bool(importlib.util.find_spec(name)))
'@ | ssh rk3576 'python3 -'
```

### 23. WIN

```powershell
(Invoke-RestMethod 'https://pypi.org/pypi/tokenizers/0.20.1/json').urls | Where-Object { $_.filename -match 'aarch64' -and $_.filename -match 'manylinux' -and $_.filename -match 'cp311|abi3' } | Select-Object filename,url | Format-List
```

### 24. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -m pip download tokenizers==0.20.1 --no-deps --only-binary=:all: --platform manylinux2014_aarch64 --python-version 3.11 --implementation cp --abi cp311 -d wheels --index-url https://pypi.org/simple --retries 0 --timeout 6 && scp wheels/*.whl ../../models/Qwen2.5-0.5B-Instruct/tokenizer.json root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/'
```

### 25. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && python3 -m zipfile -e tokenizers-0.20.1-cp311-cp311-manylinux_2_17_aarch64.manylinux2014_aarch64.whl vendor && PYTHONPATH=vendor python3 -c "from tokenizers import Tokenizer; print(Tokenizer.from_file(\"tokenizer.json\").encode(\"hello\").ids)"'
```

### 26. WIN ↔ 对应 SSH 主机

```powershell
scp research/qwen-direct-matmul/export.py research/qwen-direct-matmul/run.py research/qwen-direct-matmul/reference.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/"
```

### 27. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && cp ../../models/Qwen2.5-0.5B-Instruct/tokenizer*.json pkg/ && scp pkg/tokenizer*.json root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/pkg/ && scp run.py root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/'
```

### 28. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && OMP_NUM_THREADS=2 /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python export.py ../../models/Qwen2.5-0.5B-Instruct pkg75 --clip 0.75 && tar cf - pkg75 | ssh root@192.168.31.153 tar xf - -C /userdata/ai-infra/research/direct-matmul-dec06'
```

### 29. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && OPENBLAS_NUM_THREADS=1 python3 run.py pkg75 --test --out probes75.json && PYTHONPATH=vendor OPENBLAS_NUM_THREADS=1 python3 run.py pkg75 --prompt 你好 --steps 6 --out live75.json'
```

### 30. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && scp root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/live.* . && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python reference.py ../../models/Qwen2.5-0.5B-Instruct live.json --clip 1 --out ref1.json && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python reference.py ../../models/Qwen2.5-0.5B-Instruct live.json --out hf1.json'
```

### 31. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && scp root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/live75.* . && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python reference.py ../../models/Qwen2.5-0.5B-Instruct live75.json --clip 0.75 --out ref75.json && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python reference.py ../../models/Qwen2.5-0.5B-Instruct live75.json --out hf75.json'
```

### 32. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
@'
import json, numpy as np, torch
from safetensors import safe_open
from pathlib import Path
from reference import W4A8
from export import quantize
torch.set_num_threads(2)
for clip in (1,.75):
    count=total=0
    with safe_open("../../models/Qwen2.5-0.5B-Instruct/model.safetensors",framework="pt") as f:
        for key in f.keys():
            if not key.endswith("_proj.weight"):continue
            w=f.get_tensor(key).float()
            s=(w.abs().amax(1)*(clip/7)).clamp_min(torch.finfo(w.dtype).tiny)
            q=(w/s[:,None]).round().clamp(-7,7).to(torch.int8)
            qp,sp=quantize(w.numpy(),clip)
            count+=int(np.count_nonzero(q.numpy()!=qp));total+=qp.size
    print(clip,count,total)
'@ | ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && /home/tronlong/miniforge3/envs/RKLLM-Toolkit/bin/python -'
```

### 33. WIN ↔ 对应 SSH 主机

```powershell
scp research/qwen-direct-matmul/fp16_probe.c research/qwen-direct-matmul/fp16_check.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/"
```

### 34. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && aarch64-linux-gnu-gcc -O2 -Wall -Wextra -Werror -I../../third_party/rknn/include fp16_probe.c -L../../third_party/rknn/lib/aarch64 -lrknnrt -o fp16_probe && scp fp16_probe fp16_check.py root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/'
```

### 35. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && python3 fp16_check.py pkg fp16.json'
```

### 36. WIN ↔ 对应 SSH 主机

```powershell
scp research/qwen-direct-matmul/run.py "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/"
```

### 37. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && scp run.py root@192.168.31.153:/userdata/ai-infra/research/direct-matmul-dec06/'
```

### 38. WIN → BOARD

```powershell
ssh rk3576 'cd /userdata/ai-infra/research/direct-matmul-dec06 && PYTHONPATH=vendor OPENBLAS_NUM_THREADS=1 python3 run.py pkg --kv fp32 --prompt 你好 --steps 6 --out kvfloat.json && PYTHONPATH=vendor OPENBLAS_NUM_THREADS=1 python3 run.py pkg --kv int8 --prompt 你好 --steps 6 --out kvint8.json'
```

### 39. WIN → VM（内含 ssh/scp 时到 BOARD）

```powershell
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/direct-matmul-dec06 && aarch64-linux-gnu-readelf -d bridge.so && sha256sum ../../models/Qwen2.5-0.5B-Instruct/model.safetensors'
```

### 40. WIN

```powershell
New-Item -ItemType Directory -Force -Path 'research/qwen-direct-matmul/evidence','research/qwen-direct-matmul/build-local' | Select-Object Name
```

### 41. WIN ↔ 对应 SSH 主机

```powershell
scp rk3576:/userdata/ai-infra/research/direct-matmul-dec06/fp16.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/probes*.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/live*.json rk3576:/userdata/ai-infra/research/direct-matmul-dec06/kv*.json research/qwen-direct-matmul/evidence/
```

### 42. WIN ↔ 对应 SSH 主机

```powershell
scp "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/ref*.json" "vm-ai:/home/tronlong/Desktop/AI Infra/research/direct-matmul-dec06/hf*.json" research/qwen-direct-matmul/evidence/
```

### 43. WIN ↔ 对应 SSH 主机

```powershell
scp rk3576:/userdata/ai-infra/research/direct-matmul-dec06/bridge.so rk3576:/userdata/ai-infra/research/direct-matmul-dec06/fp16_probe research/qwen-direct-matmul/build-local/
```

### 44. WIN

```powershell
git remote get-url origin
```

### 45. WIN

```powershell
Get-ChildItem -Name 'research/qwen-direct-matmul/evidence'
```

### 46. WIN

```powershell
git add -- research/qwen-direct-matmul
```

### 47. WIN

```powershell
git diff --cached --check
```

### 48. WIN

```powershell
git diff --cached --stat
```

### 49. WIN

```powershell
git commit -m "Run custom HF Qwen W4A8 projections and KV policies on RK3576"
```

### 50. WIN

```powershell
git push -u origin experiment/qwen-direct-matmul-dec06
```

### 51. WIN

```powershell
git status --short --branch
```

### 52. WIN

```powershell
git rev-parse --short HEAD
```
