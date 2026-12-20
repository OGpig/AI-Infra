# INT8 对称与非对称量化实验命令

[实验报告](int8-affine.md)。本轮沿用既有的 HF 文件、RKLLM 模型和 rk 对照程序。Windows 保留源码和 build/int8-affine 下的 infer 与 quantize。VM 为 /home/tronlong/Desktop/AI Infra/research/int8-affine，开发板为 /userdata/ai-infra/research/int8-affine。板端的逐进程 argv 存放在 [hidden.jsonl](../results/int8-affine/hidden.jsonl) 和 [bench.jsonl](../results/int8-affine/bench.jsonl)。

## 文件校验

~~~text
22935b2c294e3321eba0e465676dfa8a6ef74d92838c74d4f43c8f64b3a52006  q05_final.pack
e100037c3cc6defd2b8e406c340d7644706b3132e34ce37bd6bb177fd45867c7  symmetric.pack
8bd0d4926327c89ae2c464a9ee9b9db042bc128fe5adad146b6e1dd0630ef9d2  affine.pack
0334bf201b9c12ab2dd4ec6ec5250d91d441420e20a94629165fdc5ff7d4a72e  infer
8bd793f69aa0d4995ff215d533f80d2205e93dd7d60afd7bcb5160b418b1588a  quantize
{"path": "q05_final.pack", "version": 1, "affine": false, "segments": 230, "head_tiles": 38, "codes": 493961216, "scales": 477568, "centered_sums": 0, "nonzero_zero_points": 0, "compensated_dots": 0}
{"path": "symmetric.pack", "version": 2, "affine": false, "segments": 230, "head_tiles": 38, "codes": 493961216, "scales": 477568, "centered_sums": 325632, "nonzero_zero_points": 0, "compensated_dots": 1728}
{"path": "affine.pack", "version": 2, "affine": true, "segments": 230, "head_tiles": 38, "codes": 493961216, "scales": 477568, "centered_sums": 325632, "nonzero_zero_points": 313998, "compensated_dots": 2304}
~~~

## Windows 发起的命令

按目标环境标明，VM 内的 scp 与开发板互传。命令记录含最初连接超时、第一次 glob 转义错误、后续成功重试和两条有意触发的无效参数检查。采集脚本拒绝覆盖已有数据。复现时使用新的输出目录。VM 的 baseline.json 来自原 int8-dec14/cases.json，按权重文件相对路径放置新目录。

~~~powershell
# 1 WIN
git status --short --branch
# 2 WIN / BOARD
ssh -o BatchMode=yes -o ConnectTimeout=4 rk3576 'uname -m && df -h /userdata && free -m && ls /userdata/ai-infra/research/int8-dec14 && which g++ && g++ --version'
# 3 WIN / VM
ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'which aarch64-linux-gnu-g++ && df -h ~ && ls ~/Desktop/AI\ Infra/models'
# 4 WIN
Get-Command aarch64-linux-gnu-g++,zig,clang++,wsl,vmrun,g++,cmake,python -ErrorAction SilentlyContinue | Select-Object Name,Source
# 5 WIN
Get-CimInstance Win32_Process -Filter "Name = 'vmware-vmx.exe' OR Name = 'VirtualBoxVM.exe'" | Select-Object Name,CommandLine
# 6 WIN
Get-Content -LiteralPath "$env:APPDATA\VMware\inventory.vmls" -ErrorAction SilentlyContinue | Select-String -Pattern 'config|DisplayName'
# 7 WIN
Get-Item 'F:\resources\VirtualMachine\VM1\Ubuntu64bit.vmx','C:\Program Files (x86)\VMware\VMware Workstation\vmrun.exe','C:\Program Files\VMware\VMware Workstation\vmrun.exe' -ErrorAction SilentlyContinue | Select-Object FullName
# 8 WIN
Get-ItemProperty -Path 'HKLM:\SOFTWARE\WOW6432Node\VMware, Inc.\VMware Workstation','HKLM:\SOFTWARE\VMware, Inc.\VMware Workstation' -ErrorAction SilentlyContinue | Select-Object InstallPath
# 9 WIN
& 'F:\App\VMW\vmrun.exe' -T ws list
# 10 WIN
& 'F:\App\VMW\vmrun.exe' -T ws start 'F:\resources\VirtualMachine\VM1\Ubuntu64bit.vmx' nogui
# 11 WIN
Get-Content src/cpp/npu/pack_format.hpp,src/cpp/base/quant.hpp -Encoding utf8
# 12 WIN
git switch -c codex/int8-affine-eval
# 13 WIN / VM
ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'which aarch64-linux-gnu-g++ && df -h ~ && ls ~/Desktop/AI\ Infra/models && free -m'
# 14 WIN / VM
ssh vm-ai 'cd ~/Desktop/AI\ Infra && mkdir research/int8-affine && ls -lh research/int8-dec14/rk && ls -lh models/q05_final.pack'
# 15 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research && mkdir int8-affine && ln -s ../int8-dec14/rk int8-affine/rk && ls -lh ../models/q05_final.pack'
# 16 WIN / VM
scp tools/int8_eval/affine_cases.py tools/int8_eval/score.py tools/int8_eval/board.py results/int8-dec14/cases.json 'vm-ai:Desktop/AI Infra/research/int8-affine/'
# 17 WIN / VM / BOARD
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-affine && cp cases.json baseline.json && ~/miniforge3/envs/RKLLM-Toolkit/bin/python affine_cases.py && scp cases.json board.py root@192.168.31.153:/userdata/ai-infra/research/int8-affine/'
# 18 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-affine && python3 board.py rk-hidden.jsonl --hidden --native --names rk8 fp16 --cases zh wiki zh2 wiki2 zh3 wiki3 zh4 wiki4 zh5 wiki5'
# 19 WIN
Get-Content src/cpp/npu/backend.hpp -Encoding utf8 | Select-Object -Skip 139 -First 79
# 20 WIN
tar -czf "$env:TEMP/int8-affine.tar.gz" src/cpp tools/int8_eval
# 21 WIN / VM
scp "$env:TEMP/int8-affine.tar.gz" 'vm-ai:Desktop/AI Infra/research/int8-affine/'
# 22 WIN / VM / BOARD
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-affine && tar xzf int8-affine.tar.gz && g++ -O3 -std=c++17 src/cpp/quantize.cpp -o quantize && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer && ./quantize ../../models/Qwen2.5-0.5B-Instruct symmetric.pack --bits 8 --weight-sums && ./quantize ../../models/Qwen2.5-0.5B-Instruct affine.pack --bits 8 --affine-w && scp infer symmetric.pack affine.pack root@192.168.31.153:/userdata/ai-infra/research/int8-affine/'
# 23 WIN / BOARD
scp tools/int8_eval/board.py rk3576:/userdata/ai-infra/research/int8-affine/
# 24 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-affine && python3 board.py own-hidden.jsonl --hidden --native --names sym aa both wa --cases zh wiki zh2 wiki2 zh3 wiki3 zh4 wiki4 zh5 wiki5 && python3 board.py bench.jsonl --native --names sym wa aa both rk8 fp16 --rounds 3 --cases long'
# 25 WIN / VM
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-affine && ./quantize ../../models/Qwen2.5-0.5B-Instruct q05_final.pack --bits 8 && sha256sum q05_final.pack symmetric.pack affine.pack infer quantize && ~/miniforge3/envs/RKLLM-Toolkit/bin/python tools/int8_eval/verify_affine.py --v1 q05_final.pack'
# 26 WIN
Get-Content tools/int8_eval/affine_score.py -Encoding utf8
# 27 WIN
git diff -- src/cpp/npu/pack_format.hpp src/cpp/base/quant.hpp src/cpp/quantize.cpp
# 28 WIN
New-Item -ItemType Directory -Path build/int8-affine,results/int8-affine | Select-Object Name
# 29 WIN / VM
scp 'vm-ai:Desktop/AI Infra/research/int8-affine/infer' 'vm-ai:Desktop/AI Infra/research/int8-affine/quantize' build/int8-affine/
# 30 WIN
Get-Content src/cpp/npu/pack_format.hpp -Encoding UTF8 | Select-Object -Skip 74 -First 80
# 31 WIN
Get-Content tools/int8_eval/verify_affine.py -Encoding utf8 | Select-Object -Last 112
# 32 WIN / VM
scp tools/int8_eval/verify_affine.py 'vm-ai:Desktop/AI Infra/research/int8-affine/'
# 33 WIN / VM
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-affine && ~/miniforge3/envs/RKLLM-Toolkit/bin/python verify_affine.py --v1 q05_final.pack'
# 34 WIN
git status --short --untracked-files=all
# 35 WIN / VM / BOARD
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-affine && scp root@192.168.31.153:/userdata/ai-infra/research/int8-affine/\\*.f32 root@192.168.31.153:/userdata/ai-infra/research/int8-affine/rk-hidden.jsonl root@192.168.31.153:/userdata/ai-infra/research/int8-affine/own-hidden.jsonl root@192.168.31.153:/userdata/ai-infra/research/int8-affine/bench.jsonl . && cat rk-hidden.jsonl own-hidden.jsonl | tee hidden.jsonl | wc -l && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python tools/int8_eval/affine_score.py'
# 36 WIN / VM / BOARD
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-affine && scp root@192.168.31.153:/userdata/ai-infra/research/int8-affine/\*.f32 root@192.168.31.153:/userdata/ai-infra/research/int8-affine/rk-hidden.jsonl root@192.168.31.153:/userdata/ai-infra/research/int8-affine/own-hidden.jsonl root@192.168.31.153:/userdata/ai-infra/research/int8-affine/bench.jsonl . && cat rk-hidden.jsonl own-hidden.jsonl | tee hidden.jsonl | wc -l && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python tools/int8_eval/affine_score.py'
# 37 WIN / VM
scp 'vm-ai:Desktop/AI Infra/research/int8-affine/cases.json' 'vm-ai:Desktop/AI Infra/research/int8-affine/affine-score.json' 'vm-ai:Desktop/AI Infra/research/int8-affine/affine-examples.json' 'vm-ai:Desktop/AI Infra/research/int8-affine/hidden.jsonl' 'vm-ai:Desktop/AI Infra/research/int8-affine/bench.jsonl' results/int8-affine/
# 38 WIN
python -B tools/int8_eval/affine_summary.py
# 39 WIN
Get-Content -Raw -Encoding utf8 results/int8-affine/summary.json
# 40 WIN
Get-Content -Raw -Encoding utf8 results/int8-affine/affine-examples.json
# 41 WIN
Get-Content results/int8-affine/bench.jsonl -Encoding utf8 | ConvertFrom-Json | Where-Object name -in 'sym','wa','aa','both' | ForEach-Object { $_.name + ' ' + (($_.log -match 'warmup done:|prefetch embed:') -join ' ') }
# 42 WIN
git status --short --branch --untracked-files=all
# 43 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-affine && ./infer ../../models/Qwen2.5-0.5B-Instruct --ids 16 --mode npu-all --pack ../../models/q05_final.pack --bits 8 --affine-a --steps 1'
# 44 WIN
git add -- README.md docs/int8-affine.md docs/int8-affine-commands.md results/int8-affine src/cpp/base/quant.hpp src/cpp/main.cpp src/cpp/model/qwen.hpp src/cpp/npu/backend.hpp src/cpp/npu/pack_format.hpp src/cpp/quantize.cpp tools/int8_eval/affine_cases.py tools/int8_eval/affine_score.py tools/int8_eval/affine_summary.py tools/int8_eval/board.py tools/int8_eval/verify_affine.py
# 45 WIN
git diff --cached --check
# 46 WIN
git diff --cached --stat
# 47 WIN
git commit -m "Compare symmetric and affine INT8 weight and activation quantization on RK3576" -- README.md docs/int8-affine.md docs/int8-affine-commands.md results/int8-affine src/cpp/base/quant.hpp src/cpp/main.cpp src/cpp/model/qwen.hpp src/cpp/npu/backend.hpp src/cpp/npu/pack_format.hpp src/cpp/quantize.cpp tools/int8_eval/affine_cases.py tools/int8_eval/affine_score.py tools/int8_eval/affine_summary.py tools/int8_eval/board.py tools/int8_eval/verify_affine.py
# 48 WIN
git push -u origin codex/int8-affine-eval
# 49 WIN
git status --short --branch
~~~

## 本地独立核对

~~~powershell
# WIN 权重量化与文件格式
Get-Content src/cpp/quantize.cpp,src/cpp/base/quant.hpp,src/cpp/npu/pack_format.hpp
Get-Content src/cpp/quantize.cpp,src/cpp/base/quant.hpp,src/cpp/npu/pack_format.hpp
git diff --check -- src/cpp/quantize.cpp src/cpp/base/quant.hpp src/cpp/npu/pack_format.hpp
# WIN 质量评分与数据格式
Get-Content -Encoding utf8 tools/int8_eval/score.py
Get-Content -Encoding utf8 results/int8-dec14/hidden.jsonl -TotalCount 1
Get-Content -Encoding utf8 results/int8-dec14/hidden.jsonl | ConvertFrom-Json | Where-Object name -eq custom | Select-Object -First 1 -ExpandProperty argv
python -c "import ast,tokenize; ast.parse(tokenize.open('tools/int8_eval/affine_score.py').read(),feature_version=(3,8)); print('Python 3.8 grammar ok')"
# WIN 独立校验与小矩阵测试
Get-Content src/cpp/npu/pack_format.hpp -Encoding UTF8
Get-Content src/cpp/quantize.cpp -Encoding UTF8
Get-Content src/cpp/base/quant.hpp -Encoding UTF8
python -B -c "import sys; sys.path.insert(0,'tools/int8_eval'); import verify_affine as v; import numpy as np; w=np.array([[0,0,0],[0,1,2],[-2,-1,0],[-5,2,0],[2,3,4]],np.float32); q,s,z=v.reference(w,True); print(q,s,z,v.check_compensation(q,z,q.astype(np.int64).sum(1)-3*z,'test'))"
rg -n 'affine|weight_sums|zero|sums|v2|kPackVersion|scale_cursor|reserved' src/cpp/quantize.cpp src/cpp/npu/pack_format.hpp src/cpp/base/quant.hpp
Get-Content src/cpp/base/quant.hpp -Encoding UTF8 | Select-Object -Skip 40 -First 50
python -B -c "import sys; sys.path.insert(0,'tools/int8_eval'); import verify_affine as v; import numpy as np; from unittest.mock import patch; w=np.random.default_rng(738).standard_normal((64,96)).astype('f4'); q,s,z=v.reference(w,True); sums=(q.sum(1)-96*z).astype('i4'); native=q.reshape(2,32,3,32).transpose(0,2,1,3); blob=(v.HEADER.pack(b'QWPK',2,1,1,192,q.size,192+q.size,64*12)+v.DESC.pack(b'L0.qkv',64,96,8,64,0,q.size,0)).ljust(192,b'\0')+native.tobytes()+s.tobytes()+z.tobytes()+sums.tobytes(); ctx=patch.object(v.np,'memmap',return_value=np.frombuffer(blob,dtype='u1')); ctx.start(); p=v.Pack('memory',2,True); unpacked=p.arrays('L0.qkv',w.shape); [v.equal(got,want,'test') for got,want in zip(unpacked,(q,s,z,sums))]; print(v.check_compensation(q,z,sums,'test')); ctx.stop()"
rg -n 'header|reserved|version|centered|zeros|scale_cursor|flags' src/cpp/quantize.cpp src/cpp/npu/pack_format.hpp
~~~
