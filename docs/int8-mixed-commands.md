# 分层混合 INT8 命令记录

[实验报告](int8-mixed.md)。Windows 为本工作树，VM 在 /home/tronlong/Desktop/AI Infra/research/int8-mixed，开发板在 /userdata/ai-infra/research/int8-mixed。本轮复用 int8-affine 下的测试 ID 和统一策略包、int8-dec14 的官方驱动。运行时每个进程的实际参数在 [mixed-hidden.jsonl](../results/int8-mixed/mixed-hidden.jsonl) 与 [bench.jsonl](../results/int8-mixed/bench.jsonl) 的 argv 字段。Windows 留存程序在 build/int8-mixed。

## 板端 SHA-256

~~~text
6080077f6f27b46da84ea6dcfa1b6c1f61bb951bbbef82e3b1e46a75f00744c2  budget.pack
5ba1c3d69ac58f892c333050f31e45945fc829063b5ab88edbb4064c87cce62b  best.pack
18d2aa2db74f2044278f91ea8b0e5a6b96ed2ee33c57ec71f43eb5cba73de346  w60.pack
0da6cfff38332a6dd6ababee6540f3a85bce0bdfd8acda6fa0a259f86486fa2d  infer
~~~

## 主流程

按目标环境标注 Windows 发起的命令，含初版文本长度不足的失败、校准脚本更新与最后一次验证开关冲突的预期失败。最新脚本一次输出三份 TSV。在新的空目录复现时可直接运行最终脚本并打包三份，避免重复创建链接或写入同名结果。

~~~powershell
# 1 WIN
git status --short --branch
# 2 WIN
git switch -c codex/int8-mixed-policy
# 3 WIN / VM
ssh -o BatchMode=yes -o ConnectTimeout=5 vm-ai 'cd ~/Desktop/AI\ Infra/research && ls -lh int8-affine/*.pack && mkdir int8-mixed && free -m'
# 4 WIN / BOARD
ssh -o BatchMode=yes -o ConnectTimeout=5 rk3576 'cd /userdata/ai-infra/research && ls -lh int8-affine/*.pack && mkdir int8-mixed && df -h /userdata && free -m'
# 5 WIN / VM
scp tools/int8_eval/mixed_calibrate.py tools/int8_eval/score.py results/int8-affine/cases.json 'vm-ai:Desktop/AI Infra/research/int8-mixed/'
# 6 WIN / VM
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-mixed && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python mixed_calibrate.py'
# 7 WIN / VM
scp tools/int8_eval/mixed_calibrate.py 'vm-ai:Desktop/AI Infra/research/int8-mixed/'
# 8 WIN / VM
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-mixed && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python mixed_calibrate.py'
# 9 WIN
rg -n 'affine|mixed|w_zero|weight_uploaded|policy' src/cpp/npu/backend.hpp src/cpp/main.cpp src/cpp/npu/pack_format.hpp tools/int8_eval/affine_score.py | Select-Object -First 64
# 10 WIN
tar -czf "$env:TEMP/int8-mixed.tar.gz" src/cpp tools/int8_eval
# 11 WIN / VM
scp "$env:TEMP/int8-mixed.tar.gz" 'vm-ai:Desktop/AI Infra/research/int8-mixed/'
# 12 WIN / VM / BOARD
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-mixed && tar xzf int8-mixed.tar.gz && g++ -O3 -std=c++17 src/cpp/quantize.cpp -o quantize && aarch64-linux-gnu-g++ -O3 -std=c++17 -fopenmp -pthread src/cpp/main.cpp -I../../third_party/rknn/include -L../../third_party/rknn/lib/aarch64 -lrknnrt -o infer && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python tools/int8_eval/mixed_calibrate.py && ./quantize ../../models/Qwen2.5-0.5B-Instruct budget.pack --bits 8 --mix-policy budget.tsv && ./quantize ../../models/Qwen2.5-0.5B-Instruct best.pack --bits 8 --mix-policy best.tsv && scp infer budget.pack best.pack cases.json tools/int8_eval/board.py root@192.168.31.153:/userdata/ai-infra/research/int8-mixed/'
# 13 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-mixed && ln -s ../int8-affine/symmetric.pack symmetric.pack && ln -s ../int8-affine/affine.pack affine.pack && ln -s ../int8-dec14/rk rk && python3 board.py first-hidden.jsonl --hidden --native --names budget best --cases zh wiki zh2 wiki2 zh3 wiki3 zh4 wiki4 zh5 wiki5'
# 14 WIN
rg -n 'MIXED|budget' tools/int8_eval/affine_score.py tools/int8_eval/board.py
# 15 WIN / VM
scp tools/int8_eval/mixed_calibrate.py tools/int8_eval/affine_score.py tools/int8_eval/board.py tools/int8_eval/verify_affine.py 'vm-ai:Desktop/AI Infra/research/int8-mixed/'
# 16 WIN / VM / BOARD
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-mixed && sha256sum budget.tsv best.tsv && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python mixed_calibrate.py && sha256sum budget.tsv best.tsv && ./quantize ../../models/Qwen2.5-0.5B-Instruct w60.pack --bits 8 --mix-policy w60.tsv && scp w60.pack board.py root@192.168.31.153:/userdata/ai-infra/research/int8-mixed/ && ~/miniforge3/envs/RKLLM-Toolkit/bin/python verify_affine.py --mixed budget.pack best.pack w60.pack'
# 17 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-mixed && python3 board.py w60-hidden.jsonl --hidden --native --names w60 --cases zh wiki zh2 wiki2 zh3 wiki3 zh4 wiki4 zh5 wiki5 && python3 board.py bench.jsonl --native --names sym budget wa w60 aa best both rk8 --rounds 3 --cases long'
# 18 WIN
New-Item -ItemType Directory -Path build/int8-mixed,results/int8-mixed | Select-Object Name
# 19 WIN / VM
scp 'vm-ai:Desktop/AI Infra/research/int8-mixed/infer' 'vm-ai:Desktop/AI Infra/research/int8-mixed/quantize' build/int8-mixed/
# 20 WIN / VM
scp 'vm-ai:Desktop/AI Infra/research/int8-mixed/budget.tsv' 'vm-ai:Desktop/AI Infra/research/int8-mixed/best.tsv' 'vm-ai:Desktop/AI Infra/research/int8-mixed/w60.tsv' 'vm-ai:Desktop/AI Infra/research/int8-mixed/calibration.json' 'vm-ai:Desktop/AI Infra/research/int8-mixed/cases.json' results/int8-mixed/
# 21 WIN
Get-Content results/int8-mixed/budget.tsv | Where-Object { $_ -match 'both' }
# 22 WIN
python -B tools/int8_eval/mixed_summary.py --plot
# 23 WIN
git diff --stat
# 24 WIN / VM / BOARD
ssh vm-ai 'cd ~/Desktop/AI\ Infra/research/int8-mixed && scp root@192.168.31.153:/userdata/ai-infra/research/int8-mixed/\*.f32 root@192.168.31.153:/userdata/ai-infra/research/int8-mixed/first-hidden.jsonl root@192.168.31.153:/userdata/ai-infra/research/int8-mixed/w60-hidden.jsonl root@192.168.31.153:/userdata/ai-infra/research/int8-mixed/bench.jsonl . && cat first-hidden.jsonl w60-hidden.jsonl | tee mixed-hidden.jsonl | wc -l && OMP_NUM_THREADS=4 ~/miniforge3/envs/RKLLM-Toolkit/bin/python affine_score.py --mixed'
# 25 WIN / VM
scp 'vm-ai:Desktop/AI Infra/research/int8-mixed/mixed-hidden.jsonl' 'vm-ai:Desktop/AI Infra/research/int8-mixed/bench.jsonl' 'vm-ai:Desktop/AI Infra/research/int8-mixed/mixed-score.json' 'vm-ai:Desktop/AI Infra/research/int8-mixed/mixed-examples.json' results/int8-mixed/
# 26 WIN
python -B tools/int8_eval/mixed_summary.py
# 27 WIN
Get-Content -Raw -Encoding utf8 results/int8-mixed/summary.json
# 28 WIN / BOARD
ssh rk3576 'cd /userdata/ai-infra/research/int8-mixed && sha256sum budget.pack best.pack w60.pack infer && ./infer ../../models/Qwen2.5-0.5B-Instruct --ids 16 --mode npu-all --pack w60.pack --bits 8 --affine-a --steps 1'
# 29 WIN
git add -- README.md docs/int8-mixed.md docs/int8-mixed-commands.md results/int8-mixed src/cpp/main.cpp src/cpp/npu/backend.hpp src/cpp/npu/pack_format.hpp src/cpp/quantize.cpp tools/int8_eval/affine_score.py tools/int8_eval/board.py tools/int8_eval/verify_affine.py tools/int8_eval/mixed_calibrate.py tools/int8_eval/mixed_summary.py
# 30 WIN
git diff --cached --check
# 31 WIN
git diff --cached --stat
# 32 WIN
git commit -m "Calibrate and evaluate per-projection mixed W8A8 policies on RK3576" -- README.md docs/int8-mixed.md docs/int8-mixed-commands.md results/int8-mixed src/cpp/main.cpp src/cpp/npu/backend.hpp src/cpp/npu/pack_format.hpp src/cpp/quantize.cpp tools/int8_eval/affine_score.py tools/int8_eval/board.py tools/int8_eval/verify_affine.py tools/int8_eval/mixed_calibrate.py tools/int8_eval/mixed_summary.py
# 33 WIN
git push -u origin codex/int8-mixed-policy
# 34 WIN
git status --short --branch
~~~

## Windows 独立检查

~~~powershell
Get-Content src/cpp/npu/pack_format.hpp,src/cpp/quantize.cpp,src/cpp/io/safetensors.hpp
git diff --check -- src/cpp/quantize.cpp src/cpp/npu/pack_format.hpp
Get-Content -Encoding utf8 tools/int8_eval/affine_score.py
Get-Content -Encoding utf8 tools/int8_eval/affine_score.py
python -c "import ast,tokenize; ast.parse(tokenize.open('tools/int8_eval/affine_score.py').read(),feature_version=(3,8)); print('Python 3.8 grammar ok')"
Get-Content tools/int8_eval/verify_affine.py -Encoding UTF8
rg -n 'mixed|policy|flags|scheme|pack_scale_bytes|correct_seg' src/cpp/quantize.cpp src/cpp/npu/pack_format.hpp
Get-Content src/cpp/npu/pack_format.hpp -Encoding UTF8 | Select-Object -Skip 23 -First 123
python -B tools/int8_eval/verify_affine.py --help
python -B -c "import sys; sys.path.insert(0,'tools/int8_eval'); import verify_affine as v; from unittest.mock import patch; import numpy as np; keys=[f'L{i}.{op}' for i in range(24) for op in ('qkv','o','gate','up','down')]; tsv='\n'.join(key+' '+list(v.METHODS)[i%4] for i,key in enumerate(keys)); a=patch.object(v.Path,'read_text',return_value=tsv); a.start(); names=[(key+ext,i%4) for i,key in enumerate(keys) for ext in ([''] if key.endswith(('qkv','.o')) else (['.kseg0','.kseg1'] if key.endswith('down') else ['.nseg0','.nseg1']))]+[(f'head.t{i}',0) for i in range(38)]; base=v.HEADER.size+v.DESC.size*230; start=(base+230+63)//64*64; data=230*1024; meta=192*384+38*128; blob=bytearray((v.HEADER.pack(b'QWPK',3,230,0,start,data,start+data,meta)+b''.join(v.DESC.pack(key.encode(),32,32,8,32,i*1024,1024,min(i,192)*384+max(i-192,0)*128) for i,(key,_) in enumerate(names))+bytes(m for _,m in names)).ljust(start+data+meta,b'\0')); b=patch.object(v.np,'memmap',return_value=np.frombuffer(blob,dtype='u1')); b.start(); assert v.Pack('budget.pack',3,False).masks==dict(names); print('v3 masks match'); blob[base+3]^=2; import unittest; unittest.TestCase().assertRaisesRegex(ValueError,'nseg1 policy',v.Pack,'budget.pack',3,False); print('bad nseg policy rejected'); b.stop(); a.stop()"
~~~
