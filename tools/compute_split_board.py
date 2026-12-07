"""Compare compute scheduling on the board, keeping model and NPU placement fixed."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from ttft_check_logits import check

EXE="./qwen-compute"
PKG="../direct-matmul-dec06/cpp/pkg9"

def config(mode):
    threads,pipe,*places=mode.split(":")
    env=dict(QWEN_COMPUTE_THREADS=threads,QWEN_PAIR_PIPE=pipe,QWEN_LANES="hybrid",
             QWEN_PAGE_THREADS="1",QWEN_DECODE_PAIR="0",OMP_DYNAMIC="FALSE")
    if places and places[-1]=="dual":
        assert pipe=="0"
        env["QWEN_LANES"]="dual"
        places.pop()
    if places==["one"]:
        env.update(OMP_THREAD_LIMIT="1",OMP_PLACES="{4}",OMP_PROC_BIND="close")
    elif places:
        assert places==["big"]
        env.update(OMP_PLACES="{4},{5},{6},{7}",OMP_PROC_BIND="close")
    return env

def bench(mode,ids):
    env=os.environ.copy()
    env.update(config(mode),QWEN_PROFILE="1",TTFT_PHASES="1")
    cmd=[EXE,"generate",PKG,"--ids",",".join(map(str,ids)),"--steps","1"]
    p=subprocess.run(cmd,env=env,text=True,capture_output=True,check=True)
    result=json.loads(p.stdout)
    marks={a[1]:a for line in p.stderr.splitlines() if (a:=line.split()) and a[0]=="TTFT_PHASE"}
    s,e=marks["ready"],marks["first"]
    wall=(int(e[2])-int(s[2]))/1e6
    prof=next(l for l in p.stderr.splitlines() if l.startswith("[prefill]"))
    chunks=int(re.search(r"chunks=(\d+)",prof)[1])
    field=lambda k:float(re.search(k+r"[= ](\d+\.\d+)",prof)[1])*chunks
    return dict(mode=mode,ttft_ms=wall,cpu_cores=(float(e[3])+float(e[4])-float(s[3])-float(s[4]))/wall,
                majfaults=int(e[6])-int(s[6]),hwm_kib=int(e[8]),attn_ms=field("attn"),
                mlp_ms=field("mlp"),silu_region_ms=field("silu"),profile=prof,generated=result["generated"],
                calls=result["tile_calls"],ids=ids)

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("action",choices=("bench","verify"))
    ap.add_argument("--modes",required=True); ap.add_argument("--out",required=True)
    ap.add_argument("--rounds",type=int,default=3); ap.add_argument("--long",action="store_true"); a=ap.parse_args()
    short=json.loads(subprocess.check_output([EXE,"tokenize",PKG,"--prompt","你好"]))["ids"]
    long=short[:24]+[108386,3837]*100+short[25:]; modes=a.modes.split(",")
    for k in ("OMP_PLACES","OMP_PROC_BIND","OMP_THREAD_LIMIT","OMP_NUM_THREADS","GOMP_CPU_AFFINITY",
              "QWEN_GATE_SCHEDULE","QWEN_TRACE_MARKER","QWEN_SERIAL_RECLAIM","QWEN_PAGE_SAMPLE"):
        os.environ.pop(k,None)
    with open(a.out,"x") as out:
        def write(r): print(json.dumps(r),file=out,flush=True)
        if a.action=="verify":
            refs={r["case"]:r for r in map(json.loads,Path("ttft-dec07-logits.jsonl").read_text().splitlines())}
            for mode in modes:
                os.environ.pop("OMP_PLACES",None); os.environ.pop("OMP_PROC_BIND",None)
                os.environ.update(config(mode))
                for tag,ids,steps in [("short",short,4),("long",long,2),("single",[108386],2),("tail",[108386]*65,2)]:
                    with tempfile.TemporaryDirectory() as tmp:
                        r=check(EXE,PKG,["--ids",",".join(map(str,ids))],steps,tmp)
                    assert dict(case=tag,**r)==refs[tag], (mode,tag,r)
                    write(dict(case=tag,mode=mode,**r))
        else:
            for i in range(a.rounds):
                order=modes[i%len(modes):]+modes[:i%len(modes)]
                if i%2: order=order[::-1]
                for mode in order:
                    r=bench(mode,long if a.long else short); write(dict(trial=i,**r))
                    print(i,mode,round(r["ttft_ms"]),flush=True)
