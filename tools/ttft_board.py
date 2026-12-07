"""Run on RK3576; independent processes, identical serialized ChatML, no cache dropping."""
import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

def read(path):
    return Path(path).read_text()

def sample(pid):
    # debugfs reports a driver-window utilization, not the active time of this PID.
    npu = list(map(int, re.findall(r"(\d+)\s*%", read("/sys/kernel/debug/rknpu/load"))))
    disk = int(read("/sys/block/mmcblk0/stat").split()[2])
    proc = read(f"/proc/{pid}/status")
    rss = re.search(r"^VmRSS:\s+(\d+)", proc, re.M)
    return [time.monotonic_ns(), *npu, disk, int(rss[1]) if rss else 0]

def run(name, args, seq):
    rendered = ("<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful "
                "assistant.<|im_end|>\n<|im_start|>user\n"+args.prompt+"<|im_end|>\n<|im_start|>assistant\n")
    with tempfile.TemporaryDirectory() as tmp:
        result = tmp+"/result.json"
        if name == "rk":
            cmd = ["./rk","--model",args.rk_model,"--warmup" if args.rk_warmup else "--no-warmup","--no-chat","--prompt",rendered,
                   "--max-new-tokens","1","--prompt-tokens",str(args.tokens),"--out",result]
        else:
            cmd = ["./"+name,"generate",args.package,"--prompt",args.prompt,"--steps","1","--out",result]
        if args.ids:
            p = cmd.index("--prompt")
            cmd[p:p+2] = ["--ids", args.ids]
        with open(tmp+"/out","w") as out, open(tmp+"/err","w") as err:
            launch = time.monotonic_ns()
            p = subprocess.Popen(cmd,stdout=out,stderr=err,env=dict(os.environ,TTFT_PHASES="1",QWEN_PROFILE="1"))
            samples = []
            while p.poll() is None:
                try:
                    samples.append(sample(p.pid))
                except (FileNotFoundError, ProcessLookupError):
                    pass
                time.sleep(.015)
        log = read(tmp+"/err")
        if p.returncode:
            raise RuntimeError(log+read(tmp+"/out"))
        payload = json.loads(read(result))
    markers = {line.split()[1]:list(map(float,line.split()[2:])) for line in log.splitlines()
               if line.startswith("TTFT_PHASE ")}
    ready, first = markers["ready"], markers["first"]
    ms = (first[0]-ready[0])/1e6
    inside = [s for s in samples if ready[0]<=s[0]<=first[0]]
    summary = dict(warm_ms=ms, launch_ms=(first[0]-launch)/1e6,
                   user_ms=first[1]-ready[1], sys_ms=first[2]-ready[2],
                   majfaults=first[4]-ready[4], samples=len(inside), hwm_mib=first[6]/1024)
    if len(inside)>=2:
        summary.update(npu_percent=[statistics.mean(s[i] for s in inside) for i in (1,2)],
                       mmc_read_sectors=inside[-1][3]-inside[0][3],
                       rss_mib=max(s[4] for s in inside)/1024)
    if "prefill_math_done" in markers:
        done, clean = markers["prefill_math_done"],markers["cleanup_done"]
        summary.update(math_ms=(done[0]-ready[0])/1e6,drain_ms=(clean[0]-done[0])/1e6,
                       head_ms=(first[0]-clean[0])/1e6)
        assert len(payload["prompt_ids"])==args.tokens
    return dict(name=name, seq=seq, argv=cmd, summary=summary, markers=markers, samples=samples,
                profile=[l for l in log.splitlines() if l.startswith("[prefill]")], result=payload)

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--package",default="../direct-matmul-dec06/cpp/pkg9")
    ap.add_argument("--rk-model",default="/userdata/ai-infra/models/qwen2.5-0.5b_w4a16.rkllm")
    ap.add_argument("--prompt",default="你好")
    ap.add_argument("--ids",help="identical pre-tokenized input to both runtimes")
    ap.add_argument("--tokens",type=int,default=30)
    ap.add_argument("--programs",default="rk,base,opt")
    ap.add_argument("--rounds",type=int,default=5)
    ap.add_argument("--rk-warmup",action="store_true",help="official warm repeat, not fresh-process TTFT")
    ap.add_argument("--out",required=True)
    args=ap.parse_args()
    if args.ids: args.tokens=len(args.ids.split(","))
    programs=args.programs.split(",")
    with open(args.out,"x") as f:
        for i in range(args.rounds):
            shift=i%len(programs)
            for prog in programs[shift:]+programs[:shift]:
                run_data=run(prog,args,i)
                print(json.dumps(run_data),file=f,flush=True)
                print(prog,round(run_data["summary"]["warm_ms"],1),flush=True)
