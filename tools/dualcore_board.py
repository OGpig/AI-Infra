"""Board-only interleaved benchmarks, lossy-trace rejection and page diagnostics."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile

EXE="./qwen-dual"
PKG="../direct-matmul-dec06/cpp/pkg9"
MODES=["off:1","serial:1","same:1","dual:1","dual:2","dual:4"]


def config(mode):
    lanes,workers,*decode=mode.split(":")
    return dict(QWEN_LANES=lanes,QWEN_PAGE_THREADS=workers,QWEN_DECODE_PAIR=decode[0] if decode else "0")


def run(mode,ids,steps,env=None):
    e=os.environ.copy()
    e.update(config(mode), TTFT_PHASES="1")
    for k in ["QWEN_GATE_SCHEDULE","QWEN_TRACE_MARKER","QWEN_PAGE_SAMPLE"]: e.pop(k,None)
    e.update(env or {})
    argv=[EXE,"generate",PKG,"--ids",",".join(map(str,ids)),"--steps",str(steps)]
    proc=subprocess.run(argv,env=e,text=True,capture_output=True,check=True)
    marks={f[1]:f for line in proc.stderr.splitlines() if (f:=line.split()) and f[0]=="TTFT_PHASE"}
    data=json.loads(proc.stdout)
    def dt(a,b):return (int(marks[b][2])-int(marks[a][2]))/1e6
    first=dt("ready","first")
    return dict(mode=mode,ttft_ms=first,head_ms=dt("cleanup_done","first"),
                math_ms=dt("ready","prefill_math_done"),hwm_kib=int(marks["first"][8]),
                after_first_ms=(data["seconds"]*1000-first)/(len(data["generated"])-1) if len(data["generated"])>1 else None,
                generated=data["generated"],calls=data["tile_calls"],ids=ids,steps=steps,
                pages=[l.split()[1:] for l in proc.stderr.splitlines() if l.startswith("PAGE ")],
                workers=[l.split()[1:] for l in proc.stderr.splitlines() if l.startswith("WORKER ")])


def trace(mode,ids,path,sched_comm=None):
    inst=Path("/sys/kernel/debug/tracing/instances")/f"dual_qwen_{os.getpid()}"
    inst.mkdir()
    def put(k,v):(inst/k).write_text(v)
    try:
        put("tracing_on","0"); put("trace_clock","mono"); put("buffer_size_kb","1024")
        put("set_ftrace_filter","rknpu_job_schedule rknpu_core0_irq_handler rknpu_core1_irq_handler")
        put("current_tracer","function")
        if sched_comm:
            assert sched_comm.replace("-","").isalnum()
            put("events/sched/sched_switch/filter", f'prev_comm == "{sched_comm}" || next_comm == "{sched_comm}"')
            put("events/sched/sched_switch/enable","1")
        put("tracing_on","1")
        run(mode,ids,1,{"QWEN_TRACE_MARKER":str(inst/"trace_marker")})
        put("tracing_on","0")
        for f in (inst/"per_cpu").glob("cpu*/stats"):
            values=dict(l.split(":",1) for l in f.read_text().splitlines() if ":" in l)
            assert int(values["overrun"])==int(values["dropped events"])==0,values
        with gzip.open(path,"xt") as f:f.write((inst/"trace").read_text())
    finally:
        put("tracing_on","0"); inst.rmdir()


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("kind",choices=["bench","trace","pages","verify"])
    ap.add_argument("--long",action="store_true"); ap.add_argument("--rounds",type=int,default=5)
    ap.add_argument("--steps",type=int,default=4); ap.add_argument("--modes",default=",".join(MODES))
    ap.add_argument("--exe",default=EXE)
    ap.add_argument("--out",required=True); opts=ap.parse_args()
    EXE=opts.exe
    short=json.loads(subprocess.check_output([EXE,"tokenize",PKG,"--prompt","你好"]))["ids"]
    long=short[:24]+[108386,3837]*100+short[25:]; ids=long if opts.long else short
    modes=opts.modes.split(",")
    if opts.kind=="trace":
        for mode in modes: trace(mode,ids,opts.out+"-"+mode.replace(":","_")+".gz")
    else:
        with open(opts.out,"x") as out:
            def write(r): print(json.dumps(r),file=out,flush=True)
            if opts.kind=="pages":
                for mode in modes:
                    write(run(mode,ids,1,{"QWEN_PAGE_SAMPLE":"1"}))
            elif opts.kind=="verify":
                from ttft_check_logits import check
                refs={r["case"]:r for r in map(json.loads,Path("ttft-dec07-logits.jsonl").read_text().splitlines())}
                for mode in modes:
                    os.environ.update(config(mode))
                    for name,case,steps in [("short",short,4),("long",long,2),("tail",[108386]*65,2),("single",[108386],2)]:
                        with tempfile.TemporaryDirectory() as scratch:
                            row=check(EXE,PKG,["--ids",",".join(map(str,case))],steps,scratch)
                        assert dict(case=name,**row)==refs[name], (mode,name,row)
                        write(dict(mode=mode,case=name,**row))
            else:
                for i in range(opts.rounds):
                    j=i%len(modes)
                    for mode in modes[j:]+modes[:j]:
                        row=run(mode,ids,opts.steps)
                        print(mode,i,round(row["ttft_ms"]),flush=True)
                        write(dict(trial=i,**row))
