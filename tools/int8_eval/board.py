"""Serial RK3576 trials. Keep output hashes, phase markers and raw driver samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

MODELS = Path("../../models")
HF = str(MODELS / "Qwen2.5-0.5B-Instruct")
PACK = str(MODELS / "q05_final.pack")
RK = {k:str(MODELS / ("qwen2.5-0.5b_"+t+".rkllm")) for k,t in
      (("rk8","w8a8"),("fp16","fp16"))}
AFFINE = {"sym":(False,False), "wa":(True,False), "aa":(False,True), "both":(True,True)}
MIXED = ("budget", "best", "w60")


def trial(name, case, ids, steps, hidden, native=False):
    csv = ",".join(map(str,ids))
    env = {k:v for k,v in os.environ.items() if not k.startswith(("OMP_", "GOMP_"))}
    env.update(INT8_EVAL="1")
    if not native:
        env.update(OMP_DYNAMIC="FALSE", OMP_WAIT_POLICY="PASSIVE")
    dest = Path(name+"-"+case+".f32")
    if name in RK:
        cmd = ["./rk",RK[name],csv,str(steps)] + ([str(dest)] if hidden else [])
    else:
        cmd = ["./tuned" if name in TUNINGS else "./custom",HF,"--ids",csv,"--steps",str(steps),"--pack",PACK,"--bits","8",
               "--mode","npu-all","--kbatch","16","--head-threads","4"]
        if name=="custom": cmd.append("--full-kv")
        if name in TUNINGS: cmd.extend(TUNINGS[name])
        if name in ("opt","bind","serial"): cmd.extend(["--attention-threads","4"])
        if name=="serial": cmd.append("--no-par-gate-up")
        if name in ("batch32","m32","m64","m16"):
            cmd[cmd.index("--kbatch")+1] = "32" if name=="batch32" else name[1:]
        if name in ("m32","m64","m16"): cmd[0] = "./split"
        if name in AFFINE or name in MIXED:
            aw, aa = AFFINE.get(name, (False, False))
            cmd[0] = "./infer"
            pack = "affine.pack" if aw else "symmetric.pack"
            cmd[cmd.index("--pack")+1] = name+".pack" if name in MIXED else pack
            cmd[cmd.index("--kbatch")+1] = "64"
            if aa: cmd.append("--affine-a")
        if name in MIXED or name in AFFINE or name in ("bind","big","prefill","batch32","m32","m64","m16"):
            cmd = ["taskset","-c","4-7"] + cmd
        if hidden: cmd.extend(["--dump-hidden",str(dest)])
    if hidden and dest.exists(): raise FileExistsError(dest)
    launch, samples, out, rc = sample_process(cmd, env)
    if rc:
        raise RuntimeError(f"{name} {case} rc={rc}: {out[-1600:]}")
    if name in MIXED:
        assert "BACKBONE mixed v3" in out and "topk -> 256" in out, out[:1200]
    if name in AFFINE:
        expected = "BACKBONE W=%s A=%s" % tuple("affine" if v else "sym" for v in AFFINE[name])
        assert expected in out and "topk -> 256" in out, out[:1200]
    marks=[[tag,int(ns),float(cpu),int(rss)] for tag,ns,cpu,rss in
           re.findall(r"EVAL (\S+) (\d+) ([\d.]+) (\d+)",out)]
    tokens=[int(m[0][6:]) for m in marks if m[0].startswith("token_")]
    if hidden:
        assert dest.stat().st_size==896*4*len(ids)
    else:
        assert len(tokens)>=2 and marks[1][0]=="ready", out[-1200:]
    return dict(name=name,case=case,n=len(ids),ids=tokens,argv=cmd,marks=marks,launch=launch,native=native,
                samples=samples if not hidden else [],sha256=hashlib.sha256(dest.read_bytes()).hexdigest() if hidden else None,
                log=[l for l in out.splitlines() if l and not l.startswith(("EVAL","[qwen_cpu] step","[qwen_cpu] prefill "))])


def sample_process(cmd, env):
    """Collect monotonic launch time, RSS/available KiB, two NPU loads and merged logs."""
    samples=[]
    with tempfile.TemporaryFile() as log:
        launch=time.monotonic_ns()
        with subprocess.Popen(cmd,env=env,stderr=log,stdout=log) as p:
            while p.poll() is None:
                try:
                    status = Path(f"/proc/{p.pid}/status").read_text()
                    rss = re.search(r"VmRSS:\s+(\d+)",status)
                    avail = re.search(r"MemAvailable:\s+(\d+)",Path("/proc/meminfo").read_text())
                    npu = re.findall(r"(\d+)\s*%",Path("/sys/kernel/debug/rknpu/load").read_text())
                    if rss and len(npu)==2:
                        samples.append([time.monotonic_ns(),int(rss[1]),int(avail[1]),*map(int,npu)])
                except (FileNotFoundError,ProcessLookupError):
                    pass
                time.sleep(.025)
        log.seek(0)
        out=log.read().decode("utf-8","replace").replace("\r","\n")
    return launch, samples, out, p.returncode


DUAL = ["--drop-pack-pages","--reuse-workers","--split-cores"]
TUNINGS = {
    "drop":["--drop-pack-pages"],
    "pool":["--drop-pack-pages","--reuse-workers"],
    "dual":DUAL,
    "big":DUAL,
    "prefill":DUAL+["--threads","4"],
    "batch32":DUAL+["--threads","4"],
    **{n:DUAL+["--threads","4","--decode-m1"] for n in ("m16","m32","m64",*AFFINE,*MIXED)},
    "all":DUAL+["--attention-threads","4"],
    "mask":["--drop-pack-pages","--split-cores"],
}

if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--hidden",action="store_true")
    ap.add_argument("--native",action="store_true",help="do not impose OpenMP wait policy")
    ap.add_argument("--rounds",type=int,default=1)
    ap.add_argument("--steps",type=int,default=24)
    ap.add_argument("--names",nargs="+",choices=["custom","kv","opt","bind","serial",*RK,*TUNINGS],
                    default=["opt","rk8","custom","fp16"])
    ap.add_argument("--cases",nargs="+")
    a=ap.parse_args()
    cases=json.loads(Path("cases.json").read_text())
    with open(a.out,"x") as f:
        for i in range(a.rounds):
            for case in a.cases or (["zh","wiki"] if a.hidden else ["short","long"]):
                k=i%len(a.names)
                for name in a.names[k:]+a.names[:k]:
                    r=trial(name,case,cases[case],1 if a.hidden else a.steps,a.hidden,a.native)
                    print(json.dumps(dict(trial=i,**r),ensure_ascii=False),file=f,flush=True)
                    m=r["marks"]
                    print(i,case,name,r["sha256"] if a.hidden else
                          (len(r["ids"]),round((m[2][1]-m[1][1])/1e6),
                           round((m[-1][1]-m[2][1])/1e6/(len(m)-3),2),round(m[-1][3]/1024)),flush=True)
