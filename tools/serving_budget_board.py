"""Board-side interleaved latency/CPU trials; isolated logits checks (no dump during timing)."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

EXE = "./budget-run"
PKG = "../direct-matmul-dec06/cpp/pkg9"
MODES = ["dedicated/full", "dedicated/tile", "passive/tile", "shared/tile"]


def run(mode, ids, steps, kv, verify):
    budget, head = mode.split("/")
    argv = ["sh", "./rk3576-budget.sh", budget, EXE, "generate", PKG, "--ids",
            ",".join(map(str, ids)), "--steps", str(steps), "--kv", kv, "--greedy-head", head]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("QWEN_", "TTFT_", "OMP_", "GOMP_"))}
    with tempfile.TemporaryDirectory() as d:
        if verify:
            argv.extend(["--dump",d+"/row"])
        env.update(TTFT_PHASES="1", TTFT_TOKENS="1")
        proc = subprocess.run(argv, env=env, check=True, capture_output=True, text=True)
        data = json.loads(proc.stdout)
        assert data["prompt_ids"] == ids
        logits = [hashlib.sha256(Path(f"{d}/row.step{i}.npy").read_bytes()).hexdigest()
                  for i in range(len(data["generated"]))] if verify else []
    marks = [(f[1], int(f[2]), float(f[3])+float(f[4]), int(f[8]))
             for l in proc.stderr.splitlines() if (f:=l.split()) and f[0]=="TTFT_PHASE"]
    ready, = (m for m in marks if m[0]=="ready")
    tokens = [m for m in marks if m[0].startswith("token_")]
    assert len(tokens)>=2 and [int(t[0][6:]) for t in tokens]==data["generated"]
    a,b = tokens[0], tokens[-1]
    delta = lambda a,b:(b[1]-a[1])/1e6
    return dict(mode=mode, n=len(ids), kv=kv, argv=argv, marks=marks, logits=logits,
                ids=data["generated"], calls=data["tile_calls"], ttft=delta(ready,a),
                tpot=delta(a,b)/(len(tokens)-1), prefill_cpu_ms=a[2]-ready[2],
                decode_cpu_ms=(b[2]-a[2])/(len(tokens)-1), hwm_mib=b[3]/1024,
                head_first_ms=delta(next(m for m in marks if m[0]=="cleanup_done"),a))


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("action", choices=["bench","verify"])
    ap.add_argument("output")
    ap.add_argument("--rounds",type=int,default=4)
    ap.add_argument("--lengths",type=int,nargs="+",default=[30,229])
    ap.add_argument("--modes",nargs="+",default=MODES,choices=MODES+["balanced/tile"])
    args=ap.parse_args()
    short=json.loads(subprocess.check_output([EXE,"tokenize",PKG,"--prompt","\u4f60\u597d"]))["ids"]
    assert len(short)==30
    verify=args.action=="verify"
    refs={}
    with open(args.output,"x") as f:
        for i in range(1 if verify else args.rounds):
            for n in args.lengths:
                ids=short if n==30 else short[:24]+([108386,3837]*n)[:n-29]+short[25:]
                assert len(ids)==n
                for kv in (["fp32","int8"] if verify else ["fp32"]):
                    modes=args.modes
                    for mode in modes[i%len(modes):]+modes[:i%len(modes)]:
                        row=run(mode,ids,3 if kv=="int8" else 8,kv,verify)
                        sig=(row["ids"], row["calls"],row["logits"])
                        assert refs.setdefault((n,kv),sig)==sig,(n,kv,mode)
                        print(json.dumps(dict(trial=i,**row)),file=f,flush=True)
                        print(i,n,mode,round(row["ttft"]),round(row["tpot"],2),round(row["decode_cpu_ms"],2),flush=True)
