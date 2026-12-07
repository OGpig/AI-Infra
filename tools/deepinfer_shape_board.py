"""RK3576: compare prefill shape buckets, keeping the logical prompt and decode path fixed."""
import argparse
import json
import os
import subprocess
import tempfile

from compute_split_board import config
from ttft_check_logits import check


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["bench", "verify"])
    ap.add_argument("output")
    ap.add_argument("--lengths", nargs="+", type=int, default=[30, 65, 96, 229])
    ap.add_argument("--rounds", type=int, default=3)
    args = ap.parse_args()
    exe, pkg = "./shape-run", "../direct-matmul-dec06/cpp/pkg9"
    for k in list(os.environ):
        if k.startswith(("QWEN_", "TTFT_", "OMP_", "GOMP_")):
            del os.environ[k]
    os.environ.update(config("4:0:big"))
    base = json.loads(subprocess.check_output([exe, "tokenize", pkg, "--prompt", "\u4f60\u597d"]))["ids"]
    assert len(base) == 30
    with open(args.output, "x") as f:
        for i in range(args.rounds if args.action == "bench" else 1):
            for j,n in enumerate(args.lengths):
                assert n >= len(base)
                ids = base[:24] + ([108386, 3837]*n)[:n-29] + base[25:]
                assert len(ids) == n
                ref = None
                for m in ((32,64) if (i+j)%2 == 0 else (64,32)):
                    opts = ["--ids", ",".join(map(str, ids)), "--prefill-rows", str(m)]
                    if args.action == "verify":
                        with tempfile.TemporaryDirectory() as tmp:
                            obs = check(exe, pkg, opts, 2, tmp)
                        if ref is not None:
                            assert obs == ref, (n,m,obs,ref)
                        ref = obs
                    else:
                        argv = [exe,"generate",pkg,*opts,"--steps","1"]
                        p = subprocess.run(argv,env=dict(os.environ,TTFT_PHASES="1"),
                                           capture_output=True,text=True,check=True)
                        result = json.loads(p.stdout)
                        assert result["prompt_ids"] == ids and result["prefill_rows"] == m
                        marks = {v[1]: int(v[2]) for l in p.stderr.splitlines()
                                 if (v:=l.split()) and v[0]=="TTFT_PHASE"}
                        ms = lambda a,b: (marks[b]-marks[a])/1e6
                        obs = dict(ttft_ms=ms("ready","first"), math_ms=ms("ready","prefill_math_done"),
                                   load_ms=ms("main","ready"), tile_calls=result["tile_calls"],
                                   generated=result["generated"], argv=argv)
                    print(json.dumps(dict(n=n,m=m,repeat=i,**obs)),file=f,flush=True)
                    print(args.action,i,n,m,obs.get("ttft_ms",obs["generated"]),flush=True)


if __name__ == "__main__":
    main()
