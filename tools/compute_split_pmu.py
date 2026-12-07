"""Run the optional PMU binary on one big CPU; print raw counts, not a DDR estimate."""
import json
import os
from pathlib import Path
import subprocess
import sys
from compute_split_board import PKG, config

def main(out):
    os.sched_setaffinity(0,{4})
    ids=json.loads(subprocess.check_output(["./qwen-pmu","tokenize",PKG,"--prompt","你好"]))["ids"]
    ids=ids[:24]+[108386,3837]*100+ids[25:]
    with Path(out).open("x") as f:
        for i in range(3):
            for t in ([0,1] if i%2==0 else [1,0]):
                mode=f"{t}:0:one";env=os.environ.copy();env.update(config(mode))
                p=subprocess.run(["./qwen-pmu","generate",PKG,"--ids",",".join(map(str,ids)),"--steps","1"],
                                 text=True,capture_output=True,check=True,env=env)
                marks=[l for l in p.stderr.splitlines() if l.startswith("PMU ")]
                rec=dict(mode=mode,trial=i,raw=marks)
                if marks and marks[0].split()[1].isdigit():
                    enabled,running,cycles,instructions,refill=map(int,marks[0].split()[1:])
                    assert running>0 and cycles>0
                    rec.update(run_fraction=running/enabled,cycles=cycles,instructions=instructions,
                               ipc=instructions/cycles,l2_refill=refill)
                print(json.dumps(rec),file=f,flush=True)
                print(mode,rec.get("ipc",marks),flush=True)

if __name__=="__main__": main(sys.argv[1])
