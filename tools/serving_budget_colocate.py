"""Synthetic soft-deadline co-tenant. CPU 6 and 7 each need 2 ms CPU every 10 ms."""
import argparse
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import tempfile
import time

from serving_budget_board import EXE, PKG, run


def peer(core, stop, started, path):
    os.sched_setaffinity(0, {core})
    release = time.monotonic_ns()
    rows = []
    started.set()
    while not stop.is_set():
        slack = release-time.monotonic_ns()
        if slack > 0:
            time.sleep(slack/1e9)
        goal = time.process_time_ns()+2_000_000
        while time.process_time_ns()<goal:
            pass
        rows.append([release,time.monotonic_ns()])
        release += 10_000_000
    Path(path).write_text(json.dumps(rows))


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("out")
    args=ap.parse_args()
    short=json.loads(subprocess.check_output([EXE,"tokenize",PKG,"--prompt","\u4f60\u597d"]))["ids"]
    ids=short[:24]+[108386,3837]*100+short[25:]
    modes=["dedicated/tile","passive/tile","shared/tile"]
    with open(args.out,"x") as f:
        for trial in range(3):
            for mode in modes[trial:]+modes[:trial]:
                with tempfile.TemporaryDirectory() as d:
                    stop=mp.Event()
                    procs=[]
                    try:
                        for core in (6,7):
                            e=mp.Event()
                            p=mp.Process(target=peer,args=(core,stop,e,Path(d)/str(core)))
                            p.start()
                            procs.append(p)
                            if not e.wait(3):
                                raise RuntimeError("peer did not start")
                        row=run(mode,ids,8,"fp32",False)
                    finally:
                        stop.set()
                        for p in procs:
                            p.join(3)
                            if p.is_alive():
                                p.terminate()
                                p.join()
                    assert all(p.exitcode==0 for p in procs)
                    a=next(m[1] for m in row["marks"] if m[0]=="ready")
                    ts=[m[1] for m in row["marks"] if m[0].startswith("token_")]
                    # Classify by release, not completion; late jobs must not disappear.
                    peer_rows={str(c):[z for z in json.loads((Path(d)/str(c)).read_text())
                                       if a<=z[0]<ts[-1]] for c in (6,7)}
                    assert all(peer_rows.values())
                    print(json.dumps(dict(trial=trial,peers=peer_rows,**row)),file=f,flush=True)
                    print(trial,mode,round(row["tpot"],2),flush=True)


if __name__=="__main__":
    main()
