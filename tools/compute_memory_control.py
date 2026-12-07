"""Bounded contention test: identical big-core inference, four independent little-core loads."""
import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import subprocess
import time
from compute_split_board import EXE, PKG, bench


def worker(core,kind,channel):
    os.sched_setaffinity(0,{core})
    n=16*1024**2
    if kind=="copy":
        a=ctypes.create_string_buffer(n); b=ctypes.create_string_buffer(n)
        ctypes.memset(a,0x5A,n); ctypes.memset(b,0xA5,n)
    channel.send("ready")
    start=time.monotonic(); count=0
    while not channel.poll() and time.monotonic()-start<35:
        if kind=="copy":
            ctypes.memmove(b,a,n); a,b=b,a
            count+=2*n  # logical read + write bytes, not a DRAM performance counter
        else:
            hashlib.pbkdf2_hmac("sha256",b"x",b"y",2048)
    channel.send(count/(time.monotonic()-start))
    channel.close()


def measure(kind,ids):
    procs=[]
    try:
        if kind!="idle":
            for i in range(4):
                parent,child=mp.Pipe()
                p=mp.Process(target=worker,args=(i,kind,child))
                p.start(); child.close(); procs.append((p,parent))
            for p,ch in procs:
                if not ch.poll(6) or ch.recv()!="ready": raise RuntimeError("load startup failed")
        ret=bench("4:0:big",ids)
        for _,ch in procs: ch.send("stop")
        rates=[ch.recv() for _,ch in procs]
        return dict(ret,load=kind,background_logical_GBs=sum(rates)/1e9)
    finally:
        for p,ch in procs:
            p.join(.5)
            if p.is_alive(): p.terminate(); p.join()
            ch.close()


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",required=True); args=ap.parse_args()
    short=json.loads(subprocess.check_output([EXE,"tokenize",PKG,"--prompt","你好"]))["ids"]
    ids=short[:24]+[108386,3837]*100+short[25:]
    modes=["idle","compute","copy"]
    with Path(args.out).open("x") as out:
        for i in range(3):
            for mode in modes[i:]+modes[:i]:
                row=measure(mode,ids);print(json.dumps(dict(trial=i,**row)),file=out,flush=True)
                print(i,mode,round(row["ttft_ms"]),flush=True)
