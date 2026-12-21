"""Run from the board's int8-mixed directory. No changes to clocks or model files."""
import ctypes
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

# One process per little core. Same allocation and same copy size in all runs.
# hot touches only 8 KiB per process, stream cycles over 32 MiB per process.
BLOCK = 4096
SPAN = 16 << 20


def worker(core, kind):
    os.sched_setaffinity(0, {core})
    src = ctypes.create_string_buffer(SPAN)
    dst = ctypes.create_string_buffer(SPAN)
    a, b = ctypes.addressof(src), ctypes.addressof(dst)
    ctypes.memset(a, 37, SPAN)
    ctypes.memset(b, 95, SPAN)
    mask = SPAN - 1 if kind == "stream" else 0
    print("ready", flush=True)
    begin = time.monotonic()
    offset = copied = 0
    while time.monotonic() - begin < 100:
        if kind == "idle":
            time.sleep(.1)
            continue
        for _ in range(1024):
            ctypes.memmove(b + offset, a + offset, BLOCK)
            offset = (offset + BLOCK) & mask
        copied += 1024 * BLOCK
        if copied % (256 << 20) == 0:
            print(time.monotonic_ns(), copied, flush=True)


def snapshot():
    def number(path):
        return int(Path(path).read_text())
    return [time.monotonic_ns(),
            number("/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq"),
            number("/sys/class/devfreq/27700000.npu/cur_freq"),
            max(number(p) for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"))]


def run(kind, index, args):
    helpers = []
    traffic = []
    samples = []
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GOMP_", "OMP_"))}
    env["INT8_EVAL"] = "1"
    try:
        for core in [0, 1]:
            p = subprocess.Popen([sys.executable, __file__, "worker", str(core), kind],
                                 stdout=subprocess.PIPE, text=True)
            helpers.append(p)
            assert p.stdout.readline().strip() == "ready"
        begin = time.monotonic()
        with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env) as infer:
            try:
                while infer.poll() is None:
                    samples.append(snapshot())
                    if time.monotonic() - begin > 90 or samples[-1][-1] > 80000:
                        raise RuntimeError(("time or temperature guard",time.monotonic()-begin,samples[-1]))
                    time.sleep(.05)
                log = infer.stdout.read().decode("utf-8","replace")
                assert infer.returncode == 0, log[-1200:]
            finally:
                if infer.poll() is None:
                    infer.kill()
        assert all(p.poll() is None for p in helpers)
    finally:
        for p in helpers:
            p.terminate()
            traffic.append([list(map(int,line.split())) for line in p.communicate()[0].splitlines()])
    marks = [(tag,int(ns),float(cpu),int(rss)) for tag,ns,cpu,rss in
             re.findall(r"EVAL (\S+) (\d+) ([\d.]+) (\d+)",log)]
    cap = len(args[args.index("--ids")+1].split(",")) + 23
    assert "topk -> 256" in log and f"KV_CAPACITY {cap}" in log and len(marks) == 26, log[:1200]
    return dict(kind=kind,round=index,argv=args,marks=marks,samples=samples,
                copy_progress=traffic,log=[s for s in log.splitlines() if not s.startswith("EVAL ")])


if __name__ == "__main__":
    if sys.argv[1] == "worker":
        worker(int(sys.argv[2]), sys.argv[3])
    else:
        os.sched_setaffinity(0, {2, 3})
        case = next(x for x in map(json.loads, open("bench.jsonl")) if x["name"] == "w60")
        args = ["taskset","-c","4-7","./infer","../../models/Qwen2.5-0.5B-Instruct",
                "--ids",",".join(map(str,json.loads(Path("cases.json").read_text())["long"])),
                "--steps","24","--pack","w60.pack","--bits","8","--mode","npu-all",
                "--kbatch","64","--head-threads","4","--drop-pack-pages","--reuse-workers",
                "--split-cores","--threads","4","--decode-m1"]
        assert case["argv"] == args
        if len(sys.argv) > 2 and sys.argv[2] == "length":
            # 103 + 896 (14 complete blocks). Keep the 39-row tail, first
            # 24 template IDs and final prompt intact. Synthetic stress only.
            pos = args.index("--ids")+1
            raw = args[pos].split(",")
            longer = args.copy()
            longer[pos] = ",".join(raw[:24]+raw[24:88]*14+raw[24:])
            with open(sys.argv[1],"x") as out:
                for i in range(3):
                    for command in ([args,longer] if i%2==0 else [longer,args]):
                        row = run("idle", i, command)
                        marks = row["marks"]
                        print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
                        print(i,len(command[pos].split(",")), (marks[2][1]-marks[1][1])/1e6,
                              (marks[-1][1]-marks[2][1])/23e6,flush=True)
            sys.exit()
        order = ["idle","hot","stream"]
        with open(sys.argv[1],"x") as out:
            for i in range(3):
                for condition in order[i:] + order[:i]:
                    row = run(condition, i, args)
                    marks = row["marks"]
                    assert [int(m[0][6:]) for m in marks[2:]] == case["ids"]
                    print(json.dumps(row,ensure_ascii=False),file=out,flush=True)
                    print(i,condition,"TTFT/TPOT", (marks[2][1]-marks[1][1])/1e6,
                          (marks[-1][1]-marks[2][1])/23e6,flush=True)
