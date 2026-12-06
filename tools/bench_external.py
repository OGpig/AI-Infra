#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tools/bench_external.py —— 给"不输出分阶段计时"的外部程序补上部署指标。

做法：起子进程，每 20 ms 采一次 /proc/<pid>/status（VmRSS/VmHWM）、
RK3576 NPU 频率与负载、SoC 温度；结束后从程序 stdout 的 JSON 取总耗时，
并按多次运行做差得到"每个生成 token"的成本（含 lm_head）。

用法（板端）：
    python3 bench_external.py --repeats 1,11,21 -- ./qwen-run generate pkg --prompt 你好 --kv fp32 --steps {n}
    # {n} 会被替换成 repeats 里的值；-- 之后是命令模板
"""
import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time

NPU_FREQ = "/sys/class/devfreq/27700000.npu/cur_freq"
NPU_LOAD = "/sys/kernel/debug/rknpu/load"
TEMP = "/sys/class/thermal/thermal_zone0/temp"


def read_int(path, default=0):
    try:
        with open(path) as f:
            return int(f.read().strip())
    except Exception:
        return default


def npu_load():
    try:
        with open(NPU_LOAD) as f:
            vals = [int(x) for x in re.findall(r":\s*(\d+)%", f.read())]
        return sum(vals) / len(vals) if vals else -1.0
    except Exception:
        return -1.0


class Sampler(threading.Thread):
    def __init__(self, pid, interval=0.02):
        super().__init__(daemon=True)
        self.pid = pid
        self.interval = interval
        self.stop = False
        self.samples = []

    def run(self):
        status = f"/proc/{self.pid}/status"
        while not self.stop:
            rss = hwm = -1
            try:
                with open(status) as f:
                    for line in f:
                        if line.startswith("VmRSS:"):
                            rss = int(line.split()[1])
                        elif line.startswith("VmHWM:"):
                            hwm = int(line.split()[1])
            except FileNotFoundError:
                break
            self.samples.append((time.time(), rss, hwm, read_int(NPU_FREQ), npu_load(), read_int(TEMP)))
            time.sleep(self.interval)


def run_once(template, n):
    cmd = [a.replace("{n}", str(n)) for a in template]
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    s = Sampler(p.pid)
    s.start()
    out, err = p.communicate()
    s.stop = True
    s.join()
    wall = time.time() - t0
    text = out.decode("utf-8", "replace")
    m = re.search(r"\{.*\}\s*$", text, re.S)
    doc = json.loads(m.group()) if m else {}
    samples = s.samples or [(0, -1, -1, 0, -1, 0)]
    return {
        "n": n, "wall_s": wall, "program_s": doc.get("seconds"),
        "rss_max_mib": max(x[1] for x in samples) / 1024.0,
        "hwm_mib": max(x[2] for x in samples) / 1024.0,
        "npu_freq_mhz": max(x[3] for x in samples) / 1e6,
        "npu_load_avg": sum(x[4] for x in samples) / len(samples),
        "temp_c": max(x[5] for x in samples) / 1000.0,
        "text": doc.get("text"), "generated": doc.get("generated"),
        "tile_calls": doc.get("tile_calls"), "kv_payload": doc.get("kv_payload_bytes"),
        "rc": p.returncode, "stderr": err.decode("utf-8", "replace")[-400:],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repeats", default="1,11")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        sys.exit("需要命令模板，放在 -- 之后")
    reps = [int(x) for x in a.repeats.split(",")]
    rows = []
    for n in reps:
        r = run_once(cmd, n)
        rows.append(r)
        print(f"  steps={n:3d} wall={r['wall_s']:.2f}s prog={r['program_s']} "
              f"RSS={r['rss_max_mib']:.0f}MiB HWM={r['hwm_mib']:.0f}MiB "
              f"NPU={r['npu_freq_mhz']:.0f}MHz/{r['npu_load_avg']:.0f}% "
              f"T={r['temp_c']:.1f}C rc={r['rc']}")
    base = rows[0]
    out = {"runs": rows}
    if len(rows) >= 2:
        d_n = rows[-1]["n"] - rows[0]["n"]
        t0, t1 = rows[0]["program_s"], rows[-1]["program_s"]
        if t0 and t1 and d_n > 0:
            per_tok = (t1 - t0) / d_n
            out.update({
                "first_point_s": round(t0, 3),
                "per_generated_token_ms": round(per_tok * 1000, 2),
                "decode_tok_s": round(1.0 / per_tok, 2),
            })
            # TTFT 只有在第一点就是 steps=1 时才精确（此时总时长=prompt+1 次 logits）
            if rows[0]["n"] == 1:
                out["ttft_ms"] = round(t0 * 1000, 1)
            print("\n  decode ≈ %.2f tok/s（每 token %.1f ms）%s"
                  % (1.0 / per_tok, per_tok * 1000,
                     ("   TTFT %.1f ms" % (t0 * 1000)) if rows[0]["n"] == 1 else
                     "   (TTFT 需首点 steps=1)"))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
