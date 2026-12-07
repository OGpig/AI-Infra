"""RK3576-only: collect private ftrace timelines separately from untraced trials."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import tempfile

MODES = ["off", "serial", "overlap", "reuse"]
PKG = "../direct-matmul-dec06/cpp/pkg9"
EXE = "./qwen-probe"


def run(mode, ids, extra=None):
    env = dict(os.environ, QWEN_GATE_SCHEDULE=mode, TTFT_PHASES="1")
    env.pop("QWEN_TRACE_MARKER", None)
    env.update(extra or {})
    argv = [EXE, "generate", PKG, "--ids", ",".join(map(str, ids)), "--steps", "1"]
    proc = subprocess.run(argv, capture_output=True, text=True, env=env, check=True)
    marks = {a[1]: int(a[2]) for line in proc.stderr.splitlines()
             if (a := line.split()) and a[0] == "TTFT_PHASE"}
    row = json.loads(proc.stdout)
    assert row["prompt_ids"] == ids
    return dict(mode=mode, input_ids=ids, generated=row["generated"], argv=argv,
                ttft_ms=(marks["first"]-marks["ready"])/1e6,
                math_ms=(marks["prefill_math_done"]-marks["ready"])/1e6,
                tile_calls=row["tile_calls"])


def trace(mode, ids, out):
    inst = Path("/sys/kernel/debug/tracing/instances") / f"qwen_gate_{os.getpid()}"
    inst.mkdir()
    def put(name, value):
        (inst/name).write_text(value)
    try:
        put("tracing_on", "0")
        put("trace_clock", "mono")
        put("buffer_size_kb", "1024")
        put("set_ftrace_filter", "rknpu_job_schedule rknpu_core0_irq_handler rknpu_core1_irq_handler")
        put("current_tracer", "function")
        put("events/sched/sched_switch/filter",
            'prev_comm == "qwen-prep" || next_comm == "qwen-prep" || prev_comm == "qwen-probe" || next_comm == "qwen-probe"')
        put("events/sched/sched_switch/enable", "1")
        put("tracing_on", "1")
        run(mode, ids, {"QWEN_TRACE_MARKER": str(inst/"trace_marker")})
        put("tracing_on", "0")
        for stat in (inst/"per_cpu").glob("cpu*/stats"):
            fields = dict(line.split(":", 1) for line in stat.read_text().splitlines() if ":" in line)
            assert int(fields["overrun"]) == 0 and int(fields["dropped events"]) == 0, fields
        with gzip.open(out, "xt") as f:
            f.write((inst/"trace").read_text())
    finally:
        put("tracing_on", "0")
        inst.rmdir()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("trace", "bench", "verify"))
    ap.add_argument("--reference", help="previous full-logit hashes (ttft-dec07-logits.jsonl)")
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ids = json.loads(subprocess.check_output([EXE, "tokenize", PKG, "--prompt", "你好"]))["ids"]
    if args.long:
        ids = ids[:24] + [108386, 3837]*100 + ids[25:]
    if args.action == "verify":
        from ttft_check_logits import check
        refs = {r["case"]: r for r in map(json.loads, Path(args.reference).read_text().splitlines())}
        cases = [("short", ids, 4), ("single", [108386], 2), ("tail", [108386]*65, 2),
                 ("long", ids[:24]+[108386,3837]*100+ids[25:], 2)]
        with open(args.out, "x") as f:
            for mode in MODES[1:]:
                os.environ["QWEN_GATE_SCHEDULE"] = mode
                for tag, case, steps in cases:
                    with tempfile.TemporaryDirectory() as scratch:
                        r = check(EXE, PKG, ["--ids", ",".join(map(str,case))], steps, scratch)
                    assert dict(case=tag, **r) == refs[tag], (tag, mode, r)
                    print(json.dumps(dict(mode=mode, case=tag, **r)), file=f, flush=True)
    elif args.action == "trace":
        for mode in MODES[1:]:
            trace(mode, ids, args.out+"-"+mode+".trace.gz")
    else:
        with open(args.out, "x") as f:
            for i in range(args.rounds):
                j = i % len(MODES)
                for mode in MODES[j:]+MODES[:j]:
                    row = dict(run(mode, ids), trial=i)
                    print(json.dumps(row), file=f, flush=True)
                    print(i, mode, round(row["ttft_ms"], 2), flush=True)


if __name__ == "__main__":
    main()
