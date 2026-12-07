"""RK3576: identical prompt IDs, fresh processes, external sampler and isolated trace."""
import argparse
from contextlib import contextmanager, nullcontext
import gzip
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from compute_split_board import config
from ttft_board import sample

PKG = "../direct-matmul-dec06/cpp/pkg9"
RK = "/userdata/ai-infra/models/qwen2.5-0.5b_w4a16.rkllm"


@contextmanager
def trace(path):
    inst = Path("/sys/kernel/debug/tracing/instances") / f"stage_compare_{os.getpid()}"
    inst.mkdir()
    def put(k, v):
        (inst / k).write_text(v)
    try:
        put("tracing_on", "0")
        put("trace_clock", "mono")
        put("buffer_size_kb", "4096")
        put("set_ftrace_filter", "rknpu_job_schedule rknpu_core0_irq_handler rknpu_core1_irq_handler")
        put("current_tracer", "function")
        for event in ("sched_switch", "sched_process_fork"):
            put(f"events/sched/{event}/enable", "1")
        put("tracing_on", "1")
        yield inst / "trace_marker"
        put("tracing_on", "0")
        for f in (inst / "per_cpu").glob("cpu*/stats"):
            counters = dict(l.split(":", 1) for l in f.read_text().splitlines() if ":" in l)
            assert int(counters["overrun"]) == int(counters["dropped events"]) == 0, counters
        with gzip.open(path, "xb") as out, (inst / "trace").open("rb") as src:
            shutil.copyfileobj(src, out)
    finally:
        put("tracing_on", "0")
        inst.rmdir()


def run(name, ids, steps, tracefile=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("QWEN_", "OMP_", "GOMP_"))}
    env.update(TTFT_PHASES="1", TTFT_TOKENS="1", LLM_BENCH_EXTERNAL_SAMPLER="1")
    with tempfile.TemporaryDirectory() as tmp:
        result = tmp + "/result"
        argv = ["--ids", ",".join(map(str, ids)), "--out", result]
        if name == "rk":
            argv = ["./stage-rk", "--model", RK, "--no-chat", "--no-warmup",
                    "--max-new-tokens", str(steps), "--prompt-tokens", str(len(ids))] + argv
        else:
            assert name in ("custom", "opt", "optpair", "opt1")
            env.update(config("4:0:big"), QWEN_PROFILE="1")
            if name == "optpair":
                env["QWEN_DECODE_PAIR"] = "1"
            if name == "opt1":
                env["QWEN_COMPUTE_THREADS"] = "1"
            exe = "stage-custom" if name == "custom" else "stage-opt"
            argv = ["./" + exe, "generate", PKG, "--steps", str(steps)] + argv
        samples = []
        with trace(tracefile) if tracefile else nullcontext():
            with open(tmp + "/stdout", "w") as out, open(tmp + "/stderr", "w") as err:
                launch = time.monotonic_ns()
                proc = subprocess.Popen(argv, env=env, stdout=out, stderr=err)
                while proc.poll() is None:
                    try:
                        s = sample(proc.pid)
                        stat = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
                        samples.append(s + [int(stat[11]) + int(stat[12])])
                    except (FileNotFoundError, ProcessLookupError):
                        pass
                    time.sleep(.018)
        log = Path(tmp + "/stderr").read_text()
        if proc.returncode:
            raise RuntimeError(log + Path(tmp + "/stdout").read_text())
        payload = json.loads(Path(result).read_text())
    marks, tokens, waiting = {}, [], []
    for line in log.splitlines():
        if not line.startswith("TTFT_PHASE "):
            continue
        _, tag, ns, user, sys, *counts = line.split()
        m = [int(ns), float(user), float(sys), *map(int, counts)]
        if tag.startswith(("token_", "waiting_")):
            (waiting if tag.startswith("waiting") else tokens).append([int(tag.split("_")[1]), *m])
        else:
            marks[tag] = m
    assert payload["prompt_ids"] == ids and len(tokens) >= 2
    if name == "rk":
        assert len(tokens) == payload["generated_tokens"]
    else:
        assert [t[0] for t in tokens] == payload["generated"]
    return dict(name=name, ids=ids, steps=steps, pid=proc.pid, launch=launch, marks=marks,
                tokens=tokens, waiting=waiting, samples=samples, hz=os.sysconf("SC_CLK_TCK"),
                text=payload.get("output_text", payload.get("text")),
                profile=[l for l in log.splitlines() if l.startswith(("[profile]", "[prefill]"))],
                argv=argv, env={k:v for k,v in env.items() if k.startswith(("TTFT_", "OMP_", "QWEN_", "LLM_BENCH_"))})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default="rk,custom")
    ap.add_argument("--lengths", default="30,229")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    short = json.loads(subprocess.check_output(["./stage-custom", "tokenize", PKG, "--prompt", "\u4f60\u597d"]))["ids"]
    cases = {30: short, 229: short[:24] + [108386, 3837]*100 + short[25:]}
    names = a.names.split(",")
    with open(a.out, "x") as f:
        for i in range(a.rounds):
            for n in map(int, a.lengths.split(",")):
                assert len(cases[n]) == n
                for name in names[i % len(names):] + names[:i % len(names)]:
                    row = run(name, cases[n], a.steps, f"{a.out}-{name}-{n}-{i}.gz" if a.trace else None)
                    print(json.dumps(dict(trial=i, **row)), file=f, flush=True)
                    ts = [t[1] for t in row["tokens"]]
                    print(i, n, name, [t[0] for t in row["tokens"]], "waiting", len(row["waiting"]),
                          "ttft/tpot ms", round((ts[0]-row["marks"]["ready"][0])/1e6, 1),
                          round((ts[-1]-ts[0])/(len(ts)-1)/1e6, 1), row["profile"][:1], flush=True)
