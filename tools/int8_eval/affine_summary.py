"""Rebuild the paired quality/latency comparison from archived data (stdlib only)."""
import json
import math
from pathlib import Path
import sys

from board import AFFINE, RK
from summary import group, read


def main(root):
    def load(name):
        return json.loads((root / name).read_text(encoding="utf-8"))

    cases = load("cases.json")
    score = load("affine-score.json")
    hidden = read(root / "hidden.jsonl")
    bench = read(root / "bench.jsonl")
    names = [*AFFINE, *RK]
    keys = score["group_cases"]["all"]
    assert len(hidden) == len(keys)*len(names) and len(bench) == 3*len(names)
    for row in hidden + bench:
        name = row["name"]
        assert name in names and row["native"]
        assert ",".join(map(str,cases[row["case"]])) in row["argv"]
        if name in AFFINE:
            aw, aa = AFFINE[name]
            assert ("--affine-a" in row["argv"]) == aa
            assert ("affine.pack" if aw else "symmetric.pack") in row["argv"]
            assert "--decode-m1" in row["argv"] and row["argv"][row["argv"].index("--kbatch")+1]=="64"
            assert any("topk -> 256" in line for line in row["log"])
    previous = read(root.parent / "int8-dec14" / "split-check.jsonl")
    for key in ("zh", "wiki"):
        expected = next(r for r in previous if r["case"] == key and r["name"] == "m64")
        assert next(r for r in hidden if r["name"]=="sym" and r["case"]==key)["sha256"]==expected["sha256"]
    for name in names:
        trials = [r for r in bench if r["name"] == name]
        assert sorted(r["trial"] for r in trials) == [0, 1, 2]
        assert all(r["case"]=="long" and len(r["ids"])==24 for r in trials)
        assert len({tuple(r["ids"]) for r in trials}) == 1
        assert {r["case"] for r in hidden if r["name"]==name} == set(keys)
    perf = group(bench, cases)
    output = {}
    for name in ["hf"] + names:
        subset = {k:score["cases"][k][name] for k in keys}
        for k,r in subset.items():
            assert r["norm_diagnostic"] == "closer_to_post_norm"
            assert len(r["token_nll"]) == r["n"] == len(cases[k])-1
            assert math.isclose(math.fsum(r["token_nll"]),r["nll"])
        breakdown = {}
        for grp, parts in score["group_cases"].items():
            vals = score["groups"][grp][name]
            n = sum(subset[k]["n"] for k in parts)
            nll = sum(subset[k]["nll"] for k in parts)
            assert n==vals["n"] and math.isclose(math.exp(nll/n),vals["ppl"])
            breakdown[grp] = dict(n=n, ppl=round(vals["ppl"],4),
                accuracy_pct=round(vals["top1_accuracy"]*100,2),
                agreement_pct=round(vals["top1_agreement_hf"]*100,2),
                better_than_sym=sum(subset[k]["nll"] < score["cases"][k]["sym"]["nll"] for k in parts))
        # Fixed positions identified in the earlier experiment, one-based targets.
        probs = {word:math.exp(-subset["zh"]["token_nll"][pos-1])*100
                 for pos,word in [(45,"请求"),(75,"矩阵"),(1,"设备")]}
        timing = perf.get("long:"+name)
        output[name] = dict(quality=breakdown, original_zh_probability_pct=probs, timing=timing)
        print(name, *[breakdown[g]["ppl"] for g in ("old_zh","all_zh","all_wiki","all")],
              breakdown["all"]["accuracy_pct"], breakdown["all"]["agreement_pct"],
              *([timing[v] for v in ("ttft","tpot","tps","hwm","dec_cpu","dec_npu0","dec_npu1")] if timing else []))
    (root / "summary.json").write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path("results/int8-affine"))
