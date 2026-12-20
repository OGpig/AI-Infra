"""Check paired inputs and summarize mixed and uniform W8A8 measurements."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path

from board import AFFINE, MIXED
from summary import group, read


OPS = ("qkv", "o", "gate", "up", "down")


def data(path):
    return json.loads(path.read_text(encoding="utf8"))


def policies(root):
    errors = data(root/"calibration.json")["normalized_mse"]
    keys = {f"L{layer}.{op}" for layer in range(24) for op in OPS}
    assert set(errors) == keys
    mappings = {name:dict.fromkeys(keys, name) for name in AFFINE}
    for name in MIXED:
        items = (root/(name+".tsv")).read_text().splitlines()
        mapping = dict(line.split() for line in items)
        assert len(items) == 120 and set(mapping) == keys and set(mapping.values()) <= set(AFFINE)
        mappings[name] = mapping
    output = {}
    for name, policy in mappings.items():
        output[name] = dict(
            per_operation={op:dict(Counter(policy[f"L{i}.{op}"] for i in range(24))) for op in OPS},
            count=dict(Counter(policy.values())),
            slots=sum(sum(AFFINE[m]) for m in policy.values()),
            mean_nmse=math.fsum(errors[k][mode] for k,mode in policy.items())/120)
    assert output["budget"]["slots"] == output["w60"]["slots"] == 60
    assert output["best"]["slots"] <= 120
    for record in data(root/"weights.json"):
        counts = output[Path(record["path"]).stem]["count"]
        assert Counter(record["policy_projections"]) == Counter(counts)
    return mappings, output


def plot(root, mappings):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    names = ["budget", "w60", "best"]
    colors = ["#e1e6ed", "#00776d", "#c26210", "#6346a4"]
    labels = ["Symmetric W and A", "Affine W only", "Affine A only", "Affine W and A"]
    titles = ["30 projection groups, both operands", "60 projection groups, weights only",
              "120 affine operands, allocated by minimum local error"]
    fig, axes = plt.subplots(3, 1, figsize=(12,8))
    fig.subplots_adjust(top=.81, bottom=.074, left=.08, right=.97, hspace=.55)
    for ax, name, title in zip(axes, names, titles):
        grid = [[list(AFFINE).index(mappings[name][f"L{i}.{op}"]) for i in range(24)] for op in OPS]
        ax.imshow(grid, cmap=ListedColormap(colors), aspect="auto", vmin=0, vmax=3)
        ax.set_title(title, loc="left", fontsize=12, weight="bold", pad=8)
        ax.set_xticks(range(24))
        ax.set_yticks(range(5), ["QKV", "O", "gate", "up", "down"])
        ax.set_xticks([i-.5 for i in range(25)], minor=True)
        ax.set_yticks([i-.5 for i in range(6)], minor=True)
        ax.grid(which="minor", color="white", lw=1.5)
        ax.spines[:].set_visible(False)
        ax.tick_params(which="both",length=0)
    axes[-1].set_xlabel("Transformer layer")
    fig.suptitle("Qwen2.5-0.5B  |  Mixed W8A8 policies",x=.08,ha="left",weight="bold",fontsize=18,y=.975)
    fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,labels)], ncol=4,
               loc="upper left", bbox_to_anchor=(.071,.93),frameon=False)
    fig.savefig(root/"policies.png",dpi=135)
    plt.close(fig)


def summarize(root, allocation):
    previous = root.parent/"int8-affine"
    cases = data(root/"cases.json")
    assert cases == data(previous/"cases.json")
    new, old = data(root/"mixed-score.json"), data(previous/"affine-score.json")
    assert new["group_cases"] == old["group_cases"]
    for key in new["group_cases"]["all"]:
        assert math.isclose(new["cases"][key]["hf"]["nll"],old["cases"][key]["hf"]["nll"], abs_tol=.001)
    names = [*AFFINE, *MIXED, "rk8"]
    bench = read(root/"bench.jsonl")
    hidden = read(root/"mixed-hidden.jsonl")
    assert len(bench) == 3*len(names) and len(hidden)==10*len(MIXED)
    for row in bench+hidden:
        name = row["name"]
        assert row["native"] and name in names
        assert ",".join(map(str, cases[row["case"]])) in row["argv"]
        if name != "rk8":
            assert "--decode-m1" in row["argv"] and row["argv"][row["argv"].index("--kbatch")+1]=="64"
            assert any("topk -> 256" in line for line in row["log"])
            if name in MIXED:
                assert name+".pack" in row["argv"] and "BACKBONE mixed v3" in row["log"]
            else:
                w,a = AFFINE[name]
                assert ("affine.pack" if w else "symmetric.pack") in row["argv"]
                assert ("--affine-a" in row["argv"]) == a
    timing = group(bench, cases)
    result = {}
    for name in names:
        runs = [r for r in bench if r["name"] == name]
        assert sorted(r["trial"] for r in runs) == [0,1,2]
        assert all(r["case"]=="long" and len(r["ids"])==24 for r in runs)
        assert len({tuple(r["ids"]) for r in runs}) == 1
        if name in MIXED:
            assert {r["case"] for r in hidden if r["name"]==name} == set(new["group_cases"]["all"])
        else:
            assert runs[0]["ids"] == next(r["ids"] for r in read(previous/"bench.jsonl") if r["name"]==name)
        scores = new if name in MIXED else old
        stats = {}
        for key, parts in scores["group_cases"].items():
            metrics = scores["groups"][key][name]
            total = math.fsum(math.fsum(scores["cases"][part][name]["token_nll"]) for part in parts)
            assert all(scores["cases"][part][name]["norm_diagnostic"]=="closer_to_post_norm" for part in parts)
            assert math.isclose(math.exp(total/metrics["n"]), metrics["ppl"])
            stats[key] = dict(metrics, wins_vs_sym=sum(scores["cases"][p][name]["nll"] <
                                                        old["cases"][p]["sym"]["nll"] for p in parts))
        t = timing["long:"+name]
        result[name] = dict(calibration=allocation.get(name), quality=stats, timing=t)
        print(name, *[round(stats[k]["ppl"],3) for k in ("all_zh","all_wiki","all")],
              t["ttft"],t["tpot"],t["tps"],t["hwm"])
    (root/"summary.json").write_text(json.dumps(result,indent=2)+"\n", encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,default=Path("results/int8-mixed"))
    parser.add_argument("--plot",action="store_true")
    args=parser.parse_args()
    mapping, allocation=policies(args.root)
    if args.plot:
        plot(args.root,mapping)
    else:
        summarize(args.root,allocation)
