"""Choose per-projection INT8 policies on fixed passages disjoint from PPL evaluation."""
from collections import Counter
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from score import HF, write


PASSAGES = [
    "天还没有亮，渔港里已经传来发动机的声音。码头的工作人员把装有碎冰的箱子搬上船，"
    "逐一核对当天的潮汐时间和风向。岸边的小饭馆里，一锅热粥正冒着白气。等最后一位船员"
    "放好行李，船长向岸上的朋友挥了挥手，慢慢驶出了防波堤。阳光穿过云层照亮了海面，灯塔已经看不见了。",
    "电池容量与环境温度和放电电流有关。测量时先将所有样品静置一段时间，然后按相同的标准"
    "充满电。在恒温条件下记录电压随时间的变化，达到截止电压时停止放电。每次测试结束后，"
    "检查外壳是否变形，等待温度恢复正常再进行下一轮。将同一批次的测量结果绘制在一张图中，便于比较各组差异。",
    "The orchestra rehearsed in a small hall near the station. Before the conductor arrived, "
    "the players moved the chairs into a semicircle and checked that everyone could see the score. "
    "The first few bars sounded uneven. They played them again at half the tempo, listening for "
    "the entrance of the lower strings. By the time the doors opened the room had grown quiet. "
    "There were a few minutes left for a final check of the lighting and microphones.",
    "A stream gauge records water level at regular intervals. Engineers compare its readings "
    "with direct measurements of flow to estimate the amount of water passing a bridge each day. "
    "After a flood, sediment can shift the channel. A new survey is then required before the "
    "original relationship between level and flow can be used with confidence. "
    "The new data should cover both high flows and the quiet periods that follow the rainy season."
]
MODES = ("sym", "wa", "aa", "both")


def quantized(x, affine):
    lo = x.amin(dim=1, keepdim=True).clamp(max=0)
    hi = x.amax(dim=1, keepdim=True).clamp(min=0)
    scale = (hi-lo)/255 if affine else torch.maximum(-lo, hi)/127
    scale = torch.where(scale == 0, torch.ones_like(scale), scale)
    z = (torch.round(-lo/scale)-128).clamp(-128, 127) if affine else 0
    q = (torch.round(x/scale) + z).clamp(-128 if affine else -127, 127)
    return (q-z)*scale


def losses(x, w):
    ref = x @ w.T
    outputs = [torch.zeros_like(ref) for _ in MODES]
    # N cuts preserve row scales. The two down-projection K cuts need separate scales.
    for xs, ws in zip(x.split(4096, dim=1), w.split(4096, dim=1)):
        xs = [quantized(xs, a) for a in (False, True)]
        ws = [quantized(ws, a) for a in (False, True)]
        for mode in range(4):
            outputs[mode].addmm_(xs[mode >> 1], ws[mode & 1].T)
    energy = ref.square().sum().clamp_min(1e-20)
    return {mode: ((y-ref).square().sum()/energy).item() for mode, y in zip(MODES, outputs)}


def allocate(scores, limit):
    # Multiple-choice knapsack. Count one slot per affine operand, not per NPU call.
    states = {0: (0.0, [])}
    for row in scores.values():
        nxt = {}
        for used, (loss, choices) in states.items():
            for mode, cost in zip(MODES, (0,1,1,2)):
                n = used + cost
                if n <= limit and (n not in nxt or loss + row[mode] < nxt[n][0]):
                    nxt[n] = (loss + row[mode], choices + [mode])
        states = nxt
    return dict(zip(scores, min(states.values())[1]))


@torch.no_grad()
def main():
    tokenizer = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    ids = [tokenizer.encode(p, add_special_tokens=False)[:64] for p in PASSAGES]
    if any(len(p) != 64 for p in ids):
        raise ValueError("short calibration passage")
    test = json.loads(Path("cases.json").read_text())
    for p in ids:
        assert all(p != row[j:j+len(p)] for row in test.values() for j in range(len(row)))
    model = AutoModelForCausalLM.from_pretrained(HF, local_files_only=True, torch_dtype=torch.float32).eval()
    values = {}

    def capture(key):
        def store(module, args):
            t = args[0]
            values[key] = t.reshape(-1, t.shape[-1]).clone()
        return store

    handles = []
    for i, layer in enumerate(model.model.layers):
        for name, mod in [("qkv",layer.self_attn.q_proj), ("o",layer.self_attn.o_proj),
                          ("gate",layer.mlp.gate_proj), ("down",layer.mlp.down_proj)]:
            handles.append(mod.register_forward_pre_hook(capture(f"L{i}.{name}")))
    model.model(input_ids=torch.tensor(ids), use_cache=False)
    for h in handles:
        h.remove()
    scores = {}
    for i, layer in enumerate(model.model.layers):
        att, mlp = layer.self_attn, layer.mlp
        qkv = torch.cat([p.weight for p in (att.q_proj, att.k_proj, att.v_proj)])
        for name, w in [("qkv",qkv), ("o",att.o_proj.weight), ("gate",mlp.gate_proj.weight),
                        ("up",mlp.up_proj.weight), ("down",mlp.down_proj.weight)]:
            key = f"L{i}.{name}"
            scores[key] = losses(values[f"L{i}.gate" if name == "up" else key], w)
    assert len(scores) == 120
    best = {k:min(v, key=v.get) for k,v in scores.items()}
    gain = {k:v["sym"] - v[best[k]] for k,v in scores.items()}
    keep = set(sorted(gain, key=gain.get, reverse=True)[:30])
    limited = {k:(v if k in keep else "sym") for k,v in best.items()}
    print("unconstrained", Counter(best.values()))
    keep_w = set(sorted(scores, key=lambda k:scores[k]["sym"]-scores[k]["wa"], reverse=True)[:60])
    weights = {k:"wa" if k in keep_w else "sym" for k in scores}
    for label, policy in [("best",allocate(scores, 120)), ("budget",limited), ("w60",weights)]:
        Path(label+".tsv").write_text("".join(k+"\t"+v+"\n" for k,v in policy.items()),encoding="ascii")
        print(label, Counter(policy.values()), "mean NMSE", sum(scores[k][policy[k]] for k in policy)/len(scores))
    write("calibration.json", dict(ids=ids, normalized_mse=scores, improvement=gain))


if __name__ == "__main__":
    main()
