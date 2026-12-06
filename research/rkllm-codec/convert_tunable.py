"""HF → RKLLM，量化策略可控（W4A16 / INT8 输出头）。

与 convert_fixed.py 的唯一区别：权重不再是"固定基线编码"，而是按 `--policy` 选策略，
必要时使用 `--stats` 里的校准统计（AWQ 的逐通道 |x|、GPTQ 的分组 H）。

非权重区域（外层目录、编译图、内层 PlanOffset/PlanSize）仍取自 plan，不做改动——
这也是"后端打包无需重写"的原因。

用法：
    python convert_tunable.py <hf_dir> <plan.zip> <out.rkllm> \
        [--policy policy.json] [--stats stats.npz] [--report "attn_q|attn_k"]

policy 示例见 policy.example.json；不传则等价于 convert_fixed.py 的基线。
"""
import argparse
import json
import re
import struct
import zipfile
from pathlib import Path

import numpy as np

from fixed_plan import FOOTER, config_id, digest
from rkllm_codec import mapping
from quantize import QuantCtx, decode_w4, pack_int8, pack_w4, quantize_int8, quantize_w4

# 只有"消费 norm 输出"的线性层才能做平滑（K = hidden）；o_proj/down_proj 的输入不是 norm 输出
NORM_GROUP = {"attn_q": "attn", "attn_k": "attn", "attn_v": "attn",
              "ffn_gate": "ffn", "ffn_up": "ffn"}

PART = {"attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
        "attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj",
        "ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
        "attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm"}


def hf_name(name):
    if name in ("output.weight", "token_embd.weight"):
        return "model.embed_tokens.weight"
    if name == "output_norm.weight":
        return "model.norm.weight"
    _, layer, part, kind = name.split(".")
    return "model.layers.%s.%s.%s" % (layer, PART[part], kind)


def tile(a, rows):
    n, k = a.shape
    return b"".join(a[:, j:j + 4096].reshape(n // rows, rows, -1, 32).transpose(0, 2, 1, 3).tobytes()
                    for j in range(0, k, 4096))


def load_policy(path):
    if not path:
        return {"default": "baseline", "rules": []}
    p = json.loads(Path(path).read_text())
    for r in p.get("rules", []):
        r["_re"] = re.compile(r["match"])
    return p


def pick(policy, name):
    for r in policy.get("rules", []):
        if r["_re"].search(name):
            return r
    return {"strategy": policy.get("default", "baseline")}


def module_of(name):
    """rk 张量名 → HF 模块名（校准统计的键没有 .weight 后缀）。"""
    return hf_name(name)[:-len(".weight")] if hf_name(name).endswith(".weight") else hf_name(name)


def load_stats(path):
    if not path:
        return {}
    z = np.load(path)
    return {k: z[k] for k in z.files}


def awq_smooth(weights, act_absmax, alpha, eps=1e-6):
    """AWQ：s_j = a_j^α / w_j^(1-α)，权重乘 s，上一级 norm 除 s，数学等价。"""
    a = np.maximum(act_absmax.astype(np.float32), eps)
    w = np.maximum(np.max(np.abs(weights), axis=0).astype(np.float32), eps)
    s = (a ** alpha) / (w ** (1.0 - alpha))
    return s / np.mean(s)          # 归一化，避免整体量级漂移


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("control_plan", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--policy")
    ap.add_argument("--stats")
    ap.add_argument("--report", help="对匹配的张量打印量化相对误差")
    ap.add_argument("--allow-control", action="store_true",
                    help="允许输入就是控制检查点（仅用于复现/回归比对）")
    a = ap.parse_args()

    policy = load_policy(a.policy)
    stats = load_stats(a.stats)
    report_re = re.compile(a.report) if a.report else None
    reports = []

    with zipfile.ZipFile(a.control_plan) as z, mapping(a.checkpoint / "model.safetensors") as h:
        s = json.loads(z.read("manifest.json"))
        if config_id(a.checkpoint) != s["config"]:
            raise ValueError("configuration or tokenizer mismatch")
        input_hash = digest(h)
        if input_hash == s["control_weights_sha256"] and not a.allow_control:
            raise ValueError("expected an independent checkpoint（要复现请加 --allow-control）")
        hn, = struct.unpack_from("<Q", h)
        hm = json.loads(h[8:8 + hn])

        def weight(key):
            meta = hm[hf_name(key)]
            lo, hi = meta["data_offsets"]
            if meta["dtype"] != "BF16":
                raise ValueError("expected BF16")
            arr = np.frombuffer(h, "<u2", (hi - lo) // 2, 8 + hn + lo).reshape(meta["shape"])
            return arr

        def floating(arr):
            return (arr.astype("<u4") << 16).view("<f4")

        # ---------------- 预处理：AWQ 需要先把每层的平滑系数算出来
        smooth = {}          # (layer, "attn"|"ffn") -> s[K]
        groups = {"attn": ("attn_q", "attn_k", "attn_v"), "ffn": ("ffn_gate", "ffn_up")}
        layers = sorted({int(k.split(".")[1]) for k in s["outer"] if k.startswith("blk.")})
        for layer in layers:
            for gname, parts in groups.items():
                hit = [p for p in parts if pick(policy, "blk.%d.%s.weight" % (layer, p))["strategy"] == "awq"]
                if not hit:
                    continue
                # 同一个 norm 的所有消费者必须一起平滑，否则等价性被破坏
                if len(hit) != len(parts):
                    raise ValueError("AWQ 必须覆盖同一 norm 的全部消费者: layer=%d %s -> %s"
                                     % (layer, gname, hit))
                rule = pick(policy, "blk.%d.%s.weight" % (layer, hit[0]))
                alpha = float(rule.get("alpha", 0.5))
                first = "blk.%d.%s.weight" % (layer, hit[0])
                amax = stats.get("absmax|" + module_of(first))
                if amax is None:
                    raise ValueError("AWQ 需要 absmax 统计: " + first)
                ws = np.concatenate([floating(weight("blk.%d.%s.weight" % (layer, p))) for p in parts], axis=0)
                smooth[(layer, gname)] = awq_smooth(ws, amax, alpha)
                print("  AWQ 平滑 layer=%d %s alpha=%.2f  s范围[%.3f,%.3f]"
                      % (layer, gname, alpha, smooth[(layer, gname)].min(), smooth[(layer, gname)].max()))

        # ---------------- 写文件
        regions = []
        with a.out.open("xb") as f:
            def put(pos, data, origin):
                b = memoryview(data).cast("B")
                f.seek(pos)
                f.write(b)
                regions.append((pos, pos + len(b), origin))

            put(0, z.read("outer-header"), "plan")
            put(s["graph_start"], z.read("compiled-graph"), "plan")
            put(s["length"] - len(FOOTER), FOOTER, "writer")

            for key, row in s["outer"].items():
                pos = s["base"] + row["rel"]
                arr = weight(key)
                if list(arr.shape) != row["shape"]:
                    raise ValueError("shape mismatch: " + key)
                if key == "token_embd.weight":
                    for i in range(0, len(arr), 2048):
                        b = floating(arr[i:i + 2048]).astype("<f2")
                        put(pos + i * arr.shape[1] * 2, b, "writer")
                    continue
                if arr.ndim == 1:
                    b = floating(arr)
                    if key.endswith(("attn_norm.weight", "ffn_norm.weight")):
                        layer = int(key.split(".")[1])
                        g = "attn" if ".attn_norm" in key else "ffn"
                        if (layer, g) in smooth:
                            b = b / smooth[(layer, g)].astype(np.float32)   # 平滑的等价改写
                    put(pos, b, "writer")
                    continue

                main = s["inner"][key + "_B"]
                n, k = arr.shape
                dtype = row["type"]
                step = 2048 if key == "output.weight" else n
                rule = pick(policy, key)
                for i in range(0, n, step):
                    b = floating(arr[i:i + step])
                    if dtype == 1:                     # FP16：不量化
                        packed = tile(b.astype("<f2"), 16)
                        start = main["offset"] + i * k * 2
                        if len(packed) * n != main["size"] * len(b):
                            raise ValueError("weight size mismatch")
                        put(start, packed, "writer")
                    elif dtype == 102:                 # INT8 输出头
                        ctx = QuantCtx(name=key, strategy=rule["strategy"],
                                       smooth=None)
                        q, sc, sums = quantize_int8(b, ctx)
                        packed = pack_int8(q)
                        start = main["offset"] + i * k
                        put(pos + i * 4, sc.astype("<f4"), "writer")
                        put(pos + (n + i) * 4, sums, "writer")
                        if len(packed) * n != main["size"] * len(b):
                            raise ValueError("int8 size mismatch")
                        if report_re and report_re.search(key):
                            back = q.astype(np.float32) * sc[:, None]
                            reports.append((key, "int8", float(np.linalg.norm(back - b) / np.linalg.norm(b))))
                        put(start, packed, "writer")
                    elif dtype == 112:                 # W4A16
                        layer = int(key.split(".")[1]) if key.startswith("blk.") else -1
                        g = NORM_GROUP.get(key.split(".")[2]) if key.startswith("blk.") else None
                        ctx = QuantCtx(name=key, strategy=rule["strategy"],
                                       alpha=float(rule.get("alpha", 0.5)),
                                       grid=tuple(rule.get("grid", (0.5, 1.0, 0.05))),
                                       pct=float(rule.get("pct", 99.9)),
                                       smooth=smooth.get((layer, g)) if g else None,
                                       act_absmax=stats.get("absmax|" + module_of(key)),
                                       hess_groups=stats.get("hess|" + module_of(key)))
                        codes, sc = quantize_w4(b, ctx)
                        packed, scb = pack_w4(codes, sc)
                        aux = s["inner"][key + "_Bias"]
                        if len(scb) * n != aux["size"] * len(b):
                            raise ValueError("scale size mismatch")
                        if len(packed) * n != main["size"] * len(b):
                            raise ValueError("weight size mismatch")
                        for gi, (lanes, param) in enumerate(zip(packed.reshape(k // 128, -1),
                                                                scb.reshape(k // 128, -1))):
                            put(main["offset"] + (gi * n + i) * 64, lanes, "writer")
                            put(aux["offset"] + (gi * n + i) * 2, param, "writer")
                        if report_re and report_re.search(key):
                            back = decode_w4(packed, scb, n, k)
                            ref = b * ctx.smooth[None, :].astype(np.float32) if ctx.smooth is not None else b
                            reports.append((key, ctx.strategy,
                                            float(np.linalg.norm(back - ref) / np.linalg.norm(ref))))
                        continue
                    else:
                        raise ValueError("unknown layout: " + key)
                del arr

            end = 0
            totals = {"writer": 0, "plan": 0}
            problems = []
            for lo, hi, origin in sorted(regions):
                if lo != end:
                    problems.append(("gap/overlap", end, lo, origin))
                totals[origin] += hi - lo
                end = max(end, hi)
            print("DIAG end=%d length=%d regions=%d problems=%d" % (end, s["length"], len(regions), len(problems)))
            for pr in problems[:5]:
                print("   ", pr)
            over = [r for r in regions if r[1] > s["length"]]
            if over:
                print("   over-length regions:", over[:3])

    if reports:
        print("\n张量量化误差（相对 L2）：")
        for k, st, e in reports:
            print("  %-28s %-9s %.4f" % (k, st, e))
    print(json.dumps({"input_sha256": input_hash, "total_bytes": end,
                      "provenance": totals}, ensure_ascii=False))


if __name__ == "__main__":
    main()
