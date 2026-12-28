"""Calibrate Qwen2.5-0.5B on the existing w60 IDs and export compatible QWPK v3 packs."""
import argparse
import hashlib
import json
from pathlib import Path
import struct

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2] / "results/int8-mixed"
HF_SHA = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
W60_SHA = "18d2aa2db74f2044278f91ea8b0e5a6b96ed2ee33c57ec71f43eb5cba73de346"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Weights:
    def __init__(self, file):
        if digest(file) != HF_SHA:
            raise ValueError("Expected the Qwen2.5-0.5B-Instruct BF16 checkpoint")
        with file.open("rb") as f:
            self.header = json.loads(f.read(int.from_bytes(f.read(8), "little")))
            self.data = f.tell()
        self.words = torch.from_file(str(file), size=file.stat().st_size // 2, dtype=torch.bfloat16)

    def __call__(self, name):
        info = self.header[name]
        a, b = info["data_offsets"]
        return self.words[(self.data+a)//2:(self.data+b)//2].view(info["shape"]).to(DEVICE).float()


def calibration_inputs(weights, ids):
    """FP32 teacher, 4 independent 64-token sequences. Capture the input of each projection."""
    h = weights("model.embed_tokens.weight")[ids]
    t = torch.arange(ids.size(1), device=DEVICE)[:, None]
    angle = t * (1e6 ** (-torch.arange(32, device=DEVICE).float() / 32))
    c, s = angle.cos(), angle.sin()

    def rope(a):
        u, v = a.chunk(2, dim=-1)
        return torch.cat([u*c - v*s, v*c + u*s], dim=-1)

    for i in range(24):
        p = f"model.layers.{i}."
        def get(k):
            return weights(p+k)

        def norm(key):
            raw = h * torch.rsqrt(h.square().mean(-1, keepdim=True) + 1e-6)
            return raw.view(-1, 896), get(key)

        def qkv(kind):
            return torch.cat([get(f"self_attn.{k}_proj.{kind}") for k in "qkv"])

        key = "input_layernorm.weight"
        raw, gamma = norm(key)
        x, w = raw*gamma, qkv("weight")
        yield i, {"qkv": w}, x, (p+key, raw, gamma)
        q, k, v = F.linear(x, w, qkv("bias")).split([896, 128, 128], dim=1)
        def heads(a):
            return a.view(*ids.shape, -1, 64).transpose(1, 2)
        q, k, v = rope(heads(q)), rope(heads(k)), heads(v)
        scores = (q @ k.repeat_interleave(7, dim=1).mT) / 8
        prob = scores.masked_fill(t.T > t, -torch.inf).softmax(dim=-1)
        x = (prob @ v.repeat_interleave(7, dim=1)).transpose(1, 2).reshape(-1, 896)
        w = get("self_attn.o_proj.weight")
        yield i, {"o": w}, x, None
        h = h + F.linear(x, w).view_as(h)

        key = "post_attention_layernorm.weight"
        raw, gamma = norm(key)
        x = raw*gamma
        gu = {k: get(f"mlp.{k}_proj.weight") for k in ("gate", "up")}
        yield i, gu, x, (p+key, raw, gamma)
        x = F.silu(F.linear(x, gu["gate"])) * F.linear(x, gu["up"])
        w = get("mlp.down_proj.weight")
        yield i, {"down": w}, x, None
        h = h + F.linear(x, w).view_as(h)


def grid(w, affine):
    if affine:
        lo = w.amin(1, keepdim=True).clamp_max(0)
        span = w.amax(1, keepdim=True).clamp_min(0) - lo
    else:
        span = w.abs().amax(1, keepdim=True)
    # Tensor division matches the scalar FP32 division used by the C++ packer.
    # A CUDA scalar divisor can turn into a rounded reciprocal multiply.
    step = span / torch.full_like(span, 255 if affine else 127)
    step = torch.where(step > 0, step, 1.)
    z = ((-lo/step).round() - 128).clamp(-128, 127) if affine else torch.zeros_like(step)
    return step, z, -128 if affine else -127


def quant(w, affine=False, upper=None):
    """RTN or blocked GPTQ, fixed row grid per physical K segment."""
    step, z, low = grid(w, affine)
    if upper is None:
        codes = ((w/step).round()+z).clamp(low, 127)
    else:
        work = w.clone()
        codes = torch.empty_like(w)
        for a in range(0, w.size(1), 128):
            b = min(a+128, w.size(1))
            errors = torch.empty_like(work[:, a:b])
            for j in range(a, b):
                col = work[:, j:j+1]
                code = ((col/step).round()+z).clamp(low, 127)
                codes[:, j:j+1] = code
                err = (col - (code-z)*step) / upper[j, j]
                errors[:, j-a:j-a+1] = err
                work[:, j+1:b].addcmul_(err, upper[j, j+1:b], value=-1)
            if b < w.size(1):
                work[:, b:].addmm_(errors, upper[a:b, b:], alpha=-1)
    return (codes-z)*step, (codes.to(torch.int8), step, z.int())


def factor(x, damp):
    # 256 samples with up to 4096 features. Damping makes the Gram matrix invertible.
    x = x.double()
    gram = x.T @ x / len(x)
    gram.diagonal().add_(damp * gram.diagonal().mean())
    inverse = torch.cholesky_inverse(torch.linalg.cholesky(gram))
    return torch.linalg.cholesky(inverse, upper=True).float()


def nmse(y, ref):
    return ((y-ref).square().sum()/ref.square().sum().clamp_min(1e-20)).item()


def search_scale(x, group, params, affine, weight_only):
    # Only rescale projections directly after RMSNorm. Include the actual BF16 rounding.
    _, raw, gamma = params
    magnitude = x.abs().mean(0).clamp_min(1e-6)
    refs = {k: F.linear(x, w) for k, w in group.items()}
    candidates = []
    for n in range(11):
        scale = magnitude.pow(n/10)
        scale /= (scale.min()*scale.max()).sqrt()
        folded = (gamma/scale).bfloat16().float()
        # Use the effective ratio to compensate gamma's rounding on the weight side.
        scale = torch.where(gamma == 0, 1., gamma/folded)
        inp = raw * folded
        a = inp if weight_only else quant(inp)[0]
        loss = sum(nmse(F.linear(a, quant(w*scale, affine[k])[0]), refs[k]) for k,w in group.items())
        candidates.append((loss, n/10, scale, folded))
    _, alpha, scale, folded = min(candidates, key=lambda row: row[0])
    return alpha, scale, folded


class Pack:
    """Use w60 as the schema and policy source. Keep the vocabulary bytes unchanged."""
    def __init__(self, src):
        if digest(src) != W60_SHA:
            raise ValueError("Expected the verified w60.pack from int8-mixed")
        self.blob = bytearray(src.read_bytes())
        _, _, count, _, data, _, meta, _ = struct.unpack_from("<4sIII4Q", self.blob)
        desc = struct.Struct("<48siiii3Q")
        self.parts = {}
        self.policy = {}
        for i in range(count):
            name, n, k, _, _, off, _, so = desc.unpack_from(self.blob, 48 + i*desc.size)
            name = name.rstrip(b"\0").decode()
            if name.startswith("head."):
                continue
            policy = self.blob[48 + count*desc.size + i]
            key = ".".join(name.split(".")[:2])
            if policy not in (0, 1) or self.policy.setdefault(key, policy) != policy:
                raise ValueError("Unexpected w60 quantization policy: " + name)
            self.parts[name] = (n, k, data+off, meta+so)
        self.done = set()

    def store(self, key, values):
        n,k,off,so = self.parts[key]
        q,step,z = values
        if q.shape != (n,k) or key in self.done:
            raise ValueError(key)
        native = q.view(n//32,32,k//32,32).transpose(1,2).contiguous()
        sums = q.sum(1, keepdim=True, dtype=torch.int32) - k*z
        for pos, arr in [(off,native), (so,step), (so+4*n,z), (so+8*n,sums)]:
            raw = arr.cpu().numpy().tobytes()
            self.blob[pos:pos+len(raw)] = raw
        self.done.add(key)

    def write(self, key, parts):
        if key.endswith((".gate", ".up")):
            for i, rows in enumerate(zip(*(a.split(4096, dim=0) for a in parts[0]))):
                self.store(f"{key}.nseg{i}", rows)
        elif key.endswith(".down"):
            for i, part in enumerate(parts):
                self.store(f"{key}.kseg{i}", part)
        else:
            self.store(key, parts[0])


@torch.no_grad()
def build(root, method, damp):
    torch.backends.cuda.matmul.allow_tf32 = False
    pack = Pack(root/"w60.pack")
    weights = Weights(root/"model.safetensors")
    cal = json.loads((ROOT/"calibration.json").read_text(encoding="utf8"))
    ids = torch.tensor(cal["ids"], device=DEVICE)
    if ids.shape != (4, 64):
        raise ValueError("unexpected calibration data")
    policy = dict(line.split() for line in (ROOT/"w60.tsv").read_text().splitlines())
    if policy != {k: ("wa" if v else "sym") for k, v in pack.policy.items()}:
        raise ValueError("w60.tsv and QWPK disagree")
    metrics, patches = {}, {}
    for i, group, x, params in calibration_inputs(weights, ids):
        key = f"L{i}."
        affine = {k: policy[key+k] == "wa" for k in group}
        alpha, scale, inp = 0., 1., x
        if method.startswith("awq") and params is not None:
            alpha, scale, folded = search_scale(x, group, params, affine, method == "awq_w")
            norm, raw, _ = params
            inp = raw * folded
            patches[norm] = folded.bfloat16().view(torch.uint16).cpu().numpy().tobytes().hex()
        blocks = inp.split(4096, dim=1)
        factors = [factor(a, damp) if method == "gptq" else None for a in blocks]
        for k, w in group.items():
            ref = F.linear(x, w)
            y, yw = torch.zeros_like(ref), torch.zeros_like(ref)
            parts = []
            for a, b, u in zip(blocks, (w*scale).split(4096, dim=1), factors):
                deq, part = quant(b, affine[k], u)
                y.addmm_(quant(a)[0], deq.T)
                yw.addmm_(a, deq.T)
                parts.append(part)
            pack.write(key+k, parts)
            metrics[key+k] = dict(alpha=alpha, w8a8=nmse(y, ref), w8_float=nmse(yw, ref))
        if "down" in group:
            print(method, i, flush=True)
    if pack.done != set(pack.parts) or len(metrics) != 120:
        raise ValueError("missing projection")
    sha = hashlib.sha256(pack.blob).hexdigest()
    if method == "rtn":
        if sha != W60_SHA:
            raise ValueError("RTN failed w60 byte reconstruction")
    else:
        out = root/(method+".pack")
        out.write_bytes(pack.blob)
    if patches:
        (root/(method+".norm.json")).write_text(json.dumps(patches), encoding="ascii")
    data = dict(method=method, sha256=sha, damp=damp if method=="gptq" else None,
                mean_nmse={k:sum(row[k] for row in metrics.values())/len(metrics)
                           for k in ("w8a8", "w8_float")}, layers=metrics)
    (root/(method+".cal.json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n")
    print(sha, data["mean_nmse"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("methods", nargs="+", choices=["rtn", "awq", "awq_w", "gptq"])
    parser.add_argument("--damp", type=float, default=0.01)
    args = parser.parse_args()
    for name in args.methods:
        build(args.root, name, args.damp)
