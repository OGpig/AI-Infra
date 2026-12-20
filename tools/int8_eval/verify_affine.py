"""Independent Qwen2.5-0.5B QWPK W8 verifier. Run from research/int8-affine."""
import argparse
import json
import struct
from pathlib import Path

import numpy as np


HEADER = struct.Struct("<4sIIIQQQQ")
DESC = struct.Struct("<48siiiiQQQ")
METHODS = {"sym": 0, "wa": 1, "aa": 2, "both": 3}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def equal(actual, expected, label):
    if not np.array_equal(actual, expected):
        pos = tuple(np.argwhere(actual != expected)[0])
        raise ValueError(f"{label}{pos}: {actual[pos]} != {expected[pos]}")


def read_policy(path):
    missing = {f"L{i}.{op}" for i in range(24) for op in ("qkv", "o", "gate", "up", "down")}
    policy = {}
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        require(len(fields) == 2 and fields[0] in missing and fields[1] in METHODS,
                f"{path}:{line_no}: unexpected or duplicate policy {line!r}")
        key, method = fields
        missing.remove(key)
        policy[key] = METHODS[method]
    require(not missing, f"{path}: missing policies {sorted(missing)}")
    return policy


def hf_segments(model):
    raw = np.memmap(model / "model.safetensors", dtype="u1", mode="r")
    start = 8 + struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8:start].tobytes())

    def tensor(key, shape):
        meta = header[key + ".weight"]
        lo, hi = meta["data_offsets"]
        require(meta["dtype"] == "BF16" and tuple(meta["shape"]) == shape and
                hi - lo == 2 * np.prod(shape) and 0 <= lo < hi <= len(raw) - start, key)
        return np.ndarray(shape, "<u2", buffer=raw, offset=start + lo)

    for i in range(24):
        prefix = f"model.layers.{i}."
        p = f"L{i}."
        yield p + "qkv", np.concatenate([
            tensor(prefix + f"self_attn.{proj}_proj", (n, 896))
            for proj, n in [("q", 896), ("k", 128), ("v", 128)]])
        yield p + "o", tensor(prefix + "self_attn.o_proj", (896, 896))
        for proj in ("gate", "up"):
            w = tensor(prefix + f"mlp.{proj}_proj", (4864, 896))
            yield p + proj + ".nseg0", w[:4096]
            yield p + proj + ".nseg1", w[4096:]
        w = tensor(prefix + "mlp.down_proj", (896, 4864))
        yield p + "down.kseg0", w[:, :4096]
        yield p + "down.kseg1", w[:, 4096:]
    embed = tensor("model.embed_tokens", (151936, 896))
    for row in range(0, len(embed), 4096):
        yield f"head.t{row // 4096}", embed[row:row + 4096]


class Pack:
    def __init__(self, path, version, affine):
        self.raw = np.memmap(path, dtype="u1", mode="r")
        self.version, self.affine = version, affine
        self.label = str(path)
        magic, ver, count, flags, start, size, meta, msize = HEADER.unpack_from(self.raw)
        require((magic, ver, flags) == (b"QWPK", version, int(affine)), f"{path}: header")
        desc_end = HEADER.size + count * DESC.size
        require(desc_end <= start and start % 64 == meta % 64 == 0
                and start + size <= meta and meta + msize == len(self.raw), f"{path}: offsets")
        self.policy = {}
        if version == 3:
            require(count == 230 and flags == 0 and start == (desc_end + count + 63) // 64 * 64,
                    f"{path}: v3 policy layout")
            self.policy = read_policy(Path(path).with_suffix(".tsv"))
        self.masks = {}
        self.entries = {}
        data_end = meta_end = 0
        for i in range(count):
            name, n, k, bits, ns, q, length, s = DESC.unpack_from(self.raw, HEADER.size + i * DESC.size)
            name = name.split(b"\0", 1)[0].decode("ascii")
            head = name.startswith("head.")
            extra = version >= 2 and not head
            mask = int(affine and not head)
            if version == 3:
                mask = int(self.raw[desc_end + i])
                # Slices of an output or input projection share its logical policy.
                key = ".".join(name.split(".")[:2])
                expected = 0 if head else self.policy.get(key)
                require(mask == expected, f"{path}: {name} policy {mask} != {expected}")
            self.masks[name] = mask
            require(name not in self.entries and 0 < n <= 4096 and 0 < k <= 4096 and
                    n % 32 == k % 32 == 0 and bits == 8 and ns == n and length == n*k and
                    q % 64 == s % 64 == 0 and q >= data_end and s >= meta_end, f"{path}: {name}")
            data_end, meta_end = q + length, s + n * (12 if extra else 4)
            require(data_end <= size and meta_end <= msize, f"{path}: truncated {name}")
            self.entries[name] = (n, k, start + q, meta + s, extra)

    def arrays(self, name, shape):
        n, k, q, s, extra = self.entries.pop(name)
        require(shape == (n, k), f"{self.label}: {name} shape")
        native = np.ndarray((n//32, k//32, 32, 32), "i1", buffer=self.raw, offset=q)
        weights = native.transpose(0, 2, 1, 3).reshape(n, k)
        scale = np.ndarray(n, "<f4", buffer=self.raw, offset=s)
        zero = sums = None
        if extra:
            zero, sums = np.ndarray((2, n), "<i4", buffer=self.raw, offset=s + 4*n)
        return weights, scale, zero, sums


def reference(w, affine):
    lo = np.minimum(w.min(axis=1), 0)
    hi = np.maximum(w.max(axis=1), 0)
    scale = (hi - lo) / np.float32(255) if affine else np.maximum(-lo, hi) / np.float32(127)
    empty = scale == 0
    scale[empty] = 1
    zero = np.zeros(len(w), np.int32)
    if affine:
        zero = np.clip(np.rint(-lo / scale) - 128, -128, 127).astype(np.int32)
        zero[empty] = 0
    codes = w / scale[:, None]
    np.rint(codes, out=codes)
    codes += zero[:, None]
    np.clip(codes, -128 if affine else -127, 127, out=codes)
    return codes.astype(np.int8), scale, zero


def check_compensation(q, zero, sums, label):
    # Use asymmetric inputs with nonzero sum and both endpoints of the signed range.
    k = q.shape[1]
    ids = np.unique([0, len(q)//2, len(q)-1, np.argmax(np.abs(zero))])
    weights = q[ids].astype(np.int64)
    a = np.stack([(np.arange(k) * 73 + 21) % 256 - 128, np.full(k, 127), np.full(k, -128)])
    za = np.array([-37, 127, 57], dtype=np.int64)
    direct = (a - za[:, None]) @ (weights - zero[ids, None]).T
    corrected = a @ weights.T - a.sum(axis=1)[:, None]*zero[ids] - za[:, None]*sums[ids]
    equal(corrected, direct, label + " compensated dot")
    return direct.size


def verify(model, pack):
    stats = dict(path=pack.label, version=pack.version, affine=pack.affine,
                 segments=0, head_tiles=0, codes=0, scales=0, centered_sums=0,
                 nonzero_zero_points=0, compensated_dots=0)
    if pack.version == 3:
        stats["affine"] = None
        stats["policy_projections"] = {k: list(pack.policy.values()).count(v) for k, v in METHODS.items()}
        stats["policy_segments"] = {k: list(pack.masks.values()).count(v) for k, v in METHODS.items()}
    squared_error, energy, count = 0.0, 0.0, 0
    for name, bf16 in hf_segments(model):
        label = pack.label + " " + name
        q, scale, zero, sums = pack.arrays(name, bf16.shape)
        head = name.startswith("head.")
        w = (bf16.astype(np.uint32) << 16).view(np.float32)
        require(np.isfinite(w).all(), label + " nonfinite source")
        expected, scales, zeros = reference(w, bool(pack.masks[name] & 1))
        equal(scale.view(np.uint32), scales.view(np.uint32), label + " scale bits")
        equal(q, expected, label + " codes")
        if not head:
            residual = (q.astype(np.float32)-zeros[:, None].astype(np.float32))*scale[:, None]-w
            squared_error += np.sum(residual**2, dtype=np.float64)
            energy += np.sum(w**2, dtype=np.float64)
            count += q.size
        if zero is not None:
            equal(zero, zeros, label + " zero")
            equal(sums, q.sum(axis=1, dtype=np.int64) - zero * q.shape[1], label + " centered sums")
            stats["compensated_dots"] += check_compensation(q, zero, sums, label)
            stats["centered_sums"] += len(sums)
            stats["nonzero_zero_points"] += int(np.count_nonzero(zero))
        stats["segments"] += 1
        stats["head_tiles"] += int(head)
        stats["codes"] += q.size
        stats["scales"] += len(q)
    require(not pack.entries, f"{pack.label}: unexpected keys {list(pack.entries)}")
    stats["backbone_values"] = count
    stats["backbone_mse"] = float(squared_error/count)
    stats["backbone_relative_l2"] = float(np.sqrt(squared_error/energy))
    stats["file_bytes"] = len(pack.raw)
    return stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", type=Path, default=Path("../../models/Qwen2.5-0.5B-Instruct"))
    ap.add_argument("--v1", type=Path, help="optional original symmetric QWPK v1")
    ap.add_argument("--symmetric", type=Path, default=Path("symmetric.pack"))
    ap.add_argument("--affine", type=Path, default=Path("affine.pack"))
    ap.add_argument("--mixed", type=Path, nargs="+", help="verify only these v3 packs and their sibling .tsv policies")
    args = ap.parse_args()
    packs = ([(p, 3, False) for p in args.mixed] if args.mixed else
             [(args.v1, 1, False), (args.symmetric, 2, False), (args.affine, 2, True)])
    for path, version, affine in packs:
        if path is not None:
            print(json.dumps(verify(args.model, Pack(path, version, affine))), flush=True)
