"""Read-only RKLLM 1.1.4 / Qwen2 weight-layout experiment, not a general converter."""
import argparse
import json
import mmap
import struct
from pathlib import Path

import numpy as np
from flatbuffers.table import Table


def mapping(path):
    with path.open("rb") as f:
        return mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)


def unpack_weights(model):
    """Read the RKRK tensor directory, without importing Rockchip modules."""
    version = b"rkllm-toolkit version: 1.1.4"
    if model[:8] != bytes.fromhex("da ee b3 36 03 00 00 00") or not model[-len(version):] == version:
        raise ValueError("only tested with RKLLM 1.1.4, outer format v3")
    cursor = 0
    while True:
        start = model.find(b"RLLM\0\0\0\0\1\0\0\0\0\0\0\0", cursor)
        if start == -1:
            raise ValueError("no supported RLLM/RKRK block")
        fb = start + 256
        if model[fb+4:fb+8] == b"RKRK":
            break
        cursor = start + 1
    lengths = struct.unpack_from("<3Q", model, start + 16)
    pool = fb + sum(lengths)
    if not fb < pool <= len(model)-len(version):
        raise ValueError("inconsistent segment sizes")
    # Standard FlatBuffers traversal. Slots were cross-checked with 1.1.4 accessors.
    meta = model[fb:fb+lengths[0]]
    root = Table(meta, struct.unpack_from("<I", meta)[0])
    vector = root.Offset(4 + 2*4)
    count = root.VectorLen(vector)
    tables = {}
    for i in range(count):
        t = Table(meta, root.Indirect(root.Vector(vector) + 4*i))

        def field(slot, fmt):
            offset = t.Offset(4 + 2*slot)
            return struct.unpack_from(fmt, meta, t.Pos + offset)[0] if offset else 0

        def dims(slot):
            offset = t.Offset(4 + 2*slot)
            if not offset:
                return ()
            return struct.unpack_from("<%di" % t.VectorLen(offset), meta, t.Vector(offset))

        category = field(2, "<B")
        if category not in (4, 5):  # constant weight pool and auxiliary pool respectively
            continue
        name = t.String(t.Pos + t.Offset(4 + 2*5)).decode("ascii")
        if name in tables:
            raise ValueError("duplicate tensor: " + name)
        tables[name] = dict(category=category, dtype=field(0, "<B"), shape=dims(4),
                            packed_shape=dims(3), rel=field(7, "<I"), size=field(6, "<I"))
    const_size = max(x["rel"]+x["size"] for x in tables.values() if x["category"] == 4)
    aux_size = max((x["rel"]+x["size"] for x in tables.values() if x["category"] == 5), default=0)
    if pool + const_size + aux_size + len(version) != len(model):
        raise ValueError("unexplained bytes after the pools")
    for x in tables.values():
        x["offset"] = pool + x["rel"] + (const_size if x["category"] == 5 else 0)
    return pool, tables


def outer_norm_offsets(model):
    """Walk the outer GGUF-like directory; read inline norm vectors, not matmul weights."""
    pos = 8

    def take(fmt):
        nonlocal pos
        result = struct.unpack_from("<"+fmt, model, pos)
        pos += struct.calcsize("<"+fmt)
        return result

    def string():
        nonlocal pos
        n, = take("Q")
        pos += n
        return pos-n, n

    def skip(typ):
        nonlocal pos
        widths = {0:1, 1:1, 2:2, 3:2, 4:4, 5:4, 6:4, 7:1, 10:8, 11:8, 12:8}
        if typ == 8:
            string()
        elif typ == 9:
            it, n = take("IQ")
            if it == 8:
                for _ in range(n):
                    string()
            else:
                pos += n * widths[it]
        else:
            pos += widths[typ]

    nt,nk = take("QQ")
    known = b"qwen2.attention.layer_norm_rms_epsilon"
    mask = None
    for _ in range(nk):
        at,n = string()
        typ, = take("I")
        if n == len(known) and typ == 6 and np.isclose(struct.unpack_from("<f",model,pos)[0], 1e-6):
            mask = bytes(a^b for a,b in zip(model[at:at+n], known))
        skip(typ)
    if mask is None:
        raise ValueError("unsupported architecture/metadata")
    norms = {}
    for _ in range(nt):
        at,n = string()
        name = bytes(a^b for a,b in zip(model[at:at+n], mask))
        nd, = take("I")
        shape = take("Q"*nd)
        dtype, rel = take("IQ")
        if name.endswith(b".attn_norm.weight"):
            if nd != 1 or dtype != 0:
                raise ValueError("expected inline F32 norm")
            norms[name.decode("ascii")] = rel, shape[0]
    base = (pos+31)//32*32
    return {k:(base+rel,n) for k,(rel,n) in norms.items()}


def hf_reader(source):
    n, = struct.unpack_from("<Q", source)
    header = json.loads(source[8:8+n])

    def read(key):
        entry = header[key]
        if entry["dtype"] != "BF16":
            raise ValueError("expected HF BF16: "+key)
        a,b = entry["data_offsets"]
        bits = np.frombuffer(source, "<u2", (b-a)//2, 8+n+a)
        return (bits.astype("<u4") << 16).view("<f4").reshape(entry["shape"])

    return read


def encode_w4(matrix):
    """Input: [N,K] float32 effective weights, already corrected for channel rescaling."""
    n,k = matrix.shape
    if n % 16 or k % 128:
        raise ValueError("unsupported partial tile")
    groups = matrix.reshape(n,k//128,128)
    scales = np.max(np.abs(groups),axis=2)/np.float32(7)
    safe_scales = np.where(scales != 0, scales, np.float32(1))
    codes = np.rint(groups/safe_scales[:,:,None]).clip(-7,7).astype(np.int8)
    # [K group, N tile, K tile within group, row, column]; low nibble first.
    lane = codes.reshape(n//16,16,k//128,4,32).transpose(2,0,3,1,4).ravel().view(np.uint8)
    payload = ((lane[0::2]&15) | (lane[1::2]<<4))
    return payload, scales.T.astype("<f2").ravel()


def decode_w4(packed, scales, n, k):
    """Undo packing and apply the stored FP16 scales; yields effective weights."""
    if n % 16 or k % 128 or packed.size != n*k//2 or scales.size != n*k//128:
        raise ValueError("incompatible dimensions")
    lanes = np.stack((packed & 15, packed >> 4), axis=1).ravel().astype(np.int8)
    lanes[lanes >= 8] -= 16
    codes = lanes.reshape(k//128,n//16,4,16,32).transpose(1,3,0,2,4).reshape(n,k//128,128)
    return (codes * scales.reshape(k//128,n).T.astype("<f4")[:,:,None]).reshape(n,k)


def compare_w4(model, table, source):
    hf = hf_reader(source)
    norms = outer_norm_offsets(model)
    rows = []
    for name,(offset,norm_len) in sorted(norms.items()):
        layer = int(name.split(".")[1])
        prefix = "model.layers.%d." % layer
        original_norm = hf(prefix+"input_layernorm.weight")
        exported_norm = np.frombuffer(model,"<f4",norm_len,offset).copy()
        if np.any(exported_norm == 0):
            raise ValueError("cannot infer scaling for a zero norm channel")
        factor = original_norm / exported_norm
        for proj in ("q","k"):
            name = "blk.%d.attn_%s.weight" % (layer,proj)
            weight, scale = table[name+"_B"], table[name+"_Bias"]
            matrix = hf(prefix+"self_attn."+proj+"_proj.weight")
            packed, scales = encode_w4(matrix * factor)
            if weight["dtype"] != 64 or weight["size"] != packed.nbytes or scale["size"] != scales.nbytes:
                raise ValueError("unexpected weight/scale layout: "+name)
            actual = np.frombuffer(model,"u1",packed.size,weight["offset"])
            diff = np.bitwise_xor(actual, packed)
            actual_s = np.frombuffer(model,"<u2",scales.size,scale["offset"])
            restored = decode_w4(actual, actual_s.view("<f2"), *matrix.shape)
            effective = matrix * factor
            rows.append(dict(tensor=name,codes=2*packed.size,scales=scales.size,
                             relative_l2=float(np.linalg.norm(restored-effective)/np.linalg.norm(effective)),
                             different_codes=int(np.count_nonzero(diff&15)+np.count_nonzero(diff>>4)),
                             different_scales=int(np.count_nonzero(actual_s!=scales.view("<u2")))))
    if len(rows) != 48:
        raise ValueError("expected 24 Q/K pairs for this experiment")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model",type=Path)
    parser.add_argument("--hf",type=Path,help="verify W4A16 Q/K using the HF safetensors file")
    parser.add_argument("--directory",action="store_true",help="include individual constant offsets")
    args = parser.parse_args()
    with mapping(args.model) as model:
        start, table = unpack_weights(model)
        result = dict(model=args.model.name, pool=start,
                      weights=sum(x["category"]==4 for x in table.values()),
                      auxiliary=sum(x["category"]==5 for x in table.values()))
        if args.directory:
            result["directory"] = table
        if args.hf:
            with mapping(args.hf) as hf:
                rows = compare_w4(model,table,hf)
            result.update(tensors=rows, totals={k:sum(row[k] for row in rows)
                          for k in ("codes","scales","different_codes","different_scales")})
        print(json.dumps(result,indent=2))


if __name__ == "__main__":
    main()
