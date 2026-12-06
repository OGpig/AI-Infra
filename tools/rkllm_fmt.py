#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_fmt.py —— .rkllm 容器目录解析器（独立实现）

已实测的容器布局（rkllm 1.1.4，三个文件一致）：

    offset 0 : u32 magic = 0x36B3EEDA (LE 字节序 DA EE B3 36)
    offset 4 : u32 version = 3
    offset 8 : u64 tensor_count = 291
    offset 16: u64 metadata_count = 28
    --- metadata: metadata_count × { u64 key_len, key[] (XOR 掩码), u32 type, value }
    --- records : tensor_count × { u64 name_len, name[] (XOR 掩码), u32 ndim,
                                   u64 dims[ndim], u32 type_id, u64 rel_offset }
    data_base = align32(records_end)     # 本模型 5 947 968

张量名不是明文：与一段已知明文做 XOR 得到固定掩码，再解其它名字。
本脚本用文件 385 处的已知键 "qwen2.attention.layer_norm_rms_epsilon" 反推掩码。

用法:
    python3 tools/rkllm_fmt.py <a.rkllm> [--limit N] [--json out.json]
    python3 tools/rkllm_fmt.py <a.rkllm> <b.rkllm> ...      # 多文件对比类型号/尺寸
"""
import argparse
import json
import struct
import sys


TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0",
    9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K",
    15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S",
    20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8",
    25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M", 30: "BF16",
    34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4",
    102: "RK_W8A8", 112: "RK_W4A16",
}

KV_TYPES = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
            10: "Q", 11: "q", 12: "d"}


class Reader:
    def __init__(self, buf):
        self.d = buf
        self.pos = 0

    def take(self, fmt):
        n = struct.calcsize(fmt)
        r = struct.unpack_from(fmt, self.d, self.pos)
        self.pos += n
        return r

    def raw(self, n):
        s = self.pos
        self.pos += n
        return self.d[s:s + n]


def build_mask(buf):
    """用已知明文/密文对反推 XOR 掩码。"""
    known = b"qwen2.attention.layer_norm_rms_epsilon"
    off = 0x181
    cipher = buf[off:off + len(known)]
    return bytes(a ^ b for a, b in zip(cipher, known))


def unmask(c, mask):
    return bytes(a ^ b for a, b in zip(c, mask)).decode("ascii", "replace")


def parse(path):
    with open(path, "rb") as f:
        buf = f.read()
    r = Reader(buf)
    magic, ver, nt, nk = r.take("<IIQQ")

    # ---- metadata ----
    kv = []
    for _ in range(nk):
        (klen,) = r.take("<Q")
        key = None
        kv.append([klen, r.pos])          # 先记位置，掩码稍后统一解
        r.pos += klen
        (typ,) = r.take("<I")
        if typ == 8:
            (n,) = r.take("<Q")
            start = r.pos
            r.pos += n
            v = ("str", n, start)
        elif typ == 9:
            it, n = r.take("<IQ")
            if it == 8:
                for _ in range(n):
                    (m,) = r.take("<Q")
                    r.pos += m
            else:
                r.pos += struct.calcsize("<" + KV_TYPES[it]) * n
            v = ("arr", it, n)
        else:
            v = ("num", typ, r.take("<" + KV_TYPES[typ])[0])
        kv[-1].append((typ, v))

    # ---- tensor records ----
    recs = []
    for _ in range(nt):
        (nlen,) = r.take("<Q")
        start = r.pos
        r.pos += nlen
        (nd,) = r.take("<I")
        dims = r.take("<" + "Q" * nd)
        (typ, rel) = r.take("<IQ")
        recs.append({"name_raw": (start, nlen), "dims": dims, "type": typ, "rel": rel})

    data_base = (r.pos + 31) // 32 * 32

    mask = build_mask(buf)
    for rec in recs:
        st, n = rec.pop("name_raw")
        rec["name"] = unmask(buf[st:st + n], mask)
    meta = {}
    for klen, kstart, (typ, v) in kv:
        kname = unmask(buf[kstart:kstart + klen], mask)
        if v[0] == "num":
            meta[kname] = v[2]
        elif v[0] == "str":
            meta[kname] = unmask(buf[v[2]:v[2] + v[1]], mask)
        else:
            meta[kname] = f"<array it={v[1]} n={v[2]}>"

    # ---- 载荷尺寸：按相对偏移排序后的差值 ----
    ordered = sorted(recs, key=lambda x: x["rel"])
    for i, rec in enumerate(ordered):
        if i + 1 < len(ordered):
            rec["payload_bytes"] = ordered[i + 1]["rel"] - rec["rel"]
        else:
            rec["payload_bytes"] = len(buf) - (data_base + rec["rel"])
    for rec in recs:
        rec["abs"] = data_base + rec["rel"]

    return {
        "path": path, "bytes": len(buf), "magic": "0x%08x" % magic, "version": ver,
        "tensor_count": nt, "meta_count": nk, "meta": meta,
        "records_end": r.pos, "data_base": data_base, "records": recs,
    }


def summarize(info, limit=0):
    print("=" * 78)
    print(f"文件: {info['path']}")
    print(f"大小: {info['bytes']} B  magic={info['magic']} version={info['version']}")
    print(f"张量: {info['tensor_count']}  元数据: {info['meta_count']}  "
          f"目录结束: {info['records_end']}  数据基址: {info['data_base']}")
    print("\n--- 元数据 ---")
    for k, v in list(info["meta"].items())[:14]:
        print(f"  {k:44s} = {v}")
    print("\n--- 类型号分布 ---")
    from collections import Counter
    c = Counter(r["type"] for r in info["records"])
    for t, n in sorted(c.items()):
        print(f"  type {t:3d} ({TYPES.get(t, '?'):9s}) : {n} 个")
    print("\n--- 张量（按载荷大小排序，前 8）---")
    for rec in sorted(info["records"], key=lambda x: -x["payload_bytes"])[:8]:
        print(f"  {rec['name']:34s} dims={rec['dims']} type={TYPES.get(rec['type'], rec['type']):9s} "
              f"payload={rec['payload_bytes']:>10,} B")
    if limit:
        print(f"\n--- 全部 {len(info['records'])} 条 ---")
        for rec in info["records"][:limit]:
            print(f"  {rec['name']:34s} dims={str(rec['dims']):18s} "
                  f"type={TYPES.get(rec['type'], rec['type']):9s} rel={rec['rel']:>12,} "
                  f"payload={rec['payload_bytes']:>10,}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--json", help="把第一个文件的完整解析写成 JSON")
    args = ap.parse_args()

    for path in args.files:
        info = parse(path)
        summarize(info, args.limit)
        if args.json and path == args.files[0]:
            out = {k: v for k, v in info.items() if k != "records"}
            out["records"] = [{k: v for k, v in r.items()} for r in info["records"]]
            json.dump(out, open(args.json, "w"), ensure_ascii=False, indent=1)
            print(f"\nJSON: {args.json}")


if __name__ == "__main__":
    main()
