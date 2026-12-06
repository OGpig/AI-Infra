#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_dump.py —— 从 .rkllm 文件里抽出模型图的"可读骨架"

为什么需要它：rkllm-toolkit 的量化/打包内核是闭源 .so，没有可读源码。
但 .rkllm 文件本身把张量表以明文存放（GGUF 风格命名 + 定长描述块），
于是可以直接从成品文件反推"运行时到底要执行哪些张量"，用于核对量化策略、估算内存。

已验证可用（2026-12-06，qwen2.5-0.5b 三档）：
  - 文件头 magic = 0x36b3eeda, version = 3
  - 张量名区位于文件后段（本次约 1.9 MB），名字形如 blk.N.xxx.weight / output.weight
  - 每个名字后跟定长"量化描述块"（本模型为 1164~1168 B），块内是周期性的小整数表
  - 三档的张量名集合完全相同（679 个），量化只改存储格式，不改图拓扑
  - 每个权重拆 4 份：xxx.weight + _A/_B/_C（NPU matmul 的三操作数约定），共 504 个带后缀
  - 记录大小随量化档位变大：fp16 429 B / w8a8 422 B / w4a16 1183 B（分组量化元数据）

用法:
    python3 tools/rkllm_dump.py <model.rkllm> [--list] [--json out.json]

注意：本工具只解析"名字表"，不解码权重与量化参数（那部分未公开，属逆向范畴）。
"""
import argparse
import collections
import json
import re
import struct
import sys

MAGIC = 0x36B3EEDA

NAME_RE = re.compile(
    rb"(?:blk\.\d+\.[a-z0-9_]+(?:\.weight)?(?:_[ABC])?"
    rb"|token_embd\.weight|output\.weight|output_norm\.weight"
    rb"|matmul_[a-z0-9_]+)"
)


def read_header(f, n=16):
    f.seek(0)
    raw = f.read(n * 4)
    if len(raw) < n * 4:
        return {}
    vals = struct.unpack("<%dI" % n, raw)
    return {
        "magic": "0x%08x" % vals[0],
        "magic_ok": vals[0] == MAGIC,
        "version": vals[1],
        "header_u32": ["0x%08x" % v for v in vals[:8]],
        "file_size": None,
    }


def scan_names(path, chunk=8 << 20):
    """流式扫描，收集 (offset, name)。"""
    pat = NAME_RE
    found = []
    keep = 64
    with open(path, "rb") as f:
        base = 0
        tail = b""
        while True:
            buf = f.read(chunk)
            if not buf:
                break
            data = tail + buf
            for m in pat.finditer(data):
                off = base - len(tail) + m.start()
                s = m.group()
                # 名字必须在可打印串边界上（前 1 字节非字母数字）
                if m.start() > 0:
                    prev = data[m.start() - 1]
                    if 32 <= prev < 127:
                        continue
                found.append((off, s.decode("ascii", "ignore")))
            base += len(buf)
            tail = data[-keep:]
    # 去重（同一偏移只留一条）
    seen = {}
    for off, name in found:
        seen.setdefault(off, name)
    return sorted(seen.items())


def classify(names):
    """按层归类。names 里同一张量名可能出现多次（图节点引用），这里同时统计
    "提及次数" 与 "唯一张量数"，避免把 10 次引用误读成 10 个张量。"""
    per_layer = collections.defaultdict(list)
    kinds = collections.Counter()
    uniq = set()
    others = []
    for off, n in names:
        uniq.add(n)
        m = re.match(r"blk\.(\d+)\.(.+)$", n)
        if m:
            layer = int(m.group(1))
            rest = m.group(2)
            base = re.sub(r"_[ABC]$", "", rest)
            per_layer[layer].append((base, rest[-2:] if re.search(r"_[ABC]$", rest) else ""))
            kinds[base] += 1
        else:
            others.append(n)
            kinds[n] += 1
    return per_layer, kinds, others, uniq


def gap_stats(offsets):
    gaps = [offsets[i + 1] - offsets[i] for i in range(len(offsets) - 1)]
    if not gaps:
        return {}
    c = collections.Counter(gaps)
    span = offsets[-1] - offsets[0]
    return {
        "region_start": "0x%x" % offsets[0],
        "region_end": "0x%x" % offsets[-1],
        "region_span_bytes": span,
        "avg_record_bytes": round(span / max(1, len(offsets) - 1), 1),
        "top_gaps": [{"gap": g, "count": n} for g, n in c.most_common(5)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--list", action="store_true", help="逐层打印张量名")
    ap.add_argument("--json", help="把结果写成 JSON")
    args = ap.parse_args()

    hdr = read_header(open(args.model, "rb"))
    names = scan_names(args.model)
    if not names:
        sys.exit("未找到张量名（可能不是 rkllm 1.x 格式）")

    per_layer, kinds, others, uniq = classify(names)
    offsets = [o for o, _ in names]
    gs = gap_stats(offsets)

    print("=" * 68)
    print(f"文件      : {args.model}")
    print(f"文件大小  : {hdr.get('file_size') or ''}{'' if hdr.get('file_size') else ''}"
          f"{__import__('os').path.getsize(args.model)} B "
          f"({__import__('os').path.getsize(args.model)/1048576:.1f} MiB)")
    print(f"头部      : magic={hdr['magic']} version={hdr['version']} "
          f"{'OK' if hdr['magic_ok'] else '未知'}")
    print(f"名字出现次数: {len(names)}   唯一张量名: {len(uniq)}")
    print(f"名字区    : {gs['region_start']} .. {gs['region_end']} "
          f"({gs['region_span_bytes']/1048576:.2f} MiB, 平均记录 {gs['avg_record_bytes']} B)")
    print(f"层数      : {len(per_layer)} (0..{max(per_layer) if per_layer else '-'})")

    uniq_kinds = collections.Counter()
    for n in uniq:
        m = re.match(r"blk\.\d+\.(.+)$", n)
        uniq_kinds[re.sub(r"_[ABC]$", "", m.group(1) if m else n)] += 1
    print("\n--- 唯一张量按种类 ---")
    for k, v in uniq_kinds.most_common(24):
        print(f"  {v:5d}  {k}")

    if others:
        print("\n--- 非层内张量 ---")
        for n in others[:20]:
            print(f"  {n}")

    if per_layer:
        cnt = collections.Counter(len(v) for v in per_layer.values())
        print("\n--- 每层张量数分布 ---")
        for k, v in sorted(cnt.items()):
            print(f"  每层 {k} 个: {v} 层")

    if args.list:
        print("\n--- 逐层张量 ---")
        for layer in sorted(per_layer):
            items = per_layer[layer]
            print(f"\n[blk.{layer}] ({len(items)})")
            for base, suffix in items:
                print(f"   {base}{('_' + suffix) if suffix else ''}")

    if args.json:
        payload = {
            "file": args.model,
            "header": hdr,
            "name_entries": len(names),
            "gap_stats": gs,
            "unique_tensor_names": len(uniq),
            "kinds": dict(kinds),
            "unique_kinds": dict(uniq_kinds),
            "layers": {str(k): [b + (("_" + s) if s else "") for b, s in v]
                       for k, v in sorted(per_layer.items())},
            "others": others,
        }
        json.dump(payload, open(args.json, "w"), ensure_ascii=False, indent=2)
        print(f"\nJSON 已写: {args.json}")


if __name__ == "__main__":
    main()
