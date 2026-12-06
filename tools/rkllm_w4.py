#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tools/rkllm_w4.py —— RKLLM type=112（W4A16）载荷的编解码

已破解的格式（用 /tmp/tiny_w4.rkllm 受控实验验证到字节）：

  1) 元素排布：与 FP16 档相同的分块 [N/16, K/32, 16, 32]
     —— 即 16 行 × 32 列 为一个 tile，tile 内行优先；
  2) 字节打包：每字节两个元素，**低半字节 = 偶列/偶位置，高半字节 = 奇位置**；
     数值为 4bit 二进制补码（0..7 正，8..15 对应 -8..-1）；
  3) 量化尺度：每行每 128 个输入元素一组，**fp16**，s = max|x_g| / 7；
  4) 量化前的权重变换：RKLLM 会先做按输入通道的平滑，W' = W / s_in，
     s_in 可从同层 attn_norm / ffn_norm 的改写值反推（受控实验里 norm 初值为 1，差值即 s）。

解码后 w = q * s。

用法:
    python tools/rkllm_w4.py selftest <tiny_w4.rkllm> <tiny_hf_dir>
    python tools/rkllm_w4.py decode   <x.rkllm> <tensor> <offset> <N> <K>
"""
import sys
import numpy as np


def decode_payload(buf, N, K):
    """type=112 载荷（N*K/2 字节）→ int4 矩阵 [N, K]。"""
    b = np.frombuffer(buf, dtype=np.uint8)
    lo = (b & 0x0F).astype(np.int16)
    hi = (b >> 4).astype(np.int16)
    flat = np.empty(b.size * 2, dtype=np.int16)
    flat[0::2] = lo
    flat[1::2] = hi
    flat = np.where(flat >= 8, flat - 16, flat)
    return flat.reshape(N // 16, K // 32, 16, 32).transpose(0, 2, 1, 3).reshape(N, K)


def encode_payload(q, N, K):
    """int4 矩阵 [N, K] → type=112 载荷字节。"""
    a = q.astype(np.int16).reshape(N // 16, 16, K // 32, 32).transpose(0, 2, 1, 3).ravel()
    nib = (a & 0x0F).astype(np.uint8)
    return (nib[0::2] | (nib[1::2] << 4)).tobytes()


def quantize(w, group=128, div=7.0):
    """逐行分组对称量化，返回 (q, scales[N, K/group], dequant)。"""
    N, K = w.shape
    x = w.astype(np.float32).reshape(N, -1, group)
    s = np.abs(x).max(axis=2) / div
    s = np.maximum(s, 1e-8)
    q = np.clip(np.rint(x / s[:, :, None]), -8, 7).astype(np.int16).reshape(N, K)
    return q, s, q.astype(np.float32).reshape(N, -1, group) * s[:, :, None]


def selftest(rk_path, hf_dir):
    import mmap
    import torch
    from transformers import AutoModelForCausalLM
    sys.path.insert(0, "/tmp")
    from rkllm_fmt import parse

    info = parse(rk_path)
    D = info["data_base"]
    fh = open(rk_path, "rb")
    mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)

    def rd(name):
        r = [x for x in info["records"] if x["name"] == name][0]
        n = int(np.prod(r["dims"]))
        return np.frombuffer(mm[D + r["rel"]:D + r["rel"] + n * 4], dtype="<f4")

    s_in = rd("blk.0.attn_norm.weight")
    m = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.float32)
    sd = {k: v.numpy().astype(np.float32) for k, v in m.state_dict().items()}

    # 已定位：nibble 块起点 + 三个已知 scale 槽
    cases = [
        ("q_proj", "model.layers.0.self_attn.q_proj.weight", 128, 128, 0x309DA20, 0x433BA20),
        ("k_proj", "model.layers.0.self_attn.k_proj.weight", 128, 64, 0x309FA20, 0x433BB20),
    ]
    ok = True
    for tag, hf, K, N, noff, soff in cases:
        w = sd[hf] / s_in[None, :]                     # 平滑：除以输入通道系数
        # 关键：量化用**未舍入**的 s，存储时才舍入到 fp16
        s_exact = np.abs(w).reshape(N, -1, 128).max(axis=2) / 7.0
        s_store = np.frombuffer(mm[soff:soff + N * (K // 128) * 2],
                                dtype="<f2").astype(np.float32).reshape(N, -1)
        q = np.clip(np.rint(w.reshape(N, -1, 128) / s_exact[:, :, None]), -8, 7).astype(np.int16)
        q = q.reshape(N, K)
        blob_vendor = mm[noff:noff + N * K // 2]
        blob_ours = encode_payload(q, N, K)
        same = blob_vendor == blob_ours
        # 反向：解码 + scale 还原
        err = float(np.abs(s_store - s_exact).max() / s_exact.max())
        print(f"  {tag:7s} N={N} K={K} 载荷={len(blob_ours)}B "
              f"编码字节一致={same}  存储 scale 与未舍入 scale 相对偏差={err:.2e}")
        ok = ok and same
    mm.close()
    print("SELFTEST:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "selftest":
        sys.exit(selftest(sys.argv[2], sys.argv[3]))
    print(__doc__)
