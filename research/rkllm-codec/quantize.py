"""可插拔权重量化器（RKLLM 1.1.4 / Qwen2，W4A16 与 INT8 输出头）。

设计约束（必须保持，否则 NPU 后端读不了）：
  * W4：沿 K 每 128 个元素一组；scale 为 FP16，存放顺序 [K//128, N]；
        整数为 4bit 补码，打包 lane 顺序 [K组, N块, K块内(4), 16行, 32列]，低半字节在前。
  * INT8：逐行 scale 为 FP32；整数 int8；另有逐行补偿和（FP32），必须由新的整数重算。

替换点只有 `quantize_*()`；`pack_*()` 是纯布局函数，不要改，否则字节排布就变了。

用法：给每个张量构造 QuantCtx，然后
    codes, scales = quantize_w4(W, ctx)
    payload, scale_bytes = pack_w4(codes, scales)
"""
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

GROUP = 128


@dataclass
class QuantCtx:
    """一个张量的量化上下文：算法选择 + 校准统计量。"""
    name: str                                  # rk 名，如 blk.0.attn_q.weight
    strategy: str = "baseline"                 # baseline|mse|awq|gptq
    alpha: float = 0.5                         # awq 平滑指数
    grid: Sequence[float] = (0.5, 1.0, 0.05)    # mse 裁剪搜索区间 (lo, hi, step)
    pct: float = 99.9                          # pct 策略的百分位裁剪
    smooth: Optional[np.ndarray] = None        # awq 的逐输入通道系数（乘到权重上）
    act_absmax: Optional[np.ndarray] = None    # 校准：逐输入通道 |x| 最大值
    hess_groups: Optional[np.ndarray] = None   # 校准：每组 H = X^T X，形状 [K//128, 128, 128]
    meta: dict = field(default_factory=dict)   # 记录用了哪些统计量，便于追溯


# ---------------------------------------------------------------- W4A16
def _scales_absmax(xg):
    return np.max(np.abs(xg), axis=2) / np.float32(7)


def _scales_pct(xg, pct):
    """按 |x| 的分位数定尺度（抗离群），再交给统一舍入。"""
    q = np.percentile(np.abs(xg), pct, axis=2)
    return np.maximum(q / np.float32(7), np.float32(1e-12))


def _mse_clip(xg, grid):
    """逐组在 [lo,hi] 上搜索 α，使反量化误差 Σ(x-ŵ)² 最小（等价于裁剪搜索）。"""
    lo, hi, step = grid
    amax = np.max(np.abs(xg), axis=2)
    best_s = np.zeros_like(amax)
    best_e = np.full_like(amax, np.inf)
    for a in np.arange(lo, hi + 1e-9, step):
        s = np.maximum(a * amax / np.float32(7), np.float32(1e-12))
        # 4bit 补码的完整码空间是 -8..7；基线 absmax 不会命中 -8，但裁剪搜索会用到
        q = np.clip(np.rint(xg / s[:, :, None]), -8, 7)
        e = ((xg - q * s[:, :, None]) ** 2).sum(axis=2)
        m = e < best_e
        best_e = np.where(m, e, best_e)
        best_s = np.where(m, s, best_s)
    return best_s


def quantize_w4(x, ctx: QuantCtx):
    """[N,K] 有效权重 → (codes int8 [N,K], scales float32 [N, K//128])。"""
    n, k = x.shape
    if n % 16 or k % GROUP:
        raise ValueError("unsupported partial tile: %s" % (ctx.name,))
    w = x.astype(np.float32, copy=False)
    if ctx.smooth is not None:                      # AWQ：先把通道系数乘到权重上
        if ctx.smooth.shape[0] != k:
            raise ValueError("smooth size mismatch: %s" % (ctx.name,))
        w = w * ctx.smooth[None, :].astype(np.float32)
        ctx.meta["smoothed"] = True
    xg = w.reshape(n, k // GROUP, GROUP)

    if ctx.strategy in ("baseline", "awq"):
        scales = _scales_absmax(xg)
    elif ctx.strategy == "mse":
        scales = _mse_clip(xg, ctx.grid)
    elif ctx.strategy == "pct":
        scales = _scales_pct(xg, ctx.pct)
    elif ctx.strategy == "gptq":
        if ctx.hess_groups is None:
            raise ValueError("gptq 需要 hess_groups：%s" % (ctx.name,))
        return _gptq_groups(xg, ctx.hess_groups, ctx)
    else:
        raise ValueError("unknown strategy: " + ctx.strategy)

    safe = np.where(scales != 0, scales, np.float32(1))
    codes = np.rint(xg / safe[:, :, None]).clip(-8, 7)   # 见上：完整补码区间
    return codes.reshape(n, k).astype(np.int8), scales.astype(np.float32)


def _gptq_groups(xg, hess, ctx: QuantCtx):
    """分组 GPTQ：组内按列序量化，用 H^-1 把误差补偿到尚未量化的列。

    H = X^T X（该组输入的二阶矩），只保留组内块对角，和 4bit 的物理分组一致。
    """
    n, ng, g = xg.shape
    damp = np.float32(0.01) * np.eye(g, dtype=np.float32)
    out = np.zeros((n, ng, g), dtype=np.int8)
    scales = np.zeros((n, ng), dtype=np.float32)
    for gi in range(ng):
        w = xg[:, gi, :].copy()                      # [N, 128]
        s = np.abs(w).max(axis=1) / np.float32(7)
        s = np.maximum(s, np.float32(1e-12))
        H = hess[gi].astype(np.float32)
        try:
            Hinv = np.linalg.cholesky(np.linalg.inv(H + damp)).T
        except np.linalg.LinAlgError:
            Hinv = np.eye(g, dtype=np.float32)       # 退化则退回 RTN
        q = np.zeros_like(w)
        for j in range(g):
            qj = np.clip(np.rint(w[:, j] / s), -8, 7)
            q[:, j] = qj
            err = (w[:, j] - qj * s) / Hinv[j, j]
            if j + 1 < g:
                w[:, j + 1:] -= err[:, None] * Hinv[j, j + 1:][None, :]
        out[:, gi, :] = q.astype(np.int8)
        scales[:, gi] = s
    return out.reshape(n, ng * g), scales


def pack_w4(codes, scales):
    """布局打包（不要改）：lane 顺序 [K组, N块, 4, 16行, 32列]，低半字节在前。"""
    n, k = codes.shape
    ng = k // GROUP
    lane = codes.reshape(n // 16, 16, ng, 4, 32).transpose(2, 0, 3, 1, 4).ravel().view(np.uint8)
    payload = (lane[0::2] & 15) | (lane[1::2] << 4)
    # 返回 ndarray（而非 bytes）：调用方要按 [K//128, N] 切片写入
    return payload, scales.reshape(n, ng).T.astype("<f2").ravel().view(np.uint8)


def decode_w4(packed, scales, n, k):
    """反向解码，用于自检：把码字还原成有效权重。"""
    lane = np.frombuffer(packed, dtype=np.uint8)
    nib = np.stack((lane & 15, lane >> 4), axis=1).ravel().astype(np.int8)
    nib[nib >= 8] -= 16
    codes = nib.reshape(k // GROUP, n // 16, 4, 16, 32).transpose(1, 3, 0, 2, 4).reshape(n, k)
    s = np.frombuffer(scales, dtype="<f2").astype(np.float32).reshape(k // GROUP, n).T
    return codes.astype(np.float32) * s[:, :, None].repeat(GROUP, axis=2).reshape(n, k)


# ---------------------------------------------------------------- INT8（输出头）
def quantize_int8(x, ctx: QuantCtx):
    """[N,K] → (q int8 [N,K], scales float32 [N], sums float32 [N])。

    注意：sums 是 NPU 的补偿项，必须由**新的整数码**求和，不能用 HF 的值。
    """
    w = x.astype(np.float32, copy=False)
    if ctx.smooth is not None:
        w = w * ctx.smooth[None, :].astype(np.float32)
    scales = np.max(np.abs(w), axis=1) / np.float32(127)
    safe = np.where(scales == 0, np.float32(1), scales)
    q = np.rint(w / safe[:, None]).clip(-127, 127).astype(np.int8)
    sums = q.sum(axis=1).astype(np.float32)
    return q, np.where(scales == 0, np.float32(0), scales), sums


def pack_int8(q, rows=32, chunk=4096):
    """布局打包（不要改）：K 方向每 chunk 列一段，段内 [N块, K块, rows, 32]。"""
    n, k = q.shape
    out = bytearray()
    for j in range(0, k, chunk):
        part = q[:, j:j + chunk]
        out += part.reshape(n // rows, rows, -1, 32).transpose(0, 2, 1, 3).tobytes()
    return np.frombuffer(bytes(out), dtype=np.uint8)


# ---------------------------------------------------------------- 自检
def _selftest():
    rng = np.random.default_rng(0)
    for n, k in ((128, 128), (64, 128), (256, 128), (128, 256)):
        w = (rng.standard_normal((n, k)) * 0.02).astype(np.float32)
        for st in ("baseline", "mse"):
            ctx = QuantCtx(name="t", strategy=st)
            codes, sc = quantize_w4(w, ctx)
            payload, scale_b = pack_w4(codes, sc)
            back = decode_w4(payload, scale_b, n, k)
            err = float(np.linalg.norm(back - w) / np.linalg.norm(w))
            assert payload.__len__() == n * k // 2
            print(f"  {n}x{k} {st:9s} rel_l2={err:.4f} bytes={len(payload)}")
    # INT8 补偿项必须等于新码字之和
    w = (rng.standard_normal((128, 128)) * 0.02).astype(np.float32)
    q, s, sums = quantize_int8(w, QuantCtx(name="o"))
    assert np.allclose(sums, q.sum(axis=1).astype(np.float32))
    print("  int8 补偿项一致: True")


if __name__ == "__main__":
    _selftest()
