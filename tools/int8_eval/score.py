"""VM only: common prompt IDs, HF FP32 reference and shared-head teacher-forcing scores."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


HF = "../../models/Qwen2.5-0.5B-Instruct"
WIKI = (Path.home() / "miniforge3/envs/RKLLM-Toolkit/lib/python3.8/site-packages"
        / "rkllm/api/dataset/wikitext/test-00000-of-00001.parquet")
SHORT = "你好，请用三句话介绍一下你自己。"
LONG = (
    "一家工厂准备在设备旁部署语言模型，帮助工程师查询维修手册。"
    "现场网络不稳定，原始记录不能离开厂区，开发板只有 2 GB 内存，"
    "还要同时运行数据采集任务。设备偶尔会收到多名工程师的请求。"
    "请用三句话分别说明如何保护数据、如何缩短等待时间，以及如何避免影响采集任务。"
)
ZH = (
    "边缘设备启动推理服务时，操作系统先把模型文件映射到进程的虚拟地址空间。"
    "第一次访问尚未驻留的页面时，内核需要从存储设备读取数据，因而冷启动通常比重复请求慢。"
    "模型完成加载后，处理器对输入文本进行分词，将整数编号转换为向量，再交给计算单元执行矩阵乘法。"
    "生成后续词元时，缓存可以复用前文的键和值，避免每一步都重新计算已经处理过的内容。"
    "如果多个请求同时到达，服务还需要限制队列长度，防止可用内存耗尽。"
)


def write(path, data):
    Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                          encoding="utf-8")


def prepare(tok):
    import pyarrow.parquet as pq
    rows = pq.read_table(WIKI, columns=["text"]).column("text").to_pylist()
    if len(rows) < 700:
        raise ValueError("Incomplete WikiText parquet")
    wiki = tok.encode("\n\n".join(rows[400:700]), add_special_tokens=False)[:256]
    if len(wiki) != 256:
        raise ValueError("WikiText test segment too short")
    cases = {key: tok.apply_chat_template([{"role": "user", "content": text}],
                                          tokenize=True, add_generation_prompt=True)
             for key, text in (("short", SHORT), ("long", LONG))}
    cases.update(wiki=wiki, zh=tok.encode(ZH, add_special_tokens=False))
    write("cases.json", cases)
    print({k: len(v) for k, v in cases.items()})


def diagnose(h, ref, pre):
    def cosine(x):
        return F.cosine_similarity(h, x, dim=-1).mean().item()
    def error(x):
        return ((h-x).norm()/x.norm()).item()
    after, before = error(ref), error(pre)
    status = "ambiguous"
    if after < 0.8 * before:
        status = "closer_to_post_norm"
    elif before < 0.8 * after:
        status = "closer_to_pre_norm"
    return dict(norm_diagnostic=status, rms=h.square().mean().sqrt().item(),
                cosine_vs_hf=cosine(ref), cosine_vs_pre_norm=cosine(pre),
                relative_error_vs_hf=after, relative_error_vs_pre_norm=before)


def project(head, h, targets, hf_top1):
    # Slice before projection to avoid allocating [sequence,vocab] logits for each path.
    nll, preds = [], []
    for offset in range(0, len(targets), 32):
        y = targets[offset:offset+32]
        logits = head(h[offset:offset+len(y)])
        nll.append(F.cross_entropy(logits, y, reduction="none").double())
        preds.append(logits.argmax(dim=-1))
    pred = torch.cat(preds)
    loss = torch.cat(nll).sum().item()
    if hf_top1 is None:
        hf_top1 = pred
    return dict(n=len(targets), nll=loss, ppl=math.exp(loss/len(targets)),
                top1_accuracy=(pred == targets).float().mean().item(),
                top1_agreement_hf=(pred == hf_top1).float().mean().item()), pred


@torch.no_grad()
def output(tok):
    cases = json.loads(Path("cases.json").read_text())
    bench = Path("bench.jsonl")
    if bench.exists():
        examples = []
        for line in bench.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            examples.append(dict(name=row["name"], case=row["case"], ids=row["ids"],
                                 text=tok.decode(row["ids"], skip_special_tokens=True)))
        write("examples.json", examples)
    model = AutoModelForCausalLM.from_pretrained(HF, local_files_only=True,
                                                torch_dtype=torch.float32).eval()
    head = model.get_output_embeddings()
    before = []
    hook = model.model.norm.register_forward_pre_hook(
        lambda module, args: before.append(args[0].detach().clone()))
    scores = {}
    for key in ("wiki", "zh"):
        ids = torch.tensor(cases[key], dtype=torch.long)
        before.clear()
        ref = model.model(input_ids=ids[None], use_cache=False).last_hidden_state[0]
        pre = before[0][0]
        if ref.shape != (len(ids), 896):
            raise ValueError("Unexpected HF hidden shape")
        scores[key] = {}
        hf_top1 = None
        for name in ("hf", "custom", "opt", "rk8", "fp16"):
            if name == "hf":
                h = ref
            else:
                path = Path(f"{name}-{key}.f32")
                if not path.exists():
                    continue
                if path.stat().st_size != 4 * ref.numel():
                    raise ValueError(f"Truncated or extra hidden states in {path}")
                h = torch.from_numpy(np.fromfile(path, dtype="<f4").reshape(len(ids), 896))
            if not torch.isfinite(h).all():
                raise ValueError(f"Non-finite hidden states: {key}/{name}")
            diag = diagnose(h, ref, pre)
            # Do not silently normalize or rescale board states. Flag suspect scores separately.
            print(key, name, diag, flush=True)
            score, pred = project(head, h, ids[1:], hf_top1)
            if name == "hf":
                hf_top1 = pred
            scores[key][name] = dict(score, **diag)
            print(key, name, score, flush=True)
    hook.remove()
    write("score.json", scores)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["prepare", "output"])
    args = ap.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(HF, local_files_only=True)
    (prepare if args.action == "prepare" else output)(tokenizer)
