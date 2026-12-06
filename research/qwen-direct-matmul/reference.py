"""Independent HF eager attention baseline, teacher-forced at the board prefixes."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


class W4A8(nn.Module):
    def __init__(self, layer, clip):
        super().__init__()
        w = layer.weight.detach()
        s = (w.abs().amax(1) * (clip/7)).clamp_min(torch.finfo(w.dtype).tiny)
        self.register_buffer("q", (w/s[:,None]).round().clamp(-7,7))
        self.register_buffer("s", s)
        self.bias = layer.bias

    def forward(self, x):
        sx = x.abs().amax(-1, keepdim=True)/127
        sx = torch.where(sx == 0, 1., sx)
        qx = (x/sx).round().clamp(-127,127)
        out = (qx @ self.q.T) * sx * self.s
        return out if self.bias is None else out+self.bias


@torch.inference_mode()
def compare(model, result, clip):
    meta = json.loads(result.read_text())
    tok = AutoTokenizer.from_pretrained(model,local_files_only=True)
    if "prompt" in meta:
        ids = tok.apply_chat_template([{"role":"user","content":meta["prompt"]}],add_generation_prompt=True)
        assert ids == meta["prompt_ids"], "on-device tokenizer differs from HF"
    net = AutoModelForCausalLM.from_pretrained(model, local_files_only=True,
          torch_dtype=torch.float32,attn_implementation="eager").eval()
    if clip is not None:
        for name,mod in list(net.named_modules()):
            if name.startswith("model.layers.") and isinstance(mod,nn.Linear):
                parent,attr = name.rsplit(".",1)
                setattr(net.get_submodule(parent),attr,W4A8(mod,clip))
    seq = meta["prompt_ids"] + meta["generated"][:-1]
    pred = net(torch.tensor([seq]),use_cache=False).logits[0,len(meta["prompt_ids"])-1:]
    metrics = []
    for i, row in enumerate(pred.numpy()):
        board = np.load(result.with_suffix(f".step{i}.npy"))
        delta = board-row
        metrics.append({"hf_id":int(row.argmax()),"board_id":int(board.argmax()),
                        "cos":float(np.dot(row,board)/(np.linalg.norm(row)*np.linalg.norm(board))),
                        "rmse":float(np.sqrt(np.mean(delta*delta))),
                        "max_abs":float(np.max(np.abs(delta)))})
    return {"clip":clip,"text":tok.decode(meta["generated"],skip_special_tokens=True),
            "top1_matches":sum(v["hf_id"]==v["board_id"] for v in metrics),"steps":metrics}


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("model",type=Path)
    p.add_argument("result",type=Path)
    p.add_argument("--clip",type=float,help="omit for unquantized float32 HF reference")
    p.add_argument("--out",required=True,type=Path)
    a=p.parse_args()
    torch.set_num_threads(4)
    report=compare(a.model,a.result,a.clip)
    a.out.write_text(json.dumps(report,indent=2,ensure_ascii=False))
    print(report)
