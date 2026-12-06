"""Board-side Qwen2 greedy inference. No RKLLM, torch or transformers."""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from native import NPU


def cache_write(x, mode):
    if mode == "fp32":
        return (x,)
    s = np.max(np.abs(x),axis=1,keepdims=True)/np.float32(127)
    s = np.where(s==0,np.float32(1),s)
    return (np.clip(np.rint(x/s),-127,127).astype(np.int8),s)


def cache_read(entry):
    return entry[0] if len(entry)==1 else entry[0].astype(np.float32)*entry[1]


class Decoder:
    def __init__(self, path, kv="fp32"):
        self.path = path
        self.kv = kv
        self.cfg = json.loads((path/"manifest.json").read_text())
        self.arrays, self.ops = {}, {}
        self.calls = 0
        self.embed = self.array("embed.npy")
        self.cache = [[] for _ in range(self.cfg["num_hidden_layers"])]
        self.inv_freq = self.cfg["rope_theta"] ** (-np.arange(0,64,2,dtype=np.float32)/64)

    def array(self, name):
        if name not in self.arrays:
            self.arrays[name] = np.load(self.path/name, mmap_mode="r")
        return self.arrays[name]

    def integer(self, key, x):
        n, k, tiles = self.cfg["linears"][key]
        assert len(x) == k
        y = np.zeros(n, np.int32)
        for i,j,nt,kt,name in tiles:
            packed = self.array(name)
            if (kt,nt) in self.ops:
                op = self.ops[kt,nt]
                op.bind(packed)
            else:
                op = self.ops[kt,nt] = NPU(kt,nt,packed)
            y[i:i+nt] += op(x[j:j+kt])
            self.calls += 1
        return y

    def linear(self, key, x, bias=False):
        sx = np.float32(np.max(np.abs(x))/127) or np.float32(1)
        qx = np.rint(x/sx).clip(-127,127).astype(np.int8)
        name = key+".weight"
        y = self.integer(name,qx).astype(np.float32) * sx * self.array(name+".scale.npy")
        if bias:
            y += self.array(key+".bias.npy")
        return y

    def norm(self, x, key):
        return (x / np.sqrt(np.mean(x*x)+np.float32(self.cfg["rms_norm_eps"]))) * self.array(key+".weight.npy")

    def step(self, token):
        pos = len(self.cache[0])
        if pos >= self.cfg["max_position_embeddings"]:
            raise ValueError("context limit reached")
        angles = pos*self.inv_freq
        co,si = np.cos(angles), np.sin(angles)

        def rotate(x):
            a,b = np.split(x.reshape(-1,64), 2, axis=1)
            return np.concatenate([a*co-b*si, b*co+a*si], axis=1)

        x = self.embed[token].astype(np.float32)
        for l, cache in enumerate(self.cache):
            base = f"model.layers.{l}."
            att = base+"self_attn."
            h = self.norm(x,base+"input_layernorm")
            q = rotate(self.linear(att+"q_proj",h,True)).reshape(2,7,64)
            k = rotate(self.linear(att+"k_proj",h,True))
            v = self.linear(att+"v_proj",h,True).reshape(2,64)
            cache.append((cache_write(k,self.kv),cache_write(v,self.kv)))
            keys,values = (np.stack([cache_read(item[j]) for item in cache]) for j in (0,1))
            score = np.einsum("gsd,tgd->gst",q,keys) / 8
            prob = np.exp(score-score.max(axis=-1,keepdims=True))
            prob /= prob.sum(axis=-1,keepdims=True)
            out = np.einsum("gst,tgd->gsd",prob,values).reshape(-1)
            x += self.linear(att+"o_proj",out)
            h = self.norm(x, base+"post_attention_layernorm")
            gate = self.linear(base+"mlp.gate_proj",h)
            gate /= 1+np.exp(-np.clip(gate,-80,80))
            x += self.linear(base+"mlp.down_proj",gate*self.linear(base+"mlp.up_proj",h))
        return self.norm(x,"model.norm")

    def logits(self, h):
        return np.concatenate([self.embed[i:i+2048].astype(np.float32) @ h
                               for i in range(0,len(self.embed),2048)])

    def check(self):
        with np.load(self.path/"probes.npz") as refs:
            key = "model.layers.0.self_attn.k_proj.weight"
            for idx,j in enumerate(refs["cols"]):
                x = np.zeros(896,np.int8)
                x[j] = 1
                np.testing.assert_array_equal(self.integer(key,x),refs["onehot"][idx])
            count = 0
            for key in self.cfg["linears"]:
                y = self.integer(key,refs[key+".x"])
                np.testing.assert_array_equal(y,refs[key+".y"], err_msg=key)
                count += y.size
        return {"one_hot_columns":9,"exact_projections":len(self.cfg["linears"]),
                "exact_dense_values":count,"tile_calls":self.calls}

    def close(self):
        for op in self.ops.values():
            op.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("pkg",type=Path)
    p.add_argument("--test",action="store_true")
    p.add_argument("--raw",action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--ids",help="override prompt with comma-separated token IDs")
    group.add_argument("--prompt",help="tokenize and decode text locally on the board")
    p.add_argument("--steps",type=int,default=4)
    p.add_argument("--kv",choices=["fp32","int8"],default="fp32")
    p.add_argument("--out",type=Path,required=True)
    a = p.parse_args()
    d = Decoder(a.pkg,a.kv)
    try:
        if a.test:
            result = d.check()
        else:
            ids = list(map(int,a.ids.split(","))) if a.ids else d.cfg["raw" if a.raw else "ids"]
            if a.prompt is not None:
                from jinja2.sandbox import ImmutableSandboxedEnvironment
                from tokenizers import Tokenizer
                tok = Tokenizer.from_file(str(a.pkg/"tokenizer.json"))
                source = a.prompt
                if not a.raw:
                    tpl = json.loads((a.pkg/"tokenizer_config.json").read_text())["chat_template"]
                    env = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
                    source = env.from_string(tpl).render(messages=[{"role":"user","content":source}],
                                                         add_generation_prompt=True)
                ids = tok.encode(source,add_special_tokens=False).ids
            if not ids or any(i < 0 or i >= len(d.embed) for i in ids) or a.steps < 1:
                p.error("invalid prompt IDs or generation length")
            start = time.monotonic()
            for token in ids:
                h = d.step(token)
            generated = []
            for i in range(a.steps):
                logits = d.logits(h)
                np.save(a.out.with_suffix(f".step{i}.npy"),logits)
                generated.append(int(np.argmax(logits)))
                if generated[-1] == d.cfg["eos_token_id"] or i+1 == a.steps:
                    break
                h = d.step(generated[-1])
            result = {"prompt_ids":ids,"generated":generated,"seconds":time.monotonic()-start,
                      "npu_tile_calls":d.calls,"cached_positions":len(d.cache[0])}
            result.update(kv=a.kv,kv_payload_bytes=sum(v.nbytes for layer in d.cache
                          for pair in layer for entry in pair for v in entry))
            if a.prompt is not None:
                result.update(prompt=a.prompt,text=tok.decode(generated))
        a.out.write_text(json.dumps(result,indent=2))
        print(result)
    finally:
        d.close()
