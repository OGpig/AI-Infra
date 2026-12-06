"""Write Qwen2.5-0.5B RK3576 images from HF weights plus a fixed, separately compiled plan.

FP16 aims for bit accuracy. Quantized modes are intentionally uncalibrated baselines.
The writer never opens the target SDK reference. Trusted local profiles only.
"""
import argparse
import json
import struct
import zipfile
from pathlib import Path
import numpy as np
from fixed_plan import FOOTER, config_id, digest
from rkllm_codec import mapping, encode_w4

PART = {"attn_q":"self_attn.q_proj","attn_k":"self_attn.k_proj",
        "attn_v":"self_attn.v_proj","attn_output":"self_attn.o_proj",
        "ffn_gate":"mlp.gate_proj","ffn_up":"mlp.up_proj","ffn_down":"mlp.down_proj",
        "attn_norm":"input_layernorm","ffn_norm":"post_attention_layernorm"}

def hf_name(name):
    if name in ("output.weight","token_embd.weight"): return "model.embed_tokens.weight"
    if name == "output_norm.weight": return "model.norm.weight"
    _,layer,part,kind = name.split(".")
    return "model.layers.%s.%s.%s" % (layer,PART[part],kind)

def tile(a, rows):
    n,k=a.shape
    return b"".join(a[:,j:j+4096].reshape(n//rows,rows,-1,32).transpose(0,2,1,3).tobytes()
                    for j in range(0,k,4096))

def encode_int8(x):
    scales=np.max(np.abs(x),axis=1)/np.float32(127)
    q=np.rint(x/np.where(scales==0,1,scales)[:,None]).clip(-127,127).astype("i1")
    return tile(q,32), scales.astype("<f4"), q.sum(axis=1).astype("<f4")

def write_image(checkpoint, plan, out):
    with zipfile.ZipFile(plan) as z, mapping(checkpoint/"model.safetensors") as h:
        s=json.loads(z.read("manifest.json"))
        if config_id(checkpoint)!=s["config"]: raise ValueError("configuration or tokenizer mismatch")
        input_hash=digest(h)
        if input_hash==s["control_weights_sha256"]: raise ValueError("expected an independent checkpoint")
        hn,=struct.unpack_from("<Q",h)
        hm=json.loads(h[8:8+hn])
        def weight(key):
            meta=hm[hf_name(key)]
            lo,hi=meta["data_offsets"]
            if meta["dtype"]!="BF16": raise ValueError("expected BF16")
            a=np.frombuffer(h,"<u2",(hi-lo)//2,8+hn+lo).reshape(meta["shape"])
            return a

        def floating(a):
            return (a.astype("<u4")<<16).view("<f4")

        regions=[]
        with out.open("xb") as f:
            def put(pos, data, origin):
                b=memoryview(data).cast("B")
                f.seek(pos)
                f.write(b)
                regions.append((pos,pos+len(b),origin))
            put(0,z.read("outer-header"),"plan")
            put(s["graph_start"],z.read("compiled-graph"),"plan")
            put(s["length"]-len(FOOTER),FOOTER,"writer")
            for key,row in s["outer"].items():
                pos=s["base"]+row["rel"]
                a=weight(key)
                if list(a.shape)!=row["shape"]: raise ValueError("shape mismatch: "+key)
                if key=="token_embd.weight":
                    for i in range(0,len(a),2048):
                        b=floating(a[i:i+2048]).astype("<f2")
                        put(pos+i*a.shape[1]*2,b,"writer")
                    continue
                if a.ndim==1:
                    put(pos,floating(a),"writer")
                    continue
                main=s["inner"][key+"_B"]
                n,k=a.shape
                dtype=row["type"]
                step=2048 if key=="output.weight" else n
                for i in range(0,n,step):
                    b=floating(a[i:i+step])
                    if dtype==1:
                        packed=tile(b.astype("<f2"),16)
                        start=main["offset"]+i*k*2
                    elif dtype==102:
                        packed,sc,sums=encode_int8(b)
                        start=main["offset"]+i*k
                        put(pos+i*4,sc,"writer")
                        put(pos+(n+i)*4,sums,"writer")
                    elif dtype==112:
                        packed,sc=encode_w4(b)
                        aux=s["inner"][key+"_Bias"]
                        if sc.nbytes*n!=aux["size"]*len(b): raise ValueError("scale size mismatch")
                        if packed.nbytes*n!=main["size"]*len(b): raise ValueError("weight size mismatch")
                        for g,(lanes,param) in enumerate(zip(packed.reshape(k//128,-1),sc.reshape(k//128,-1))):
                            put(main["offset"]+(g*n+i)*64,lanes,"writer")
                            put(aux["offset"]+(g*n+i)*2,param,"writer")
                        continue
                    else: raise ValueError("unknown layout: "+key)
                    if len(packed)*n!=main["size"]*len(b): raise ValueError("weight size mismatch")
                    put(start,packed,"writer")
                del a
            # Every byte must have a known source; never silently leave placeholders.
            end=0
            totals={"writer":0,"plan":0}
            for lo,hi,origin in sorted(regions):
                if lo!=end: raise ValueError("gap/overlap at %d -> %d"%(end,lo))
                totals[origin]+=hi-lo
                end=hi
            if end!=s["length"]: raise ValueError("incorrect total size")
    return {"input_sha256":input_hash,"total_bytes":end,"provenance":totals}


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint",type=Path)
    ap.add_argument("control_plan",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    print(json.dumps(write_image(a.checkpoint,a.control_plan,a.out)))
