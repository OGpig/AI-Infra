"""Freeze only header/tokenizer and graph segments from a non-target RKLLM control."""
import argparse
import hashlib
import json
import struct
import zipfile
from pathlib import Path
from rkllm_codec import mapping, unpack_weights

SIGNATURE = b"RLLM\0\0\0\0\1\0\0\0\0\0\0\0"
FOOTER = b"rkllm-toolkit version: 1.1.4"
CONFIG = ("config.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt","generation_config.json")

def digest(x):
    return hashlib.sha256(x).hexdigest()

def config_id(root):
    return {k:digest((root/k).read_bytes()) for k in CONFIG}

def outer_records(d):
    pos = 8
    def take(fmt):
        nonlocal pos
        val = struct.unpack_from("<"+fmt,d,pos)
        pos += struct.calcsize("<"+fmt)
        return val
    def string():
        nonlocal pos
        n, = take("Q")
        pos += n
        return pos-n,n
    def value(t):
        nonlocal pos
        widths=(1,1,2,2,4,4,4,1,0,0,8,8,8)
        if t==8:
            string()
        elif t==9:
            it,n=take("IQ")
            if it==8:
                for _ in range(n): string()
            else: pos+=n*widths[it]
        else: pos+=widths[t]
    nt,nk=take("QQ")
    if (nt,nk)!=(291,28):
        raise ValueError("not the supported Qwen2 0.5B layout")
    mask=None
    known=b"qwen2.attention.layer_norm_rms_epsilon"
    for _ in range(nk):
        off,n=string()
        t,=take("I")
        if t==6 and n==len(known):
            mask=bytes(a^b for a,b in zip(d[off:off+n],known))
        value(t)
    if mask is None: raise ValueError("unknown key layout")
    records={}
    for _ in range(nt):
        at,n=string()
        key=bytes(a^b for a,b in zip(d[at:at+n],mask)).decode("ascii")
        nd,=take("I")
        dims=take("Q"*nd)
        ty,rel=take("IQ")
        if key in records: raise ValueError("duplicate name")
        records[key]=dict(shape=list(reversed(dims)),type=ty,rel=rel)
    return (pos+31)//32*32, records

def extract(model, control, dest):
    with mapping(model) as d:
        base,rows=outer_records(d)
        pool,table=unpack_weights(d)
        at=d.find(SIGNATURE,base+rows["output.weight"]["rel"],pool)
        if at<0 or d[at+260:at+264]!=b"RKRK" or not d[-len(FOOTER):]==FOOTER:
            raise ValueError("unrecognized compiled section")
        with mapping(control/"model.safetensors") as x: control_id=digest(x)
        spec=dict(length=len(d),base=base,graph_start=at,pool=pool,
                  config=config_id(control),control_weights_sha256=control_id,
                  control_model_sha256=digest(d),outer=rows,inner=table)
        with zipfile.ZipFile(dest,"x",zipfile.ZIP_DEFLATED) as z:
            z.writestr("outer-header",d[:base])
            z.writestr("compiled-graph",d[at:pool])
            z.writestr("manifest.json",json.dumps(spec))
    print(json.dumps({k:spec[k] for k in ("length","base","graph_start","pool","control_model_sha256")}))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("control_checkpoint",type=Path)
    p.add_argument("dest",type=Path)
    a=p.parse_args()
    extract(a.model,a.control_checkpoint,a.dest)
