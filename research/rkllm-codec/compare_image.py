"""Full-file byte comparison; include hashes and the first difference in each section."""
import argparse
import hashlib
import json
import zipfile
from pathlib import Path
import numpy as np

def compare(left, right, cuts):
    lengths=[p.stat().st_size for p in (left,right)]
    common=min(lengths)
    hashes=[hashlib.sha256(),hashlib.sha256()]
    sections={}
    with left.open("rb") as a, right.open("rb") as b:
        pos=0
        for end,label in cuts:
            if end<pos: raise ValueError("unordered file sections")
            stop=min(common,end)
            first=None
            count=0
            while pos<stop:
                n=min(1<<20,stop-pos)
                x,y=a.read(n),b.read(n)
                if len(x)!=n or len(y)!=n: raise IOError("file changed while comparing")
                hashes[0].update(x)
                hashes[1].update(y)
                mask=np.frombuffer(x,"u1")!=np.frombuffer(y,"u1")
                num=np.count_nonzero(mask)
                if num and first is None:
                    i=int(mask.argmax())
                    first=dict(offset=pos+i,expected=x[i],candidate=y[i])
                count+=int(num)
                pos+=n
            sections[label]={"different_bytes":count,"first":first}
        if pos!=common: raise ValueError("uncompared data")
        for f,h in ((a,hashes[0]),(b,hashes[1])):
            for block in iter(lambda:f.read(1<<20),b""): h.update(block)
    differences=sum(x["different_bytes"] for x in sections.values())+abs(lengths[0]-lengths[1])
    return dict(reference=left.name,candidate=right.name,lengths=lengths,
                sha256=[h.hexdigest() for h in hashes],different_bytes=differences,
                identical=(differences==0),sections=sections)

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference",type=Path)
    ap.add_argument("candidate",type=Path)
    ap.add_argument("plan",type=Path)
    ap.add_argument("--require-identical",action="store_true")
    a=ap.parse_args()
    with zipfile.ZipFile(a.plan) as z:
        s=json.loads(z.read("manifest.json"))
    aux=s["pool"]+max(x["rel"]+x["size"] for x in s["inner"].values() if x["category"]==4)
    cuts=[(s["base"],"header"),(s["graph_start"],"outer_weights"),
          (s["pool"],"compiled_graph"),(aux,"main_weights"),(s["length"]-28,"aux_weights"),
          (s["length"],"footer"),(max(a.reference.stat().st_size,a.candidate.stat().st_size),"extra")]
    r=compare(a.reference,a.candidate,cuts)
    print(json.dumps(r,indent=2))
    if a.require_identical and not r["identical"]: raise SystemExit(1)
