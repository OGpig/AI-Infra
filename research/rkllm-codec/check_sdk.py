"""Optional independent comparison with the installed RKLLM 1.1.4 schema bindings."""
import argparse
import struct
from pathlib import Path
from rkllm.llmFbs.Model import Model
from rkllm_codec import mapping, unpack_weights


def check(path):
    with mapping(path) as d:
        base, tables = unpack_weights(d)
        offset = d.find(b"RLLM\x00\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00")
        root = Model.GetRootAs(d,offset+256)
        lengths = struct.unpack_from("<3Q",d,offset+16)
        domain = root.DomainManage(0)
        assert root.DomainManageLength()==1
        assert base==offset+256+sum(lengths)
        count=0
        for i in range(root.TensorsLength()):
            t=root.Tensors(i)
            if t.Category() not in (4,5):
                continue
            row=tables[t.Name().decode("ascii")]
            assert row["category"]==t.Category() and row["dtype"]==t.Type()
            assert row["size"]==t.PlanSize() and row["rel"]==t.PlanOffset()
            assert row["shape"]==tuple(t.OrigShapeAsNumpy())
            assert row["packed_shape"]==tuple(t.ShapeAsNumpy())
            assert row["offset"]==base+t.PlanOffset()+(domain.ConstSize() if t.Category()==5 else 0)
            count+=1
        assert count==len(tables)
        print(path.name, "verified constant/auxiliary records:",count,"pool base:",base)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("models",type=Path,nargs="+")
    for model in parser.parse_args().models:
        check(model)
