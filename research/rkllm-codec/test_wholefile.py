import tempfile
import unittest
from pathlib import Path
import numpy as np

from compare_image import compare
from convert_fixed import encode_int8, tile


class WholeFileTests(unittest.TestCase):
    def test_equal_and_unequal_and_extra(self):
        with tempfile.TemporaryDirectory() as temp:
            a,b=Path(temp)/"a",Path(temp)/"b"
            a.write_bytes(b"abcdef")
            b.write_bytes(b"abcdef")
            self.assertTrue(compare(a,b,[(6,"data")])["identical"])
            b.write_bytes(b"abXde")
            r=compare(a,b,[(2,"prefix"),(6,"rest")])
            self.assertEqual(r["different_bytes"],2)
            self.assertEqual(r["sections"]["rest"]["first"]["offset"],2)
            self.assertNotEqual(*r["sha256"])

    def test_tiling_across_k_boundary(self):
        a=np.arange(32*4128,dtype="<u2").reshape(32,4128)
        raw=np.frombuffer(tile(a,16),"<u2")
        self.assertEqual(raw[32],a[1,0])
        self.assertEqual(raw[32*4096],a[0,4096])

    def test_int8_auxiliary(self):
        w=np.zeros((32,32),dtype="<f4")
        w[0,0],w[0,1]=-1,0.5
        payload,sc,comp=encode_int8(w)
        self.assertEqual(len(payload),1024)
        self.assertAlmostEqual(float(sc[0]),1/127,places=8)
        self.assertEqual(payload[0],129)
        self.assertEqual(comp[0],-63)
        self.assertEqual(comp[1],0)


if __name__=="__main__":
    unittest.main()
