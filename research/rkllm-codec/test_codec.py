import unittest
import numpy as np

from rkllm_codec import decode_w4, encode_w4


class CodecTests(unittest.TestCase):
    def test_known_bytes_and_group_order(self):
        w = np.zeros((32,256), np.float32)
        w[0,:4] = [-7,7,2,-1]
        w[16,128:130] = [14,-14]
        packed, scales = encode_w4(w)
        self.assertEqual(packed[0], 0x79)
        self.assertEqual(packed[1], 0xf2)
        # Second K group, second N tile, first lane.
        self.assertEqual(packed[32*128//2 + 16*128//2], 0x97)
        self.assertEqual(scales[0], 1)
        self.assertEqual(scales[32+16], 2)
        np.testing.assert_array_equal(decode_w4(packed,scales,*w.shape),w)

    def test_scale_precision(self):
        rng = np.random.RandomState(1)
        w = rng.normal(size=(32,256)).astype("<f4")
        data, s = encode_w4(w)
        groups = w.reshape(32,2,128)
        full = np.max(np.abs(groups),axis=2)/7
        expected = np.rint(groups/full[:,:,None]).clip(-7,7) * full.astype("<f2").astype("<f4")[:,:,None]
        np.testing.assert_array_equal(decode_w4(data,s,*w.shape),expected.reshape(w.shape))

    def test_partial_tiles_rejected(self):
        with self.assertRaises(ValueError):
            encode_w4(np.zeros((16,127),np.float32))


if __name__ == "__main__":
    unittest.main()
