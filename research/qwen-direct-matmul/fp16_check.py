import json
import subprocess
import sys
from pathlib import Path

import numpy as np

with np.load(Path(sys.argv[1])/"probes.npz") as probe:
    w = probe["fp_weight"]
    ref = w[:,probe["cols"]].T.astype(np.float32)
raw = subprocess.check_output([str(Path(__file__).resolve().with_name("fp16_probe"))],
                              input=w.T.copy().tobytes())
out = np.frombuffer(raw,np.float32).reshape(ref.shape)
np.testing.assert_array_equal(out,ref)
stats = {"fp16_exact_values":int(out.size),"shape":list(out.shape)}
Path(sys.argv[2]).write_text(json.dumps(stats))
print(stats)
