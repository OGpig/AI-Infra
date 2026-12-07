"""Board: compare whole-vocabulary logits in the measured modes, including an INT8 KV control."""
import json
import os
import subprocess
import tempfile

from compute_split_board import config
from stage_compare_board import PKG
from ttft_check_logits import check

if __name__ == "__main__":
    short = json.loads(subprocess.check_output(["./stage-custom", "tokenize", PKG, "--prompt", "\u4f60\u597d"]))["ids"]
    long = short[:24]+[108386,3837]*100+short[25:]
    os.environ.update(config("4:0:big"))
    for ids, kv, steps in [(short, "fp32", 8), (long, "fp32", 8), (long, "int8", 3)]:
        ref = None
        for exe, pair in [("./stage-custom", "0"), ("./stage-opt", "0"), ("./stage-opt", "1")]:
            os.environ["QWEN_DECODE_PAIR"] = pair
            with tempfile.TemporaryDirectory() as scratch:
                r = check(exe, PKG, ["--kv", kv, "--ids", ",".join(map(str, ids))], steps, scratch)
            if ref is None:
                ref = r
            assert ref == r, (exe, pair, r, ref)
            print(json.dumps(dict(exe=exe, pair=pair, inputs=len(ids), kv=kv, **r)), flush=True)
