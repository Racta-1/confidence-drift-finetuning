"""02_build_train.py: build the fine-tuning set from official training splits.

Plain-language summary: reads SLAKE and VQA-RAD training questions downloaded by
GroundCheck's code/01_fetch.py, drops any whose image matches (or nearly matches)
an image in the GroundCheck suite, words each question exactly as GroundCheck
does, and saves runs/<run>/train_data/{train,val}.jsonl plus build_report.txt.

Run:  python code/02_build_train.py configs/qwen2_5_vl_7b_lora.yaml
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ftdrift import config  # noqa: E402
from ftdrift.data import training_set  # noqa: E402

cfg, gc_root, run_dir = config.load(sys.argv[1])
out = os.path.join(run_dir, "train_data")
os.makedirs(out, exist_ok=True)
rows, val, rep = training_set(cfg, gc_root, out)
for name, rr in (("train", rows), ("val", val)):
    with open(os.path.join(out, f"{name}.jsonl"), "w") as f:
        for r in rr:
            f.write(json.dumps(r) + "\n")
open(os.path.join(out, "build_report.txt"), "w").write("\n".join(rep) + "\n")
print("\n".join(rep))
