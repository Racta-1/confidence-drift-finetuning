"""05_analyze.py: turn probe outputs into the RQ1 tables.

Plain-language summary: reliability of each estimator at each checkpoint, the
paired change from step 0, per-case trajectories, category transitions, rank
stability and estimator agreement. Writes runs/<run>/tables/ (see docs/CODEBOOK.md).

Run:  python code/05_analyze.py configs/qwen2_5_vl_7b_lora.yaml
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ftdrift import config  # noqa: E402
from ftdrift.tracking import analyze  # noqa: E402

cfg, gc_root, run_dir = config.load(sys.argv[1])
s = analyze(run_dir, config.read_probe(run_dir), cfg)
print(json.dumps(s, indent=1, default=float)[:3000])
print("tables:", os.path.join(run_dir, "tables"))
