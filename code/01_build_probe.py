"""01_build_probe.py: choose the fixed probe set every checkpoint will answer.

Plain-language summary: picks a fixed, seeded sample of GroundCheck questions
(both halves: 'cal' to refit Platt scaling per checkpoint, 'test' to measure
reliability) and saves the list to runs/<run>/probe_set.json. Run once per run;
never change it after training starts, or the same-cases design breaks.

Run:  python code/01_build_probe.py configs/qwen2_5_vl_7b_lora.yaml
"""
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ftdrift import config  # noqa: E402
from ftdrift.data import probe_set  # noqa: E402

cfg, gc_root, run_dir = config.load(sys.argv[1])
path = os.path.join(run_dir, "probe_set.json")
if os.path.exists(path) and "--force" not in sys.argv:
    sys.exit(f"{path} exists; the probe set must stay fixed. Use --force only before any checkpoint is probed.")
probe = probe_set(cfg, gc_root)
json.dump(probe, open(path, "w"), indent=1)
c = Counter((p["dataset"], p["domain"], p["split"]) for p in probe)
print(f"{len(probe)} probe questions -> {path}")
for k in sorted(c):
    print("  ", *k, c[k])
