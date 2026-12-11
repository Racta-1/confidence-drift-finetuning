"""04_probe_checkpoints.py: every checkpoint answers the same probe questions.

Plain-language summary: loads the base model once, then plugs in each saved
checkpoint in turn and scores the fixed probe set with every confidence
estimator. Output: runs/<run>/probe/step_XXXXXX.jsonl (one line per question).
Resumes where it stopped. Needs a GPU for real models.

Run:  python code/04_probe_checkpoints.py configs/qwen2_5_vl_7b_lora.yaml
      ... --steps 0 120 1260      (only these checkpoints)
"""
import argparse
import glob
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ftdrift import config  # noqa: E402
from ftdrift.models import load_trainable  # noqa: E402
from ftdrift.probe import score_checkpoint  # noqa: E402
from ftdrift.tracking import step_from_dir  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config")
ap.add_argument("--steps", type=int, nargs="*")
a = ap.parse_args()
cfg, gc_root, run_dir = config.load(a.config)
from groundcheck.suite import Suite  # noqa: E402

probe = config.read_probe(run_dir)
suite = Suite(gc_root)
dirs = sorted(glob.glob(os.path.join(run_dir, "checkpoints", "step_*")), key=step_from_dir)
if a.steps:
    dirs = [d for d in dirs if step_from_dir(d) in set(a.steps)]
if not dirs:
    sys.exit("no checkpoints found; run code/03_finetune.py first")
tr = load_trainable(cfg)
tr.eval_mode()
for d in dirs:
    s = step_from_dir(d)
    t0 = time.time()
    tr.use_checkpoint(d, f"step_{s}")
    score_checkpoint(tr, suite, probe, os.path.join(run_dir, "probe", f"step_{s:06d}.jsonl"), s, cfg)
    print(f"step {s}: probed {len(probe)} questions in {(time.time() - t0) / 60:.1f} min")
