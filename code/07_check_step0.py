"""07_check_step0.py: does step 0 reproduce GroundCheck's base-model run?

Plain-language summary: step 0 is the original model with nothing learned yet,
asked the same questions with the same wording as GroundCheck. So on the probe
questions it should get the same answers right and report nearly the same
confidence as GroundCheck's own run of that model. This script compares them.
If they disagree, something in the setup differs (model revision, image size,
software versions) and the later checkpoints cannot be compared with GroundCheck.

Run:  python code/07_check_step0.py configs/qwen2_5_vl_7b_lora.yaml [GroundCheck run name]
      (the run name defaults to GroundCheck's config of the same model, e.g. qwen2_5_vl_7b)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ftdrift import config  # noqa: E402

GC_RUN = {"Qwen/Qwen2.5-VL-7B-Instruct": "qwen2_5_vl_7b", "google/gemma-3-4b-it": "gemma3_4b",
          "google/medgemma-4b-it": "medgemma_4b"}

cfg, gc_root, run_dir = config.load(sys.argv[1])
name = sys.argv[2] if len(sys.argv) > 2 else GC_RUN.get(cfg["model"].get("model_id"))
gc_csv = os.path.join(gc_root, "results", str(name), "item_scores.csv")
if not name or not os.path.exists(gc_csv):
    sys.exit(f"GroundCheck scores not found at {gc_csv}; pass the GroundCheck run name as the second argument")
p0 = os.path.join(run_dir, "probe", "step_000000.jsonl")
if not os.path.exists(p0):
    sys.exit(f"{p0} missing: run  python code/04_probe_checkpoints.py {sys.argv[1]} --steps 0  first")

mine = pd.DataFrame([json.loads(l) for l in open(p0)])
mine = mine[mine.variant == "original"][["item_id", "answer_type", "correct", "conf_msp"]]
gc = pd.read_csv(gc_csv, usecols=["item_id", "dataset", "correct", "conf_token"])
m = mine.merge(gc, on="item_id", suffixes=("", "_gc"))
if m.empty:
    sys.exit("no probe questions overlap with GroundCheck's run (did GroundCheck run on these datasets?)")
m["correct_gc"] = m.correct_gc.astype(str).str.lower().eq("true")
m["diff"] = (m.conf_msp - m.conf_token).abs()
rows = []
for ds, g in m.groupby("dataset"):
    rows.append(dict(dataset=ds, n=len(g), acc_here=g.correct.mean(), acc_groundcheck=g.correct_gc.mean(),
                     same_right_wrong=(g.correct == g.correct_gc).mean(),
                     median_conf_diff=g["diff"].median(), share_conf_diff_over_0_05=(g["diff"] > .05).mean()))
t = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print(t.round(3).to_string(index=False))
ok = (t.same_right_wrong >= 0.97).all() and (t.median_conf_diff <= 0.02).all()
print("\nPASS: step 0 matches GroundCheck closely." if ok else
      "\nCHECK: step 0 differs from GroundCheck more than expected. Compare model revision, max_image_side, "
      "dtype and transformers version with GroundCheck's results/<run>/run_meta.json.")
worst = m.sort_values("diff", ascending=False).head(5)[["item_id", "answer_type", "conf_msp", "conf_token",
                                                        "correct", "correct_gc"]]
print("\nLargest confidence differences:\n" + worst.round(4).to_string(index=False))
