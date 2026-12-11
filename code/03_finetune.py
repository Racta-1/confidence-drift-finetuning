"""03_finetune.py: LoRA fine-tuning with checkpoints saved along the way.

Plain-language summary: trains the model on runs/<run>/train_data/train.jsonl
and saves checkpoints (step 0 = original model, then log-spaced steps and every
epoch end) to runs/<run>/checkpoints/step_XXXXXX/. Needs a GPU for real models.

Run:  python code/03_finetune.py configs/qwen2_5_vl_7b_lora.yaml
"""
import json
import os
import platform
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ftdrift import config  # noqa: E402
from ftdrift.data import resolve_image  # noqa: E402
from ftdrift.gc import HERE  # noqa: E402
from ftdrift.models import load_trainable  # noqa: E402
from ftdrift.train import train  # noqa: E402

cfg, gc_root, run_dir = config.load(sys.argv[1])
td = os.path.join(run_dir, "train_data")
rows = [json.loads(l) for l in open(os.path.join(td, "train.jsonl"))]
val = [json.loads(l) for l in open(os.path.join(td, "val.jsonl"))] if os.path.exists(os.path.join(td, "val.jsonl")) else []
if os.path.isdir(os.path.join(run_dir, "checkpoints")) and os.listdir(os.path.join(run_dir, "checkpoints")) \
        and "--overwrite" not in sys.argv:
    sys.exit(f"{run_dir}/checkpoints is not empty; use a new run_name or pass --overwrite")
meta = dict(config=cfg, started=time.strftime("%Y-%m-%d %H:%M:%S"), python=platform.python_version(),
            host=platform.platform())
try:
    import peft
    import torch
    import transformers
    meta.update(torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                cuda=torch.cuda.is_available())
except ImportError:
    pass
json.dump(meta, open(os.path.join(run_dir, "train_meta.json"), "w"), indent=2)
tr = load_trainable(cfg)
train(tr, rows, val, cfg, run_dir, lambda r: resolve_image(r["image_path"], gc_root, HERE))
if hasattr(tr, "lora_modules"):
    meta["lora_modules"] = len(tr.lora_modules)
meta["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
json.dump(meta, open(os.path.join(run_dir, "train_meta.json"), "w"), indent=2)
print("done:", run_dir)
