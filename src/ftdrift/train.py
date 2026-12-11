"""Fine-tune with LoRA and save checkpoints along the way.

Plain-language summary: the model studies the training questions for a few
passes (epochs). At pre-chosen moments it saves a snapshot of what it has
learned so far (a checkpoint). Snapshots are packed closely at the start, where
the model changes fastest, and spread out later (log spacing), plus one at the
end of every pass. Step 0 is saved too: it is the original model, so every later
checkpoint can be compared with where training started.

Everything needed to explain a checkpoint is saved beside it: the step, the pass,
how many questions had been seen, the learning rate, the recent training loss
and a validation loss on held-out questions. The exact order in which training
questions were shown is saved to train_order.jsonl.
"""
from __future__ import annotations

import json
import math
import os
import random
import time

import numpy as np
from PIL import Image


def checkpoint_schedule(total_steps: int, steps_per_epoch: int, spec: dict) -> list[int]:
    """Optimizer steps at which to save. Always includes 0 and the last step."""
    s = {0, total_steps}
    n = int(spec.get("log_points", 12))
    if n > 0 and total_steps > 1:
        s |= {int(round(x)) for x in np.geomspace(1, total_steps, n)}
    if spec.get("every_epoch", True):
        s |= {steps_per_epoch * e for e in range(1, math.ceil(total_steps / max(1, steps_per_epoch)) + 1)}
    if spec.get("every"):
        s |= set(range(0, total_steps + 1, int(spec["every"])))
    s |= {int(x) for x in spec.get("extra_steps", [])}
    return sorted(x for x in s if 0 <= x <= total_steps)


def lr_at(step: int, total: int, base: float, warmup: int, kind: str = "cosine") -> float:
    if warmup and step < warmup:
        return base * (step + 1) / warmup
    if kind == "constant":
        return base
    prog = (step - warmup) / max(1, total - warmup)
    return base * (0.5 * (1 + math.cos(math.pi * min(1.0, prog))) if kind == "cosine" else max(0.0, 1 - prog))


def step_dir(run_dir: str, step: int) -> str:
    return os.path.join(run_dir, "checkpoints", f"step_{step:06d}")


def train(trainable, rows: list[dict], val: list[dict], cfg: dict, run_dir: str, image_path, log=print):
    """Run fine-tuning. `image_path(row)` returns a readable image path."""
    import torch
    tc = cfg["train"]
    seed = int(tc.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    params = trainable.prepare_for_training()
    opt = torch.optim.AdamW(params, lr=float(tc.get("lr", 1e-4)), weight_decay=float(tc.get("weight_decay", 0.0)))
    accum = int(tc.get("grad_accum", 16))
    epochs = float(tc.get("epochs", 3))
    steps_per_epoch = max(1, len(rows) // accum)
    total = int(tc.get("max_steps") or round(steps_per_epoch * epochs))
    warmup = int(round(float(tc.get("warmup_ratio", 0.03)) * total))
    sched = checkpoint_schedule(total, steps_per_epoch, cfg.get("checkpoints", {}))
    os.makedirs(run_dir, exist_ok=True)
    json.dump(dict(total_steps=total, steps_per_epoch=steps_per_epoch, schedule=sched, n_train=len(rows),
                   n_val=len(val), grad_accum=accum), open(os.path.join(run_dir, "train_plan.json"), "w"), indent=2)
    log(f"{len(rows)} training questions, {total} optimizer steps, checkpoints at {sched}")

    rng = np.random.default_rng(seed)
    n_val = int(cfg.get("checkpoints", {}).get("val_examples", 200))
    val_rows = [val[i] for i in sorted(rng.choice(len(val), size=min(n_val, len(val)), replace=False))] if val else []
    clip = float(tc.get("max_grad_norm", 1.0))
    order_f = open(os.path.join(run_dir, "train_order.jsonl"), "w")
    log_f = open(os.path.join(run_dir, "train_log.jsonl"), "w")
    img_cache: dict[str, Image.Image] = {}

    def img(r):
        p = image_path(r)
        if p not in img_cache:
            if len(img_cache) > 2000:
                img_cache.clear()
            img_cache[p] = Image.open(p).convert("RGB")
        return img_cache[p]

    def val_loss():
        if not val_rows:
            return float("nan")
        trainable.eval_mode()
        with torch.no_grad():
            v = float(np.mean([float(trainable.loss(r, img(r))) for r in val_rows]))
        trainable.train_mode()
        return v

    recent: list[float] = []
    seen = 0

    def save(step, epoch):
        d = step_dir(run_dir, step)
        trainable.save_checkpoint(d)
        meta = dict(step=step, epoch=round(epoch, 4), examples_seen=seen,
                    lr=lr_at(max(0, step - 1), total, float(tc.get("lr", 1e-4)), warmup, tc.get("schedule", "cosine")),
                    train_loss_recent=float(np.mean(recent[-accum * 8:])) if recent else float("nan"),
                    val_loss=val_loss(), saved=time.strftime("%Y-%m-%d %H:%M:%S"))
        json.dump(meta, open(os.path.join(d, "checkpoint_meta.json"), "w"), indent=2)
        log(f"  checkpoint step {step}: train loss {meta['train_loss_recent']:.4f}, val loss {meta['val_loss']:.4f}")

    trainable.train_mode()
    save(0, 0.0)
    step, epoch_i, t0 = 0, 0, time.time()
    while step < total:
        perm = np.random.default_rng(seed + epoch_i).permutation(len(rows))
        micro = 0
        opt.zero_grad(set_to_none=True)
        for j in perm:
            r = rows[j]
            loss = trainable.loss(r, img(r))
            (loss / accum).backward()
            recent.append(float(loss.detach()))
            seen += 1
            order_f.write(json.dumps(dict(step=step + 1, epoch=epoch_i, ex_id=r["ex_id"])) + "\n")
            micro += 1
            if micro % accum:
                continue
            for g in opt.param_groups:
                g["lr"] = lr_at(step, total, float(tc.get("lr", 1e-4)), warmup, tc.get("schedule", "cosine"))
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % int(tc.get("log_every", 10)) == 0:
                log_f.write(json.dumps(dict(step=step, loss=float(np.mean(recent[-accum:])),
                                            lr=opt.param_groups[0]["lr"], minutes=(time.time() - t0) / 60)) + "\n")
                log_f.flush()
            if step in sched:
                save(step, seen / len(rows))
            if step >= total:
                break
        epoch_i += 1
    order_f.close()
    log_f.close()
    return sched
