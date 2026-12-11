"""Build the fixed probe set and the fine-tuning set.

Plain-language summary: two lists of questions are needed.

The PROBE SET is a fixed sample of GroundCheck suite questions (test splits of
SLAKE, VQA-RAD, PathVQA and MedXpertQA). Every checkpoint answers exactly these
questions, so any change in confidence is a change in the model, not in the
questions. Datasets the model is fine-tuned on are tagged in-domain; the rest are
out-of-domain, which shows whether fine-tuning damages confidence on data the
model did not train on.

The TRAINING SET comes from the official training splits of SLAKE and VQA-RAD.
Any training question whose image is the same as, or nearly the same as, an image
in the GroundCheck suite is dropped, so no probe image (or a neighbouring slice of
it) is ever trained on. VQA-RAD's official split reuses many test images in
training, so this step removes a large share of VQA-RAD training questions; the
build report says how many.
"""
from __future__ import annotations

import glob
import hashlib
import io
import json
import os

import pandas as pd
from PIL import Image

from .gc import use_groundcheck


def probe_set(cfg: dict, gc_root: str) -> list[dict]:
    from groundcheck.run import select_items
    from groundcheck.suite import Suite, is_private
    pc = cfg["probe"]
    suite = Suite(gc_root)
    ids = select_items(suite, pc["datasets"], pc.get("splits", ["cal", "test"]), pc.get("limit_per_dataset"),
                       seed=pc.get("seed", "ftdrift-probe"))
    ids = [i for i in ids if not is_private(i)] if not pc.get("include_private", False) else ids
    train_ds = set(cfg["train"]["datasets"])
    out = []
    for i in ids:
        it = suite.item(i)
        out.append(dict(item_id=i, dataset=it.dataset, split=it.split, answer_type=it.answer_type,
                        domain="in_domain" if it.dataset in train_ds else "out_of_domain"))
    return out


def _answer_type(question: str, answer: str, closed_hint: bool | None):
    from groundcheck import prompts as PR
    a = str(answer).strip()
    if a.lower() in ("yes", "no"):
        return "closed", ["yes", "no"]
    opts = PR.choice_options(question, a)
    if opts:
        return "choice", opts
    return "open", []


def _target(answer: str, at: str) -> str:
    a = str(answer).strip()
    return a.lower() if at == "closed" else a


def _slake(raw: str, split_file: str):
    base = os.path.join(raw, "slake")
    p = os.path.join(base, split_file)
    if not os.path.exists(p):
        return []
    rows = []
    for q in json.load(open(p)):
        if q.get("q_lang") != "en":
            continue
        at, opts = _answer_type(q["question"], q["answer"], q.get("answer_type") == "CLOSED")
        rows.append(dict(ex_id=f"slake-train-{q['qid']}", dataset="SLAKE",
                         image_path=os.path.join(base, "imgs", q["img_name"]), question=q["question"],
                         answer=str(q["answer"]), answer_type=at, options=opts))
    return rows


def _vqarad(raw: str, image_dir: str):
    files = sorted(glob.glob(os.path.join(raw, "vqa_rad", "**", "train-*.parquet"), recursive=True))
    if not files:
        return []
    os.makedirs(image_dir, exist_ok=True)
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    rows = []
    for i, r in df.iterrows():
        b = r["image"]["bytes"]
        k = hashlib.sha256(b).hexdigest()[:12]
        path = os.path.join(image_dir, f"{k}.png")
        if not os.path.exists(path):
            Image.open(io.BytesIO(b)).convert("RGB").save(path)
        at, opts = _answer_type(r["question"], r["answer"], None)
        rows.append(dict(ex_id=f"vqarad-train-{i:04d}", dataset="VQA-RAD", image_path=path,
                         question=str(r["question"]), answer=str(r["answer"]), answer_type=at, options=opts))
    return rows


LOADERS = {"SLAKE": lambda raw, img: _slake(raw, "train.json"),
           "VQA-RAD": _vqarad}


def training_set(cfg: dict, gc_root: str, out_dir: str) -> tuple[list[dict], list[dict], list[str]]:
    """Returns (train rows, validation rows, report lines). Rows carry the exact
    prompt (GroundCheck wording) and the target answer text."""
    from groundcheck import prompts as PR
    from groundcheck.dedup import image_groups
    from groundcheck.suite import Suite
    raw = os.path.join(gc_root, "data", "raw")
    tc = cfg["train"]
    rows = []
    rep = []
    for ds in tc["datasets"]:
        if ds not in LOADERS:
            raise ValueError(f"no training loader for {ds}; available: {sorted(LOADERS)}")
        r = LOADERS[ds](raw, os.path.join(out_dir, "images", ds.lower().replace("-", "_")))
        if not r:
            raise FileNotFoundError(f"{ds} training files not found under {raw}; run GroundCheck's code/01_fetch.py")
        rep.append(f"{ds}: {len(r)} training questions read")
        rows += r
    val = _slake(raw, "validation.json") if "SLAKE" in tc["datasets"] else []
    # leakage guard: drop training/validation images that match any suite image of the same datasets
    suite = Suite(gc_root)
    held = suite.items[suite.items.dataset.isin(tc["datasets"])]
    held_paths = sorted({os.path.join(gc_root, p) for p in held.image_path})
    tr_paths = sorted({r["image_path"] for r in rows + val})
    groups = image_groups(held_paths + tr_paths)
    bad = {groups[p] for p in held_paths}
    keep = lambda r: groups[r["image_path"]] not in bad
    for ds in tc["datasets"]:
        n0 = sum(r["dataset"] == ds for r in rows)
        n1 = sum(r["dataset"] == ds and keep(r) for r in rows)
        rep.append(f"{ds}: dropped {n0 - n1} of {n0} training questions whose image matches a suite (probe) image")
    n0v = len(val)
    rows = [r for r in rows if keep(r)]
    val = [r for r in val if keep(r)]
    if n0v:
        rep.append(f"SLAKE validation: dropped {n0v - len(val)} of {n0v} for the same reason")
    for r in rows + val:
        r["prompt"] = PR.build_prompt(r["question"], r["answer_type"], options=r["options"] or None)
        r["target"] = _target(r["answer"], r["answer_type"])
        r["image_path"] = os.path.relpath(r["image_path"], gc_root) if r["image_path"].startswith(gc_root) \
            else r["image_path"]
    by = pd.Series([r["answer_type"] for r in rows]).value_counts().to_dict()
    rep.append(f"final: {len(rows)} training questions ({by}), {len(val)} validation questions")
    return rows, val, rep


def resolve_image(path: str, gc_root: str, repo_root: str) -> str:
    for base in ("", gc_root, repo_root):
        p = os.path.join(base, path) if base else path
        if os.path.exists(p):
            return p
    raise FileNotFoundError(path)


def setup(cfg: dict) -> str:
    return use_groundcheck(cfg)
