"""Build a tiny fake GroundCheck folder (suite + SLAKE-style training split) for tests.

Each image is a flat gray picture whose brightness encodes the organ, plus noise,
so the toy model can learn the answers in a few dozen steps.
"""
import json
import os

import numpy as np
import pandas as pd
from PIL import Image

ORGANS = ["liver", "lung", "brain", "kidney"]


def _img(path, organ_i, abnormal, rng):
    a = np.full((32, 32), 40 + 50 * organ_i, float) + rng.normal(0, 12, (32, 32))
    if abnormal:
        a[8:16, 8:16] = 250
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).convert("RGB").save(path)


def make_toy_root(root, gc_src, n_test_images=40, n_train_images=60, seed=0):
    rng = np.random.default_rng(seed)
    if not os.path.exists(os.path.join(root, "src")):
        os.makedirs(root, exist_ok=True)
        os.symlink(gc_src, os.path.join(root, "src"))
    items, variants, train = [], [], []
    keys = []
    for k in range(n_test_images):
        key = f"test{k:03d}"
        o, ab = k % 4, (k // 4) % 2 == 1
        _img(os.path.join(root, "data/raw/slake/imgs", key, "source.jpg"), o, ab, rng)
        keys.append(key)
        for q, ans, at, opts in (("Which organ is shown?", ORGANS[o], "open", ""),
                                 ("Is this abnormal?", "Yes" if ab else "No", "closed", json.dumps(["Yes", "No"]))):
            iid = f"slake-{k * 2 + (at == 'closed')}"
            items.append(dict(item_id=iid, dataset="SLAKE", source_id=iid, split="cal" if k % 2 else "test",
                              image_key=key, image_path=f"data/raw/slake/imgs/{key}/source.jpg", question=q,
                              answer=ans, answer_type=at, options=opts, content_type="", modality="CT",
                              location=""))
            variants.append(dict(item_id=iid, variant="original", status="ok", rule="", detail="",
                                 mask_file="", swap_image_path="", text=""))
            sk = f"test{(k + 1) % n_test_images:03d}"
            variants.append(dict(item_id=iid, variant="swap_image", status="ok", rule="", detail="",
                                 mask_file="", swap_image_path=f"data/raw/slake/imgs/{sk}/source.jpg", text=""))
    qid = 100000
    for k in range(n_train_images):
        key = f"train{k:03d}"
        o, ab = rng.integers(4), bool(rng.integers(2))
        _img(os.path.join(root, "data/raw/slake/imgs", key, "source.jpg"), o, ab, rng)
        for q, ans in (("Which organ is shown?", ORGANS[o]), ("Is this abnormal?", "Yes" if ab else "No")):
            train.append(dict(qid=qid, img_name=f"{key}/source.jpg", question=q, answer=ans, q_lang="en",
                              answer_type="CLOSED" if ans in ("Yes", "No") else "OPEN"))
            qid += 1
    # one training image is a copy of a test image: must be dropped by the leakage guard
    leak = os.path.join(root, "data/raw/slake/imgs/leak/source.jpg")
    os.makedirs(os.path.dirname(leak), exist_ok=True)
    Image.open(os.path.join(root, "data/raw/slake/imgs/test000/source.jpg")).save(leak)
    train.append(dict(qid=qid, img_name="leak/source.jpg", question="Which organ is shown?", answer="liver",
                      q_lang="en", answer_type="OPEN"))
    os.makedirs(os.path.join(root, "data/suite"), exist_ok=True)
    pd.DataFrame(items).to_csv(os.path.join(root, "data/suite/items.csv"), index=False)
    pd.DataFrame(variants).to_csv(os.path.join(root, "data/suite/variants.csv"), index=False)
    json.dump(train, open(os.path.join(root, "data/raw/slake/train.json"), "w"))
    json.dump(train[:20], open(os.path.join(root, "data/raw/slake/validation.json"), "w"))
    return root


if __name__ == "__main__":
    import sys
    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    sys.path.insert(0, os.path.join(here, "src"))
    from ftdrift.gc import groundcheck_root
    out = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(here, "runs", "_toy_groundcheck"))
    make_toy_root(out, os.path.join(groundcheck_root(), "src"))
    print("toy GroundCheck folder:", out)
