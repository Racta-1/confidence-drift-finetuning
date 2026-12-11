"""Score one checkpoint on the fixed probe set.

Plain-language summary: plug a checkpoint into the model, ask it every probe
question exactly the way GroundCheck asks it, and save for each question the
answer, whether it was right, and every confidence estimator's value. One line
per question per checkpoint, so the same question can be followed from step 0 to
the end of training. Interrupted runs resume where they stopped.

Optionally (probe.variants in the config) the same checkpoint is also shown
GroundCheck's altered versions of each question (image swapped, region hidden,
text removed), recording its confidence in its original answer. That links RQ1 to
RQ2: it shows whether fine-tuning makes confidence depend more or less on the
evidence.
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

from . import estimators as E


def _done(path):
    out = set()
    if os.path.exists(path):
        for line in open(path):
            try:
                r = json.loads(line)
                out.add((r["item_id"], r["variant"]))
            except Exception:
                pass
    return out


def _clean(d):
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in d.items()}


def score_checkpoint(tr, suite, probe: list[dict], out_path: str, step: int, cfg: dict, log=print):
    from groundcheck import prompts as PR
    pc = cfg["probe"]
    variants = ["original"] + [v for v in pc.get("variants", ["original"]) if v != "original"]
    verbal = bool(pc.get("verbalized", False))
    k = int(pc.get("consistency_k", 0))
    temp = float(pc.get("temperature", 1.0))
    max_new = int(pc.get("max_new_tokens", 24))
    ad = tr.adapter
    done = _done(out_path)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "a") as f:
        for n, p in enumerate(probe):
            iid = p["item_id"]
            if all((iid, v) in done for v in variants if v == "original" or v in suite.available(iid)):
                continue
            it = suite.item(iid)
            at = it.answer_type
            opts = PR.option_strings(at, json.loads(it.options) if it.options else [])
            a0 = None
            if (iid, "original") in done:
                for line in open(out_path):
                    r = json.loads(line)
                    if r["item_id"] == iid and r["variant"] == "original":
                        a0 = r["a0"]
                        break
            for var in variants:
                if var != "original" and var not in suite.available(iid):
                    continue
                if (iid, var) in done:
                    continue
                rd = suite.render(iid, var)
                prompt = PR.build_prompt(rd.question, at, options=opts)
                rec = dict(item_id=iid, step=step, variant=var, answer_type=at)
                if at in ("closed", "mcq", "choice"):
                    probs = ad.option_probs(rd.image, prompt, opts)
                    pred = max(probs, key=probs.get)
                    est = E.closed_set(probs)
                    if var == "original":
                        a0 = pred
                    rec.update(probs=probs, pred=pred, p_a0=probs.get(a0, float("nan")))
                else:
                    text, lps, ents, mars = tr.generate_scored(rd.image, prompt, max_new_tokens=max_new)
                    est = E.open_ended(lps, ents, mars)
                    pred = PR.parse_choice(text, at, opts)
                    if var == "original":
                        a0 = text if text else " "
                        rec["p_a0"] = est["conf_msp"]
                    else:
                        lp, nt = ad.answer_logprob(rd.image, prompt, a0)
                        rec["p_a0"] = math.exp(lp / max(1, nt))
                    rec.update(gen_text=text, pred=pred)
                rec.update(est)
                rec["correct"] = bool(PR.is_correct(pred, it.answer, at))
                if var == "original":
                    rec["a0"] = a0
                    if verbal:
                        vt, _ = ad.generate(rd.image, PR.build_prompt(rd.question, at, verbalized=True, options=opts),
                                            n=1, temperature=0.0, max_new_tokens=max_new + 16)[0]
                        rec.update(verbal_text=vt, conf_verbal=PR.parse_verbal_conf(vt))
                    if k > 0:
                        s = ad.generate(rd.image, prompt, n=k, temperature=temp, max_new_tokens=max_new)
                        sp = [PR.parse_choice(x, at, opts) for x, _ in s]
                        rec["conf_consistency"] = float(np.mean([PR.norm(x) == PR.norm(pred) for x in sp]))
                f.write(json.dumps(_clean(rec)) + "\n")
                f.flush()
            if (n + 1) % 100 == 0:
                log(f"    step {step}: {n + 1}/{len(probe)} probe questions")
