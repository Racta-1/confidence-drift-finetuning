"""Confidence estimators computed for every case at every checkpoint.

Plain-language summary: a confidence estimator turns a model's output into one
number between 0 and 1 saying how sure the model is. RQ1 asks how fine-tuning
changes how trustworthy these numbers are, so every estimator here is a standard,
existing one; nothing is new or learned (Platt scaling, fitted per checkpoint,
is added at analysis time in tracking.py).

Closed-set questions (yes/no, "X or Y", lettered options) give a probability for
each option:
  msp      maximum softmax probability: probability of the chosen option.
  entropy  1 - H(p) / log K: one minus normalized predictive entropy, so 1 means
           all mass on one option and 0 means uniform over the K options.
  margin   probability gap between the top two options.

Open questions give a generated answer, token by token:
  msp      exp(mean token log-probability) of the greedy answer (geometric-mean
           token probability; matches GroundCheck's conf_token for open items).
  entropy  exp(-mean token entropy) over the answer's tokens (1 = every token
           was certain).
  margin   mean over answer tokens of the gap between the top two next-token
           probabilities.

Optional, model-agnostic estimators (switched on in the config):
  verbal       the model's own "Confidence: N" statement.
  consistency  share of k sampled answers that agree with the greedy answer.
Raw entropy in nats is also stored for both kinds of question.
"""
from __future__ import annotations

import math

import numpy as np

ESTIMATORS = ("msp", "entropy", "margin", "verbal", "consistency")


def closed_set(probs: dict[str, float]) -> dict[str, float]:
    p = np.asarray(list(probs.values()), float)
    if p.size == 0 or not np.isfinite(p).all() or p.sum() <= 0:
        return dict(conf_msp=np.nan, conf_entropy=np.nan, conf_margin=np.nan, entropy_nats=np.nan)
    p = p / p.sum()
    k = len(p)
    srt = np.sort(p)[::-1]
    h = float(-(p[p > 0] * np.log(p[p > 0])).sum())
    return dict(conf_msp=float(srt[0]),
                conf_entropy=float(1.0 - h / math.log(k)) if k > 1 else 1.0,
                conf_margin=float(srt[0] - srt[1]) if k > 1 else 1.0,
                entropy_nats=h)


def open_ended(token_logprobs, token_entropies, token_margins) -> dict[str, float]:
    lp = np.asarray(token_logprobs, float)
    if lp.size == 0:
        return dict(conf_msp=0.0, conf_entropy=np.nan, conf_margin=np.nan, entropy_nats=np.nan,
                    min_token_prob=np.nan, n_tokens=0)
    ent = np.asarray(token_entropies, float)
    mar = np.asarray(token_margins, float)
    return dict(conf_msp=float(math.exp(lp.mean())),
                conf_entropy=float(math.exp(-ent.mean())) if ent.size else np.nan,
                conf_margin=float(mar.mean()) if mar.size else np.nan,
                entropy_nats=float(ent.mean()) if ent.size else np.nan,
                min_token_prob=float(math.exp(lp.min())),
                n_tokens=int(lp.size))


def step_stats(logits_row) -> tuple[float, float]:
    """(entropy in nats, top-2 probability margin) of one next-token distribution,
    given its log-probabilities as a 1-D numpy array."""
    lp = np.asarray(logits_row, float)
    p = np.exp(lp - lp.max())
    p /= p.sum()
    nz = p > 0
    h = float(-(p[nz] * np.log(p[nz])).sum())
    top = np.partition(p, -2)[-2:] if p.size > 1 else np.array([0.0, p[0]])
    return h, float(top.max() - top.min())


CATEGORIES = ("correct_confident", "correct_unsure", "wrong_unsure", "wrong_confident")


def category(correct, conf, tau: float) -> np.ndarray:
    """Four-way label per case: right or wrong, crossed with confidence >= tau.
    'wrong_confident' is the overconfident error that matters most clinically."""
    c = np.asarray(correct, bool)
    s = np.asarray(conf, float)
    hi = s >= tau
    out = np.where(c & hi, "correct_confident",
                   np.where(c & ~hi, "correct_unsure",
                            np.where(~c & hi, "wrong_confident", "wrong_unsure")))
    return np.where(np.isnan(s), "missing", out)
