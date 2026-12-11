"""Track estimator reliability and each case's confidence across checkpoints.

Plain-language summary: after every checkpoint has answered the probe set, this
file turns the answers into tables that answer RQ1.

1. long table: one row per question, checkpoint and estimator (the raw material).
2. reliability per checkpoint: for each estimator, how trustworthy its numbers
   are at each checkpoint (ECE, Brier, AUROC, AURC, overconfidence), with
   bootstrap 95% intervals.
3. change from the start: the same metrics as differences from step 0. Because
   every checkpoint answered the SAME questions, the intervals come from a paired
   bootstrap (the same resampled questions for both checkpoints), which is much
   tighter than comparing two separate samples.
4. per-case trajectories: for each question, when it was first answered right,
   whether it was later forgotten, how often it flipped, how its confidence
   moved, and whether it ended as a confident error.
5. transitions: how many questions moved between four states (right and sure,
   right and unsure, wrong and unsure, wrong and sure) from step 0 to each
   checkpoint.
6. rank stability: whether the estimator still ranks the questions in the same
   order (Spearman correlation with step 0 and with the previous checkpoint).
7. estimator agreement: whether the estimators drift apart during training.
8. evidence dependence (if GroundCheck variants were probed): drop in confidence
   when the evidence is removed, per checkpoint.

Platt scaling is refitted at each checkpoint on the probe set's calibration half
and evaluated on its test half, so it shows how much of any damage a standard
recalibration can undo.
"""
from __future__ import annotations

import glob
import json
import os
import re

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from . import estimators as E

EST_COLS = {"msp": "conf_msp", "entropy": "conf_entropy", "margin": "conf_margin",
            "verbal": "conf_verbal", "consistency": "conf_consistency", "platt_msp": "conf_platt_msp"}
METRICS = ("ece", "brier", "auroc", "aurc", "overconf")


def _metric_fns():
    from groundcheck import metrics as MT
    return {"ece": MT.ece, "brier": MT.brier, "auroc": fast_auroc, "aurc": MT.aurc,
            "overconf": lambda c, y: float(np.nanmean(c) - np.mean(y)) if len(c) else np.nan}


def fast_auroc(conf, correct) -> float:
    """AUROC by the rank-sum formula (same value as sklearn, much faster inside a bootstrap)."""
    from scipy.stats import rankdata
    c = np.asarray(conf, float)
    y = np.asarray(correct, float)
    m = ~np.isnan(c)
    c, y = c[m], y[m]
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    r = rankdata(c)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------------------
def load_probe_outputs(run_dir: str, probe: list[dict]) -> pd.DataFrame:
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, "probe", "step_*.jsonl"))):
        for line in open(p):
            rows.append(json.loads(line))
    if not rows:
        raise FileNotFoundError(f"no probe outputs in {run_dir}/probe")
    df = pd.DataFrame(rows)
    meta = pd.DataFrame(probe)[["item_id", "dataset", "split", "domain"]]
    df = df.merge(meta, on="item_id", how="inner")
    ck = []
    for m in glob.glob(os.path.join(run_dir, "checkpoints", "step_*", "checkpoint_meta.json")):
        ck.append(json.load(open(m)))
    if ck:
        df = df.merge(pd.DataFrame(ck)[["step", "epoch", "examples_seen"]], on="step", how="left")
    for c in EST_COLS.values():
        if c not in df.columns and c != "conf_platt_msp":
            df[c] = np.nan
    return df


def complete_cases(orig: pd.DataFrame) -> pd.DataFrame:
    """Keep only questions answered at every checkpoint (the same-cases design)."""
    steps = orig.step.nunique()
    n = orig.groupby("item_id").step.nunique()
    return orig[orig.item_id.isin(n[n == steps].index)].copy()


def add_platt(orig: pd.DataFrame) -> pd.DataFrame:
    from groundcheck.method import Platt
    orig = orig.copy()
    orig["conf_platt_msp"] = np.nan
    for (s, ds), g in orig.groupby(["step", "dataset"]):
        cal = g[g.split == "cal"]
        if cal.correct.nunique() < 2 or cal.conf_msp.notna().sum() < 10:
            continue
        pl = Platt().fit(cal.conf_msp.values, cal.correct.astype(int).values)
        orig.loc[g.index, "conf_platt_msp"] = pl.predict(g.conf_msp.values)
    return orig


def long_table(orig: pd.DataFrame) -> pd.DataFrame:
    keep = ["item_id", "dataset", "domain", "split", "answer_type", "step", "correct"]
    keep += [c for c in ("epoch", "examples_seen") if c in orig.columns]
    parts = []
    for name, col in EST_COLS.items():
        if col in orig.columns and orig[col].notna().any():
            parts.append(orig[keep].assign(estimator=name, conf=orig[col].astype(float)))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
def _boot_idx(n, B, seed):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))


def reliability_over_training(lt: pd.DataFrame, eval_split="test", B=1000, seed=0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per (dataset, estimator, step) metrics with CIs, and paired change vs step 0."""
    fns = _metric_fns()
    t = lt[lt.split == eval_split] if eval_split else lt
    per, delta = [], []
    for (ds, est), g in t.groupby(["dataset", "estimator"]):
        wide_c = g.pivot(index="item_id", columns="step", values="conf")
        wide_y = g.pivot(index="item_id", columns="step", values="correct").astype(float)
        ok = wide_c.notna().all(axis=1)
        wide_c, wide_y = wide_c[ok], wide_y[ok]
        if len(wide_c) < 10:
            continue
        steps = sorted(wide_c.columns)
        idx = _boot_idx(len(wide_c), B, seed)
        C, Y = wide_c[steps].values, wide_y[steps].values
        point = {s: {m: fns[m](C[:, j], Y[:, j]) for m in METRICS} for j, s in enumerate(steps)}
        boots = {m: np.array([[fns[m](C[i, j], Y[i, j]) for j in range(len(steps))] for i in idx]) for m in METRICS}
        for j, s in enumerate(steps):
            row = dict(dataset=ds, estimator=est, step=s, n=len(C), accuracy=float(Y[:, j].mean()),
                       mean_conf=float(C[:, j].mean()))
            for m in METRICS:
                b = boots[m][:, j]
                b = b[~np.isnan(b)]
                row[m] = point[s][m]
                row[f"{m}_lo"], row[f"{m}_hi"] = (np.quantile(b, [0.025, 0.975]) if len(b) else (np.nan, np.nan))
            per.append(row)
            if j == 0:
                continue
            drow = dict(dataset=ds, estimator=est, step=s, n=len(C),
                        d_accuracy=float(Y[:, j].mean() - Y[:, 0].mean()))
            for m in METRICS:
                b = boots[m][:, j] - boots[m][:, 0]
                b = b[~np.isnan(b)]
                drow[f"d_{m}"] = point[s][m] - point[steps[0]][m]
                lo, hi = (np.quantile(b, [0.025, 0.975]) if len(b) else (np.nan, np.nan))
                drow[f"d_{m}_lo"], drow[f"d_{m}_hi"] = lo, hi
            delta.append(drow)
    return pd.DataFrame(per), pd.DataFrame(delta)


def case_trajectories(lt: pd.DataFrame, tau: float) -> pd.DataFrame:
    rows = []
    for (iid, est), g in lt.groupby(["item_id", "estimator"]):
        g = g.sort_values("step")
        y = g.correct.astype(bool).values
        c = g.conf.values.astype(float)
        st = g.step.values
        if np.isnan(c).all():
            continue
        flips = int((y[1:] != y[:-1]).sum())
        first = st[np.argmax(y)] if y.any() else np.nan
        cat0, catN = E.category(y[[0, -1]], c[[0, -1]], tau)
        dc = np.diff(c)
        rows.append(dict(item_id=iid, estimator=est, dataset=g.dataset.iloc[0], domain=g.domain.iloc[0],
                         split=g.split.iloc[0], answer_type=g.answer_type.iloc[0], n_checkpoints=len(g),
                         correct_base=bool(y[0]), correct_final=bool(y[-1]), n_flips=flips,
                         first_correct_step=first, ever_correct=bool(y.any()),
                         learned=bool(~y[0] & y[-1]), forgotten=bool(y[0] & ~y[-1]),
                         forgotten_ever=bool(any(y[i] and not y[i + 1] for i in range(len(y) - 1))),
                         conf_base=c[0], conf_final=c[-1], d_conf=c[-1] - c[0], conf_max=np.nanmax(c),
                         conf_min=np.nanmin(c), conf_path_length=float(np.nansum(np.abs(dc))),
                         share_conf_up=float(np.mean(dc > 0)) if len(dc) else np.nan,
                         brier_base=(c[0] - y[0]) ** 2, brier_final=(c[-1] - y[-1]) ** 2,
                         category_base=cat0, category_final=catN))
    return pd.DataFrame(rows)


def transitions(lt: pd.DataFrame, tau: float) -> pd.DataFrame:
    rows = []
    for (ds, est), g in lt.groupby(["dataset", "estimator"]):
        w = g.pivot(index="item_id", columns="step", values="conf")
        y = g.pivot(index="item_id", columns="step", values="correct").astype(bool)
        steps = sorted(w.columns)
        base = E.category(y[steps[0]].values, w[steps[0]].values, tau)
        for s in steps[1:]:
            cur = E.category(y[s].values, w[s].values, tau)
            tab = pd.crosstab(pd.Series(base, name="from"), pd.Series(cur, name="to"))
            for a in tab.index:
                for b in tab.columns:
                    rows.append(dict(dataset=ds, estimator=est, step=s, from_category=a, to_category=b,
                                     n=int(tab.loc[a, b])))
    return pd.DataFrame(rows)


def category_shares(lt: pd.DataFrame, tau: float) -> pd.DataFrame:
    t = lt.dropna(subset=["conf"]).copy()
    t["category"] = E.category(t.correct.values, t.conf.values, tau)
    out = t.groupby(["dataset", "estimator", "step", "category"]).size().rename("n").reset_index()
    out["share"] = out.n / out.groupby(["dataset", "estimator", "step"]).n.transform("sum")
    return out


def rank_stability(lt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, est), g in lt.groupby(["dataset", "estimator"]):
        w = g.pivot(index="item_id", columns="step", values="conf").dropna()
        steps = sorted(w.columns)
        if len(w) < 10:
            continue
        for i, s in enumerate(steps[1:], 1):
            rows.append(dict(dataset=ds, estimator=est, step=s, n=len(w),
                             spearman_vs_base=float(spearmanr(w[steps[0]], w[s]).statistic),
                             spearman_vs_previous=float(spearmanr(w[steps[i - 1]], w[s]).statistic)))
    return pd.DataFrame(rows)


def estimator_agreement(lt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ds, s), g in lt.groupby(["dataset", "step"]):
        w = g.pivot(index="item_id", columns="estimator", values="conf")
        ests = [e for e in w.columns if w[e].notna().sum() >= 10]
        for i, a in enumerate(ests):
            for b in ests[i + 1:]:
                m = w[[a, b]].dropna()
                if len(m) >= 10:
                    rows.append(dict(dataset=ds, step=s, estimator_a=a, estimator_b=b, n=len(m),
                                     spearman=float(spearmanr(m[a], m[b]).statistic)))
    return pd.DataFrame(rows)


def evidence_dependence(df: pd.DataFrame) -> pd.DataFrame:
    """Mean drop in confidence in the original answer when evidence is altered,
    per checkpoint (only if GroundCheck variants were probed)."""
    v = df[df.variant != "original"]
    if v.empty:
        return pd.DataFrame()
    o = df[df.variant == "original"][["item_id", "step", "p_a0", "correct"]].rename(columns={"p_a0": "p_orig"})
    m = v[["item_id", "step", "variant", "dataset", "p_a0"]].merge(o, on=["item_id", "step"])
    m["drop"] = m.p_orig - m.p_a0
    out = m.groupby(["dataset", "variant", "step"]).agg(n=("drop", "size"), mean_drop=("drop", "mean")).reset_index()
    oc = m[m.correct].groupby(["dataset", "variant", "step"])["drop"].mean().rename("mean_drop_correct").reset_index()
    return out.merge(oc, on=["dataset", "variant", "step"], how="left")


def analyze(run_dir: str, probe: list[dict], cfg: dict, log=print) -> dict:
    ac = cfg.get("analysis", {})
    tau = float(ac.get("confident_threshold", 0.8))
    B = int(ac.get("bootstrap", 1000))
    out = os.path.join(run_dir, "tables")
    os.makedirs(out, exist_ok=True)
    df = load_probe_outputs(run_dir, probe)
    orig = df[df.variant == "original"].copy()
    n_all = orig.item_id.nunique()
    orig = complete_cases(orig)
    log(f"{orig.item_id.nunique()} of {n_all} probe questions were answered at all {orig.step.nunique()} checkpoints")
    orig = add_platt(orig)
    lt = long_table(orig)
    lt.to_csv(os.path.join(out, "long.csv"), index=False)
    per, delta = reliability_over_training(lt, ac.get("eval_split", "test"), B=B)
    per.to_csv(os.path.join(out, "reliability_by_checkpoint.csv"), index=False)
    delta.to_csv(os.path.join(out, "reliability_change_vs_base.csv"), index=False)
    ct = case_trajectories(lt, tau)
    ct.to_csv(os.path.join(out, "case_trajectories.csv"), index=False)
    transitions(lt, tau).to_csv(os.path.join(out, "transitions_vs_base.csv"), index=False)
    category_shares(lt, tau).to_csv(os.path.join(out, "category_shares.csv"), index=False)
    rank_stability(lt).to_csv(os.path.join(out, "rank_stability.csv"), index=False)
    estimator_agreement(lt).to_csv(os.path.join(out, "estimator_agreement.csv"), index=False)
    ev = evidence_dependence(df[df.item_id.isin(orig.item_id)])
    if not ev.empty:
        ev.to_csv(os.path.join(out, "evidence_dependence_by_checkpoint.csv"), index=False)
    summ = summary(per, delta, ct, orig)
    json.dump(summ, open(os.path.join(out, "summary.json"), "w"), indent=2, default=float)
    return summ


def summary(per, delta, ct, orig) -> dict:
    s = dict(n_cases=int(orig.item_id.nunique()), steps=sorted(int(x) for x in orig.step.unique()),
             datasets=sorted(orig.dataset.unique().tolist()))
    if not delta.empty:
        last = delta[delta.step == delta.step.max()]
        s["final_vs_base"] = last[["dataset", "estimator", "d_accuracy", "d_ece", "d_ece_lo", "d_ece_hi",
                                   "d_auroc", "d_auroc_lo", "d_auroc_hi"]].round(4).to_dict("records")
    m = ct[ct.estimator == "msp"]
    if not m.empty:
        g = m.groupby("dataset")
        s["case_level_msp"] = pd.DataFrame(dict(
            learned=g.learned.mean(), forgotten=g.forgotten.mean(), mean_flips=g.n_flips.mean(),
            confident_error_base=g.category_base.apply(lambda x: float((x == "wrong_confident").mean())),
            confident_error_final=g.category_final.apply(lambda x: float((x == "wrong_confident").mean())),
        )).round(4).reset_index().to_dict("records")
    return s


def step_from_dir(d: str) -> int:
    return int(re.search(r"step_(\d+)", d).group(1))
