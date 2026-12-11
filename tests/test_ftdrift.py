"""Automatic tests. Run:  python -m pytest -q tests

Plain-language summary: checks each estimator and the checkpoint schedule on
hand-made numbers, then runs the whole pipeline (build probe and training sets,
fine-tune, probe every checkpoint, analyze) on a tiny fake model and fake data.
Needs GroundCheck next to this repository (or GROUNDCHECK_ROOT set) and torch.
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from ftdrift import estimators as E  # noqa: E402
from ftdrift.gc import groundcheck_root  # noqa: E402
from ftdrift.train import checkpoint_schedule, lr_at  # noqa: E402


# --- estimators ---------------------------------------------------------------
def test_closed_set_certain_and_uniform():
    a = E.closed_set({"yes": 1.0, "no": 0.0})
    assert a["conf_msp"] == 1 and a["conf_entropy"] == pytest.approx(1) and a["conf_margin"] == 1
    b = E.closed_set({"A": .25, "B": .25, "C": .25, "D": .25})
    assert b["conf_msp"] == .25 and b["conf_entropy"] == pytest.approx(0) and b["conf_margin"] == 0
    assert b["entropy_nats"] == pytest.approx(math.log(4))


def test_closed_set_renormalizes():
    a = E.closed_set({"yes": 2.0, "no": 2.0})
    assert a["conf_msp"] == .5


def test_open_ended():
    o = E.open_ended([math.log(.5), math.log(.5)], [0.0, 0.0], [.2, .4])
    assert o["conf_msp"] == pytest.approx(.5) and o["conf_entropy"] == 1 and o["conf_margin"] == pytest.approx(.3)
    assert E.open_ended([], [], [])["conf_msp"] == 0


def test_step_stats():
    h, m = E.step_stats(np.log([.7, .2, .1]))
    assert m == pytest.approx(.5) and h == pytest.approx(-(.7 * math.log(.7) + .2 * math.log(.2) + .1 * math.log(.1)))


def test_category():
    c = E.category([True, True, False, False, True], [.9, .5, .4, .95, np.nan], .8)
    assert list(c) == ["correct_confident", "correct_unsure", "wrong_unsure", "wrong_confident", "missing"]


# --- schedule -------------------------------------------------------------------
def test_schedule_contains_start_end_epochs_and_is_log_dense():
    s = checkpoint_schedule(1000, 250, {"log_points": 8})
    assert s[0] == 0 and s[-1] == 1000 and {250, 500, 750} <= set(s)
    early = [x for x in s if 0 < x <= 100]
    assert len(early) >= 4  # dense at the start


def test_lr_warmup_then_decay():
    assert lr_at(0, 100, 1.0, 10) == pytest.approx(.1)
    assert lr_at(10, 100, 1.0, 10) == pytest.approx(1.0)
    assert lr_at(100, 100, 1.0, 10) == pytest.approx(0, abs=1e-9)


# --- tracking on hand-made data ------------------------------------------------------
def test_paired_change_detects_worse_calibration():
    from ftdrift.gc import use_groundcheck
    use_groundcheck()
    from ftdrift.tracking import reliability_over_training
    rng = np.random.default_rng(0)
    n = 400
    y = rng.random(n) < .7
    good = np.clip(np.where(y, .75, .65) + rng.normal(0, .05, n), 0, 1)   # roughly calibrated
    bad = np.full(n, .99)                                                  # overconfident
    rows = [dict(item_id=f"i{i}", dataset="D", split="test", estimator="msp", step=s, conf=c[i], correct=y[i])
            for s, c in ((0, good), (10, bad)) for i in range(n)]
    per, delta = reliability_over_training(pd.DataFrame(rows), B=200)
    d = delta.iloc[0]
    assert d.d_ece > 0.1 and d.d_ece_lo > 0      # ECE got worse, interval excludes 0
    assert d.d_overconf > 0.1


# --- end to end with a toy model ------------------------------------------------------
@pytest.fixture(scope="module")
def toy_run(tmp_path_factory):
    pytest.importorskip("torch")
    try:
        gc = groundcheck_root()
    except FileNotFoundError:
        pytest.skip("GroundCheck not found")
    from toy_data import make_toy_root
    root = make_toy_root(str(tmp_path_factory.mktemp("gc")), os.path.join(gc, "src"))
    run_dir = str(tmp_path_factory.mktemp("run"))
    cfg = dict(run_name="toy", groundcheck_root=root, model=dict(adapter="toy"),
               train=dict(datasets=["SLAKE"], epochs=6, lr=0.01, grad_accum=4, warmup_ratio=0.0, seed=0,
                          schedule="constant"),
               checkpoints=dict(log_points=5, val_examples=10),
               probe=dict(datasets=["SLAKE"], splits=["cal", "test"], variants=["original", "swap_image"]),
               analysis=dict(confident_threshold=0.8, bootstrap=50))
    from ftdrift.gc import use_groundcheck
    use_groundcheck(cfg)
    from groundcheck.suite import Suite
    from ftdrift import data, probe as PB, tracking
    from ftdrift.models import load_trainable
    from ftdrift.train import train
    probe = data.probe_set(cfg, root)
    rows, val, rep = data.training_set(cfg, root, os.path.join(run_dir, "train_data"))
    tr = load_trainable(cfg)
    sched = train(tr, rows, val, cfg, run_dir, lambda r: data.resolve_image(r["image_path"], root, ROOT),
                  log=lambda *a: None)
    suite = Suite(root)
    tr.eval_mode()
    for s in sched:
        d = os.path.join(run_dir, "checkpoints", f"step_{s:06d}")
        tr.use_checkpoint(d, f"step_{s}")
        PB.score_checkpoint(tr, suite, probe, os.path.join(run_dir, "probe", f"step_{s:06d}.jsonl"), s, cfg)
    summ = tracking.analyze(run_dir, probe, cfg, log=lambda *a: None)
    return dict(run_dir=run_dir, root=root, cfg=cfg, probe=probe, rows=rows, rep=rep, sched=sched, summ=summ)


def test_leak_image_dropped(toy_run):
    assert not any("leak" in r["image_path"] for r in toy_run["rows"])
    assert any("dropped 1 of" in line for line in toy_run["rep"])


def test_checkpoints_saved_with_meta(toy_run):
    for s in toy_run["sched"]:
        m = json.load(open(os.path.join(toy_run["run_dir"], "checkpoints", f"step_{s:06d}", "checkpoint_meta.json")))
        assert m["step"] == s
    assert toy_run["sched"][0] == 0


def test_same_cases_at_every_checkpoint(toy_run):
    lt = pd.read_csv(os.path.join(toy_run["run_dir"], "tables", "long.csv"))
    per_step = lt[lt.estimator == "msp"].groupby("step").item_id.apply(frozenset)
    assert per_step.nunique() == 1 and len(per_step.iloc[0]) == len(toy_run["probe"])


def test_training_changes_model(toy_run):
    per = pd.read_csv(os.path.join(toy_run["run_dir"], "tables", "reliability_by_checkpoint.csv"))
    m = per[(per.estimator == "msp")].groupby("step").accuracy.mean()
    assert m.iloc[-1] > m.iloc[0] + 0.2  # the toy model learns


def test_tables_written(toy_run):
    t = os.path.join(toy_run["run_dir"], "tables")
    for f in ("reliability_change_vs_base.csv", "case_trajectories.csv", "transitions_vs_base.csv",
              "category_shares.csv", "rank_stability.csv", "estimator_agreement.csv",
              "evidence_dependence_by_checkpoint.csv", "summary.json"):
        assert os.path.exists(os.path.join(t, f)), f
    ct = pd.read_csv(os.path.join(t, "case_trajectories.csv"))
    assert {"learned", "forgotten", "n_flips", "category_base", "category_final"} <= set(ct.columns)
    assert set(ct.estimator) >= {"msp", "entropy", "margin", "platt_msp"}


def test_probe_resume_is_idempotent(toy_run):
    from groundcheck.suite import Suite
    from ftdrift import probe as PB
    from ftdrift.models import ToyTrainable
    p = os.path.join(toy_run["run_dir"], "probe", "step_000000.jsonl")
    n = sum(1 for _ in open(p))
    tr = ToyTrainable(toy_run["cfg"])
    PB.score_checkpoint(tr, Suite(toy_run["root"]), toy_run["probe"], p, 0, toy_run["cfg"])
    assert sum(1 for _ in open(p)) == n
