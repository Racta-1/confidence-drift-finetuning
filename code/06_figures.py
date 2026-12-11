"""06_figures.py: RQ1 figures from the analysis tables.

Plain-language summary:
  fig1  reliability over training: ECE, AUROC and accuracy at every checkpoint,
        one line per estimator, one row per dataset (shaded = 95% interval).
  fig2  change from step 0 in ECE and AUROC (paired intervals; 0 = no change).
  fig3  where the cases go: share of probe questions that are right and sure,
        right and unsure, wrong and unsure, or wrong and sure (the confident
        errors), at every checkpoint, for the msp estimator.
  fig4  individual cases: msp confidence of a sample of questions across
        checkpoints, colored by whether the final answer is right.
Writes runs/<run>/figures/. The x axis is the optimizer step on a symmetric log
scale, because checkpoints are log-spaced.

Run:  python code/06_figures.py configs/qwen2_5_vl_7b_lora.yaml
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from ftdrift import config  # noqa: E402

# Reference categorical palette, fixed order, light mode (dataviz skill); color follows the estimator.
SERIES = {"msp": "#257de0", "entropy": "#f47230", "margin": "#00b894", "platt_msp": "#6a4ce2",
          "verbal": "#ee7fac", "consistency": "#008a17"}
LABEL = {"msp": "Max prob. (MSP)", "entropy": "1 - norm. entropy", "margin": "Top-2 margin",
         "platt_msp": "Platt-scaled MSP", "verbal": "Verbalized", "consistency": "Sampling consistency"}
CATS = [("correct_confident", "#257de0", "Right, sure"), ("correct_unsure", "#9cc3ef", "Right, unsure"),
        ("wrong_unsure", "#f8b48f", "Wrong, unsure"), ("wrong_confident", "#ec4647", "Wrong, sure")]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False})


def xlog(ax, steps):
    ax.set_xscale("symlog", linthresh=max(1, min(s for s in steps if s > 0)))
    ax.set_xlabel("optimizer step")


def main():
    cfg, gc_root, run_dir = config.load(sys.argv[1])
    tdir, fdir = os.path.join(run_dir, "tables"), os.path.join(run_dir, "figures")
    os.makedirs(fdir, exist_ok=True)
    per = pd.read_csv(os.path.join(tdir, "reliability_by_checkpoint.csv"))
    delta = pd.read_csv(os.path.join(tdir, "reliability_change_vs_base.csv"))
    shares = pd.read_csv(os.path.join(tdir, "category_shares.csv"))
    lt = pd.read_csv(os.path.join(tdir, "long.csv"))
    ct = pd.read_csv(os.path.join(tdir, "case_trajectories.csv"))
    ests = [e for e in SERIES if e in set(per.estimator)]
    dsets = sorted(per.dataset.unique())
    steps = sorted(per.step.unique())

    # fig1
    cols = [("ece", "ECE (lower is better)"), ("auroc", "AUROC (higher is better)"), ("accuracy", "Accuracy")]
    fig, axes = plt.subplots(len(dsets), 3, figsize=(11, 2.6 * len(dsets)), squeeze=False)
    for i, ds in enumerate(dsets):
        for j, (m, lab) in enumerate(cols):
            ax = axes[i, j]
            for e in (ests if m != "accuracy" else ests[:1]):
                d = per[(per.dataset == ds) & (per.estimator == e)].sort_values("step")
                c = SERIES[e] if m != "accuracy" else INK2
                ax.plot(d.step, d[m], color=c, lw=2, marker="o", ms=4, label=LABEL[e])
                if f"{m}_lo" in d:
                    ax.fill_between(d.step, d[f"{m}_lo"], d[f"{m}_hi"], color=c, alpha=0.12, lw=0)
            xlog(ax, steps)
            ax.set_title(f"{ds}: {lab}" if j else f"{ds}\n{lab}", fontsize=9, color=INK, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(ests), fontsize=8)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(fdir, "fig1_reliability_over_training.png"), dpi=200)
    plt.close(fig)

    # fig2
    fig, axes = plt.subplots(len(dsets), 2, figsize=(8.5, 2.4 * len(dsets)), squeeze=False)
    for i, ds in enumerate(dsets):
        for j, m in enumerate(("ece", "auroc")):
            ax = axes[i, j]
            ax.axhline(0, color=INK2, lw=1)
            for e in ests:
                d = delta[(delta.dataset == ds) & (delta.estimator == e)].sort_values("step")
                ax.plot(d.step, d[f"d_{m}"], color=SERIES[e], lw=2, marker="o", ms=4, label=LABEL[e])
                ax.fill_between(d.step, d[f"d_{m}_lo"], d[f"d_{m}_hi"], color=SERIES[e], alpha=0.12, lw=0)
            xlog(ax, steps)
            ax.set_title(f"{ds}: change in {m.upper()} from step 0", fontsize=9, color=INK, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=len(ests), fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(os.path.join(fdir, "fig2_change_vs_base.png"), dpi=200)
    plt.close(fig)

    # fig3
    tau = cfg.get("analysis", {}).get("confident_threshold", 0.8)
    fig, axes = plt.subplots(1, len(dsets), figsize=(max(6.4, 3.2 * len(dsets)), 3.4), squeeze=False)
    for i, ds in enumerate(dsets):
        ax = axes[0, i]
        d = shares[(shares.dataset == ds) & (shares.estimator == "msp")].pivot(
            index="step", columns="category", values="share").fillna(0).reindex(columns=[c for c, _, _ in CATS],
                                                                              fill_value=0)
        x = np.arange(len(d))
        bottom = np.zeros(len(d))
        for c, col, lab in CATS:
            ax.bar(x, d[c], bottom=bottom, color=col, width=0.8, edgecolor="white", linewidth=1, label=lab)
            bottom += d[c].values
        ax.set_xticks(x, [str(s) for s in d.index], rotation=90, fontsize=7)
        ax.set_ylim(0, 1)
        ax.grid(False)
        ax.set_xlabel("checkpoint (step)")
        ax.set_title(ds, fontsize=9, color=INK, loc="left")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2 if len(dsets) < 3 else 4, fontsize=8,
               title=f"MSP, 'sure' = confidence >= {tau}", title_fontsize=8)
    fig.tight_layout(rect=(0, 0.22 if len(dsets) < 3 else 0.14, 1, 1))
    fig.savefig(os.path.join(fdir, "fig3_case_categories.png"), dpi=200)
    plt.close(fig)

    # fig4
    m = lt[(lt.estimator == "msp") & (lt.split == "test")]
    fin = ct[ct.estimator == "msp"].set_index("item_id").correct_final
    fig, axes = plt.subplots(1, len(dsets), figsize=(max(6.4, 3.2 * len(dsets)), 3), squeeze=False)
    rng = np.random.default_rng(0)
    for i, ds in enumerate(dsets):
        ax = axes[0, i]
        ids = m[m.dataset == ds].item_id.unique()
        for iid in rng.choice(ids, size=min(60, len(ids)), replace=False):
            d = m[m.item_id == iid].sort_values("step")
            ax.plot(d.step, d.conf, color="#257de0" if fin.get(iid, False) else "#ec4647", lw=0.8, alpha=0.5)
        xlog(ax, steps)
        ax.set_ylim(0, 1)
        ax.set_title(f"{ds}: 60 cases, MSP", fontsize=9, color=INK, loc="left")
    from matplotlib.lines import Line2D
    fig.legend([Line2D([], [], color="#257de0", lw=2), Line2D([], [], color="#ec4647", lw=2)],
               ["right at final checkpoint", "wrong at final checkpoint"], loc="lower center", ncol=2, fontsize=8)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(fdir, "fig4_case_trajectories.png"), dpi=200)
    plt.close(fig)
    print("figures:", fdir)


if __name__ == "__main__":
    main()
