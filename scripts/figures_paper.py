"""Paper figures with both subsets (ML 157k, DNN 2.2M). Reads the A4 result files and oracle files.

Usage: python scripts/figures_paper.py   -> figures/fig_inflation_both.pdf, figures/fig_heatmap_both.pdf
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
FAMS = ["DDoS", "InfoGathering", "MITM", "Injection", "Malware"]
FAM_LBL = ["DDoS", "InfoGath.", "MITM", "Injection", "Malware"]
INFL = ["hbos", "iforest", "lof", "ae", "rf", "xgb", "hybrid_minp"]
HEAT = ["hbos", "iforest", "lof", "ae", "rf", "xgb", "hybrid_minp"]
LBL = {"hbos": "HBOS", "iforest": "IF", "lof": "LOF", "ae": "AE", "rf": "RF", "xgb": "XGB",
       "hybrid_minp": "XGB+AE\n(min-p)"}
SUBSETS = [("", "ML subset (157 k rows)"), ("dnn_", "DNN subset (2.2 M rows)")]
# reference palette (dataviz skill, references/palette.md): slot 1 blue, slot 2 orange; blue ramp
BLUE, ORANGE = "#257de0", "#f47230"
RAMP = ["#f4f8fe", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
TEXT, MUTED = "#222222", "#6b6b6b"

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                     "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
                     "xtick.labelcolor": TEXT, "ytick.labelcolor": TEXT, "pdf.fonttype": 42})


def inflation():
    fig, axes = plt.subplots(2, 1, figsize=(3.35, 3.6), sharex=True)
    x = np.arange(len(INFL)); w = 0.38
    for ax, (pre, title) in zip(axes, SUBSETS):
        e1 = pd.read_csv(RES / f"{pre}E1_lofo_a4.csv").groupby("model").recall_unseen.mean()[INFL]
        e2 = pd.read_csv(RES / f"{pre}E2_lofo_a4.csv").groupby("model").recall_unseen.mean()[INFL]
        ax.bar(x - w / 2 - 0.01, e1.values, w, color=BLUE, label="Leakage-free (E1)")
        ax.bar(x + w / 2 + 0.01, e2.values, w, color=ORANGE, label="Documented encoding (E2)")
        ax.set_ylim(0, 1.05); ax.set_yticks([0, 0.5, 1]); ax.set_ylabel("Recall (unseen)")
        ax.set_title(title, fontsize=8, color=TEXT, loc="left", pad=2)
        ax.grid(axis="y", color="#e6e6e6", lw=0.5); ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].legend(ncol=2, frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, 1.12))
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([LBL[m].replace("\n", " ") for m in INFL], fontsize=7,
                            rotation=30, ha="right", rotation_mode="anchor")
    fig.tight_layout(h_pad=0.6)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_inflation_both.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def heatmap():
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.75), sharey=True)
    for ax, (pre, title) in zip(axes, SUBSETS):
        d = pd.read_csv(RES / f"{pre}E1_lofo_a4.csv")
        h = d.groupby(["model", "family"]).recall_unseen.mean().unstack("family").loc[HEAT, FAMS]
        o = pd.read_csv(RES / f"{pre}oracle_bound_by_family.csv", index_col=0)["oracle_rand_recall@2%"]
        h.loc["oracle"] = o.reindex(FAMS).values
        rng = d.groupby(["model", "family"]).recall_unseen.agg(lambda s: s.max() - s.min()).unstack("family")
        im = ax.imshow(h.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i, m in enumerate(h.index):
            for j, f in enumerate(FAMS):
                v = h.values[i, j]
                lab = f"{v:.2f}"
                if m in rng.index and rng.loc[m, f] > 0.1:  # seed-unstable cell
                    lab += "*"
                ax.text(j, i, lab, ha="center", va="center", fontsize=7,
                        color="white" if v > 0.55 else TEXT)
        ax.axhline(len(HEAT) - 0.5, color="white", lw=2.5)
        ax.set_xticks(range(len(FAMS))); ax.set_xticklabels(FAM_LBL, fontsize=7)
        ax.set_yticks(range(len(h.index)))
        ax.set_yticklabels([LBL.get(m, "Oracle bound").replace("\n", " ") for m in h.index], fontsize=7)
        ax.set_title(title, fontsize=8, color=TEXT, loc="left", pad=3)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
    cb.set_label("Recall on unseen family", fontsize=7); cb.ax.tick_params(labelsize=7); cb.outline.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_heatmap_both.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def heatmap_column():
    """Same data as heatmap(), panels stacked to fit one column (Word version of the paper)."""
    cmap = LinearSegmentedColormap.from_list("blue", RAMP)
    fig, axes = plt.subplots(2, 1, figsize=(3.3, 5.5), sharex=True)
    for ax, (pre, title) in zip(axes, SUBSETS):
        d = pd.read_csv(RES / f"{pre}E1_lofo_a4.csv")
        h = d.groupby(["model", "family"]).recall_unseen.mean().unstack("family").loc[HEAT, FAMS]
        o = pd.read_csv(RES / f"{pre}oracle_bound_by_family.csv", index_col=0)["oracle_rand_recall@2%"]
        h.loc["oracle"] = o.reindex(FAMS).values
        rng = d.groupby(["model", "family"]).recall_unseen.agg(lambda s: s.max() - s.min()).unstack("family")
        im = ax.imshow(h.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
        for i, m in enumerate(h.index):
            for j, f in enumerate(FAMS):
                v = h.values[i, j]
                lab = f"{v:.2f}" + ("*" if m in rng.index and rng.loc[m, f] > 0.1 else "")
                ax.text(j, i, lab, ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.55 else TEXT)
        ax.axhline(len(HEAT) - 0.5, color="white", lw=2.5)
        ax.set_yticks(range(len(h.index)))
        ax.set_yticklabels([LBL.get(m, "Oracle bound").replace("\n", " ") for m in h.index], fontsize=6.5)
        ax.set_title(title, fontsize=7.5, color=TEXT, loc="left", pad=3)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    axes[1].set_xticks(range(len(FAMS))); axes[1].set_xticklabels(FAM_LBL, fontsize=6.5)
    fig.tight_layout(h_pad=1.0)
    cb = fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.03, pad=0.06, aspect=40)
    cb.set_label("Recall on unseen family", fontsize=6.5); cb.ax.tick_params(labelsize=6.5)
    cb.outline.set_visible(False)
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"fig_heatmap_both_col.{ext}", dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    inflation(); heatmap(); heatmap_column(); print("ok")
