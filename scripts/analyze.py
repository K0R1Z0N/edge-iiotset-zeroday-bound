"""Tables, pre-registered tests (protocol section 9) and figures.

Usage: python scripts/analyze.py            # reads results/E1_lofo.csv and results/E2_lofo.csv
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
MODELS = ["hbos", "iforest", "lof", "ae", "rf", "xgb", "fusion", "hybrid"]
LABELS = {"hbos": "HBOS", "iforest": "IF", "lof": "LOF", "ae": "AE", "rf": "RF",
          "xgb": "XGB", "fusion": "HBOS+AE", "hybrid": "XGB+AE"}
FAMS = ["DDoS", "InfoGathering", "MITM", "Injection", "Malware"]
E1_TESTS = [("fusion", "hbos"), ("fusion", "ae"), ("hybrid", "xgb"), ("hybrid", "ae"), ("xgb", "ae")]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def paired(df, a, b, metric="recall_unseen"):
    pa = df[df.model == a].set_index(["family", "seed"])[metric]
    pb = df[df.model == b].set_index(["family", "seed"])[metric]
    d = (pa - pb.reindex(pa.index)).dropna()
    if np.allclose(d, 0):
        return len(d), float(d.mean()), float(d.median()), 1.0
    return len(d), float(d.mean()), float(d.median()), float(wilcoxon(d, zero_method="wilcox").pvalue)


def ms(x):
    return f"{x.mean():.3f} ± {x.std(ddof=1):.3f}"


def main():
    FIG.mkdir(exist_ok=True)
    e1 = pd.read_csv(RES / "E1_lofo.csv")
    e2 = pd.read_csv(RES / "E2_lofo.csv") if (RES / "E2_lofo.csv").exists() else None
    for df in [d for d in (e1, e2) if d is not None]:
        assert df[["protocol_sha", "code_sha", "data_sha"]].nunique().max() == 1, "mixed runs"
    out = [f"# Results summary\n\nhashes: {e1[['protocol_sha', 'code_sha', 'data_sha']].iloc[0].to_dict()}\n"]

    # Table 1: per family x model (E1)
    t = e1.groupby(["family", "model"])["recall_unseen"].apply(ms).unstack("model")[MODELS]
    t = t.reindex(FAMS).rename(columns=LABELS)
    out += ["## E1 recall_unseen per family (mean ± std over 5 seeds)\n", t.to_markdown(), ""]
    t.to_csv(RES / "table_E1_recall_per_family.csv")

    # Table 2: overall (E1)
    cols = ["recall_unseen", "recall_unseen_unique", "far", "recall_known", "auroc_unseen", "ap_unseen"]
    ov = e1.groupby("model")[cols].mean().reindex(MODELS).rename(index=LABELS).round(4)
    out += ["## E1 overall mean (families x seeds)\n", ov.to_markdown(), ""]
    ov.to_csv(RES / "table_E1_overall.csv")

    # Pre-registered tests (E1)
    rows = [(a, b, *paired(e1, a, b)) for a, b in E1_TESTS]
    tt = pd.DataFrame(rows, columns=["model", "vs", "n", "mean_diff", "median_diff", "p"])
    tt["p_holm"] = holm(tt.p)
    out += ["## E1 paired Wilcoxon on recall_unseen (pairs = family x seed), Holm over 5\n",
            tt.to_markdown(index=False, floatfmt=".4g"), ""]
    tt.to_csv(RES / "tests_E1.csv", index=False)

    if e2 is not None:
        both = pd.concat([e1, e2])
        rows = []
        for m in MODELS:
            a = e2[e2.model == m].set_index(["family", "seed"]).recall_unseen
            b = e1[e1.model == m].set_index(["family", "seed"]).recall_unseen
            d = (a - b.reindex(a.index)).dropna()
            p = 1.0 if np.allclose(d, 0) else wilcoxon(d).pvalue
            rows.append((LABELS[m], b.mean(), a.mean(), d.mean(), len(d), p,
                         e1[e1.model == m].far.mean(), e2[e2.model == m].far.mean()))
        t5 = pd.DataFrame(rows, columns=["model", "E1_recall", "E2_recall", "inflation", "n", "p",
                                         "E1_far", "E2_far"])
        t5["p_holm"] = holm(t5.p)
        out += ["## H5 artefact inflation: E2 - E1 recall_unseen, Holm over 8\n",
                t5.to_markdown(index=False, floatfmt=".4g"), ""]
        t5.to_csv(RES / "tests_H5.csv", index=False)
        t2 = e2.groupby(["family", "model"])["recall_unseen"].mean().unstack("model")[MODELS]
        out += ["## E2 recall_unseen per family (mean)\n",
                t2.reindex(FAMS).rename(columns=LABELS).round(3).to_markdown(), ""]

    (RES / "summary.md").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))

    # Figure 1: heatmap E1 recall_unseen (models x families)
    plt.rcParams.update({"font.size": 7, "font.family": "serif"})
    h = e1.groupby(["model", "family"]).recall_unseen.mean().unstack().reindex(MODELS)[FAMS]
    ylabels = [LABELS[m] for m in MODELS]
    oracle_f = RES / "oracle_bound_by_family.csv"
    if oracle_f.exists():  # exploratory upper bound (scripts/ceiling.py)
        o = pd.read_csv(oracle_f, index_col=0)["oracle_rand_recall@2%"].reindex(FAMS)
        h.loc["oracle"] = o.values
        ylabels.append("Oracle bound")
    fig, ax = plt.subplots(figsize=(3.4, 2.7))
    im = ax.imshow(h.values, cmap="viridis", vmin=0, vmax=1, aspect="auto")
    if oracle_f.exists():
        ax.axhline(len(MODELS) - 0.5, color="white", lw=1.5)
    ax.set_xticks(range(len(FAMS)), ["DDoS", "InfoGath.", "MITM", "Injection", "Malware"],
                  rotation=30, ha="right")
    ax.set_yticks(range(len(ylabels)), ylabels)
    for i in range(h.shape[0]):
        for j in range(h.shape[1]):
            v = h.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=6,
                    color="black" if v > 0.6 else "white")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="Recall on unseen family")
    fig.tight_layout()
    fig.savefig(FIG / "fig_recall_heatmap.pdf")
    fig.savefig(FIG / "fig_recall_heatmap.png", dpi=300)

    # Figure 2: artefact inflation E1 vs E2
    if e2 is not None:
        fig, ax = plt.subplots(figsize=(3.4, 2.1))
        x = np.arange(len(MODELS))
        r1 = e1.groupby("model").recall_unseen.mean().reindex(MODELS)
        r2 = e2.groupby("model").recall_unseen.mean().reindex(MODELS)
        ax.bar(x - 0.2, r1, 0.4, label="Leakage-free (E1)", color="#1b6ca8")
        ax.bar(x + 0.2, r2, 0.4, label="Readme recipe (E2)", color="#e08b2c")
        ax.set_xticks(x, [LABELS[m] for m in MODELS], rotation=30, ha="right")
        ax.set_ylabel("Mean recall (unseen)")
        ax.set_ylim(0, 1.05)
        ax.legend(frameon=False, fontsize=6, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
        ax.spines[["top", "right"]].set_visible(False)
        fig.tight_layout()
        fig.savefig(FIG / "fig_artefact_inflation.pdf")
        fig.savefig(FIG / "fig_artefact_inflation.png", dpi=300)


if __name__ == "__main__":
    main()
