"""Exploratory A4 analyses (protocol amendment A4): matched-FAR comparison and calibrated fusion.

Usage:
  python scripts/analyze_a4.py              # ML subset: results/E1_lofo_a4.csv, E2_lofo_a4.csv
  python scripts/analyze_a4.py --data dnn   # DNN subset: results/dnn_E1_lofo_a4.csv, ...

"Best component" of a fusion = the component with the higher mean recall_unseen over all
(family, seed) pairs of the same file (fixed before looking at the fusion results).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze import FAMS, holm, paired  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MODELS = ["hbos", "iforest", "lof", "ae", "rf", "xgb", "fusion", "hybrid",
          "fusion_minp", "fusion_fisher", "hybrid_minp", "hybrid_fisher"]
LABELS = {"hbos": "HBOS", "iforest": "IF", "lof": "LOF", "ae": "AE", "rf": "RF", "xgb": "XGB",
          "fusion": "HBOS+AE (max-z)", "hybrid": "XGB+AE (max-z)",
          "fusion_minp": "HBOS+AE (min-p)", "fusion_fisher": "HBOS+AE (Fisher)",
          "hybrid_minp": "XGB+AE (min-p)", "hybrid_fisher": "XGB+AE (Fisher)"}
PFUSIONS = {"fusion_minp": ("hbos", "ae"), "fusion_fisher": ("hbos", "ae"),
            "hybrid_minp": ("xgb", "ae"), "hybrid_fisher": ("xgb", "ae")}
PRIMARY = {"ml": ("E1_lofo.csv", "E2_lofo.csv")}
PRE_COLS = ["recall_unseen", "recall_unseen_unique", "far", "auroc_unseen"]


def table_overall(df):
    g = df.groupby("model")
    t = pd.DataFrame({
        "recall@thr": g.recall_unseen.mean(), "FAR@thr": g.far.mean(),
        "recall@FAR1%": g.recall_at_far1.mean(), "recall@FAR2%": g.recall_at_far2.mean(),
        "recall@FAR5%": g.recall_at_far5.mean(), "AUROC": g.auroc_unseen.mean(),
    })
    t = t.reindex([m for m in MODELS if m in t.index])
    return t.rename(index=LABELS)


def test_rows(df, pairs, metric):
    rows = []
    for a, b in pairs:
        n, mean, med, p = paired(df, a, b, metric)
        rows.append({"comparison": f"{LABELS[a]} vs {LABELS[b]}", "metric": metric, "n": n,
                     "mean_diff": mean, "median_diff": med, "p": p})
    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t.p.values)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["ml", "dnn"], default="ml")
    args = ap.parse_args()
    pre = "dnn_" if args.data == "dnn" else ""
    out = [f"# A4 exploratory analyses ({args.data} subset)\n",
           "All analyses here are EXPLORATORY (protocol amendment A4).\n"]

    for exp in ["E1", "E2"]:
        f = RES / f"{pre}{exp}_lofo_a4.csv"
        if not f.exists():
            out.append(f"\n{f.name} missing; skipped.\n")
            continue
        df = pd.read_csv(f)
        assert df[["protocol_sha", "code_sha", "data_sha"]].nunique().max() == 1, "mixed runs"
        out.append(f"\n## {exp}  (hashes {df[['protocol_sha', 'code_sha', 'data_sha']].iloc[0].to_dict()})\n")

        # A4.4 reproduction check against the pre-registered run (ML only)
        if args.data == "ml":
            orig = pd.read_csv(RES / PRIMARY["ml"][0 if exp == "E1" else 1])
            k = ["family", "seed", "model"]
            m = orig.merge(df, on=k, suffixes=("_o", "_n"))
            diffs = {c: float((m[f"{c}_o"] - m[f"{c}_n"]).abs().max()) for c in PRE_COLS}
            out.append(f"Reproduction check vs {PRIMARY['ml'][0 if exp == 'E1' else 1]} "
                       f"({len(m)} rows): max |diff| = {diffs}\n")

        t = table_overall(df)
        t.to_csv(RES / f"{pre}table_{exp}_a4_overall.csv")
        out.append("\n### Overall (mean over 5 families x 5 seeds)\n\n" + t.to_markdown(floatfmt=".3f") + "\n")

        # A4.1 matched-FAR per family
        pf = df.groupby(["family", "model"]).recall_at_far2.mean().unstack("model")
        pf = pf[[m for m in MODELS if m in pf.columns]].reindex(FAMS).rename(columns=LABELS)
        pf.to_csv(RES / f"{pre}table_{exp}_a4_recall_at_far2_per_family.csv")
        out.append("\n### recall at 2 % FAR (matched), per family\n\n" + pf.to_markdown(floatfmt=".3f") + "\n")

        if exp != "E1":
            continue
        # A4.1 test: AE vs XGB at matched FAR (+ sensitivity at 1 / 5 %)
        tm = pd.concat([test_rows(df, [("ae", "xgb")], m)
                        for m in ["recall_at_far2", "recall_at_far1", "recall_at_far5"]])
        tm.to_csv(RES / f"{pre}tests_E1_a4_matched.csv", index=False)
        out.append("\n### A4.1 AE vs XGB at matched FAR (two-sided Wilcoxon; far2 is the A4 test, "
                   "far1/far5 are sensitivity)\n\n" + tm.to_markdown(index=False, floatfmt=".4g") + "\n")

        # A4.2 calibrated fusion vs best component
        means = df.groupby("model").recall_unseen.mean()
        pairs = []
        for fu, (a, b) in PFUSIONS.items():
            best = a if means[a] >= means[b] else b
            pairs.append((fu, best))
        tf = test_rows(df, pairs, "recall_unseen")
        tf.to_csv(RES / f"{pre}tests_E1_a4_fusion.csv", index=False)
        out.append("\n### A4.2 calibrated fusion vs best component (recall_unseen at conformal "
                   "threshold; Holm over 4)\n\n" + tf.to_markdown(index=False, floatfmt=".4g") + "\n")
        tf2 = test_rows(df, pairs, "recall_at_far2")
        out.append("\nSame comparisons at matched 2 % FAR (descriptive):\n\n"
                   + tf2.to_markdown(index=False, floatfmt=".4g") + "\n")

    # H5-style inflation at matched FAR (E2 - E1), descriptive
    f1, f2 = RES / f"{pre}E1_lofo_a4.csv", RES / f"{pre}E2_lofo_a4.csv"
    if f1.exists() and f2.exists():
        a = pd.read_csv(f1).groupby("model").recall_at_far2.mean()
        b = pd.read_csv(f2).groupby("model").recall_at_far2.mean()
        inf = pd.DataFrame({"E1": a, "E2": b, "E2-E1": b - a}).reindex(MODELS).rename(index=LABELS)
        out.append("\n## Artefact inflation at matched 2 % FAR (E2 - E1)\n\n" + inf.to_markdown(floatfmt=".3f") + "\n")

    path = RES / f"{pre}summary_a4.md"
    path.write_text("".join(out), encoding="utf-8")
    print("".join(out))
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
