"""Exploratory (not pre-registered). Oracle upper bound on unseen-family recall at a benign FAR
budget for ANY detector that is a function of the leakage-free (E1) feature vector: the
Neyman-Pearson optimum that flags patterns in decreasing order of (attack count / normal count)
until the normal mass reaches the budget. Computed on the full data, so it is an upper bound on
the expected recall, not an achievable result.

Two columns:
  oracle_rand_recall@X%  THE BOUND. Fractional Neyman-Pearson solution: patterns in decreasing
                         a/n order, the next one flagged with probability q so the budget is used
                         exactly. It is the LP relaxation of the 0/1 knapsack (max sum a s.t.
                         sum n <= alpha N), so it upper-bounds every detector, deterministic or
                         randomised.
  oracle_recall@X%       greedy prefix only (stop at the first pattern that does not fit). NOT an
                         upper bound (a deterministic rule may skip that pattern and take later
                         ones). Kept for transparency; do not use as a bound.

Usage: python scripts/ceiling.py [--data ml|dnn]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from icae import features as F  # noqa: E402

ALPHAS = [0.01, 0.02, 0.05]
DATA = {"ml": ROOT / "data/raw/ML-EdgeIIoT-dataset.csv",
        "dnn": ROOT / "data/raw/official/DNN-EdgeIIoT-dataset.csv"}


def bound(d, N, alpha):
    """d sorted by ratio desc with columns a (attack count), n (normal count)."""
    cum_n = d.n.cumsum().values
    a = d.a.values
    k = int(np.searchsorted(cum_n, alpha * N, side="right"))  # whole patterns within budget
    det = a[:k].sum()
    rand = det
    if k < len(d):
        left = alpha * N - (cum_n[k - 1] if k else 0.0)
        rand += a[k] * min(1.0, left / d.n.values[k]) if d.n.values[k] > 0 else a[k]
    return det, rand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["ml", "dnn"], default="ml")
    args = ap.parse_args()
    if args.data == "ml":
        raw = F.load_raw(str(DATA["ml"]))
        X, _ = F.build_features(raw)
        t = raw["Attack_type"].values
    else:
        X, ts, _ = F.build_features_chunked(str(DATA["dnn"]))
        t = ts.values
    h = pd.util.hash_pandas_object(X, index=False).values
    fam = pd.Series(t).map(F.TYPE_TO_FAMILY).values
    nc = pd.Series(h[t == "Normal"]).value_counts()
    N = int((t == "Normal").sum())
    zero = (X.values == 0).all(1)
    print(f"all-zero vectors: normal {zero[t == 'Normal'].sum()} / {N}; attacks {zero[t != 'Normal'].sum()}")
    rows = []
    for f in F.FAMILIES:
        ac = pd.Series(h[fam == f]).value_counts()
        d = pd.DataFrame({"a": ac, "n": nc.reindex(ac.index).fillna(0)})
        d["ratio"] = d.a / (d.n + 1e-12)
        d = d.sort_values("ratio", ascending=False)
        r = {"family": f, "n_rows": int(ac.sum()), "n_patterns": len(d),
             "share_never_in_normal": d.a[d.n == 0].sum() / ac.sum()}
        for al in ALPHAS:
            det, rand = bound(d, N, al)
            r[f"oracle_recall@{al:.0%}"] = det / ac.sum()
            r[f"oracle_rand_recall@{al:.0%}"] = rand / ac.sum()
        rows.append(r)
    out = pd.DataFrame(rows).set_index("family")
    print(out.round(4).to_string())
    pre = "dnn_" if args.data == "dnn" else ""
    out.to_csv(ROOT / f"results/{pre}oracle_bound_by_family.csv")


if __name__ == "__main__":
    main()
