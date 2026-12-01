"""Amendment A5 (exploratory sensitivity): results without the malformed rows (all DDoS_UDP and
MITM rows), compared with the primary A4 runs. Also the randomised NP bound at 2 % on the
filtered data, seed spread and sign counts of the calibrated fusion.

Usage: python scripts/analyze_a5.py   -> results/summary_a5.md, results/oracle_bound_a5.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from icae import features as F  # noqa: E402
from analyze import holm, paired  # noqa: E402
from ceiling import bound  # noqa: E402

RES = ROOT / "results"
DATA = {"ml": ROOT / "data/raw/ML-EdgeIIoT-dataset.csv",
        "dnn": ROOT / "data/raw/official/DNN-EdgeIIoT-dataset.csv"}
PRE = {"ml": "", "dnn": "dnn_"}
PREREG = ["hbos", "iforest", "lof", "ae", "rf", "xgb", "fusion", "hybrid"]
PFUS = {"fusion_minp": ("hbos", "ae"), "fusion_fisher": ("hbos", "ae"),
        "hybrid_minp": ("xgb", "ae"), "hybrid_fisher": ("xgb", "ae")}


def oracle(name):
    if name == "ml":
        raw = F.load_raw(str(DATA[name]))
        ok = F.well_formed(raw["frame.time"])
        X, _ = F.build_features(raw[ok].reset_index(drop=True))
        t = raw["Attack_type"].values[ok]
    else:
        X, ts, _ = F.build_features_chunked(str(DATA[name]))
        ft = pd.read_csv(DATA[name], dtype=str, keep_default_na=False, usecols=["frame.time"])["frame.time"]
        ok = F.well_formed(ft)
        X, t = F.drop_constant(X[ok].reset_index(drop=True)), ts.values[ok]
    h = pd.util.hash_pandas_object(X, index=False).values
    fam = pd.Series(t).map(F.TYPE_TO_FAMILY).values
    nc = pd.Series(h[t == "Normal"]).value_counts()
    N = int((t == "Normal").sum())
    zero = (X.values == 0).all(1)
    rows = []
    for f in F.FAMILIES:
        m = fam == f
        if not m.any():
            continue
        ac = pd.Series(h[m]).value_counts()
        d = pd.DataFrame({"a": ac, "n": nc.reindex(ac.index).fillna(0)})
        d["ratio"] = d.a / (d.n + 1e-12)
        d = d.sort_values("ratio", ascending=False)
        _, rand = bound(d, N, 0.02)
        rows.append({"subset": name, "family": f, "n_rows": int(m.sum()),
                     "empty_share": float(zero[m].mean()), "oracle_rand_recall@2%": rand / ac.sum()})
    rows.append({"subset": name, "family": "Normal", "n_rows": N,
                 "empty_share": float(zero[t == "Normal"].mean()), "oracle_rand_recall@2%": np.nan})
    return pd.DataFrame(rows)


def seed_table(df):
    s = df.groupby(["model", "seed"]).recall_unseen.mean().groupby("model").agg(["mean", "std"])
    s["far_%"] = df.groupby("model").far.mean() * 100
    s["recall_unique"] = df.groupby("model").recall_unseen_unique.mean()
    return s


out = ["# A5 sensitivity: malformed rows removed (exploratory)\n"]
bounds = []
for name in sys.argv[1:] or ["ml", "dnn"]:
    e1 = pd.read_csv(RES / f"{PRE[name]}E1_lofo_a5.csv")
    e2 = pd.read_csv(RES / f"{PRE[name]}E2_lofo_a5.csv")
    a4 = pd.read_csv(RES / f"{PRE[name]}E1_lofo_a4.csv")
    ob = oracle(name)
    bounds.append(ob)
    out.append(f"\n## {name.upper()} subset ({e1.family.nunique()} families x {e1.seed.nunique()} seeds)\n")
    out.append("\nRows, empty-vector share and randomised NP bound at 2 % (filtered data):\n\n"
               + ob.to_markdown(index=False, floatfmt=".4f") + "\n")
    fb = ob.dropna()
    out.append(f"\nMean bound over families: {fb['oracle_rand_recall@2%'].mean():.4f}\n")
    st = seed_table(e1)
    st["E2"] = e2.groupby("model").recall_unseen.mean()
    st["A4_same_4_families"] = a4[a4.family != "MITM"].groupby("model").recall_unseen.mean()
    out.append("\nE1 mean recall_unseen, SD over seeds of the per-seed mean, FAR, distinct-vector "
               "recall, E2 recall, and the primary A4 result on the same four families:\n\n"
               + st.to_markdown(floatfmt=".4f") + "\n")
    pf = e1.pivot_table(index="family", columns="model", values="recall_unseen")
    out.append("\nPer-family E1 recall_unseen (mean over seeds):\n\n" + pf.to_markdown(floatfmt=".3f") + "\n")
    sdf = e1.groupby(["family", "model"]).recall_unseen.agg(lambda x: x.max() - x.min()).unstack()
    out.append("\nPer-family seed range (max - min):\n\n" + sdf.to_markdown(floatfmt=".3f") + "\n")
    # H5
    rows = []
    for m in PREREG:
        a = e1[e1.model == m].set_index(["family", "seed"]).recall_unseen
        b = e2[e2.model == m].set_index(["family", "seed"]).recall_unseen.reindex(a.index)
        d = b - a
        p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
        rows.append({"model": m, "E1": a.mean(), "E2": b.mean(), "inflation": d.mean(), "n": len(d), "p": p})
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values)
    out.append("\nH5 (E2 - E1), Holm over 8:\n\n" + t.to_markdown(index=False, floatfmt=".4g") + "\n")
    # pre-specified H2-H4 and calibrated fusions
    rows = []
    for a, b in [("fusion", "hbos"), ("fusion", "ae"), ("hybrid", "xgb"), ("hybrid", "ae"), ("xgb", "ae")]:
        n, md, med, p = paired(e1, a, b)
        rows.append({"comparison": f"{a} vs {b}", "n": n, "mean_diff": md, "median_diff": med, "p": p})
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values)
    out.append("\nH2-H4 (Holm over 5):\n\n" + t.to_markdown(index=False, floatfmt=".4g") + "\n")
    means = e1.groupby("model").recall_unseen.mean()
    rows = []
    for fu, (a, b) in PFUS.items():
        best = a if means[a] >= means[b] else b
        n, md, med, p = paired(e1, fu, best)
        pv = e1.pivot_table(index=["family", "seed"], columns="model", values="recall_unseen")
        g = pv[fu] - pv[[a, b]].max(axis=1)
        rows.append({"comparison": f"{fu} vs {best}", "n": n, "mean_diff": md, "median_diff": med, "p": p,
                     "pairs_above_better_component": int((g > 1e-9).sum()),
                     "pairs_equal": int((g.abs() <= 1e-9).sum()), "pairs_below": int((g < -1e-9).sum())})
    t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values)
    out.append("\nCalibrated fusions vs best component (Holm over 4); sign counts vs the better "
               "component in each (family, seed) pair:\n\n" + t.to_markdown(index=False, floatfmt=".4g") + "\n")
    n, md, med, p = paired(e1, "ae", "xgb", "recall_at_far2")
    out.append(f"\nAE vs XGB at matched 2 % FAR: n={n}, mean diff {md:.4f}, median {med:.4f}, p={p:.4g}\n")
    gap = pf.sub(fb.set_index("family")["oracle_rand_recall@2%"], axis=0)
    out.append("\nE1 recall minus bound, per family:\n\n" + gap.to_markdown(floatfmt=".3f") + "\n")

pd.concat(bounds).to_csv(RES / "oracle_bound_a5.csv", index=False)
(RES / "summary_a5.md").write_text("".join(out), encoding="utf-8")
print("".join(out))
