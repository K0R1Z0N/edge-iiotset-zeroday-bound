"""Exploratory (A4.3 follow-up). (a) Pre-registered tests (H2-H5) re-run on the DNN replication.
(b) Why the benign-only AE drops on DDoS/MITM in the DNN subset: how often the unseen family's
exact feature vectors also occur in benign traffic, per subset.

Usage: python scripts/dnn_diagnostics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from icae import features as F  # noqa: E402
from analyze import holm, paired  # noqa: E402

RES = ROOT / "results"
out = ["# DNN diagnostics (exploratory)\n"]

# (a) pre-registered comparisons on the replication
e1 = pd.read_csv(RES / "dnn_E1_lofo_a4.csv")
e2 = pd.read_csv(RES / "dnn_E2_lofo_a4.csv")
rows = [dict(zip(["n", "mean_diff", "median_diff", "p"], paired(e1, a, b)), comparison=f"{a} vs {b}")
        for a, b in [("fusion", "hbos"), ("fusion", "ae"), ("hybrid", "xgb"), ("hybrid", "ae"), ("xgb", "ae")]]
t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values)
out.append("\n## H2-H4 on DNN (recall_unseen, Holm over 5)\n\n" + t.to_markdown(index=False, floatfmt=".4g") + "\n")
rows = []
for m in ["hbos", "iforest", "lof", "ae", "rf", "xgb", "fusion", "hybrid"]:
    a = e1[e1.model == m].set_index(["family", "seed"]).recall_unseen
    b = e2[e2.model == m].set_index(["family", "seed"]).recall_unseen.reindex(a.index)
    d = (b - a)
    from scipy.stats import wilcoxon
    p = 1.0 if np.allclose(d, 0) else float(wilcoxon(d).pvalue)
    rows.append({"model": m, "E1": a.mean(), "E2": b.mean(), "inflation": d.mean(), "p": p})
t = pd.DataFrame(rows); t["p_holm"] = holm(t.p.values)
out.append("\n## H5 on DNN (E2 - E1 recall_unseen, Holm over 8)\n\n" + t.to_markdown(index=False, floatfmt=".4g") + "\n")

# (b) overlap of unseen-family vectors with benign traffic
src = {"ml": ROOT / "data/raw/ML-EdgeIIoT-dataset.csv",
       "dnn": ROOT / "data/raw/official/DNN-EdgeIIoT-dataset.csv"}
rows = []
for name, path in src.items():
    if name == "ml":
        raw = F.load_raw(str(path)); X, _ = F.build_features(raw); t_ = raw["Attack_type"].values
    else:
        X, ts, _ = F.build_features_chunked(str(path)); t_ = ts.values
    h = pd.util.hash_pandas_object(X, index=False).values
    zero = (X.values == 0).all(1)
    fam = pd.Series(t_).map(F.TYPE_TO_FAMILY).values
    ben = t_ == "Normal"
    nb = ben.sum()
    bc = pd.Series(h[ben]).value_counts()
    rows.append({"subset": name, "family": "Normal", "rows": int(nb), "all_zero_share": zero[ben].mean(),
                 "share_vec_in_benign": np.nan, "share_vec_benign_ge_100ppm": np.nan})
    for f in F.FAMILIES:
        m = fam == f
        cnt = pd.Series(h[m]).map(bc).fillna(0).values
        rows.append({"subset": name, "family": f, "rows": int(m.sum()), "all_zero_share": zero[m].mean(),
                     "share_vec_in_benign": (cnt > 0).mean(),
                     # vector frequent enough in benign that a benign-only model is trained on it
                     "share_vec_benign_ge_100ppm": (cnt / nb >= 1e-4).mean()})
    del X
t = pd.DataFrame(rows)
t.to_csv(RES / "dnn_overlap_diagnostics.csv", index=False)
out.append("\n## Overlap of attack vectors with benign traffic\n\n" + t.to_markdown(index=False, floatfmt=".4f") + "\n")
(RES / "dnn_diagnostics.md").write_text("".join(out), encoding="utf-8")
print("".join(out))
