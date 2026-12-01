"""Leave-one-family-out zero-day evaluation on Edge-IIoTset (protocol sections 4-8 + A1-A4).

Usage (from the project root):
    python scripts/run_lofo.py --quick                 # smoke test -> results/quick_*.csv
    python scripts/run_lofo.py --tag a4                # ML subset, E1+E2 -> results/E1_lofo_a4.csv ...
    python scripts/run_lofo.py --data dnn --tag a4     # DNN subset (A4.3) -> results/dnn_E1_lofo_a4.csv ...
Pre-registered primary results were produced by the pre-A4 version (code_sha 24a255b2da4a)
into results/E1_lofo.csv and results/E2_lofo.csv. Those files are never overwritten.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from icae import features as F  # noqa: E402
from icae import models as M  # noqa: E402

DATA = {"ml": ROOT / "data" / "raw" / "ML-EdgeIIoT-dataset.csv",
        "dnn": ROOT / "data" / "raw" / "official" / "DNN-EdgeIIoT-dataset.csv"}
# A4.3 training caps (compute only); None = no cap
CAPS = {"ml": {"oc": None, "lof": None, "sup_type": None, "sup_benign": None},
        "dnn": {"oc": 200_000, "lof": 20_000, "sup_type": 50_000, "sup_benign": 200_000}}
RESULTS = ROOT / "results"
ALPHA = 0.02
SEEDS = [0, 1, 2, 3, 4]
FAMILIES = list(F.FAMILIES)
ONE_CLASS = {"hbos": lambda s, q: M.HBOS(),
             "iforest": lambda s, q: M.IForest(seed=s),
             "lof": lambda s, q: M.LOF(seed=s),
             "ae": lambda s, q: M.Autoencoder(epochs=3 if q else 50, seed=s)}
SUPERVISED = {"rf": lambda s: M.RF(seed=s), "xgb": lambda s: M.XGB(seed=s)}
FUSIONS = {"fusion": ("hbos", "ae"), "hybrid": ("xgb", "ae")}          # pre-registered
PFUSIONS = {"fusion_minp": ("hbos", "ae", "minp"), "fusion_fisher": ("hbos", "ae", "fisher"),
            "hybrid_minp": ("xgb", "ae", "minp"), "hybrid_fisher": ("xgb", "ae", "fisher")}  # A4.2


def sha(paths) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(Path(p).read_bytes())
    return h.hexdigest()[:12]


def split_indices(types: pd.Series, seed: int) -> dict[str, dict[str, np.ndarray]]:
    """Amendment A3: random row-level 60/15/25 split within each attack type (all rows kept)."""
    out = {}
    for t, idx in types.groupby(types).groups.items():
        idx = np.asarray(idx)
        tr, rest = train_test_split(idx, train_size=0.60, random_state=seed)
        va, te = train_test_split(rest, train_size=0.15 / 0.40, random_state=seed)
        out[t] = {"train": tr, "val": va, "test": te}
    return out


def cap(idx: np.ndarray, n: int | None, seed: int) -> np.ndarray:
    if n is None or len(idx) <= n:
        return idx
    return np.random.default_rng(seed).choice(idx, n, replace=False)


def pvalue(s: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Conformal p-value of scores s against reference benign scores (higher s = more anomalous)."""
    r = np.sort(ref)
    ge = len(r) - np.searchsorted(r, s, side="left")
    return (1.0 + ge) / (len(r) + 1.0)


def metrics(thr, s_ben_test, s_unseen, s_known_test, s_unseen_unique):
    y = np.r_[np.zeros(len(s_ben_test)), np.ones(len(s_unseen))]
    sc = np.r_[s_ben_test, s_unseen]
    fpr, tpr, _ = roc_curve(y, sc)
    return {
        "recall_unseen": float(np.mean(s_unseen > thr)),
        "recall_unseen_unique": float(np.mean(s_unseen_unique > thr)),
        "far": float(np.mean(s_ben_test > thr)),
        "recall_known": float(np.mean(s_known_test > thr)) if len(s_known_test) else float("nan"),
        "auroc_unseen": float(roc_auc_score(y, sc)),
        "ap_unseen": float(average_precision_score(y, sc)),
        # A4.1 matched operating point (exploratory)
        "recall_at_far1": float(np.interp(0.01, fpr, tpr)),
        "recall_at_far2": float(np.interp(0.02, fpr, tpr)),
        "recall_at_far5": float(np.interp(0.05, fpr, tpr)),
    }


class VectorScorer:
    """A4.4: score each distinct feature vector once and map back to rows (exact)."""

    def __init__(self, Xs: np.ndarray, vec_id: np.ndarray, rep: np.ndarray):
        self.Xs, self.vec_id, self.rep = Xs, vec_id, rep

    def __call__(self, model, idx: np.ndarray, out: np.ndarray):
        v = self.vec_id[idx]
        uv, inv = np.unique(v, return_inverse=True)
        out[idx] = model.score(self.Xs[self.rep[uv]])[inv]


def run_experiment(name, X, types, groups, vec_id, rep, seeds, quick, caps, hashes, log):
    fam = types.map(F.TYPE_TO_FAMILY)
    is_attack = (types != "Normal").values
    attack_idx = np.where(is_attack)[0]
    rows = []
    for seed in seeds:
        sp = split_indices(types, seed)
        ben = sp["Normal"]
        Xl = F.signed_log(X)
        mu = Xl[ben["train"]].mean(0)
        sd = Xl[ben["train"]].std(0)
        sd[sd == 0] = 1.0
        Xs = ((Xl - mu) / sd).astype(np.float32)
        del Xl
        score = VectorScorer(Xs, vec_id, rep)
        need_oc = np.r_[ben["val"], ben["test"], attack_idx]

        oc_scores = {}
        for mname, make in ONE_CLASS.items():
            t0 = time.time()
            tr = cap(ben["train"], caps["lof"] if mname == "lof" else caps["oc"], seed)
            m = make(seed, quick).fit(Xs[tr])
            full = np.full(len(Xs), np.nan)
            score(m, need_oc, full)
            oc_scores[mname] = full
            log(f"[{name} seed {seed}] fit {mname} on {len(tr)} ({time.time() - t0:.1f}s)")

        perm = np.random.default_rng(1000 + seed).permutation(ben["val"])
        val_a, val_b = perm[: len(perm) // 2], perm[len(perm) // 2:]

        for family in FAMILIES:
            known_types = [t for t in sp if t != "Normal" and F.TYPE_TO_FAMILY[t] != family]
            unseen = np.where((fam == family).values)[0]
            if len(unseen) == 0:  # A5: MITM has no well-formed row
                continue
            _, first = np.unique(groups[unseen], return_index=True)
            unseen_unique = unseen[first]
            known_tr = np.concatenate([cap(sp[t]["train"], caps["sup_type"], seed) for t in known_types])
            known_te = np.concatenate([sp[t]["test"] for t in known_types])
            scores = dict(oc_scores)
            for mname, make in SUPERVISED.items():
                t0 = time.time()
                btr = cap(ben["train"], caps["sup_benign"], seed)
                tr = np.r_[btr, known_tr]
                y = np.r_[np.zeros(len(btr)), np.ones(len(known_tr))]
                m = make(seed).fit(Xs[tr], y)
                full = np.full(len(Xs), np.nan)
                score(m, np.r_[ben["val"], ben["test"], known_te, unseen], full)
                scores[mname] = full
                log(f"[{name} seed {seed}] {family:<13} fit {mname} on {len(tr)} ({time.time() - t0:.1f}s)")
            for fname, (a, b) in FUSIONS.items():
                za = M.robust_z(scores[a], scores[a][ben["val"]])
                zb = M.robust_z(scores[b], scores[b][ben["val"]])
                scores[fname] = np.maximum(za, zb)
            thresholds = {}
            for fname, (a, b, rule) in PFUSIONS.items():
                pa = pvalue(scores[a], scores[a][val_a])
                pb = pvalue(scores[b], scores[b][val_a])
                f = -np.log(np.minimum(pa, pb)) if rule == "minp" else -2 * (np.log(pa) + np.log(pb))
                f[np.isnan(scores[a]) | np.isnan(scores[b])] = np.nan
                scores[fname] = f
                thresholds[fname] = M.conformal_threshold(f[val_b], ALPHA)
            for mname, s in scores.items():
                thr = thresholds.get(mname, None)
                if thr is None:
                    thr = M.conformal_threshold(s[ben["val"]], ALPHA)
                r = {"experiment": name, "family": family, "seed": seed, "model": mname,
                     **metrics(thr, s[ben["test"]], s[unseen], s[known_te], s[unseen_unique]),
                     "n_unseen": len(unseen), "n_unseen_unique": len(unseen_unique),
                     "n_benign_test": len(ben["test"]), "n_benign_val": len(ben["val"]),
                     **hashes}
                rows.append(r)
                log(f"[{name} seed {seed}] {family:<13} {mname:<13} "
                    f"recall_unseen={r['recall_unseen']:.3f} far={r['far']:.4f} "
                    f"r@far2={r['recall_at_far2']:.3f}")
    return pd.DataFrame(rows)


def vector_ids(X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    h = pd.util.hash_pandas_object(X, index=False).values
    _, first, vec_id = np.unique(h, return_index=True, return_inverse=True)
    return vec_id, first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--data", choices=["ml", "dnn"], default="ml")
    ap.add_argument("--tag", default="")
    ap.add_argument("--experiments", nargs="*", default=["E1", "E2"])
    ap.add_argument("--drop-malformed", action="store_true",
                    help="A5: drop rows whose frame.time is not a timestamp (shifted or blank rows)")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    prefix = ("quick_" if args.quick else "") + ("dnn_" if args.data == "dnn" else "")
    suffix = f"_{args.tag}" if args.tag else ""
    logf = open(RESULTS / f"{prefix}log{suffix}.txt", "a", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    path = DATA[args.data]
    hashes = {"protocol_sha": sha([ROOT / "docs" / "protocol.md"]),
              "code_sha": sha(sorted((ROOT / "src" / "icae").glob("*.py")) + [Path(__file__)]),
              "data_sha": sha([path])}
    log(f"== start {time.strftime('%Y-%m-%d %H:%M:%S')} data={args.data} quick={args.quick} "
        f"{hashes} device={M.DEVICE}")

    ok = None
    if args.data == "ml":
        raw = F.load_raw(str(path))
        if args.drop_malformed:
            ok = F.well_formed(raw["frame.time"])
            raw = raw[ok].reset_index(drop=True)
        X1, rep1 = F.build_features(raw, recipe_artefact=False)
        types = raw["Attack_type"].reset_index(drop=True)
    else:
        X1, types, rep1 = F.build_features_chunked(str(path), recipe_artefact=False)
        if args.drop_malformed:
            ft = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=["frame.time"])["frame.time"]
            ok = F.well_formed(ft)
            X1, types = F.drop_constant(X1[ok].reset_index(drop=True)), types[ok].reset_index(drop=True)
            rep1["n_features"] = X1.shape[1]
    if ok is not None:
        log(f"A5: dropped {int((~ok).sum())} malformed rows; kept {int(ok.sum())}")
    key = X1.copy()
    key["__type"] = types.values
    groups = pd.util.hash_pandas_object(key, index=False).values
    del key
    n_distinct = len(np.unique(groups))
    log(f"E1 features: {rep1['n_features']} | rows {len(X1)} | distinct (features, type) "
        f"{n_distinct} | non-numeric cells: {rep1['non_numeric_cells']}")
    is_attack = (types != "Normal").values

    canary = F.single_feature_canary(X1, is_attack)
    canary.rename("single_feature_acc").to_csv(RESULTS / f"{prefix}canary_E1{suffix}.csv")
    log(f"E1 canary top-5: {canary.head(5).round(4).to_dict()}")
    if canary.iloc[0] > 0.999:
        log("STOP: a single feature separates normal from attack (> 0.999). Write an amendment.")
        sys.exit(2)

    data = {"E1": X1}
    if "E2" in args.experiments:
        if args.data == "ml":
            X2, rep2 = F.build_features(raw, recipe_artefact=True)
        else:
            X2, _, rep2 = F.build_features_chunked(str(path), recipe_artefact=True)
            if ok is not None:
                X2 = F.drop_constant(X2[ok].reset_index(drop=True))
                rep2["n_features"] = X2.shape[1]
        c2 = F.single_feature_canary(X2, is_attack)
        c2.rename("single_feature_acc").to_csv(RESULTS / f"{prefix}canary_E2{suffix}.csv")
        log(f"E2 features: {rep2['n_features']} | canary top-5: {c2.head(5).round(4).to_dict()}")
        data["E2"] = X2
    distinct = pd.Series(groups).groupby(types.values).nunique().to_dict()
    json.dump({"E1": rep1, "n_rows": len(X1), "n_distinct_rows": n_distinct,
               "class_counts": types.value_counts().to_dict(),
               "distinct_per_class": distinct},
              open(RESULTS / f"{prefix}data_report{suffix}.json", "w"), indent=2, default=str)

    seeds = [0] if args.quick else SEEDS
    for name in args.experiments:
        vec_id, rep = vector_ids(data[name])
        log(f"{name}: {len(rep)} distinct feature vectors")
        df = run_experiment(name, data[name].values, types, groups, vec_id, rep, seeds,
                            args.quick, CAPS[args.data], hashes, log)
        out = RESULTS / f"{prefix}{name}_lofo{suffix}.csv"
        df.to_csv(out, index=False)
        log(f"-> {out}")
    log(f"== done {time.strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()
