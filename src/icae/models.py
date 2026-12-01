"""Detectors (protocol section 6). Every detector returns an anomaly score: higher = more attack-like."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.neighbors import LocalOutlierFactor
from xgboost import XGBClassifier

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class HBOS:
    """Histogram-based rarity heuristic fitted on benign rows only."""

    def __init__(self, n_bins: int = 20, max_discrete: int = 64):
        self.n_bins, self.max_discrete = n_bins, max_discrete

    def fit(self, X: np.ndarray):
        n = X.shape[0]
        self.eps = 0.5 / n
        self.cols = []
        for j in range(X.shape[1]):
            x = X[:, j]
            vals, counts = np.unique(x, return_counts=True)
            if len(vals) <= self.max_discrete:
                self.cols.append(("d", vals, counts / n))
            else:
                edges = np.linspace(x.min(), x.max(), self.n_bins + 1)
                h, _ = np.histogram(x, bins=edges)
                self.cols.append(("c", edges, h / n))
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        s = np.zeros(X.shape[0])
        for j, (kind, a, p) in enumerate(self.cols):
            x = X[:, j]
            if kind == "d":
                idx = np.searchsorted(a, x)
                idx_c = np.clip(idx, 0, len(a) - 1)
                hit = a[idx_c] == x
                pj = np.where(hit, p[idx_c], 0.0)
            else:
                b = np.searchsorted(a, x, side="right") - 1
                b = np.where(x == a[-1], len(p) - 1, b)
                inside = (b >= 0) & (b < len(p))
                pj = np.where(inside, p[np.clip(b, 0, len(p) - 1)], 0.0)
            s += -np.log(pj + self.eps)
        return s


class _AE(torch.nn.Module):
    def __init__(self, d: int):
        super().__init__()
        L = torch.nn.Linear
        R = torch.nn.ReLU
        self.net = torch.nn.Sequential(L(d, 64), R(), L(64, 32), R(), L(32, 16), R(),
                                       L(16, 32), R(), L(32, 64), R(), L(64, d))

    def forward(self, x):
        return self.net(x)


class Autoencoder:
    def __init__(self, epochs=50, batch=512, lr=1e-3, seed=0):
        self.epochs, self.batch, self.lr, self.seed = epochs, batch, lr, seed

    def fit(self, X: np.ndarray):
        torch.manual_seed(self.seed)
        self.m = _AE(X.shape[1]).to(DEVICE)
        opt = torch.optim.Adam(self.m.parameters(), lr=self.lr)
        Xt = torch.from_numpy(X.astype(np.float32)).to(DEVICE)
        g = torch.Generator(device="cpu").manual_seed(self.seed)
        self.m.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(Xt), generator=g).to(DEVICE)
            for i in range(0, len(Xt), self.batch):
                xb = Xt[perm[i:i + self.batch]]
                loss = torch.mean((self.m(xb) - xb) ** 2)
                opt.zero_grad()
                loss.backward()
                opt.step()
        return self

    @torch.no_grad()
    def score(self, X: np.ndarray) -> np.ndarray:
        self.m.eval()
        out = []
        for i in range(0, len(X), 65536):
            xb = torch.from_numpy(X[i:i + 65536].astype(np.float32)).to(DEVICE)
            out.append(torch.mean((self.m(xb) - xb) ** 2, dim=1).cpu().numpy())
        return np.concatenate(out)


class IForest:
    def __init__(self, seed=0):
        self.m = IsolationForest(n_estimators=200, random_state=seed, n_jobs=-1)

    def fit(self, X):
        self.m.fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class LOF:
    def __init__(self, seed=0):
        self.m = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)

    def fit(self, X):
        self.m.fit(X)
        return self

    def score(self, X):
        return -self.m.score_samples(X)


class RF:
    def __init__(self, seed=0):
        self.m = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


class XGB:
    def __init__(self, seed=0):
        self.m = XGBClassifier(n_estimators=300, max_depth=8, learning_rate=0.1,
                               tree_method="hist", device=DEVICE, random_state=seed,
                               eval_metric="logloss")

    def fit(self, X, y):
        self.m.fit(X, y)
        return self

    def score(self, X):
        return self.m.predict_proba(X)[:, 1]


def robust_z(s: np.ndarray, ref: np.ndarray) -> np.ndarray:
    med = np.median(ref)
    iqr = np.subtract(*np.percentile(ref, [75, 25]))
    return (s - med) / (iqr if iqr > 0 else (np.std(ref) or 1.0))


def conformal_threshold(benign_val_scores: np.ndarray, alpha: float) -> float:
    n = len(benign_val_scores)
    q = min(1.0, np.ceil((n + 1) * (1 - alpha)) / n)
    return float(np.quantile(benign_val_scores, q, method="higher"))
