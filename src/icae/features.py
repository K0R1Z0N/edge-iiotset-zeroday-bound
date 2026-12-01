"""Label-free feature pipeline for Edge-IIoTset (protocol section 4)."""
from __future__ import annotations

import math
from collections import Counter

import numpy as np
import pandas as pd

ABSENT = {"", "0", "0.0", "nan", "NaN", "None", "null"}

LABEL_COLS = ["Attack_label", "Attack_type"]

DROP_IDENTIFIERS = [
    "frame.time", "ip.src_host", "ip.dst_host", "arp.src.proto_ipv4", "arp.dst.proto_ipv4",
    "tcp.srcport", "tcp.ack", "tcp.ack_raw", "tcp.seq", "tcp.checksum", "icmp.checksum",
    "icmp.seq_le", "icmp.transmit_timestamp", "udp.stream", "tcp.options", "tcp.payload",
    "mqtt.msg", "dns.qry.name",
]
TEXT_FIELDS = ["http.request.full_uri", "http.request.uri.query", "http.file_data",
               "http.referer", "http.request.version"]
METHOD_FIELD = "http.request.method"
PRESENCE_FIELDS = ["mqtt.protoname", "mqtt.topic", "mqtt.conack.flags", "dns.qry.name.len"]
PORT_FIELDS = ["tcp.dstport", "udp.port"]
# The seven columns the dataset Readme one-hot encodes (artefact ablation E2).
RECIPE_FIELDS = ["http.request.method", "http.referer", "http.request.version",
                 "dns.qry.name.len", "mqtt.conack.flags", "mqtt.protoname", "mqtt.topic"]

FAMILIES = {
    "DDoS": ["DDoS_UDP", "DDoS_ICMP", "DDoS_TCP", "DDoS_HTTP"],
    "InfoGathering": ["Port_Scanning", "Fingerprinting", "Vulnerability_scanner"],
    "MITM": ["MITM"],
    "Injection": ["XSS", "SQL_injection", "Uploading"],
    "Malware": ["Backdoor", "Password", "Ransomware"],
}
TYPE_TO_FAMILY = {t: f for f, ts in FAMILIES.items() for t in ts}
TYPE_TO_FAMILY["Normal"] = "Normal"


TIMESTAMP = r"^\s*\d{4} \d{2}:\d{2}:\d{2}\.\d+\s*$"


def well_formed(frame_time: pd.Series) -> np.ndarray:
    """A5: a row is well formed when frame.time is a timestamp. Malformed rows (all DDoS_UDP and
    MITM rows) have values shifted against the header or are blank."""
    return frame_time.str.match(TIMESTAMP).values


def drop_constant(X: pd.DataFrame) -> pd.DataFrame:
    nun = X.nunique()
    return X.drop(columns=nun[nun <= 1].index.tolist())


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    unknown = set(df["Attack_type"]) - set(TYPE_TO_FAMILY)
    if unknown:
        raise ValueError(f"unmapped attack types: {unknown}")
    return df


def _absent(s: pd.Series) -> pd.Series:
    return s.str.strip().isin(ABSENT)


def _entropy(x: str) -> float:
    n = len(x)
    if n == 0:
        return 0.0
    return -sum(c / n * math.log2(c / n) for c in Counter(x).values())


def _text_features(s: pd.Series, name: str) -> pd.DataFrame:
    s = s.where(~_absent(s), "")
    length = s.str.len().astype(float)
    safe = length.replace(0, np.nan)
    nonalnum = s.str.count(r"[^A-Za-z0-9]") / safe
    pct = s.str.count("%") / safe
    ent = s.map(_entropy)
    return pd.DataFrame({
        f"{name}__len": length,
        f"{name}__entropy": ent,
        f"{name}__nonalnum": nonalnum.fillna(0.0),
        f"{name}__pct": pct.fillna(0.0),
    })


def _port_buckets(s: pd.Series, name: str) -> pd.DataFrame:
    v = pd.to_numeric(s.where(~_absent(s), "nan"), errors="coerce")
    return pd.DataFrame({
        f"{name}__wellknown": ((v > 0) & (v < 1024)).astype(float),
        f"{name}__registered": ((v >= 1024) & (v < 49152)).astype(float),
        f"{name}__dynamic": (v >= 49152).astype(float),
    })


def build_features_chunked(path: str, recipe_artefact: bool = False, chunksize: int = 200_000
                           ) -> tuple[pd.DataFrame, pd.Series, dict]:
    """Row-wise feature building over CSV chunks (large DNN subset). Columns are aligned across
    chunks and constant columns are dropped once at the end, so the result equals
    build_features on the whole file."""
    parts, types, bad = [], [], {}
    for chunk in pd.read_csv(path, dtype=str, keep_default_na=False, chunksize=chunksize):
        unknown = set(chunk["Attack_type"]) - set(TYPE_TO_FAMILY)
        if unknown:
            raise ValueError(f"unmapped attack types: {unknown}")
        Xc, rep = build_features(chunk, recipe_artefact=recipe_artefact, drop_constant=False)
        for k, v in rep["non_numeric_cells"].items():
            bad[k] = bad.get(k, 0) + v
        parts.append(Xc)
        types.append(chunk["Attack_type"])
    X = pd.concat(parts, axis=0, ignore_index=True).fillna(0.0).astype(np.float32)
    nun = X.nunique()
    const = nun[nun <= 1].index.tolist()
    X = X.drop(columns=const)
    rep = {"non_numeric_cells": bad, "dropped_constant": const, "n_features": X.shape[1]}
    return X, pd.concat(types, ignore_index=True), rep


def build_features(df: pd.DataFrame, recipe_artefact: bool = False, drop_constant: bool = True
                   ) -> tuple[pd.DataFrame, dict]:
    """Return (X, report). recipe_artefact=True builds the E2 ablation encoding."""
    report: dict = {}
    parts = []
    handled = set(LABEL_COLS) | set(DROP_IDENTIFIERS) | set(TEXT_FIELDS) | {METHOD_FIELD} \
        | set(PRESENCE_FIELDS) | set(PORT_FIELDS)

    if recipe_artefact:
        # E2: raw-token one-hot of the 7 Readme columns, NO absence canonicalisation.
        for c in RECIPE_FIELDS:
            parts.append(pd.get_dummies(df[c], prefix=f"{c}__tok", dtype=float))
        text_fields = [c for c in TEXT_FIELDS if c not in RECIPE_FIELDS]
    else:
        text_fields = TEXT_FIELDS
        m = df[METHOD_FIELD].where(~_absent(df[METHOD_FIELD]), "")
        parts.append(pd.DataFrame({
            f"{METHOD_FIELD}__GET": (m == "GET").astype(float),
            f"{METHOD_FIELD}__POST": (m == "POST").astype(float),
            f"{METHOD_FIELD}__other": (~m.isin(["", "GET", "POST"])).astype(float),
        }))
        for c in PRESENCE_FIELDS:
            parts.append(pd.DataFrame({f"{c}__present": (~_absent(df[c])).astype(float)}))

    for c in text_fields:
        parts.append(_text_features(df[c], c))
    for c in PORT_FIELDS:
        parts.append(_port_buckets(df[c], c))

    numeric_cols = [c for c in df.columns if c not in handled]
    num = df[numeric_cols].apply(lambda s: s.where(~_absent(s), "0"))
    num_f = num.apply(pd.to_numeric, errors="coerce")
    bad = num_f.isna().sum()
    report["non_numeric_cells"] = {k: int(v) for k, v in bad[bad > 0].items()}
    parts.append(num_f.fillna(0.0))

    X = pd.concat(parts, axis=1).astype(np.float32)
    const = []
    if drop_constant:
        nun = X.nunique()
        const = nun[nun <= 1].index.tolist()
        X = X.drop(columns=const)
    report["dropped_constant"] = const
    report["n_features"] = X.shape[1]
    return X.reset_index(drop=True), report


def dedup_mask(X: pd.DataFrame, attack_type: pd.Series) -> np.ndarray:
    key = X.copy()
    key["__type"] = attack_type.values
    return ~key.duplicated().values


def single_feature_canary(X: pd.DataFrame, is_attack: np.ndarray) -> pd.Series:
    """Best accuracy of a majority-vote-per-value rule on each single feature."""
    out = {}
    y = pd.Series(is_attack)
    for c in X.columns:
        t = pd.crosstab(X[c].values, y.values)
        out[c] = t.max(axis=1).sum() / len(y)
    return pd.Series(out).sort_values(ascending=False)


def signed_log(X: np.ndarray) -> np.ndarray:
    return np.sign(X) * np.log1p(np.abs(X))
