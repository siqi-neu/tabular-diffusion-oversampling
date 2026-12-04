"""Data loading, mixed-type encoding and controlled imbalance construction.

All three datasets are public UCI datasets downloaded from
https://archive.ics.uci.edu/ml/machine-learning-databases/ (see scripts/download_data.sh).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from pandas.api.types import is_string_dtype
from sklearn.model_selection import StratifiedKFold

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"

DATASETS = {
    "bank":   dict(file="bank-full.csv", sep=";", pos="yes",        target="y"),
    "adult":  dict(file="adult.data",    sep=",", pos=">50K",       target="y", skipinitialspace=True),
    "credit": dict(file="ccdefault.xls", sep=None, pos=1,           target="default payment next month"),
}


# --------------------------------------------------------------------------- loading
def load_dataset(name: str) -> pd.DataFrame:
    cfg = DATASETS[name]
    path = RAW / cfg["file"]
    if name == "adult":
        cols = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
                "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
                "hours-per-week", "native-country", "y"]
        df = pd.read_csv(path, header=None, names=cols, skipinitialspace=True)
        df = df.apply(lambda s: s.str.strip() if is_string_dtype(s) else s)
        df["y"] = df["y"].str.replace(".", "", regex=False)
        df = df[df["y"].isin(["<=50K", ">50K"])].reset_index(drop=True)
        df["y"] = (df["y"] == cfg["pos"]).astype(int)
    elif name == "bank":
        df = pd.read_csv(path, sep=cfg["sep"])
        df["y"] = (df["y"] == cfg["pos"]).astype(int)
    elif name == "credit":
        df = pd.read_excel(path, header=1, engine="xlrd")
        df = df.rename(columns={df.columns[0]: "ID"}).drop(columns=["ID"])
        df = df.rename(columns={"default payment next month": "y"})
        df["y"] = df["y"].astype(int)
        # these three columns are categorical codes, not quantities
        for c in ["SEX", "EDUCATION", "MARRIAGE"]:
            df[c] = df[c].astype(str)
    else:
        raise ValueError(name)

    # a few UCI files encode "unknown" as '?': keep it as its own category
    for c in df.columns:
        if is_string_dtype(df[c]):
            df[c] = df[c].astype(str)
    return df


def describe(name: str) -> dict:
    df = load_dataset(name)
    n, p = df.shape[0], df.shape[1] - 1
    pos = int(df["y"].sum())
    cats = [c for c in df.columns if c != "y" and is_string_dtype(df[c])]
    return dict(name=name, n=n, p=p, pos=pos, neg=n - pos,
                pos_rate=pos / n, ratio=(n - pos) / max(pos, 1),
                n_cat=len(cats), n_num=p - len(cats),
                cat_card={c: int(df[c].nunique()) for c in cats})


# --------------------------------------------------------------------------- encoding
@dataclass
class FeatureSpec:
    numeric: list
    categorical: list
    cat_levels: dict
    dim: int
    num_slice: slice
    cat_slices: dict

    def meta(self) -> dict:
        return dict(numeric=self.numeric, categorical=self.categorical,
                    cat_levels={k: list(v) for k, v in self.cat_levels.items()},
                    dim=self.dim)


class Encoder:
    """z-scored numeric block (clipped to [-3,3], /3) followed by one-hot blocks."""

    def __init__(self, clip: float = 3.0):
        self.clip = clip
        self.spec: FeatureSpec | None = None

    def fit(self, df: pd.DataFrame) -> "Encoder":
        self.int_ranges = {}
        feats = [c for c in df.columns if c != "y"]
        numeric = [c for c in feats if not is_string_dtype(df[c])]
        categorical = [c for c in feats if is_string_dtype(df[c])]
        cat_levels = {c: sorted(df[c].unique().tolist()) for c in categorical}
        for c in numeric:                      # remember integer-typed columns
            v = df[c].to_numpy()
            if np.all(np.isfinite(v)) and np.allclose(v, np.round(v)):
                self.int_ranges[c] = (float(v.min()), float(v.max()))
        self.mu = df[numeric].mean().to_numpy(np.float64)
        self.sd = df[numeric].std(ddof=0).replace(0, 1.0).to_numpy(np.float64)
        dim = len(numeric) + sum(len(v) for v in cat_levels.values())
        num_slice = slice(0, len(numeric))
        cat_slices, start = {}, len(numeric)
        for c in categorical:
            k = len(cat_levels[c])
            cat_slices[c] = slice(start, start + k)
            start += k
        self.spec = FeatureSpec(numeric, categorical, cat_levels, dim, num_slice, cat_slices)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        s = self.spec
        out = np.zeros((len(df), s.dim), np.float32)
        z = (df[s.numeric].to_numpy(np.float64) - self.mu) / self.sd
        out[:, s.num_slice] = np.clip(z, -self.clip, self.clip) / self.clip
        for c in s.categorical:
            levels = s.cat_levels[c]
            idx = df[c].map({v: i for i, v in enumerate(levels)}).to_numpy()
            sl = s.cat_slices[c]
            out[np.arange(len(df)), sl.start + np.nan_to_num(idx, nan=0).astype(int)] = 1.0
        return out

    def inverse(self, X: np.ndarray) -> pd.DataFrame:
        """Decode: numeric de-standardised; one-hot groups collapsed by argmax."""
        s = self.spec
        out = {}
        z = np.clip(X[:, s.num_slice].astype(np.float64), -1, 1) * self.clip
        num = z * self.sd + self.mu
        for j, c in enumerate(s.numeric):
            col = num[:, j]
            if c in self.int_ranges:           # type-aware decoding of count-like columns
                lo, hi = self.int_ranges[c]
                col = np.clip(np.round(col), lo, hi)
            out[c] = col
        for c in s.categorical:
            sl = s.cat_slices[c]
            block = X[:, sl]
            out[c] = np.asarray(s.cat_levels[c], dtype=object)[block.argmax(1)]
        return pd.DataFrame(out, columns=s.numeric + s.categorical)


# --------------------------------------------------------------------------- imbalance
def subsample_minority(df: pd.DataFrame, ratio: float, seed: int = 0) -> pd.DataFrame:
    """Return a version whose neg/pos ratio is approximately `ratio`.

    If the natural ratio is already more imbalanced than requested, the majority class is
    subsampled instead (keeps the minority class intact, which is what we want to model).
    """
    rng = np.random.default_rng(seed)
    pos = df[df.y == 1]
    neg = df[df.y == 0]
    target_pos = int(round(len(neg) / ratio))
    if target_pos < len(pos):
        keep = rng.choice(len(pos), size=target_pos, replace=False)
        pos = pos.iloc[np.sort(keep)]
    else:
        target_neg = int(round(len(pos) * ratio))
        if target_neg < len(neg):
            keep = rng.choice(len(neg), size=target_neg, replace=False)
            neg = neg.iloc[np.sort(keep)]
    return pd.concat([pos, neg]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def folds(df: pd.DataFrame, k: int = 5, seed: int = 42):
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    return list(skf.split(np.zeros(len(df)), df.y.to_numpy()))
