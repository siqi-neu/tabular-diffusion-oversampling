"""Oversampling baselines and one-hot repair utilities."""
from __future__ import annotations

import numpy as np
from imblearn.over_sampling import ADASYN, BorderlineSMOTE, RandomOverSampler, SMOTE


def make_sampler(name: str, seed: int = 0):
    k = 5
    if name == "ros":
        return RandomOverSampler(random_state=seed)
    if name == "smote":
        return SMOTE(random_state=seed, k_neighbors=k)
    if name == "bsmote":
        return BorderlineSMOTE(random_state=seed, k_neighbors=k)
    if name == "adasyn":
        return ADASYN(random_state=seed, n_neighbors=k)
    raise ValueError(name)


def repair_onehot(X: np.ndarray, spec) -> np.ndarray:
    """Project every one-hot group back to a valid (exactly-one) code.

    Interpolation-based oversamplers operate on the encoded matrix and can produce
    fractional values inside a one-hot group, which no longer corresponds to any real
    category. Snapping each group to its argmax makes the synthetic row decodable again;
    this is the cheapest possible "repair" and serves as a fair reference point for the
    diffusion model, which is decoded the same way.
    """
    Y = X.copy()
    for _, sl in spec.cat_slices.items():
        block = Y[:, sl]
        idx = block.argmax(1)
        block[:] = 0.0
        block[np.arange(len(block)), idx] = 1.0
    return Y


def validity(X: np.ndarray, spec) -> float:
    """Fraction of rows whose one-hot groups are exactly valid (sum to 1, entries in {0,1})."""
    if not spec.cat_slices:
        return 1.0
    ok = np.ones(len(X), bool)
    for _, sl in spec.cat_slices.items():
        block = X[:, sl]
        exact = np.isclose(block.sum(1), 1.0) & np.isin(np.round(block, 6), [0.0, 1.0]).all(1)
        ok &= exact
    return float(ok.mean())
