"""Distribution-level quality metrics for synthetic minority samples."""
from __future__ import annotations

import numpy as np
from sklearn.neighbors import NearestNeighbors


def _as_2d(X):
    X = np.asarray(X, dtype=np.float64)
    return X.reshape(len(X), -1)


def two_sample_accuracy(real_tr, synth_tr, real_te, synth_te) -> float:
    """Balanced 1-NN two-sample accuracy on held-out real / synthetic rows."""
    X = np.vstack([_as_2d(real_tr), _as_2d(synth_tr)])
    y = np.r_[np.zeros(len(real_tr)), np.ones(len(synth_tr))]
    nn = NearestNeighbors(n_neighbors=1).fit(X)
    p_real = nn.kneighbors(_as_2d(real_te), return_distance=False)[:, 0]
    p_syn = nn.kneighbors(_as_2d(synth_te), return_distance=False)[:, 0]
    acc_real = float((y[p_real] == 0).mean())
    acc_syn = float((y[p_syn] == 1).mean())
    return 0.5 * (acc_real + acc_syn)


def mmd_rbf(real: np.ndarray, synth: np.ndarray, max_n: int = 1000, seed: int = 0) -> float:
    """Biased MMD^2 with a median-heuristic RBF kernel."""
    rng = np.random.default_rng(seed)
    A, B = _as_2d(real), _as_2d(synth)
    if len(A) > max_n:
        A = A[rng.choice(len(A), max_n, replace=False)]
    if len(B) > max_n:
        B = B[rng.choice(len(B), max_n, replace=False)]
    Z = np.vstack([A, B])
    d2 = ((Z[:, None, :] - Z[None, :, :]) ** 2).sum(-1)
    med = np.median(d2[d2 > 0]) if np.any(d2 > 0) else 1.0
    gamma = 1.0 / max(med, 1e-9)
    K = np.exp(-gamma * d2)
    n, m = len(A), len(B)
    Kaa, Kbb, Kab = K[:n, :n], K[n:, n:], K[:n, n:]
    return float(Kaa.mean() + Kbb.mean() - 2 * Kab.mean())


def coverage(real: np.ndarray, synth: np.ndarray, k: int = 5) -> float:
    """Fraction of real minority rows that have at least one synthetic neighbour
    within the k-NN radius estimated on the real data (mode coverage)."""
    A, B = _as_2d(real), _as_2d(synth)
    nn_real = NearestNeighbors(n_neighbors=min(k + 1, len(A))).fit(A)
    dist_r, _ = nn_real.kneighbors(A)
    radius = dist_r[:, -1]
    nn_syn = NearestNeighbors(n_neighbors=1).fit(B)
    d, _ = nn_syn.kneighbors(A)
    return float((d[:, 0] <= radius).mean())


def diversity(real: np.ndarray, synth: np.ndarray, seed: int = 0) -> float:
    """Ratio of mean pairwise distance (synthetic / real); ~1 means comparable spread."""
    rng = np.random.default_rng(seed)

    def mpd(X, n=400):
        X = _as_2d(X)
        if len(X) > n:
            X = X[rng.choice(len(X), n, replace=False)]
        d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
        iu = np.triu_indices(len(X), 1)
        return float(d[iu].mean()) if len(iu[0]) else 0.0

    mr = mpd(real)
    return float(mpd(synth) / mr) if mr > 1e-12 else float('nan')


def all_quality(X_real_tr, X_syn, X_real_te, seed: int = 0) -> dict:
    """Two-sample statistics between the synthetic minority and held-out real minority.

    The synthetic pool is split in half: one half plays the role of "training synthetic"
    for the 1-NN test, the other half is the held-out synthetic side. Held-out real rows
    must come from the test fold.
    """
    rs = np.random.default_rng(seed)
    perm = rs.permutation(len(X_syn))
    half = len(perm) // 2
    syn_a, syn_b = X_syn[perm[:half]], X_syn[perm[half:half + 500]]
    return dict(
        nn_acc=two_sample_accuracy(X_real_tr, syn_a, X_real_te, syn_b),
        mmd=mmd_rbf(X_real_tr, X_syn, seed=seed),
        coverage=coverage(X_real_tr, X_syn),
        diversity=diversity(X_real_tr, X_syn, seed=seed),
    )
