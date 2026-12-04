"""
Tabular denoising diffusion probabilistic model (NumPy implementation).

Design notes
------------
* Mixed-type handling: numeric columns are z-scored, clipped to +-3 and divided by 3
  (so they live in [-1, 1]); categorical columns are one-hot encoded and kept in {0, 1}.
  At generation time each one-hot group is collapsed with argmax, which restores a valid
  categorical code while leaving the continuous marginals untouched.
* The denoiser is a small MLP with a sinusoidal time embedding, trained with the
  simplified objective L_simple (epsilon prediction) of Ho et al. (2020).
* Weights are kept as an exponential moving average (EMA), which we found necessary
  for stable full-chain sampling at T = 200.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np


# --------------------------------------------------------------------------- schedule
def linear_beta(T: int, b0: float = 1e-4, b1: float = 0.02) -> np.ndarray:
    return np.linspace(b0, b1, T, dtype=np.float64)


def cosine_beta(T: int, s: float = 0.008) -> np.ndarray:
    steps = T + 1
    x = np.linspace(0, T, steps)
    f = np.cos(((x / T) + s) / (1 + s) * np.pi / 2) ** 2
    ab = f / f[0]
    return np.clip(1 - ab[1:] / ab[:-1], 1e-8, 0.999)


@dataclass
class Schedule:
    T: int
    beta: np.ndarray
    alpha: np.ndarray = field(init=False)
    abar: np.ndarray = field(init=False)
    abar_prev: np.ndarray = field(init=False)

    def __post_init__(self):
        self.beta = np.asarray(self.beta, dtype=np.float64)
        self.alpha = 1.0 - self.beta
        self.abar = np.cumprod(self.alpha)
        self.abar_prev = np.concatenate([[1.0], self.abar[:-1]])


# --------------------------------------------------------------------------- network
def time_embedding(t: np.ndarray, dim: int, T: int) -> np.ndarray:
    half = dim // 2
    freqs = np.exp(-math.log(10000.0) * np.arange(half) / max(half - 1, 1))
    a = (t.astype(np.float64) / T)[:, None] * freqs[None, :]
    return np.concatenate([np.sin(a), np.cos(a)], axis=1).astype(np.float32)


def _silu(x):
    return x / (1.0 + np.exp(-np.clip(x, -30, 30)))


def _dsilu(x):
    s = 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))
    return s * (1.0 + x * (1.0 - s))


class MLPDenoiser:
    """3-hidden-layer MLP, manual backprop (no autograd dependency)."""

    def __init__(self, d_in: int, hidden: int = 256, temb: int = 32, depth: int = 3, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.temb = temb
        dims = [d_in + temb] + [hidden] * depth + [d_in]
        self.W, self.b = [], []
        for i in range(len(dims) - 1):
            scale = math.sqrt(2.0 / dims[i]) if i < len(dims) - 2 else 0.0
            self.W.append((rng.standard_normal((dims[i], dims[i + 1])) * scale).astype(np.float32))
            self.b.append(np.zeros(dims[i + 1], np.float32))
        self.d_in, self.depth = d_in, depth

    # -- weights as a flat list for EMA / serialisation
    def get_weights(self):
        return self.W + self.b

    def set_weights(self, ws):
        n = len(self.W)
        self.W, self.b = list(ws[:n]), list(ws[n:])

    def forward(self, x, temb):
        h = np.concatenate([x, temb], axis=1)
        acts = [h]
        for i in range(self.depth):
            h = _silu(h @ self.W[i] + self.b[i])
            acts.append(h)
        out = h @ self.W[self.depth] + self.b[self.depth]
        return out, acts

    def backward(self, acts, dout):
        gW = [None] * (self.depth + 1)
        gb = [None] * (self.depth + 1)
        d = dout
        gW[self.depth] = acts[self.depth].T @ d
        gb[self.depth] = d.sum(0)
        d = d @ self.W[self.depth].T
        for i in range(self.depth - 1, -1, -1):
            d = d * _dsilu(acts[i] @ self.W[i] + self.b[i])
            gW[i] = acts[i].T @ d
            gb[i] = d.sum(0)
            if i > 0:
                d = d @ self.W[i].T
        return gW, gb


# --------------------------------------------------------------------------- model
class TabularDDPM:
    def __init__(self, dim: int, T: int = 200, hidden: int = 256, depth: int = 3,
                 schedule: str = "cosine", seed: int = 0):
        self.dim, self.T = dim, T
        beta = cosine_beta(T) if schedule == "cosine" else linear_beta(T)
        self.sched = Schedule(T, beta)
        self.net = MLPDenoiser(dim, hidden=hidden, depth=depth, seed=seed)
        self.ema_w = [w.copy() for w in self.net.get_weights()]
        self.seed = seed

    # ---------------------------------------------------------------- training
    def fit(self, X: np.ndarray, steps: int = 8000, batch: int = 256, lr: float = 2e-3,
            ema_decay: float = 0.995, log_every: int = 0, verbose: bool = True):
        rng = np.random.default_rng(self.seed)
        X = np.asarray(X, dtype=np.float32)
        n = len(X)
        bs = min(batch, n)
        abar = self.sched.abar.astype(np.float32)
        W, B = self.net.W, self.net.b
        mW = [np.zeros_like(w) for w in W]; vW = [np.zeros_like(w) for w in W]
        mB = [np.zeros_like(b) for b in B]; vB = [np.zeros_like(b) for b in B]
        b1, b2, eps = 0.9, 0.999, 1e-8
        hist = []
        for it in range(1, steps + 1):
            idx = rng.integers(0, n, bs)
            x0 = X[idx]
            t = rng.integers(0, self.T, bs)
            e = rng.standard_normal((bs, self.dim)).astype(np.float32)
            abt = abar[t][:, None]
            xt = np.sqrt(abt) * x0 + np.sqrt(1 - abt) * e
            pred, acts = self.net.forward(xt, time_embedding(t, self.net.temb, self.T))
            diff = pred - e
            loss = float((diff ** 2).mean())
            dout = (2.0 / (bs * self.dim)) * diff
            gW, gB = self.net.backward(acts, dout.astype(np.float32))
            for p in range(len(W)):
                mW[p] = b1 * mW[p] + (1 - b1) * gW[p]; vW[p] = b2 * vW[p] + (1 - b2) * gW[p] ** 2
                mB[p] = b1 * mB[p] + (1 - b1) * gB[p]; vB[p] = b2 * vB[p] + (1 - b2) * gB[p] ** 2
                W[p] -= (lr * (mW[p] / (1 - b1 ** it)) / (np.sqrt(vW[p] / (1 - b2 ** it)) + eps)).astype(np.float32)
                B[p] -= (lr * (mB[p] / (1 - b1 ** it)) / (np.sqrt(vB[p] / (1 - b2 ** it)) + eps)).astype(np.float32)
            if it > steps // 10:
                for p in range(len(W)):
                    self.ema_w[p] = (ema_decay * self.ema_w[p] + (1 - ema_decay) * W[p]).astype(np.float32)
                    self.ema_w[len(W) + p] = (ema_decay * self.ema_w[len(W) + p] + (1 - ema_decay) * B[p]).astype(np.float32)
            if log_every and (it % log_every == 0 or it == 1):
                hist.append((it, loss))
                if verbose:
                    print(f"    step {it:6d}  loss {loss:.4f}", flush=True)
        return hist

    # ---------------------------------------------------------------- sampling
    def sample(self, n: int, steps: int | None = None, seed: int = 0,
               clip: float = 1.2, use_ema: bool = True) -> np.ndarray:
        """DDIM sampling (eta = 0) over `steps` points of the chain."""
        rng = np.random.default_rng(seed)
        if use_ema:
            self.net.set_weights(self.ema_w)
        T = self.T
        s = T if steps is None else min(steps, T)
        seq = np.linspace(0, T - 1, s + 1).round().astype(int)[::-1][:-1]
        abar = self.sched.abar
        x = rng.standard_normal((n, self.dim)).astype(np.float32)
        for i, t in enumerate(seq):
            pred, _ = self.net.forward(x, time_embedding(np.full(n, t, np.int32), self.net.temb, T))
            abt = abar[t]
            x0 = np.clip((x - math.sqrt(1 - abt) * pred) / math.sqrt(max(abt, 1e-30)), -clip, clip)
            prev = seq[i + 1] if i + 1 < len(seq) else -1
            abp = abar[prev] if prev >= 0 else 1.0
            x = (math.sqrt(abp) * x0 + math.sqrt(1 - abp) * pred).astype(np.float32)
        return x
