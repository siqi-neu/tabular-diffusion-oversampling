"""Evaluation: metrics, one CV cell, and generator training used by the diffusion arm."""
from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)

from samplers import make_sampler, repair_onehot, validity


# --------------------------------------------------------------------------- metrics
def score_all(y_true, p) -> dict:
    y_pred = (p >= 0.5).astype(int)
    rec = recall_score(y_true, y_pred, zero_division=0)
    spec = recall_score(1 - y_true, 1 - y_pred, zero_division=0)
    return dict(
        ap=float(average_precision_score(y_true, p)),
        roc=float(roc_auc_score(y_true, p)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        prec=float(precision_score(y_true, y_pred, zero_division=0)),
        rec=float(rec),
        spec=float(spec),
        gmean=float(np.sqrt(max(rec, 1e-9) * max(spec, 1e-9))),
        brier=float(brier_score_loss(y_true, p)),
    )


def make_clf(name: str, balanced: bool = False, seed: int = 0):
    if name == "lr":
        return LogisticRegression(max_iter=3000, class_weight="balanced" if balanced else None,
                                  random_state=seed)
    if name == "hgb":
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06,
                                              max_leaf_nodes=31, l2_regularization=1.0,
                                              class_weight="balanced" if balanced else None,
                                              random_state=seed)
    raise ValueError(name)


# --------------------------------------------------------------------------- generator
def train_generator(X_minority: np.ndarray, cfg: dict, seed: int):
    """Fit a TabularDDPM on encoded minority rows. Returns (model, seconds)."""
    from diffusion import TabularDDPM

    model = TabularDDPM(X_minority.shape[1], T=cfg.get("T", 200),
                        hidden=cfg.get("hidden", 256), depth=cfg.get("depth", 3),
                        schedule=cfg.get("schedule", "cosine"), seed=seed)
    t0 = time.time()
    model.fit(X_minority, steps=cfg.get("steps", 8000), batch=cfg.get("batch", 256),
              lr=cfg.get("lr", 2e-3), verbose=False)
    model.train_seconds = time.time() - t0
    return model


def generate(model, n: int, cfg: dict, seed: int) -> np.ndarray:
    return model.sample(n, steps=cfg.get("sample_steps", 100), seed=seed,
                        clip=cfg.get("clip", 1.2), use_ema=cfg.get("ema", True))


# --------------------------------------------------------------------------- one cell
def run_cell(spec_enc, df_train, df_test, method: str, clf_name: str, seed: int = 0,
             synth: np.ndarray | None = None, synth_mult: float = 1.0,
             repair: bool = False) -> dict:
    """Evaluate one (method, classifier) combination on one fold.

    spec_enc : Encoder fitted on df_train only (no leakage from the test fold)
    synth    : encoded synthetic minority rows (diffusion arm only)
    synth_mult : |synthetic rows| / |real minority rows| (1.0 = add as many as exist)
    """
    y_tr = df_train.y.to_numpy()
    y_te = df_test.y.to_numpy()
    X_tr = spec_enc.transform(df_train)
    X_te = spec_enc.transform(df_test)
    n_pos = int((y_tr == 1).sum())

    extra = {"synth_validity": 1.0}
    balanced = method == "class_weight"

    if method in ("none", "class_weight"):
        X_fit, y_fit = X_tr, y_tr
    elif method in ("ros", "smote", "smote_repair", "bsmote", "adasyn"):
        base = "smote" if method == "smote_repair" else method
        n_neg = int((y_tr == 0).sum())
        kit = make_sampler(base, seed)
        if base == "adasyn":                                     # ADASYN has no float strategy
            X_fit, y_fit = kit.fit_resample(X_tr, y_tr)
            want = int(round(n_pos * synth_mult))
            new = X_fit[len(X_tr):]
            if len(new) > want:                                  # trim to the same budget
                keep = np.random.default_rng(seed).choice(len(new), want, replace=False)
                keep.sort()
                X_fit = np.vstack([X_tr, new[keep]])
                y_fit = np.concatenate([y_tr, np.ones(want, int)])
        else:                                                    # final minority / majority ratio
            kit.set_params(sampling_strategy=min(1.0, n_pos * (1.0 + synth_mult) / max(n_neg, 1)))
            X_fit, y_fit = kit.fit_resample(X_tr, y_tr)
        new = X_fit[len(X_tr):]
        extra["synth_validity"] = validity(new, spec_enc.spec) if len(new) else 1.0
        if (repair or method == "smote_repair") and len(new):   # only the repaired arm is projected
            X_fit = np.vstack([X_tr, repair_onehot(new, spec_enc.spec)])
    elif method == "diffusion":
        if synth is None:
            raise ValueError("diffusion arm needs `synth`")
        k = max(1, int(round(n_pos * synth_mult)))
        synth = synth[:k] if len(synth) >= k else np.vstack(
            [synth, synth[np.random.default_rng(0).choice(len(synth), k - len(synth))]])
        # argmax decoding is part of the model definition: a generated row is only
        # admissible once every one-hot group has been collapsed to a valid category
        synth = repair_onehot(synth, spec_enc.spec)
        X_fit = np.vstack([X_tr, synth])
        y_fit = np.concatenate([y_tr, np.ones(len(synth), int)])
        extra["synth_validity"] = validity(synth, spec_enc.spec)
    else:
        raise ValueError(method)

    clf = make_clf(clf_name, balanced=balanced, seed=seed)
    clf.fit(X_fit, y_fit)
    p = clf.predict_proba(X_te)[:, 1]

    out = score_all(y_te, p)
    out.update(n_train=int(len(y_tr)), n_fit=int(len(y_fit)), n_pos=n_pos, **extra)
    return out
