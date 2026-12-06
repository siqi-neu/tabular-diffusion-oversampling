"""Diagnostic: how often is a sampler's *raw* output already a valid one-hot row?

Both SMOTE (interpolation on the encoded matrix) and the diffusion model (continuous
output) can leave a categorical group in a non-admissible state such as [0.37, 0.28,
0.35]. This script quantifies that for one fold of each dataset so that the report can
state the numbers instead of asserting them. The diffusion arm is always decoded with
argmax inside `evaluate.run_cell`, so no downstream delta is reported here — the
projection is part of the model definition, not a post-hoc fix.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as D
import evaluate as E
from samplers import make_sampler, repair_onehot, validity
from run_experiments import GEN_CFG

rows = []
for ds in ["bank", "credit"]:
    df = D.load_dataset(ds)
    tr_idx, te_idx = D.folds(df, k=5, seed=42)[0]
    tr = df.iloc[tr_idx]
    enc = D.Encoder().fit(tr)
    Xtr = enc.transform(tr)
    ytr = tr.y.to_numpy()
    n_pos, n_neg = int((ytr == 1).sum()), int((ytr == 0).sum())
    mb = float(np.clip(n_neg / max(n_pos, 1) - 1.0, 0.05, 10.0))

    # --- interpolation-based sampler
    kit = make_sampler("smote", 42)
    kit.set_params(sampling_strategy=min(1.0, n_pos * (1 + mb) / n_neg))
    Xs, ys = kit.fit_resample(Xtr, ytr)
    smote_new = Xs[len(Xtr):]

    # --- diffusion
    Xpos = enc.transform(tr[tr.y == 1])
    model = E.train_generator(Xpos, GEN_CFG, seed=42)
    diff_new = E.generate(model, int(round(n_pos * mb)), GEN_CFG, seed=1000)

    rows.append(dict(
        dataset=ds,
        smote_validity_raw=validity(smote_new, enc.spec),
        diffusion_validity_raw=validity(diff_new, enc.spec),
        diffusion_validity_projected=validity(repair_onehot(diff_new, enc.spec), enc.spec),
        n_synthetic=len(diff_new),
        gen_seconds=model.train_seconds,
    ))
    print(rows[-1], flush=True)

pd.DataFrame(rows).to_csv("results/projection_check.csv", index=False)
print("saved results/projection_check.csv")
