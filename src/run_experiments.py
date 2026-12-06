#!/usr/bin/env python3
"""Experiment driver.

Stages
------
main      : 3 datasets at their natural imbalance ratio, 5-fold CV,
            7 arms x 2 classifiers + a synthetic-quantity sweep for the diffusion arm.
grid      : controlled imbalance ratios (1:25, 1:100) on two datasets.
ablation  : generator design choices on bank @ 1:50 (2 folds).

Every run appends to results/<stage>.csv so that interrupted runs can be resumed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import data as D
import evaluate as E
import quality as Q
from diffusion import TabularDDPM

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results"
if not RES.exists():
    RES.mkdir(parents=True)

MAIN_METHODS = ["none", "class_weight", "ros", "smote", "smote_repair", "bsmote", "adasyn", "diffusion"]
GRID_METHODS = ["none", "smote", "diffusion"]
MULTS = [0.25, 0.5, 1.0, 2.0, 4.0]

MAX_MULT = 10.0        # synthetic budget cap, in units of the minority class size
GEN_CFG = dict(T=200, hidden=256, depth=3, schedule="cosine", steps=8000,
               batch=256, lr=2e-3, sample_steps=50, ema=True, clip=1.2)


def append(path: Path, row: dict):
    df = pd.DataFrame([row])
    header = not path.exists()
    df.to_csv(path, mode="a", header=header, index=False)


def already_done(path: Path, key: dict) -> bool:
    if not path.exists():
        return False
    df = pd.read_csv(path)
    if df.empty:
        return False
    m = np.ones(len(df), bool)
    for k, v in key.items():
        if k not in df.columns:
            return False
        m &= (df[k].astype(str) == str(v)).to_numpy()
    return bool(m.any())


def run_setting(dataset: str, ratio: float | None, k_folds: int, methods: list,
                clfs: list, mults: list | None, stage: str, gen_cfg: dict,
                seed: int = 42):
    out = RES / f"{stage}.csv"
    qual = RES / f"{stage}_quality.csv"
    df_all = D.load_dataset(dataset)
    ratio_label = "natural" if ratio is None else f"1:{int(ratio)}"
    if ratio is not None:
        df_all = D.subsample_minority(df_all, ratio, seed=seed)
    fs = D.folds(df_all, k=k_folds, seed=seed)
    natural = (df_all.y == 0).sum() / max((df_all.y == 1).sum(), 1)
    print(f"[{stage}] {dataset} ratio={ratio} n={len(df_all)} "
          f"pos={(df_all.y==1).sum()} natural_ratio={natural:.1f}", flush=True)

    for fi, (tr_idx, te_idx) in enumerate(fs):
        tr, te = df_all.iloc[tr_idx], df_all.iloc[te_idx]
        enc = D.Encoder().fit(tr)
        Xtr_pos = enc.transform(tr[tr.y == 1])
        n_pos = len(Xtr_pos)
        n_neg = int((tr.y == 0).sum())
        # full balance would need (n_neg - n_pos) synthetic rows; cap the synthetic budget at
        # 10x the minority class so that extreme ratios (1:100) stay computationally feasible
        mult_balance = float(np.clip(n_neg / max(n_pos, 1) - 1.0, 0.05, MAX_MULT))

        # resume support: if every cell of this fold is already on disk, skip the fold
        # entirely instead of re-training the generator (a fold costs 70-165 s of training)
        cells = [(m, mm, c) for m in methods
                 for mm in (["balance"] + (mults or []) if m == "diffusion" else ["balance"])
                 for c in clfs]
        if all(already_done(out, dict(dataset=dataset, ratio=ratio_label, fold=fi,
                                      method=m, clf=c, mult=mm)) for m, mm, c in cells) \
           and already_done(qual, dict(dataset=dataset, ratio=ratio_label, fold=fi)):
            print(f"   fold {fi} skipped (already on disk)", flush=True)
            continue

        need_gen = "diffusion" in methods
        model, gen_s = None, 0.0
        if need_gen:
            pool_mult = max([mult_balance] + list(mults or []))
            model = E.train_generator(Xtr_pos, gen_cfg, seed=seed + fi)
            gen_s = model.train_seconds
            pool_n = max(1, min(int(round(n_pos * pool_mult)), 40000))
            synth = E.generate(model, pool_n, gen_cfg, seed=1000 + fi)
            Xte_pos = enc.transform(te[te.y == 1])
            q = Q.all_quality(Xtr_pos, synth, Xte_pos, seed=seed + fi)
            q.update(dataset=dataset, ratio=ratio_label, fold=fi, n_pos=n_pos,
                     gen_seconds=gen_s, stage=stage)
            append(qual, q)
            print(f"   fold {fi}: gen {gen_s:.0f}s pool={pool_n} "
                  f"nn_acc={q['nn_acc']:.3f} mmd={q['mmd']:.4f} cov={q['coverage']:.3f}", flush=True)

        for method in methods:
            ms = ["balance"] if method != "diffusion" else (["balance"] + (mults or []))
            for mult in ms:
                mval = mult_balance if mult == "balance" else float(mult)
                for clf in clfs:
                    key = dict(dataset=dataset, ratio=ratio_label, fold=fi, method=method,
                               clf=clf, mult=mult)
                    if already_done(out, key):
                        continue
                    try:
                        r = E.run_cell(enc, tr, te, method, clf, seed=seed,
                                       synth=synth if method == "diffusion" else None,
                                       synth_mult=mval)
                    except Exception as ex:      # keep the sweep alive
                        print(f"   ! {method}/{clf} fold{fi} mult{mult}: {ex}", flush=True)
                        continue
                    r.update(key, stage=stage, n_neg=n_neg, gen_seconds=gen_s)
                    append(out, r)
        print(f"   fold {fi} done", flush=True)


ABLATIONS = {
    "base":        dict(),
    "T100":        dict(T=100),
    "T500":        dict(T=500),
    "linear":      dict(schedule="linear"),
    "no_ema":      dict(ema=False),
    "steps_4k":    dict(steps=4000),
    "steps_16k":   dict(steps=16000),
    "small_net":   dict(hidden=128),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True,
                    choices=["main", "grid", "ablation", "smoke", "repair"])
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    t0 = time.time()
    if args.stage == "smoke":
        run_setting("bank", 100.0, 2, ["none", "smote", "diffusion"], ["lr"],
                    [0.5, 1.0], "smoke", dict(GEN_CFG, steps=800, sample_steps=30))
    elif args.stage == "main":
        for ds in ["bank", "adult", "credit"]:
            run_setting(ds, None, args.folds, MAIN_METHODS, ["lr", "hgb"],
                        MULTS, "main", GEN_CFG)
    elif args.stage == "grid":
        for ds in ["bank", "credit"]:
            for ratio in [25.0, 100.0]:
                run_setting(ds, ratio, args.folds, GRID_METHODS, ["lr", "hgb"],
                            None, "grid", GEN_CFG)
    elif args.stage == "repair":
        # Recompute the raw-vs-projected SMOTE pair on every setting used by main/grid.
        # Seeds are identical to those stages, so the numbers are the ones `make main`
        # would produce with the (now default) repair=False behaviour.
        out = RES / "repair.csv"
        settings = [("bank", None), ("adult", None), ("credit", None),
                    ("bank", 25.0), ("bank", 100.0), ("credit", 25.0), ("credit", 100.0)]
        for ds, ratio in settings:
            df_all = D.load_dataset(ds)
            ratio_label = "natural" if ratio is None else f"1:{int(ratio)}"
            if ratio is not None:
                df_all = D.subsample_minority(df_all, ratio, seed=42)
            for fi, (tr_idx, te_idx) in enumerate(D.folds(df_all, k=args.folds, seed=42)):
                tr, te = df_all.iloc[tr_idx], df_all.iloc[te_idx]
                enc = D.Encoder().fit(tr)
                n_pos = int((tr.y == 1).sum()); n_neg = int((tr.y == 0).sum())
                mb = float(np.clip(n_neg / max(n_pos, 1) - 1.0, 0.05, MAX_MULT))
                for method in ["smote", "smote_repair"]:
                    for clf in ["lr", "hgb"]:
                        key = dict(dataset=ds, ratio=ratio_label, fold=fi,
                                   method=method, clf=clf, mult="balance")
                        if already_done(out, key):
                            continue
                        r = E.run_cell(enc, tr, te, method, clf, seed=42, synth_mult=mb)
                        r.update(key, stage="repair", n_neg=n_neg, gen_seconds=0.0)
                        append(out, r)
            print(f"[repair] {ds} {ratio_label} done", flush=True)

    elif args.stage == "ablation":
        for name, over in ABLATIONS.items():
            cfg = dict(GEN_CFG, **over)
            df_all = D.subsample_minority(D.load_dataset("bank"), 50.0, seed=42)
            fs = D.folds(df_all, k=2, seed=42)
            for fi, (tr_idx, te_idx) in enumerate(fs):
                tr, te = df_all.iloc[tr_idx], df_all.iloc[te_idx]
                enc = D.Encoder().fit(tr)
                Xpos = enc.transform(tr[tr.y == 1])
                n_neg = int((tr.y == 0).sum())
                mb = n_neg / len(Xpos) - 1
                out = RES / "ablation.csv"
                key = dict(dataset="bank", ratio=50.0, fold=fi, method=name,
                           clf="lr", mult="balance")
                if already_done(out, key):
                    continue
                model = E.train_generator(Xpos, cfg, seed=42 + fi)
                synth = E.generate(model, int(len(Xpos) * mb), cfg, seed=7 + fi)
                r = E.run_cell(enc, tr, te, "diffusion", "lr", seed=42, synth=synth,
                               synth_mult=mb)
                q = Q.all_quality(Xpos, synth, Xpos, seed=1)
                r.update(key, stage="ablation", n_neg=n_neg,
                         gen_seconds=model.train_seconds, **{f"q_{k}": v for k, v in q.items()})
                append(out, r)
                print(f"[ablation] {name} fold{fi}: ap={r['ap']:.4f} "
                      f"f1={r['f1']:.4f} ({model.train_seconds:.0f}s)", flush=True)

    print(f"STAGE {args.stage} DONE in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
