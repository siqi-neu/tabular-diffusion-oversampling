#!/usr/bin/env python3
"""Analysis: summary tables, paired tests and figures from results/*.csv."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parent.parent
RES, FIG = ROOT / "results", ROOT / "figures"
FIG.mkdir(exist_ok=True)

for f in ["/System/Library/Fonts/Hiragino Sans GB.ttc",
          "/System/Library/Fonts/Supplemental/Songti.ttc"]:
    try:
        fm.fontManager.addfont(f)
    except Exception:
        pass
plt.rcParams.update({"font.family": ["Hiragino Sans GB", "DejaVu Sans"],
                     "axes.unicode_minus": False, "figure.dpi": 200,
                     "savefig.dpi": 200, "axes.linewidth": 0.8,
                     "axes.edgecolor": "#444444", "font.size": 9})

LABEL = {"none": "无处理", "class_weight": "类权重", "ros": "随机过采样", "smote": "SMOTE",
         "smote_repair": "SMOTE+投影", "bsmote": "Borderline", "adasyn": "ADASYN",
         "diffusion": "扩散（本文）"}
CLF = {"lr": "逻辑回归", "hgb": "梯度提升树"}
DS = {"bank": "Bank", "adult": "Adult", "credit": "Credit"}
PAL = {"none": "#8c8c8c", "class_weight": "#b08968", "ros": "#a5a58d", "smote": "#457b9d",
       "smote_repair": "#6a994e", "bsmote": "#5f0f40", "adasyn": "#9a8c98",
       "diffusion": "#c1121f"}


def load(stage):
    p = RES / f"{stage}.csv"
    return pd.read_csv(p) if p.exists() else pd.DataFrame()


# ------------------------------------------------------------------ summary + tests
def summarise(df: pd.DataFrame, metric="ap"):
    """mean/std per (dataset, method, clf) and paired comparison against the untreated arm."""
    rows = []
    for (ds, clf), g in df.groupby(["dataset", "clf"]):
        base = g[g.method == "none"].set_index("fold")[metric]
        for m, gm in g.groupby("method"):
            s = gm.groupby("fold")[metric].mean()
            common = s.index.intersection(base.index)
            d = (s.loc[common] - base.loc[common]).to_numpy()
            p = np.nan
            if len(d) >= 5 and np.any(d != 0):
                try:
                    p = wilcoxon(d, alternative="two-sided").pvalue
                except Exception:
                    p = np.nan
            rows.append(dict(dataset=ds, clf=clf, method=m, mean=float(s.mean()),
                             std=float(s.std(ddof=1)) if len(s) > 1 else 0.0,
                             delta=float(d.mean()) if len(d) else np.nan,
                             p_value=p, n=len(s)))
    return pd.DataFrame(rows)


def to_markdown(df: pd.DataFrame, metric_name="AUC-PR") -> str:
    lines = [f"| 数据集 | 分类器 | 方法 | {metric_name} (mean±std) | Δ vs 无处理 | p (Wilcoxon) |",
             "|---|---|---|---|---|---|"]
    for _, r in df.iterrows():
        p = "—" if not np.isfinite(r.p_value) else f"{r.p_value:.3f}"
        lines.append(f"| {DS.get(r.dataset, r.dataset)} | {CLF.get(r.clf, r.clf)} | "
                     f"{LABEL.get(r.method, r.method)} | {r['mean']:.4f}±{r['std']:.4f} | "
                     f"{r.delta:+.4f} | {p} |")
    return "\n".join(lines)


# ------------------------------------------------------------------ figures
def fig_main(df, metric="ap"):
    ds_list = [d for d in ["bank", "adult", "credit"] if d in set(df.dataset)]
    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.1 * len(ds_list), 2.7), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, ds_list):
        g = df[(df.dataset == ds) & (df.clf == "hgb") & (df.mult == "balance")]
        agg = g.groupby("method")[metric].agg(["mean", "std"]).reindex(
            [m for m in LABEL if m in set(g.method)])
        ax.bar(range(len(agg)), agg["mean"], yerr=agg["std"], capsize=2.2,
               color=[PAL[m] for m in agg.index], edgecolor="none", width=0.72)
        ax.set_xticks(range(len(agg)))
        ax.set_xticklabels([LABEL[m] for m in agg.index], rotation=38, ha="right", fontsize=7.4)
        ax.set_title(f"{DS[ds]}（负样本/正样本 = {g_ratio(g):.0f}:1）", fontsize=8.6)
        ax.grid(axis="y", alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("AUC-PR（5 折均值，误差棒为标准差）", fontsize=8.2)
    fig.tight_layout()
    fig.savefig(FIG / "fig_main_ap.png", bbox_inches="tight")
    plt.close(fig)


def g_ratio(g):
    if "n_pos" in g and "n_neg" in g:
        return float(g.n_neg.mean() / max(g.n_pos.mean(), 1))
    return float("nan")


def fig_grid(df):
    g = df[df.mult == "balance"]
    base = g[g.method == "none"].groupby(["dataset", "ratio", "fold"])["ap"].mean()
    rows = []
    for (ds, ratio, fold), v in g.groupby(["dataset", "ratio", "fold"])["ap"].mean().items():
        rows.append(dict(dataset=ds, ratio=ratio, fold=fold, ap=v))
    piv = pd.DataFrame(rows)
    piv["delta"] = piv.apply(lambda r: r.ap - base.loc[(r.dataset, r.ratio, r.fold)], axis=1)

    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    order = sorted(piv.ratio.unique(), key=lambda s: int(s.split(":")[1]) if ":" in s else 0)
    xs = np.arange(len(order))
    for i, ds in enumerate(sorted(piv.dataset.unique())):
        s = piv[piv.dataset == ds].groupby("ratio")["delta"].mean().reindex(order)
        ax.plot(xs, s.to_numpy(), "o-", label=DS.get(ds, ds), lw=1.5, ms=4)
    ax.axhline(0, color="#666", lw=0.8, ls="--")
    ax.set_xticks(xs); ax.set_xticklabels(order)
    ax.set_xlabel("人为设置的不平衡比（负样本 : 正样本）")
    ax.set_ylabel("ΔAUC-PR（相对无处理）")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.22, lw=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_grid_delta.png", bbox_inches="tight")
    plt.close(fig)


def fig_mult(df, metric="ap"):
    g = df[(df.method == "diffusion") & (df.mult != "balance")]
    if g.empty:
        return
    fig, axes = plt.subplots(1, len(set(g.dataset)), figsize=(3.0 * len(set(g.dataset)), 2.5),
                             sharey=False)
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, sorted(set(g.dataset))):
        for clf in ["lr", "hgb"]:
            s = g[(g.dataset == ds) & (g.clf == clf)].groupby("mult")[metric].agg(["mean", "std"])
            ax.errorbar(s.index, s["mean"], yerr=s["std"], marker="o", ms=3.4, lw=1.3,
                        capsize=2, label=CLF[clf])
        base = df[(df.dataset == ds) & (df.method == "none") & (df.clf == "lr")][metric].mean()
        ax.axhline(base, color="#888", ls=":", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("合成量 / 真实少数类样本数")
        ax.set_title(DS.get(ds, ds), fontsize=8.6)
        ax.grid(alpha=0.22, lw=0.5)
    axes[0].set_ylabel("AUC-PR")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mult.png", bbox_inches="tight")
    plt.close(fig)


def fig_quality():
    p = RES / "main_quality.csv"
    main = load("main")
    if not p.exists() or main.empty:
        return
    q = pd.read_csv(p)
    rows = []
    for _, r in q.iterrows():
        b = main[(main.dataset == r.dataset) & (main.fold == r.fold) &
                 (main.clf == "hgb") & (main.method == "none")]["ap"]
        d = main[(main.dataset == r.dataset) & (main.fold == r.fold) &
                 (main.clf == "hgb") & (main.method == "diffusion") & (main.mult == "balance")]["ap"]
        if len(b) and len(d):
            rows.append(dict(dataset=r.dataset, nn_acc=r.nn_acc, mmd=r.mmd,
                             coverage=r.coverage, delta=float(d.iloc[0] - b.iloc[0])))
    if not rows:
        return
    d = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.3))
    for ax, (col, lab) in zip(axes, [("mmd", "MMD²（越低越好）"), ("nn_acc", "1-NN 两样本准确率"),
                                     ("coverage", "模式覆盖率")]):
        for ds, g in d.groupby("dataset"):
            ax.scatter(g[col], g.delta, s=22, alpha=0.85, label=DS.get(ds, ds), lw=0)
        ax.axhline(0, color="#888", ls="--", lw=0.8)
        ax.set_xlabel(lab, fontsize=8)
        ax.grid(alpha=0.2, lw=0.5)
    axes[0].set_ylabel("ΔAUC-PR（扩散 vs 无处理）", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG / "fig_quality.png", bbox_inches="tight")
    plt.close(fig)


def fig_ablation():
    df = load("ablation")
    if df.empty:
        return
    agg = df.groupby("method")["ap"].agg(["mean", "std"]).sort_values("mean")
    fig, ax = plt.subplots(figsize=(4.4, 2.5))
    ax.barh(range(len(agg)), agg["mean"], xerr=agg["std"], capsize=2.2,
            color="#c1121f", edgecolor="none", height=0.68)
    ax.set_yticks(range(len(agg))); ax.set_yticklabels(agg.index, fontsize=8)
    ax.set_xlabel("AUC-PR（2 折均值）")
    ax.grid(axis="x", alpha=0.22, lw=0.5); ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main_df = load("main")
    grid_df = load("grid")
    out = {}
    if not main_df.empty:
        s = summarise(main_df, "ap")
        s.to_csv(RES / "summary_main_ap.csv", index=False)
        (RES / "summary_main_ap.md").write_text(to_markdown(s), encoding="utf-8")
        fig_main(main_df)
        fig_mult(main_df)
        fig_quality()
        out["main_rows"] = len(main_df)
    if not grid_df.empty:
        sg = summarise(grid_df, "ap")
        sg.to_csv(RES / "summary_grid_ap.csv", index=False)
        fig_grid(grid_df)
        out["grid_rows"] = len(grid_df)
    fig_ablation()
    print(json.dumps(out))
