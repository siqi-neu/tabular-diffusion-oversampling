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
if not FIG.exists():
    FIG.mkdir(parents=True)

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
    """Load a stage and substitute the raw-SMOTE arm computed by `--stage repair`.

    The main/grid sweeps were run before the `repair` flag was split out, so their
    `smote` rows already carry the argmax projection. `repair.csv` recomputes that arm
    with the projection disabled (same seeds), which is what `make main` now produces.
    """
    p = RES / f"{stage}.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    rep = RES / "repair.csv"
    if rep.exists() and not df.empty:
        r = pd.read_csv(rep)
        keys = set(zip(df.dataset, df.ratio))
        r = r[[(d, q) in keys for d, q in zip(r.dataset, r.ratio)]]
        df = df[df.method != "smote"]
        df = pd.concat([df, r[r.method == "smote"]], ignore_index=True)
    return df


# ------------------------------------------------------------------ summary + tests
def summarise(df: pd.DataFrame, metric="ap"):
    """mean/std per (dataset, method, clf) and paired comparison against the untreated arm.

    Restrict to mult == "balance" first: the diffusion arm has extra rows for the
    synthetic-quantity sweep, and averaging over them would silently mix different
    budgets into the headline number.
    """
    if "mult" in df.columns:
        df = df[df.mult == "balance"]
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
                             wins=int((d > 0).sum()) if len(d) else 0,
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
    """Dot-and-whisker plot: AUC-PR per arm. A truncated y-axis is used on purpose so
    that the (small) differences are visible; the axis limits are printed in the caption."""
    RATIO_TXT = {"bank": "7.5 : 1", "adult": "3.2 : 1", "credit": "3.5 : 1"}
    ds_list = [d for d in ["bank", "adult", "credit"] if d in set(df.dataset)]
    fig, axes = plt.subplots(1, len(ds_list), figsize=(3.0 * len(ds_list), 2.75))
    axes = np.atleast_1d(axes)
    info = {}
    for ax, ds in zip(axes, ds_list):
        g = df[(df.dataset == ds) & (df.clf == "hgb") & (df.mult == "balance")]
        order = [m for m in LABEL if m in set(g.method)]
        for i, m in enumerate(order):
            v = g[g.method == m][metric]
            ax.errorbar([i], [v.mean()], yerr=[v.std(ddof=1)], fmt="o", ms=5.2,
                        color=PAL[m], capsize=2.6, lw=1.2, zorder=3)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([LABEL[m] for m in order], rotation=40, ha="right", fontsize=7.2)
        ax.set_title(f"{DS[ds]}（{RATIO_TXT[ds]}）", fontsize=8.8)
        vals = g[metric]
        lo, hi = vals.min(), vals.max()
        pad = max(0.006, (hi - lo) * 0.45)
        ax.set_ylim(lo - pad, hi + pad)
        info[ds] = (round(lo - pad, 4), round(hi + pad, 4))
        ax.grid(axis="y", alpha=0.25, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("AUC-PR（5 折均值 ± 标准差）", fontsize=8.4)
    fig.tight_layout()
    fig.savefig(FIG / "fig_main_ap.png", bbox_inches="tight")
    plt.close(fig)
    print("fig_main ylim:", info)
    return info


def g_ratio(g):
    if "n_pos" in g and "n_neg" in g:
        return float(g.n_neg.mean() / max(g.n_pos.mean(), 1))
    return float("nan")


def fig_grid(df):
    """ΔAUC-PR of the diffusion arm relative to no-treatment, across imbalance ratios.

    The grid stage only contains the constructed ratios (1:25, 1:100); the natural ratio
    of each dataset is taken from the main stage so that three points share one axis.
    """
    g = df[df.mult == "balance"]
    grid_ds = set(g.dataset)               # only datasets that were swept over ratios
    m = load("main")                       # natural ratio comes from the main stage
    if not m.empty:
        m = m[m.dataset.isin(grid_ds)]
        g = pd.concat([g, m[(m.mult == "balance") & m.method.isin(["diffusion", "none"])]],
                      ignore_index=True)
    if g.empty:
        return
    key = ["dataset", "ratio", "clf", "fold"]
    arm = g[g.method == "diffusion"].groupby(key)["ap"].mean().rename("arm").reset_index()
    base = g[g.method == "none"].groupby(key)["ap"].mean().rename("base").reset_index()
    piv = arm.merge(base, on=key, how="inner")
    piv["delta"] = piv.arm - piv.base
    if piv.empty:
        return

    order = [r for r in ["natural", "1:25", "1:100"] if r in set(piv.ratio)]
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.45))
    for clf, ax, title in zip(["lr", "hgb"], axes, ["逻辑回归", "梯度提升树"]):
        sub = piv[piv.clf == clf]
        for ds, gd in sub.groupby("dataset"):
            st = gd.groupby("ratio")["delta"].agg(["mean", "std"]).reindex(order)
            xs = [i for i, r in enumerate(order) if np.isfinite(st["mean"].iloc[i])]
            if not xs:
                continue
            ys = st["mean"].to_numpy()[xs]
            es = st["std"].to_numpy()[xs]
            ax.errorbar(xs, ys, yerr=es, marker="o", ms=4, lw=1.4, capsize=2.2,
                        label=DS.get(ds, ds))
        ax.axhline(0, color="#666", lw=0.8, ls="--")
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels(order)
        ax.set_xlim(-0.35, len(order) - 0.65)
        ax.set_xlabel("不平衡比（负 : 正）", fontsize=8)
        ax.set_title(title, fontsize=8.6)
        ax.grid(alpha=0.22, lw=0.5)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axes[0].set_ylabel("ΔAUC-PR（扩散 vs 无处理）", fontsize=8)
    axes[0].legend(frameon=False, fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(FIG / "fig_grid_delta.png", bbox_inches="tight")
    plt.close(fig)
    pd.DataFrame(piv).to_csv(RES / "summary_grid_delta.csv", index=False)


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
                        capsize=2, label=CLF[clf],
                        color="#1f6fb2" if clf == "lr" else "#d97706")
        for clf, col in (("lr", "#1f6fb2"), ("hgb", "#d97706")):
            base = df[(df.dataset == ds) & (df.method == "none") & (df.clf == clf)][metric].mean()
            ax.axhline(base, color=col, ls=":", lw=0.9, alpha=0.75)
        ax.set_xscale("log")
        ax.set_xticks([0.25, 0.5, 1, 2, 4])
        ax.set_xticklabels(["0.25", "0.5", "1", "2", "4"])
        ax.minorticks_off()
        ax.set_xlabel("合成量 / 真实少数类样本数")
        ax.set_title(DS.get(ds, ds), fontsize=8.6)
        ax.grid(alpha=0.22, lw=0.5)
    axes[0].set_ylabel("AUC-PR")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(FIG / "fig_mult.png", bbox_inches="tight")
    plt.close(fig)


def _quality_table():
    """Join per-fold generator quality with the downstream delta of the diffusion arm."""
    q = RES / "main_quality.csv"
    main = load("main")
    if not q.exists() or main.empty:
        return pd.DataFrame()
    q = pd.read_csv(q)
    rows = []
    for _, r in q.iterrows():
        sel = dict(dataset=r.dataset, fold=r.fold, method="none", mult="balance")
        base = main[(main.dataset == sel["dataset"]) & (main.fold == sel["fold"]) &
                    (main.method == "none") & (main.mult == "balance")]
        arm = main[(main.dataset == r.dataset) & (main.fold == r.fold) &
                   (main.method == "diffusion") & (main.mult == "balance")]
        for clf in ["lr", "hgb"]:
            b = base[base.clf == clf]["ap"]
            a = arm[arm.clf == clf]["ap"]
            if len(b) and len(a):
                rows.append(dict(dataset=r.dataset, fold=r.fold, clf=clf,
                                 nn_acc=r.nn_acc, mmd=r.mmd, coverage=r.coverage,
                                 diversity=r.diversity,
                                 delta=float(a.iloc[0] - b.iloc[0]),
                                 rel=float((a.iloc[0] - b.iloc[0]) / b.iloc[0])))
    return pd.DataFrame(rows)


def fig_quality():
    d = _quality_table()
    if d.empty:
        return
    from scipy.stats import spearmanr
    corr = []
    for clf in ["lr", "hgb"]:
        g = d[d.clf == clf]
        for col in ["coverage", "mmd", "nn_acc", "diversity"]:
            if g[col].nunique() > 2:
                rho, p = spearmanr(g[col], g["rel"])
                corr.append(dict(clf=clf, metric=col, rho=float(rho), p=float(p), n=len(g)))
    pd.DataFrame(corr).to_csv(RES / "summary_quality_corr.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5))
    for ax, (col, lab) in zip(axes, [("coverage", "模式覆盖率"), ("mmd", "MMD²")]):
        for clf, mk in (("lr", "o"), ("hgb", "s")):
            for ds, g in d[d.clf == clf].groupby("dataset"):
                ax.scatter(g[col], g.rel * 100, s=24, marker=mk, alpha=0.85, lw=0,
                           label=f"{DS.get(ds, ds)}·{CLF[clf]}" if ax is axes[0] else None)
        ax.axhline(0, color="#888", ls="--", lw=0.8)
        ax.set_xlabel(lab, fontsize=8)
        ax.grid(alpha=0.2, lw=0.5)
    axes[0].set_ylabel("相对 ΔAUC-PR（%）", fontsize=8)
    axes[0].legend(frameon=False, fontsize=6.2, ncol=1, loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "fig_quality.png", bbox_inches="tight")
    plt.close(fig)
    return corr


ABL_ORDER = ["base", "T100", "T500", "linear", "no_ema", "steps_4k", "steps_16k", "small_net"]
ABL_LABEL = {"base": "默认", "T100": "T=100", "T500": "T=500", "linear": "线性调度",
             "no_ema": "去 EMA", "steps_4k": "4k 步", "steps_16k": "16k 步",
             "small_net": "隐层 128"}


def fig_ablation():
    """Generator design choices: downstream AUC-PR (truncated axis) and the quality relation.

    A bar chart from zero would hide the entire effect (all variants sit within 0.009), so the
    left panel uses a dot plot with an explicitly truncated axis; the right panel plots the
    same variants against MMD^2 to show where the quality-to-benefit relation saturates.
    """
    df = load("ablation")
    if df.empty:
        return
    agg = df.groupby("method")[["ap", "q_mmd", "gen_seconds"]].agg(["mean", "std"])
    agg.columns = ["_".join(c) for c in agg.columns]
    names = [m for m in ABL_ORDER if m in agg.index]
    agg = agg.loc[names]

    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.35))
    ax = axes[0]
    vals = agg["ap_mean"]
    lo, hi = vals.min(), vals.max()
    pad = (hi - lo) * 0.45
    base = vals["base"]
    ax.axvline(base, color="#c1121f", ls=":", lw=1)
    for i, m in enumerate(names):
        ax.scatter([vals[m]], [i], s=26, lw=0,
                   color="#c1121f" if m == "base" else "#1f6fb2", zorder=3)
        ax.annotate(f"{vals[m]:.4f}", (hi + pad * 0.92, i), ha="right", va="center",
                    fontsize=6.6, color="#333")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels([ABL_LABEL[m] for m in names], fontsize=7.6)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_ylim(len(names) - 0.4, -0.9)
    ax.set_xlabel("AUC-PR（2 折均值；虚线为默认配置）", fontsize=8)
    ax.grid(axis="x", alpha=0.22, lw=0.5)
    ax.set_axisbelow(True)
    ax.invert_yaxis()
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax = axes[1]
    OFF = {"base": (6, 1, "left"), "T100": (-6, -7, "right"), "T500": (5, 4, "left"),
           "linear": (8, 7, "left"), "no_ema": (6, -3, "left"), "steps_4k": (6, -4, "left"),
           "steps_16k": (6, -1, "left"), "small_net": (-6, 3, "right")}
    for m in names:
        ax.scatter(agg["q_mmd_mean"][m], agg["ap_mean"][m], s=26, lw=0,
                   color="#c1121f" if m == "base" else "#1f6fb2", alpha=0.85)
        dx, dy, ha = OFF.get(m, (4, 3, "left"))
        ax.annotate(ABL_LABEL[m], (agg["q_mmd_mean"][m], agg["ap_mean"][m]),
                    textcoords="offset points", xytext=(dx, dy), ha=ha,
                    fontsize=6.2, color="#444")
    ax.set_xlabel("MMD²（生成质量，越小越好）", fontsize=8)
    ax.set_ylabel("AUC-PR", fontsize=8)
    ax.grid(alpha=0.2, lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_ablation.png", bbox_inches="tight")
    plt.close(fig)
    return agg.round(4).to_dict()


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
