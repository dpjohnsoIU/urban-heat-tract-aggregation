"""
Figure 3 - mechanism. Two panels, shared y-axis (understatement rate):
  (a) miss rate vs POPULATION-WEIGHTED within-tract LST SD  -> the correct
      predictor; the bias scales with the heterogeneity averaging destroys.
  (b) miss rate vs OVERALL block-LST SD -> the naive predictor; weak, because
      it conflates between-tract and within-tract variation.
The contrast is the argument: the causally-correct quantity predicts the bias,
the naive one does not.

Reads outputs/pooled_57.csv; recomputes pop-weighted within-tract SD from the
per-metro parquets if that column is absent. Excludes San Juan + Honolulu.

Usage:  python figures/fig3_mechanism.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import load_config

DROP = {"41980", "46520"}
cfg = load_config()
df = pd.read_csv(os.path.join(cfg["paths"]["outputs"], "pooled_57.csv"), dtype={"cbsa_geoid": str})
df = df[~df["cbsa_geoid"].isin(DROP)].copy()
df["miss2_pct"] = 100 * df["missed_top_gap_gt_2p0_pop"] / df["total_pop"]
df["short"] = df["city"].str.split(",").str[0].str.split("-").str[0]

# recompute pop-weighted within-tract SD if not already in the csv
if "popw_within_tract_sd" not in df.columns:
    vals = []
    for _, r in df.iterrows():
        slug = f"cbsa_{r['cbsa_geoid']}"
        tp = os.path.join(cfg["paths"]["data"], f"{slug}_tract_lst.parquet")
        bp = os.path.join(cfg["paths"]["data"], f"{slug}_block_lst.parquet")
        v = np.nan
        if os.path.exists(tp) and os.path.exists(bp):
            t = pd.read_parquet(tp); b = pd.read_parquet(bp)
            if "lst_var" in t.columns and "pop" in b.columns:
                tpop = b.groupby("tract_geoid")["pop"].sum().rename("tpop")
                tj = t.merge(tpop, on="tract_geoid", how="left").dropna(subset=["lst_var", "tpop"])
                if tj["tpop"].sum() > 0:
                    v = np.sqrt(np.average(tj["lst_var"], weights=tj["tpop"]))
        vals.append(v)
    df["popw_within_tract_sd"] = vals

# shared y-limits across both panels for a fair visual comparison
ypad = 0.5
ymin = max(0, df["miss2_pct"].min() - ypad)
ymax = df["miss2_pct"].max() + ypad


def lin_p(x, y):
    """slope, intercept, r, two-sided p-value for slope (no scipy dependency)."""
    n = len(x)
    b1, b0 = np.polyfit(x, y, 1)
    r = np.corrcoef(x, y)[0, 1]
    # t-stat for slope; p from a normal approx is fine at n=54, but use t dist if scipy present
    if n > 2 and abs(r) < 1:
        t = r * np.sqrt((n - 2) / (1 - r**2))
        try:
            from scipy import stats
            p = 2 * stats.t.sf(abs(t), n - 2)
        except Exception:
            # normal approximation fallback
            p = 2 * 0.5 * np.exp(-0.717 * abs(t) - 0.416 * t**2)
    else:
        p = np.nan
    return b1, b0, r, p


LABEL_METROS = {"32820", "39300", "14460", "38300", "40140", "41740"}  # Memphis, Providence, Boston, Pittsburgh, Riverside, San Diego


def panel(ax, xcol, xlabel, color, label_extremes=True):
    d = df.dropna(subset=[xcol, "miss2_pct"])
    x, y = d[xcol].values, d["miss2_pct"].values
    ax.scatter(x, y, s=30, color=color, edgecolor="white", lw=0.5, zorder=3)
    b1, b0, r, p = lin_p(x, y)
    xs = np.linspace(x.min(), x.max(), 100)
    ax.plot(xs, b0 + b1 * xs, color="0.2", lw=1.4, zorder=2)
    pstr = "p < 0.001" if (p is not None and p < 0.001) else f"p = {p:.3f}"
    ax.text(0.04, 0.96, f"$r^2$ = {r**2:.2f}\n{pstr}\nn = {len(d)}",
            transform=ax.transAxes, fontsize=9, va="top")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylim(ymin, ymax)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if label_extremes:
        for _, rr in d[d["cbsa_geoid"].isin(LABEL_METROS)].iterrows():
            ax.annotate(rr["short"], (rr[xcol], rr["miss2_pct"]), fontsize=7,
                        xytext=(4, 3), textcoords="offset points", color="0.2",
                        fontweight="medium")


fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
panel(axes[0], "popw_within_tract_sd",
      "Within-tract block-LST SD, population-weighted (\u00b0C)", "#c0392b")
axes[0].set_ylabel("Population understated \u2265 2 \u00b0C (% of metro)", fontsize=9)
axes[0].set_title("a  Within-tract heterogeneity predicts the bias", fontsize=10, loc="left")

if "heterogeneity_block_lst_sd" in df.columns:
    panel(axes[1], "heterogeneity_block_lst_sd",
          "Metro-wide block-LST SD (\u00b0C)", "#7f8c8d")
    axes[1].set_title("b  Metro-wide spread does not", fontsize=10, loc="left")

fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), "fig3_mechanism.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(os.path.dirname(__file__), "fig3_mechanism.pdf"), bbox_inches="tight")
print("wrote fig3_mechanism.png/.pdf")
