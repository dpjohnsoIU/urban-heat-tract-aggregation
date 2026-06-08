"""
Figure 4 - equity (single-panel per-group rate scatter).

Each point is one of the 54 metros:
  x = white understated rate     (share of white residents hidden by tract averaging)
  y = non-white understated rate (share of non-white residents hidden)
The dashed 1:1 line marks parity; points above it (red) are metros where minority
residents are understated more often than white residents. The vertical distance
from the line is the per-group rate ratio (y / x) reported throughout the paper.
The geography of that ratio is Figure 5.

Reads outputs/delta_hot_per_metro.csv (hidden_nw, hidden_wh as within-group fractions)
and, for a few labels, pooled_57.csv. Excludes San Juan + Honolulu.

Usage:  python figures/fig4_equity.py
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
out = cfg["paths"]["outputs"]

d = pd.read_csv(os.path.join(out, "delta_hot_per_metro.csv"), dtype={"code": str})
d = d[~d["code"].isin(DROP)].dropna(subset=["hidden_nw", "hidden_wh"]).copy()

# optional metro labels from pooled_57.csv (purely cosmetic)
try:
    p = pd.read_csv(os.path.join(out, "pooled_57.csv"), dtype={"cbsa_geoid": str})
    p["short"] = p["city"].str.split(",").str[0].str.split("-").str[0]
    d = d.merge(p[["cbsa_geoid", "short"]], left_on="code", right_on="cbsa_geoid", how="left")
except Exception as e:
    print("labels unavailable:", str(e)[:60])
    d["short"] = d["code"]

x = 100.0 * d["hidden_wh"].values      # white understated rate (%)
y = 100.0 * d["hidden_nw"].values      # non-white understated rate (%)
above = y >= x

fig, ax = plt.subplots(figsize=(5.6, 5.6))
ax.scatter(x[above], y[above], s=36, color="#c0392b", edgecolor="white", lw=0.5,
           zorder=3, label="minority understated more often")
ax.scatter(x[~above], y[~above], s=36, color="#2c7fb8", edgecolor="white", lw=0.5,
           zorder=3, label="white understated more often")

hi = float(np.nanmax([x.max(), y.max()])) * 1.08
lim = [0, hi]
ax.plot(lim, lim, color="0.4", lw=1.1, ls="--", zorder=2)
ax.text(hi * 0.97, hi * 0.92, "1:1", fontsize=8, color="0.4", ha="right")
ax.set_xlim(lim)
ax.set_ylim(lim)
ax.set_aspect("equal")
ax.set_xlabel("White residents understated (%)", fontsize=9)
ax.set_ylabel("Non-white residents understated (%)", fontsize=9)
ax.legend(fontsize=7.5, frameon=False, loc="lower right")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

LABEL = {"32820", "39300", "14460", "38300", "40140", "41740", "37980", "31140"}
for _, r in d[d["code"].isin(LABEL)].iterrows():
    ax.annotate(r["short"], (100.0 * r["hidden_wh"], 100.0 * r["hidden_nw"]),
                fontsize=7, xytext=(4, 2), textcoords="offset points", color="0.2")

fig.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(here, "fig4_equity.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(here, "fig4_equity.pdf"), bbox_inches="tight")
print(f"wrote fig4_equity.png/.pdf  ({len(d)} metros, {int(above.sum())} above 1:1 line, "
      f"median rate ratio {np.nanmedian(d['hidden_ratio']):.2f})")
