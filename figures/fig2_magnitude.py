"""
Figure 2 - magnitude. Per-metro understated population as % of metro population,
both tiers (>=2C and >=4C), with absolute counts annotated at each bar end.
Sorted high to low. Reads outputs/pooled_57.csv. Excludes San Juan (41980)
and Honolulu (46520) -> 54 CONUS metros.

Usage:  python figures/fig2_magnitude.py
Output: figures/fig2_magnitude.png/.pdf
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import load_config

DROP = {"41980", "46520"}
cfg = load_config()
df = pd.read_csv(os.path.join(cfg["paths"]["outputs"], "pooled_57.csv"), dtype={"cbsa_geoid": str})
df = df[~df["cbsa_geoid"].isin(DROP)].copy()

df["miss2_pct"] = 100 * df["missed_top_gap_gt_2p0_pop"] / df["total_pop"]
df["miss4_pct"] = 100 * df["missed_top_gap_gt_4p0_pop"] / df["total_pop"]
df["miss2_n"] = df["missed_top_gap_gt_2p0_pop"]
df["short"] = df["city"].str.split(",").str[0].str.split("-").str[0]
df = df.sort_values("miss2_pct", ascending=True)

# pooled reference
pooled_pct = 100 * df["missed_top_gap_gt_2p0_pop"].sum() / df["total_pop"].sum()
total_n = df["missed_top_gap_gt_2p0_pop"].sum()


def fmt_n(n):
    n = int(n)
    if n >= 1_000_000:
        return f"{n/1e6:.1f}M"
    if n >= 1_000:
        return f"{n/1e3:.0f}k"
    return str(n)


# colors from the warm end of the LST palette for visual consistency with Fig 1
C2 = "#d6604d"   # >=2C tier (warm red)
C4 = "#7f1d1d"   # >=4C tier (deep red, severe)

fig, ax = plt.subplots(figsize=(7.2, 11.5))
y = np.arange(len(df))
ax.barh(y, df["miss2_pct"], color=C2, height=0.74, label="\u2265 2 \u00b0C understated", zorder=3)
ax.barh(y, df["miss4_pct"], color=C4, height=0.74, label="\u2265 4 \u00b0C understated", zorder=4)

# annotate absolute count at the end of each >=2C bar
xmax = df["miss2_pct"].max()
for yi, (_, r) in zip(y, df.iterrows()):
    ax.text(r["miss2_pct"] + xmax * 0.012, yi, fmt_n(r["miss2_n"]),
            va="center", ha="left", fontsize=6.2, color="0.25")

# pooled-average reference line
ax.axvline(pooled_pct, color="0.45", lw=1.0, ls="--", zorder=5)
ax.text(pooled_pct, len(df) + 0.4, f"pooled {pooled_pct:.1f}%",
        fontsize=7, color="0.35", ha="center")

ax.set_yticks(y)
ax.set_yticklabels(df["short"], fontsize=7)
ax.set_ylim(-0.7, len(df) + 1.2)
ax.set_xlabel("Population in blocks hotter than their tract class (% of metro)", fontsize=9)
ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
ax.set_xlim(0, xmax * 1.16)   # headroom for count labels
ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.grid(axis="x", color="0.88", lw=0.5, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title(f"Heat exposure understated by census-tract averaging\n"
             f"54 largest U.S. metros; {fmt_n(total_n)} people understated \u2265 2 \u00b0C",
             fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), "fig2_magnitude.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(os.path.dirname(__file__), "fig2_magnitude.pdf"), bbox_inches="tight")
print(f"wrote fig2_magnitude.png/.pdf  (pooled {pooled_pct:.1f}%, total {fmt_n(total_n)})")
