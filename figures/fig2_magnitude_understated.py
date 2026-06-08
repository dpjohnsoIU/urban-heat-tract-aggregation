"""
Figure 2 - magnitude. Per-metro >=2C-missed population as % of metro population,
sorted, with the >=4C tier overlaid. Reads outputs/pooled_57.csv.
Excludes San Juan (41980) and Honolulu (46520) -> 54 CONUS metros.

Usage:  python figures/fig2_magnitude.py
Output: figures/fig2_magnitude.png  (+ .pdf)
"""
import os
import sys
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
df["short"] = df["city"].str.split(",").str[0].str.split("-").str[0]
df = df.sort_values("miss2_pct", ascending=True)

fig, ax = plt.subplots(figsize=(7.0, 11.0))
y = range(len(df))
ax.barh(y, df["miss2_pct"], color="#c0392b", height=0.7, label="≥2 °C understated", zorder=3)
ax.barh(y, df["miss4_pct"], color="#7b241c", height=0.7, label="≥4 °C understated", zorder=4)
ax.set_yticks(list(y))
ax.set_yticklabels(df["short"], fontsize=7)
ax.set_xlabel("Population in blocks hotter than their tract class (% of metro)", fontsize=9)
ax.xaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.grid(axis="x", color="0.85", lw=0.5, zorder=0)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("Heat exposure understated by census-tract averaging,\n54 largest U.S. metropolitan areas",
             fontsize=10, loc="left")
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), "fig2_magnitude.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(os.path.dirname(__file__), "fig2_magnitude.pdf"), bbox_inches="tight")
print("wrote fig2_magnitude.png/.pdf")
