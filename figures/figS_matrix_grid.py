"""
Supplementary figure - small-multiple of the block-quintile x tract-quintile
cross-tab for ALL metros, showing the misclassification pattern is universal.

Each panel is one metro's row-normalized NQ x NQ matrix (same construction as
the pooled matrix). Panels sorted by >=2C miss rate (descending) so the gradient
from high- to low-misclassification metros reads across the grid. Below-diagonal
cells (block hotter class than tract = hidden) are outlined.

Excludes San Juan (41980) and Honolulu (46520).

Usage:  python figures/figS_matrix_grid.py
Output: figures/figS_matrix_grid.png/.pdf
"""
import os
import sys
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import load_config

DROP = {"41980", "46520"}
cfg = load_config()
NQ = cfg["study"].get("n_quantiles", 5)
D = cfg["paths"]["data"]

# order metros by miss2 rate from the pooled csv
pooled = pd.read_csv(os.path.join(cfg["paths"]["outputs"], "pooled_57.csv"), dtype={"cbsa_geoid": str})
pooled = pooled[~pooled["cbsa_geoid"].isin(DROP)].copy()
pooled["miss2_pct"] = 100 * pooled["missed_top_gap_gt_2p0_pop"] / pooled["total_pop"]
pooled["short"] = pooled["city"].str.split(",").str[0].str.split("-").str[0]
order = pooled.sort_values("miss2_pct", ascending=False)[["cbsa_geoid", "short", "miss2_pct"]]

n = len(order)
ncol = 6
nrow = math.ceil(n / ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 2.1, nrow * 2.1))
axes = axes.flatten()

vmax = 0.8  # shared scale across panels (row-fraction)
for i, (_, r) in enumerate(order.iterrows()):
    ax = axes[i]
    f = os.path.join(D, f"cbsa_{r['cbsa_geoid']}_crosstab.parquet")
    if not os.path.exists(f):
        ax.set_axis_off(); continue
    mat = pd.read_parquet(f).values.astype(float)
    frac = mat / mat.sum(axis=1, keepdims=True)
    ax.imshow(frac, cmap="magma", origin="lower", vmin=0, vmax=vmax, aspect="equal")
    for a in range(NQ):
        for b in range(NQ):
            if a > b:
                ax.add_patch(Rectangle((b - 0.5, a - 0.5), 1, 1, fill=False,
                                       edgecolor="#39FF14", lw=0.4))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(f"{r['short']}  {r['miss2_pct']:.1f}%", fontsize=6.5, pad=2)

for j in range(n, len(axes)):
    axes[j].set_axis_off()

fig.suptitle("Block-quintile (rows) by tract-quintile (columns), row-normalized, "
             "all 54 metros, sorted by understatement rate",
             fontsize=10, y=1.005)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(__file__), "figS_matrix_grid.png"), dpi=220, bbox_inches="tight")
fig.savefig(os.path.join(os.path.dirname(__file__), "figS_matrix_grid.pdf"), bbox_inches="tight")
print(f"wrote figS_matrix_grid.png/.pdf  ({n} metros)")
