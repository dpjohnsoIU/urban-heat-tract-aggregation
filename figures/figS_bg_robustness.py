"""
Figure S2 - block-group robustness (rate-ratio version).

(a) Pooled understated population at >=2 C and >=4 C, tract vs block group.
(b) Per-metro hidden-rate ratio (non-white understated rate / white understated rate),
    tract vs block group, with the 1:1 line.

Reads outputs/tract_vs_bg_compare.csv (written by tract_vs_bg_compare.py), so it is
consistent with the block-group numbers reported in the manuscript and Table S3.

Usage:  python figures/figS_bg_robustness.py
"""
import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
try:
    from common import load_config
    OUT = load_config()["paths"]["outputs"]
except Exception:
    OUT = "outputs"

d = pd.read_csv(os.path.join(OUT, "tract_vs_bg_compare.csv"))

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))

# ---- panel a: pooled understated population, tract vs block group ----
ax = axes[0]
pairs = [(d["t2"].sum() / 1e6, d["g2"].sum() / 1e6),
         (d["t4"].sum() / 1e6, d["g4"].sum() / 1e6)]
x = np.arange(2)
w = 0.38
ax.bar(x - w / 2, [p[0] for p in pairs], w, label="Tract", color="#777777")
ax.bar(x + w / 2, [p[1] for p in pairs], w, label="Block group", color="#2c7fb8")
for i, (t, g) in enumerate(pairs):
    if t > 0:
        ax.text(i + w / 2, g, f"{100 * g / t:.0f}%", ha="center", va="bottom",
                fontsize=8, color="#2c7fb8")
ax.set_xticks(x)
ax.set_xticklabels([r"$\geq$2 $\degree$C", r"$\geq$4 $\degree$C"])
ax.set_ylabel("Understated population (millions)", fontsize=9)
ax.set_title("a  Understated population by scale", fontsize=10, loc="left")
ax.legend(fontsize=8, frameon=False)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

# ---- panel b: per-metro hidden-rate ratio, tract vs block group ----
ax = axes[1]
m = d.dropna(subset=["t_rr", "g_rr"])
ax.scatter(m["t_rr"], m["g_rr"], s=30, color="#c0392b", edgecolor="white", lw=0.4, zorder=3)
lo = min(float(m["t_rr"].min()), float(m["g_rr"].min()), 0.7)
hi = max(float(m["t_rr"].max()), float(m["g_rr"].max())) * 1.04
ax.plot([lo, hi], [lo, hi], "--", color="0.4", lw=1.0, zorder=2)
ax.set_xlim(lo, hi)
ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.set_xlabel("Tract hidden-rate ratio", fontsize=9)
ax.set_ylabel("Block-group hidden-rate ratio", fontsize=9)
r = float(np.corrcoef(m["t_rr"], m["g_rr"])[0, 1])
ax.set_title(f"b  Per-metro disparity preserved ($r = {r:.2f}$)", fontsize=10, loc="left")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)

fig.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(here, "figS_bg_robustness.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(here, "figS_bg_robustness.pdf"), bbox_inches="tight")
print(f"wrote figS_bg_robustness.pdf ({len(m)} metros; tract median {m['t_rr'].median():.2f}, "
      f"block-group median {m['g_rr'].median():.2f}, r = {r:.2f})")
