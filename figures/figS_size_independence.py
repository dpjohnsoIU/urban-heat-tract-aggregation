"""
Figure S4 - the result does not depend on metropolitan size.

Defends the >=1,000,000-population CBSA threshold: if the understatement or the
disparity grew with metro size, the finding could be a big-metro artifact and
would not generalize below the threshold. Both are flat-to-negative against
population, so the threshold is not driving the result.

(a) understated share (top-quintile understated population / metro population)
    vs metropolitan population, log x.
(b) per-group hidden-rate ratio vs metropolitan population, log x.
A dashed line marks the 1,000,000 inclusion floor; correlations are computed live.

Reads outputs/overstatement_per_metro.csv (pop, topquint_under_pop) and
outputs/delta_hot_per_metro.csv (hidden_ratio). Excludes San Juan + Honolulu.

Usage:  python figures/figS_size_independence.py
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

DROP = {"41980", "46520"}
ov = pd.read_csv(os.path.join(OUT, "overstatement_per_metro.csv"), dtype={"code": str})
dh = pd.read_csv(os.path.join(OUT, "delta_hot_per_metro.csv"), dtype={"code": str})
d = ov.merge(dh[["code", "hidden_ratio"]], on="code", how="left")
d = d[~d["code"].isin(DROP)].copy()
d["popM"] = d["pop"] / 1e6
d["under_share"] = 100 * d["topquint_under_pop"] / d["pop"]
lx = np.log10(d["pop"].values)


def panel(ax, y, ylabel, title, parity=None):
    ax.scatter(d["popM"], y, s=28, color="#444444", edgecolor="white", lw=0.4, zorder=3)
    m = np.isfinite(y)
    b = np.polyfit(lx[m], np.asarray(y)[m], 1)
    xs = np.linspace(lx[m].min(), lx[m].max(), 50)
    ax.plot(10 ** xs / 1e6, np.polyval(b, xs), color="#c0392b", lw=1.4, zorder=4)
    r = np.corrcoef(lx[m], np.asarray(y)[m])[0, 1]
    ax.set_xscale("log")
    ax.axvline(1.0, color="0.6", ls="--", lw=0.9, zorder=1)
    if parity is not None:
        ax.axhline(parity, color="0.6", ls=":", lw=0.9, zorder=1)
    ax.set_xlabel("Metropolitan population (millions, log scale)", fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.set_title(f"{title}  ($r = {r:+.2f}$)", fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
panel(axes[0], d["under_share"].values, "Understated share (% of metro)",
      "a  Magnitude vs size")
panel(axes[1], d["hidden_ratio"].values, "Hidden-rate ratio (non-white / white)",
      "b  Disparity vs size", parity=1.0)

fig.tight_layout()
here = os.path.dirname(os.path.abspath(__file__))
fig.savefig(os.path.join(here, "figS_size_independence.png"), dpi=300, bbox_inches="tight")
fig.savefig(os.path.join(here, "figS_size_independence.pdf"), bbox_inches="tight")
rs = np.corrcoef(lx, d["under_share"])[0, 1]
print(f"wrote figS_size_independence.pdf ({len(d)} metros; "
      f"corr(under_share, log pop) = {rs:+.2f})")
