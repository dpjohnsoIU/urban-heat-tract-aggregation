"""
Figure 1 (single-tract zoom) - the anchor figure.

Selects the highest-population tract classified in a low/middle quintile by its
naive mean LST but containing top-quintile blocks with a >=4C gap (the textbook
hidden-population tract). Renders a TIGHT single-tract zoom (focal tract + thin
margin) as three matched-extent panels:

  (a) block-level LST estimate
  (b) tract-mean LST (standard method, flat within the tract)
  (c) block share minority (%)

Panels a and b share an LST color scale. All three share the same extent.
Unpopulated blocks (NaN minority) render light gray, not white.

Output filename carries the metro GEOID: fig1_mechanism_<GEOID>.png/.pdf

Usage:  python figures/fig1_mechanism.py 40060   # Richmond
        python figures/fig1_mechanism.py 31140   # Louisville
"""
import os
import sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib.pyplot as plt

# Colormaps. LST is forced to a predictable cool(blue)->hot(red) ramp that is
# identical on every install (matplotlib RdYlBu_r). Minority uses a green ramp.
import matplotlib.cm as _mcm
LST_CMAP = _mcm.get_cmap("inferno")    # perceptually uniform; brightness rises with temp -> legible in greyscale
MIN_CMAP = _mcm.get_cmap("cividis")    # perceptually uniform, monotonic luminance: legible in greyscale and colour-vision-safe
print("LST cmap:", getattr(LST_CMAP, "name", LST_CMAP),
      "| MIN cmap:", getattr(MIN_CMAP, "name", MIN_CMAP))

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import load_config

cfg = load_config()
NQ = cfg["study"].get("n_quantiles", 5)
GEOID = sys.argv[1] if len(sys.argv) > 1 else "40060"
slug = f"cbsa_{GEOID}"
D = cfg["paths"]["data"]


def wq_edges(v, w, nq):
    v = np.asarray(v, float); w = np.asarray(w, float)
    ok = ~np.isnan(v) & (w > 0); v, w = v[ok], w[ok]
    o = np.argsort(v); v, w = v[o], w[o]
    c = np.cumsum(w); c = c / c[-1]
    return [float(np.interp((i + 1) / nq, c, v)) for i in range(nq - 1)]


blocks = gpd.read_file(os.path.join(D, f"{slug}_blocks.gpkg")).to_crs(5070)
tracts = gpd.read_file(os.path.join(D, f"{slug}_tracts.gpkg")).to_crs(5070)
bl = pd.read_parquet(os.path.join(D, f"{slug}_block_lst.parquet"))
tl = pd.read_parquet(os.path.join(D, f"{slug}_tract_lst.parquet"))

bk = "GEOID20" if "GEOID20" in blocks.columns else "GEOID"
tk = "GEOID" if "GEOID" in tracts.columns else "GEOID20"
race_cols = [c for c in ["poc", "race_total"] if c in bl.columns]
blocks = blocks.merge(bl[["block_geoid", "lst"] + race_cols],
                      left_on=bk, right_on="block_geoid", how="left")
tracts = tracts.merge(tl[["tract_geoid", "lst_naive"]], left_on=tk,
                      right_on="tract_geoid", how="left")
if "tract_geoid" not in blocks.columns:
    blocks["tract_geoid"] = blocks[bk].str[:11]
blocks = blocks.dropna(subset=["lst"])

if "poc" in blocks.columns and "race_total" in blocks.columns:
    blocks["pct_min"] = 100 * blocks["poc"] / blocks["race_total"].replace(0, np.nan)
else:
    blocks["pct_min"] = np.nan

edges = wq_edges(blocks["lst"], blocks["pop"], NQ)
blocks["bq"] = np.digitize(blocks["lst"], edges) + 1
tracts["tq"] = np.digitize(tracts["lst_naive"], edges) + 1
blocks = blocks.merge(tracts[["tract_geoid", "lst_naive", "tq"]].drop_duplicates("tract_geoid"),
                      on="tract_geoid", how="left")
blocks["gap"] = blocks["lst"] - blocks["lst_naive"]

# candidate focal tracts: classified Q<=3 but containing Q5 blocks with >=4C gap.
# Rank by a combined score that favors (a) high hidden population, (b) high
# minority share among the hidden blocks, (c) low share of unpopulated blocks
# (so the panel is not dominated by gray/water). Optional CLI arg 2 = rank index
# to step through candidates; arg 3 = "list" to print the top candidates.
hot_hidden = blocks[(blocks["bq"] == NQ) & (blocks["tq"] <= 3) & (blocks["gap"] >= 4)]
if hot_hidden.empty:
    raise SystemExit("no qualifying focal tract; loosen criteria")

grp = blocks.groupby("tract_geoid")
cand = pd.DataFrame({
    "hidden_pop": hot_hidden.groupby("tract_geoid")["pop"].sum(),
})
# minority share of the hidden (hot) blocks in each tract
hh = hot_hidden.groupby("tract_geoid").apply(
    lambda d: 100 * d["poc"].sum() / max(d["race_total"].sum(), 1))
cand["hidden_minority_pct"] = hh
# share of tract blocks that are populated (not gray)
pop_frac = grp.apply(lambda d: (d["pop"] > 0).mean() * 100)
cand["pct_populated"] = pop_frac
cand = cand.dropna(subset=["hidden_pop"])
cand = cand[cand["hidden_pop"] >= 200]  # require a real hidden population

# normalized 0-1 score: minority and populated-fraction weighted, hidden pop as a floor
def nrm(x):
    return (x - x.min()) / (x.max() - x.min() + 1e-9)
cand["score"] = (0.5 * nrm(cand["hidden_minority_pct"])
                 + 0.3 * nrm(cand["pct_populated"])
                 + 0.2 * nrm(cand["hidden_pop"]))
cand = cand.sort_values("score", ascending=False)

if len(sys.argv) > 3 and sys.argv[3] == "list":
    print(cand.head(15).to_string())
    raise SystemExit(0)

rank = int(sys.argv[2]) if len(sys.argv) > 2 else 0
focal = cand.index[rank]
ftq = int(tracts.loc[tracts["tract_geoid"] == focal, "tq"].iloc[0])
fmean = float(tracts.loc[tracts["tract_geoid"] == focal, "lst_naive"].iloc[0])
fblocks = blocks[blocks["tract_geoid"] == focal]
print(f"focal tract {focal}: tract Q{ftq}, mean {fmean:.1f}C, "
      f"blocks {fblocks['lst'].min():.1f}-{fblocks['lst'].max():.1f}C, "
      f"hidden(Q5,gap>=4) pop = {int(cand.loc[focal, 'hidden_pop']):,}, "
      f"tract minority {100*fblocks['poc'].sum()/max(fblocks['race_total'].sum(),1):.0f}%")

# show focal tract in full colour, surroundings in gray for context.
fgeom = tracts.loc[tracts["tract_geoid"] == focal]
focal_blocks = blocks[blocks["tract_geoid"] == focal].copy()  # coloured layer
minx, miny, maxx, maxy = fgeom.total_bounds
padx = 0.18 * (maxx - minx); pady = 0.18 * (maxy - miny)  # margin of context
bb = (minx - padx, miny - pady, maxx + padx, maxy + pady)
# context layer = all blocks in the padded window (drawn gray underneath)
ctx_blocks = blocks.cx[bb[0]:bb[2], bb[1]:bb[3]]
ctx_tracts = tracts.cx[bb[0]:bb[2], bb[1]:bb[3]]
zb = focal_blocks       # colour layer for panels a, c
ztr = fgeom.copy()      # focal tract for panel b

from mpl_toolkits.axes_grid1 import make_axes_locatable

fig = plt.figure(figsize=(14, 6.2), constrained_layout=True)
fig.get_layout_engine().set(w_pad=0.05, h_pad=0.05, hspace=0.02, wspace=0.02)
gs = fig.add_gridspec(2, 3, height_ratios=[6, 1.4])
axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
ax_loc = fig.add_subplot(gs[1, 0])   # locator strip under panel a
vmin = np.nanpercentile(zb["lst"], 2)
vmax = np.nanpercentile(zb["lst"], 98)
lst_norm = plt.Normalize(vmin, vmax)
min_norm = plt.Normalize(0, 100)

def add_cbar(ax, mappable, label):
    div = make_axes_locatable(ax)
    cax = div.append_axes("right", size="4%", pad=0.05)
    cb = fig.colorbar(mappable, cax=cax)
    cb.set_label(label, fontsize=8)
    cb.ax.tick_params(labelsize=7)


def add_scalebar(ax):
    """Greyscale-safe scale bar in the axis's projected metres (EPSG:5070)."""
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    w = x1 - x0; h = y1 - y0
    target = 0.25 * w
    p = 10 ** np.floor(np.log10(target))
    L = next((m * p for m in (1, 2, 5, 10) if m * p >= target), 10 * p)
    xs = x0 + 0.07 * w; ys = y0 + 0.09 * h
    ax.plot([xs, xs + L], [ys, ys], color="white", lw=4.5, solid_capstyle="butt", zorder=5)
    ax.plot([xs, xs + L], [ys, ys], color="black", lw=2.2, solid_capstyle="butt", zorder=6)
    tick = 0.02 * h
    for xx in (xs, xs + L):
        ax.plot([xx, xx], [ys - tick, ys + tick], color="black", lw=2.2, zorder=6)
    ax.text(xs + L / 2, ys + 0.035 * h, f"{L/1000:g} km", ha="center", va="bottom",
            fontsize=8, color="black", zorder=7,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.8, pad=1.2))

CTX_ALPHA = 0.30  # surrounding blocks shown in true colour but dimmed

# (a) block LST: dimmed context in real colours, focal blocks at full saturation
ctx_blocks.plot(column="lst", cmap=LST_CMAP, norm=lst_norm, ax=axes[0],
                alpha=CTX_ALPHA, linewidth=0, zorder=1)
zb.plot(column="lst", cmap=LST_CMAP, norm=lst_norm, ax=axes[0], linewidth=0.1,
        edgecolor="0.5", zorder=2)
axes[0].set_title("a  Block-level LST estimate", fontsize=10, loc="left")
add_cbar(axes[0], plt.cm.ScalarMappable(cmap=LST_CMAP, norm=lst_norm), "LST (°C)")

# (b) tract-mean LST: dimmed surrounding tracts, focal tract flat at its mean (full)
ctx_tracts.plot(column="lst_naive", cmap=LST_CMAP, norm=lst_norm, ax=axes[1],
                alpha=CTX_ALPHA, linewidth=0.2, edgecolor="white", zorder=1)
ztr.plot(column="lst_naive", cmap=LST_CMAP, norm=lst_norm, ax=axes[1], linewidth=0.6,
         edgecolor="white", zorder=2)
axes[1].set_title("b  Tract-mean LST (standard method)", fontsize=10, loc="left")
add_cbar(axes[1], plt.cm.ScalarMappable(cmap=LST_CMAP, norm=lst_norm), "LST (°C)")

# (c) block % minority: dimmed context, focal blocks at full saturation
ctx_blocks.plot(column="pct_min", cmap=MIN_CMAP, norm=min_norm, ax=axes[2],
                alpha=CTX_ALPHA, linewidth=0, zorder=1, missing_kwds={"color": "0.80"})
zb.plot(column="pct_min", cmap=MIN_CMAP, norm=min_norm, ax=axes[2], linewidth=0.1,
        edgecolor="0.5", zorder=2, missing_kwds={"color": "0.80"})
axes[2].set_title("c  Block share minority (%)", fontsize=10, loc="left")
add_cbar(axes[2], plt.cm.ScalarMappable(cmap=MIN_CMAP, norm=min_norm), "% minority")

for ax in axes:
    fgeom.boundary.plot(ax=ax, color="white", linewidth=2.8, zorder=3)
    fgeom.boundary.plot(ax=ax, color="black", linewidth=1.3, zorder=4)
    ax.set_xlim(bb[0], bb[2]); ax.set_ylim(bb[1], bb[3])
    ax.set_facecolor("0.80")
    ax.set_xticks([]); ax.set_yticks([])
    for _sp in ax.spines.values():
        _sp.set_visible(False)
add_scalebar(axes[0])

# locator strip (bottom-left), its own axes so it never overlaps the maps
county_fips = focal[:5]
county_tr = tracts[tracts["tract_geoid"].str[:5] == county_fips]
loc = county_tr if len(county_tr) > 3 else tracts
loc.boundary.plot(ax=ax_loc, color="0.6", linewidth=0.25, zorder=1)
loc.dissolve().boundary.plot(ax=ax_loc, color="0.2", linewidth=0.5, zorder=2)
ctr = fgeom.geometry.iloc[0].centroid
ax_loc.plot(ctr.x, ctr.y, marker="o", markersize=6, zorder=3,
            markerfacecolor="white", markeredgecolor="black", markeredgewidth=1.0)
ax_loc.set_aspect("equal")
ax_loc.set_xticks([]); ax_loc.set_yticks([])
ax_loc.set_title("focal tract within county", fontsize=7, pad=2, loc="left")
for sp in ax_loc.spines.values():
    sp.set_edgecolor("0.4"); sp.set_linewidth(0.5)

# state-level locator: full metro footprint across the states it spans (bottom-centre)
ax_state = fig.add_subplot(gs[1, 1])
try:
    from pygris import states
    from shapely.geometry import box
    st = states(cb=True, resolution="20m", year=cfg["census"]["tiger_year"], cache=True).to_crs(5070)
    metro = tracts.dissolve()
    spanned = set(blocks["tract_geoid"].str[:2])            # state FIPS the metro covers
    sel = st[st["STATEFP"].isin(spanned)]
    if sel.empty:                                           # fallback: states intersecting the footprint
        sel = st[st.intersects(metro.geometry.iloc[0])]
    sel.boundary.plot(ax=ax_state, color="0.4", linewidth=0.6, zorder=1)
    metro.plot(ax=ax_state, facecolor="0.25", edgecolor="black", linewidth=0.5, zorder=3)
    # highlight the focal tract's county within the CBSA footprint (white-cored, black-cased: reads on the dark fill and in greyscale)
    county = tracts[tracts["tract_geoid"].str[:5] == focal[:5]].dissolve()
    county.boundary.plot(ax=ax_state, color="black", linewidth=2.4, zorder=4)
    county.boundary.plot(ax=ax_state, color="white", linewidth=1.1, zorder=5)
    # frame on the metro with enough margin to show the surrounding state lines / junction
    mnx, mny, mxx, mxy = metro.total_bounds
    cx = 0.5 * (mnx + mxx); cy = 0.5 * (mny + mxy)
    half = 0.5 * max(mxx - mnx, mxy - mny) * 2.6
    ax_state.set_xlim(cx - half, cx + half); ax_state.set_ylim(cy - half, cy + half)
    ax_state.set_aspect("equal")
    # label each spanned state at the centroid of its visible portion
    view = box(cx - half, cy - half, cx + half, cy + half)
    for _, row in sel.iterrows():
        vis = row.geometry.intersection(view)
        if not vis.is_empty:
            c = vis.centroid
            ax_state.annotate(row["STUSPS"], (c.x, c.y), fontsize=7, color="0.35",
                              ha="center", va="center", zorder=2)
    abbrevs = "/".join(sorted(sel["STUSPS"]))
    ax_state.set_title(f"CBSA footprint ({abbrevs})", fontsize=7, pad=2, loc="left")
    ax_state.set_xticks([]); ax_state.set_yticks([])
    for sp in ax_state.spines.values():
        sp.set_edgecolor("0.4"); sp.set_linewidth(0.5)
except Exception as e:
    print("state inset unavailable:", str(e)[:60])
    ax_state.set_visible(False)


fig.suptitle(f"Hidden heat exposure within census tract {focal} "
             f"(tract classified Q{ftq} of {NQ})", fontsize=11)
out = os.path.join(os.path.dirname(__file__), f"fig1_mechanism_{GEOID}")
fig.savefig(out + ".png", dpi=300)
fig.savefig(out + ".pdf")
print(f"wrote fig1_mechanism_{GEOID}.png/.pdf")
