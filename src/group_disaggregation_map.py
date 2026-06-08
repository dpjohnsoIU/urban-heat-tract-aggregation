r"""
group_disaggregation_map.py - Supplementary Figure S1 (map version).

Same per-metro computation as the chart version: for each of the 54 metros,
the disparity ratio of the >=2 C top-quintile understated population for each
group (NH Black, Hispanic, NH Asian). Plots each metro at its CBSA centroid on
a CONUS map, colored by its leading group; metros with no group above parity are
drawn gray. Marker size scales with the leading group's disparity.

Geographies come from pygris (CBSA centroids + state outlines), the same source
as stage 1, so no new data files are needed. Outputs:
  outputs/group_disparity_per_metro.csv
  outputs/figS_group_disaggregation_map.pdf  (drop into the Figure S1 slot)

    python src\group_disaggregation_map.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"
EXCLUDE = {"41980", "46520"}
GUARD = 2.0
K = 5
TIGER_YEAR = 2023
GROUPS = [("nh_black", "NH Black"), ("hispanic", "Hispanic"), ("nh_asian", "NH Asian")]
COLORS = {"nh_black": "#0072B2", "hispanic": "#E69F00", "nh_asian": "#009E73"}
NONCONUS = {"02", "15", "60", "66", "69", "72", "78"}   # AK HI + territories


def codes():
    out = []
    for f in glob.glob(os.path.join(DATA, "cbsa_*_block_lst.parquet")):
        m = re.search(r"cbsa_(\d+)_block_lst", os.path.basename(f))
        if m and m.group(1) not in EXCLUDE:
            out.append(m.group(1))
    return sorted(set(out))


def wq(v, w, q):
    v = np.asarray(v, float); w = np.asarray(w, float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0); v, w = v[m], w[m]
    o = np.argsort(v); v, w = v[o], w[o]
    cw = np.cumsum(w); cw = (cw - 0.5 * w) / w.sum()
    return np.interp(q, cw, v)


def klass(x, cuts):
    return np.searchsorted(cuts, np.asarray(x, float), side="right") + 1


def detect_lst(df, gcol):
    bad = {gcol, "pop", "n_pixels", "count"}
    best = bestmed = None
    for c in df.columns:
        if c in bad: continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5: continue
        med = s.median()
        if 0 < med < 60 and (best is None or abs(med - 30) < abs(bestmed - 30)):
            best, bestmed = c, med
    return best


def metro_row(code):
    bp = os.path.join(DATA, f"cbsa_{code}_block_lst.parquet")
    tp = os.path.join(DATA, f"cbsa_{code}_tract_lst.parquet")
    if not (os.path.exists(bp) and os.path.exists(tp)):
        return None
    b = pd.read_parquet(bp)
    b["block_geoid"] = b["block_geoid"].astype(str).str.zfill(15)
    b = b[np.isfinite(b["lst"]) & (b["pop"] >= 0)].copy()
    b["tract_geoid"] = b["block_geoid"].str[:11]
    t = pd.read_parquet(tp)
    tg = next((c for c in ["tract_geoid", "GEOID", "GEOID20", "geoid"] if c in t.columns), None)
    tl = detect_lst(t, tg)
    if tg is None or tl is None:
        return None
    t = t.rename(columns={tg: "tract_geoid", tl: "tract_lst"})
    t["tract_geoid"] = t["tract_geoid"].astype(str).str.zfill(11)
    b = b.merge(t[["tract_geoid", "tract_lst"]], on="tract_geoid", how="left")
    cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, K) / K)
    qb = klass(b["lst"].values, cuts); qt = klass(b["tract_lst"].values, cuts)
    delta = b["lst"].values - b["tract_lst"].values
    hidden = (qb == K) & (qt < K) & (delta >= GUARD)
    pop = b["pop"].values; Hp = pop[hidden].sum(); P = pop.sum()
    if Hp <= 0 or P <= 0:
        return None
    row = {"code": code, "metro_pop": P, "hidden_pop": Hp}
    # overall non-white (minority) disparity -- large, stable base
    nw = (b["poc"].clip(lower=0).values if "poc" in b
          else (b["race_total"] - b["nh_white"]).clip(lower=0).values)
    sh_nw_h = nw[hidden].sum() / Hp
    sh_nw_m = nw.sum() / P
    row["nonwhite_disp"] = (sh_nw_h / sh_nw_m) if sh_nw_m > 0 else np.nan
    for col, _ in GROUPS:
        g = b[col].clip(lower=0).values if col in b else np.zeros(len(b))
        # absolute understated headcount (basis for the leading group, common-denominator)
        row[col + "_under"] = g[hidden].sum()
        # group's own-share disparity, kept for the CSV/diagnostic only
        shh = g[hidden].sum() / Hp; shm = g.sum() / P
        row[col + "_disp"] = (shh / shm) if shm > 0 else np.nan
        row[col + "_metroshare"] = shm
    return row


def geocode(codes_list):
    """CBSA centroids and CONUS state outlines (EPSG:5070), from pygris."""
    import pygris
    cb = pygris.core_based_statistical_areas(year=TIGER_YEAR)
    col = "GEOID" if "GEOID" in cb.columns else "CBSAFP"
    cb = cb[cb[col].isin(codes_list)].to_crs(5070)
    cen = cb.geometry.centroid
    pts = {g: (x, y) for g, x, y in zip(cb[col], cen.x, cen.y)}
    st = pygris.states(year=TIGER_YEAR, cb=True)
    sf = "STATEFP" if "STATEFP" in st.columns else "GEOID"
    st = st[~st[sf].str[:2].isin(NONCONUS)].to_crs(5070)
    return pts, st


def main():
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.lines import Line2D
    except ImportError:
        sys.exit("matplotlib required: conda install matplotlib")

    rows = [r for r in (metro_row(c) for c in codes()) if r is not None]
    if not rows:
        sys.exit("No metros found in data/.")
    d = pd.DataFrame(rows)
    gcols = [c for c, _ in GROUPS]
    undercols = [c + "_under" for c in gcols]
    # leading group = plurality of the understated population (common-denominator choice)
    d["dominant"] = d[undercols].idxmax(axis=1).str.replace("_under", "", regex=False)
    # magnitude shown by marker = overall non-white disparity; parity = that ratio
    d["dom_val"] = d["nonwhite_disp"]
    d["above_parity"] = d["nonwhite_disp"] > 1.0
    os.makedirs("outputs", exist_ok=True)
    d.to_csv(os.path.join("outputs", "group_disparity_per_metro.csv"), index=False)
    print(f"{len(d)} metros. Leading group (plurality of the hidden population) "
          f"among metros where minorities are over-represented overall:")
    for c, lab in GROUPS:
        print(f"  {lab:10s}: {((d.dominant == c) & d.above_parity).sum()}")
    print(f"  below parity (non-white disparity <= 1): {(~d.above_parity).sum()}")
    print(f"  median non-white disparity: {d.nonwhite_disp.median():.3f}")

    try:
        pts, states = geocode(d["code"].tolist())
    except Exception as e:
        sys.exit(f"pygris geocoding failed ({e}). Ensure pygris has network access; "
                 f"the per-metro CSV was still written.")
    d["xy"] = d["code"].map(pts)
    miss = d["xy"].isna().sum()
    if miss:
        print(f"  (note: {miss} metros had no centroid match and are omitted from the map)")
    d = d[d["xy"].notna()].copy()
    d["x"] = d["xy"].map(lambda t: t[0]); d["y"] = d["xy"].map(lambda t: t[1])

    from matplotlib.patches import Wedge, Circle
    PIE = [("nh_black", "NH Black", "#0072B2"),
           ("hispanic", "Hispanic", "#E69F00"),
           ("nh_asian", "NH Asian", "#009E73"),
           ("other", "White & other", "#C9C9C9")]
    d["other_under"] = (d["hidden_pop"]
                        - d[[c + "_under" for c in gcols]].sum(axis=1)).clip(lower=0)
    popmax = float(d["hidden_pop"].max())
    RMAX = 150000.0  # metres (EPSG:5070) for the largest pie; area scales with population

    def radius(p):
        return RMAX * np.sqrt(max(float(p), 0.0) / popmax)

    fig, ax = plt.subplots(figsize=(9.5, 6.2))
    states.boundary.plot(ax=ax, color="0.80", linewidth=0.5)
    # draw larger pies first so smaller ones remain visible where metros overlap
    for _, r in d.sort_values("hidden_pop", ascending=False).iterrows():
        fr = [r["nh_black_under"], r["hispanic_under"], r["nh_asian_under"], r["other_under"]]
        tot = float(sum(fr))
        if tot <= 0:
            continue
        fr = [f / tot for f in fr]
        rad = radius(r["hidden_pop"]); theta = 90.0
        for f, (_, _, c) in zip(fr, PIE):
            if f <= 0:
                continue
            ax.add_patch(Wedge((r["x"], r["y"]), rad, theta, theta + 360 * f,
                               facecolor=c, edgecolor="white", lw=0.3, zorder=3))
            theta += 360 * f
    ax.set_axis_off(); ax.set_aspect("equal"); ax.autoscale_view()

    # group (slice) legend
    handles = [Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                      markeredgecolor="white", markersize=9, label=lab) for _, lab, c in PIE]
    leg = ax.legend(handles=handles, title="Group share of understated population",
                    loc="lower left", frameon=False, fontsize=8.5, title_fontsize=8.5)
    ax.add_artist(leg)

    # size legend: two reference circles sharing a baseline, in the lower-centre ocean
    def fmt(v):
        return f"{v/1e6:.1f}M" if v >= 1e6 else f"{v/1e3:.0f}k"
    x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
    bx = x0 + 0.42 * (x1 - x0); by = y0 + 0.06 * (y1 - y0)
    for val in (popmax, popmax / 4.0):
        rr = radius(val)
        ax.add_patch(Circle((bx, by + rr), rr, facecolor="none", edgecolor="0.45",
                            lw=0.7, zorder=4))
        ax.text(bx + radius(popmax) * 1.15, by + 2 * rr, fmt(val),
                va="center", ha="left", fontsize=8, color="0.3")
    ax.text(bx, by - radius(popmax) * 0.22, "total understated population",
            ha="center", fontsize=8, color="0.3")

    ax.set_title("Composition of the understated population by metropolitan area\n"
                 "(pie = group share of the hidden population; area $\\propto$ its total)",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("outputs", f"figS_group_disaggregation_map.{ext}"),
                    dpi=200, bbox_inches="tight")
    print("Wrote outputs/figS_group_disaggregation_map.pdf (+ .png) and the CSV.")


if __name__ == "__main__":
    main()
