r"""
delta_hot.py - the absolute-heat-conditioned companion to delta_distribution.py.

The unconditioned version asks "is a person above their tract mean," at any
temperature, and so mixes in within-tract variation among cool tracts that is
irrelevant to heat exposure. This version conditions on the quantity the paper is
actually about: residents of the hottest blocks. Restricting to top-quintile-LST
blocks (the same population-weighted quintile used throughout), it reports, by group:
  - over-representation in the hottest blocks (group share of hot-block residents
    vs group share of the metro);
  - the population-weighted block-minus-tract delta among those hot blocks;
  - the understated rate (share of a group's hot-block residents whose tract sits in a
    lower quintile and whose block is >=2 C hotter, i.e. downgraded by tract averaging).
It also recomputes the headline non-white disparity ratio as an internal check.

Reads the same parquets. Outputs:
  outputs/delta_hot_per_metro.csv
  outputs/figS_delta_hot.pdf  (+ .png)

    python src\delta_hot.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"; EXCLUDE = {"41980", "46520"}; GUARD = 2.0; K = 5
BINS = np.arange(-8.0, 12.0001, 0.25); CENT = 0.5 * (BINS[:-1] + BINS[1:])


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
    bad = {gcol, "pop", "n_pixels", "count"}; best = bestmed = None
    for c in df.columns:
        if c in bad: continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5: continue
        med = s.median()
        if 0 < med < 60 and (best is None or abs(med - 30) < abs(bestmed - 30)):
            best, bestmed = c, med
    return best


def metro(code):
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
    b = b.merge(t[["tract_geoid", "tract_lst"]], on="tract_geoid", how="left").dropna(subset=["tract_lst"])
    cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, K) / K)
    qb = klass(b["lst"].values, cuts); qt = klass(b["tract_lst"].values, cuts)
    delta = (b["lst"] - b["tract_lst"]).values
    pop = b["pop"].values
    white = b["nh_white"].clip(lower=0).values if "nh_white" in b else np.zeros(len(b))
    nonwhite = (b["poc"].clip(lower=0).values if "poc" in b
                else (b["race_total"] - b["nh_white"]).clip(lower=0).values)
    hot = qb == K
    understated = hot & (qt < K) & (delta >= GUARD)
    return dict(delta=delta, pop=pop, white=white, nonwhite=nonwhite,
                hot=hot, understated=understated)


def main():
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("matplotlib required: conda install matplotlib")

    H = {"nonwhite": np.zeros(len(CENT)), "white": np.zeros(len(CENT))}
    acc = dict(nw_metro=0.0, wh_metro=0.0, pop_metro=0.0,
               nw_hot=0.0, wh_hot=0.0, pop_hot=0.0,
               nw_hot_dsum=0.0, wh_hot_dsum=0.0,
               nw_und=0.0, wh_und=0.0, pop_und=0.0)
    per = []
    for c in codes():
        m = metro(c)
        if m is None:
            continue
        d, nw, wh, hot, und = m["delta"], m["nonwhite"], m["white"], m["hot"], m["understated"]
        H["nonwhite"] += np.histogram(d[hot], BINS, weights=nw[hot])[0]
        H["white"] += np.histogram(d[hot], BINS, weights=wh[hot])[0]
        acc["nw_metro"] += nw.sum(); acc["wh_metro"] += wh.sum(); acc["pop_metro"] += m["pop"].sum()
        acc["nw_hot"] += nw[hot].sum(); acc["wh_hot"] += wh[hot].sum(); acc["pop_hot"] += m["pop"][hot].sum()
        acc["nw_hot_dsum"] += (nw[hot] * d[hot]).sum(); acc["wh_hot_dsum"] += (wh[hot] * d[hot]).sum()
        acc["nw_und"] += nw[und].sum(); acc["wh_und"] += wh[und].sum(); acc["pop_und"] += m["pop"][und].sum()
        if nw[hot].sum() > 0 and wh[hot].sum() > 0:
            nwm, whm = nw.sum(), wh.sum()
            exp_nw, exp_wh = nw[hot].sum() / nwm, wh[hot].sum() / whm
            hid_nw, hid_wh = nw[und].sum() / nwm, wh[und].sum() / whm
            per.append({"code": c,
                        "nw_share_hot": nw[hot].sum() / m["pop"][hot].sum(),
                        "nw_share_metro": nwm / m["pop"].sum(),
                        "nw_mean_delta_hot": (nw[hot] * d[hot]).sum() / nw[hot].sum(),
                        "wh_mean_delta_hot": (wh[hot] * d[hot]).sum() / wh[hot].sum(),
                        "nw_und_rate_hot": nw[und].sum() / nw[hot].sum(),
                        "wh_und_rate_hot": wh[und].sum() / wh[hot].sum(),
                        # per-group rates normalised within each group (the equity denominator)
                        "exposure_nw": exp_nw, "exposure_wh": exp_wh,
                        "exposure_ratio": exp_nw / exp_wh if exp_wh > 0 else np.nan,
                        "hidden_nw": hid_nw, "hidden_wh": hid_wh,
                        "hidden_ratio": hid_nw / hid_wh if hid_wh > 0 else np.nan})
    if not per:
        sys.exit("No metros found in data/.")
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(per).to_csv(os.path.join("outputs", "delta_hot_per_metro.csv"), index=False)

    nw_share_hot = acc["nw_hot"] / acc["pop_hot"]; nw_share_metro = acc["nw_metro"] / acc["pop_metro"]
    nw_mean = acc["nw_hot_dsum"] / acc["nw_hot"]; wh_mean = acc["wh_hot_dsum"] / acc["wh_hot"]
    nw_und_rate = acc["nw_und"] / acc["nw_hot"]; wh_und_rate = acc["wh_und"] / acc["wh_hot"]
    disp = (acc["nw_und"] / acc["pop_und"]) / (acc["nw_metro"] / acc["pop_metro"])
    exp_nw, exp_wh = acc["nw_hot"] / acc["nw_metro"], acc["wh_hot"] / acc["wh_metro"]
    hid_nw, hid_wh = acc["nw_und"] / acc["nw_metro"], acc["wh_und"] / acc["wh_metro"]
    print("Conditioned on residents of the hottest-quintile blocks (pooled):")
    print(f"  non-white share of hot-block residents : {nw_share_hot*100:5.1f}%  "
          f"(vs {nw_share_metro*100:.1f}% of metro -> over-rep {nw_share_hot/nw_share_metro:.2f}x)")
    print(f"  mean block-minus-tract delta, hot blocks: non-white {nw_mean:+.2f} C, white {wh_mean:+.2f} C")
    print(f"  understated rate among hot-block resids : non-white {nw_und_rate*100:.1f}%, white {wh_und_rate*100:.1f}%")
    print("Per-group rates, normalised within each group (the equity denominator):")
    print(f"  live in hottest-quintile blocks : non-white {exp_nw*100:.1f}% of all non-white, "
          f"white {exp_wh*100:.1f}% of all white  (ratio {exp_nw/exp_wh:.2f}x)")
    print(f"  hidden by tract averaging       : non-white {hid_nw*100:.1f}% of all non-white, "
          f"white {hid_wh*100:.1f}% of all white  (ratio {hid_nw/hid_wh:.2f}x)")
    print(f"  [check] composition disparity ratio of understated pop: {disp:.3f}")

    bw = BINS[1] - BINS[0]
    dnw = H["nonwhite"] / (H["nonwhite"].sum() * bw); dwh = H["white"] / (H["white"].sum() * bw)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvline(GUARD, color="0.6", lw=0.8, ls=":", zorder=1)
    ax.fill_between(CENT, dwh, color="#7f8c8d", alpha=0.45, label="NH white residents", zorder=2)
    ax.fill_between(CENT, dnw, color="#c0392b", alpha=0.45, label="non-white residents", zorder=2)
    ax.plot(CENT, dwh, color="#5d6d6e", lw=1.0, zorder=3); ax.plot(CENT, dnw, color="#902020", lw=1.0, zorder=3)
    ax.set_xlim(-5, 10)
    ax.set_xlabel("Block surface temperature minus tract-mean, hottest-quintile blocks ($^{\\circ}$C)", fontsize=9)
    ax.set_ylabel("Population-weighted density", fontsize=9)
    ax.text(0.03, 0.96,
            f"among residents of the hottest blocks\n"
            f"  non-white {nw_share_hot*100:.0f}% vs {nw_share_metro*100:.0f}% of metro "
            f"({nw_share_hot/nw_share_metro:.2f}$\\times$)\n"
            f"understated rate: non-white {nw_und_rate*100:.0f}%, white {wh_und_rate*100:.0f}%",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("outputs", f"figS_delta_hot.{ext}"), dpi=200, bbox_inches="tight")
    print("Wrote outputs/figS_delta_hot.pdf (+ .png) and delta_hot_per_metro.csv")


if __name__ == "__main__":
    main()
