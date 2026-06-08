r"""
delta_distribution.py - the quintile-free view of the bias. For every residential
block, delta = (block LST) - (its tract-mean LST). Blocks with delta > 0 are hotter
than the tract value standard methods would assign them. This builds the
population-weighted distribution of delta separately for non-white and NH-white
residents, pooled across the 54 metros, and reports how much of each group lives in
blocks hotter than their tract mean. No exposure classes or guards are involved, so it
does not depend on the quintile definitions used elsewhere.

Reads the same parquets as the rest of the pipeline. Outputs:
  outputs/delta_distribution_per_metro.csv
  outputs/figS_delta_distribution.pdf  (+ .png)

    python src\delta_distribution.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"; EXCLUDE = {"41980", "46520"}
BINS = np.arange(-15.0, 15.0001, 0.25)          # delta histogram edges (deg C)
CENT = 0.5 * (BINS[:-1] + BINS[1:])


def codes():
    out = []
    for f in glob.glob(os.path.join(DATA, "cbsa_*_block_lst.parquet")):
        m = re.search(r"cbsa_(\d+)_block_lst", os.path.basename(f))
        if m and m.group(1) not in EXCLUDE:
            out.append(m.group(1))
    return sorted(set(out))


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
    b = b.merge(t[["tract_geoid", "tract_lst"]], on="tract_geoid", how="left")
    b = b.dropna(subset=["tract_lst"])
    delta = (b["lst"] - b["tract_lst"]).values
    white = b["nh_white"].clip(lower=0).values if "nh_white" in b else np.zeros(len(b))
    nonwhite = (b["poc"].clip(lower=0).values if "poc" in b
                else (b["race_total"] - b["nh_white"]).clip(lower=0).values)
    return delta, nonwhite, white


def stats(delta, w):
    W = w.sum()
    if W <= 0:
        return {}
    return {"mean": np.average(delta, weights=w),
            "share_hotter": w[delta > 0].sum() / W,
            "share_ge2": w[delta >= 2].sum() / W,
            "share_ge4": w[delta >= 4].sum() / W}


def main():
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("matplotlib required: conda install matplotlib")

    hist = {"nonwhite": np.zeros(len(CENT)), "white": np.zeros(len(CENT))}
    per_metro = []
    for c in codes():
        r = metro(c)
        if r is None:
            continue
        delta, nonwhite, white = r
        hist["nonwhite"] += np.histogram(delta, BINS, weights=nonwhite)[0]
        hist["white"] += np.histogram(delta, BINS, weights=white)[0]
        snw, swh = stats(delta, nonwhite), stats(delta, white)
        if snw and swh:
            per_metro.append({"code": c, "nw_mean_delta": snw["mean"], "wh_mean_delta": swh["mean"],
                              "nw_share_ge2": snw["share_ge2"], "wh_share_ge2": swh["share_ge2"]})
    if not per_metro:
        sys.exit("No metros found in data/.")
    os.makedirs("outputs", exist_ok=True)
    pd.DataFrame(per_metro).to_csv(os.path.join("outputs", "delta_distribution_per_metro.csv"), index=False)

    # pooled stats from the accumulated weighted histograms
    def pooled(h):
        W = h.sum()
        return {"mean": np.sum(CENT * h) / W,
                "share_hotter": h[CENT > 0].sum() / W,
                "share_ge2": h[CENT >= 2].sum() / W,
                "share_ge4": h[CENT >= 4].sum() / W}
    pnw, pwh = pooled(hist["nonwhite"]), pooled(hist["white"])
    print("Pooled population-weighted block-minus-tract delta (deg C):")
    print(f"  {'':16s}{'non-white':>12s}{'NH white':>12s}{'gap':>10s}")
    for k, lab in [("mean", "mean delta"), ("share_hotter", "share >0"),
                   ("share_ge2", "share >=2C"), ("share_ge4", "share >=4C")]:
        g = pnw[k] - pwh[k]
        print(f"  {lab:16s}{pnw[k]:>12.3f}{pwh[k]:>12.3f}{g:>+10.3f}")

    # figure: normalised population-weighted densities
    bw = BINS[1] - BINS[0]
    dnw = hist["nonwhite"] / (hist["nonwhite"].sum() * bw)
    dwh = hist["white"] / (hist["white"].sum() * bw)
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    ax.axvline(0, color="0.7", lw=0.8, ls="--", zorder=1)
    ax.fill_between(CENT, dwh, color="#7f8c8d", alpha=0.45, label="NH white residents", zorder=2)
    ax.fill_between(CENT, dnw, color="#c0392b", alpha=0.45, label="non-white residents", zorder=2)
    ax.plot(CENT, dwh, color="#5d6d6e", lw=1.0, zorder=3)
    ax.plot(CENT, dnw, color="#902020", lw=1.0, zorder=3)
    ax.set_xlim(-8, 8)
    ax.set_xlabel("Block surface temperature minus tract-mean ($^{\\circ}$C)", fontsize=9)
    ax.set_ylabel("Population-weighted density", fontsize=9)
    ax.text(0.03, 0.96,
            f"share in hotter-than-tract blocks\n"
            f"  non-white {pnw['share_hotter']*100:.1f}%, white {pwh['share_hotter']*100:.1f}%\n"
            f"mean $\\Delta$: non-white {pnw['mean']:+.2f}, white {pwh['mean']:+.2f}",
            transform=ax.transAxes, va="top", fontsize=8)
    ax.legend(loc="upper right", frameon=False, fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("outputs", f"figS_delta_distribution.{ext}"), dpi=200, bbox_inches="tight")
    print("Wrote outputs/figS_delta_distribution.pdf (+ .png) and delta_distribution_per_metro.csv")


if __name__ == "__main__":
    main()
