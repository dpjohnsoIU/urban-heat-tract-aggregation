r"""
sensitivity.py - robustness of the headline result to analytical choices.

Reruns the understated-population and disparity computation under alternative
choices and reports them side by side on the same 54 metros, so the Methods can
state whether the result depends on the quintile/guard/tract-value choices.

Knobs swept (all on the existing block_lst / tract_lst parquets):
  * number of classes k in {3,4,5,6,8,10}   (paper uses 5)
  * magnitude guard in {0,2,4} C            (paper reports all three)
  * tract value: naive_zonal (paper) vs block_popweighted

Reported per configuration, pooled over 54 metros:
  understated_top  : residents of top-CLASS blocks whose tract is in a lower class
                     (the headline definition, generalized to k classes)
  understated_any  : residents assigned ANY cooler class than their own block
  rr_top_median    : median across metros of the per-group RATE RATIO on the
                     >=2 C top-class understated set (the equity headline);
                     disp_top_median keeps the old composition ratio for reference
  metros_disp_gt1  : how many of 54 have that ratio > 1

    python src\sensitivity.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"
BLOCK = os.path.join(DATA, "cbsa_{code}_block_lst.parquet")
TRACT = os.path.join(DATA, "cbsa_{code}_tract_lst.parquet")
OUT   = os.path.join("outputs", "sensitivity.csv")
EXCLUDE = {"41980", "46520"}          # San Juan, Honolulu -> paper's 54
K_LIST = [3, 4, 5, 6, 8, 10]
GUARDS = [0.0, 2.0, 4.0]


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


def nonwhite(b):
    if "poc" in b: return b["poc"].clip(lower=0)
    return (b["race_total"] - b["nh_white"]).clip(lower=0)


def white(b):
    return b["nh_white"].clip(lower=0)


def detect_lst(df, gcol):
    bad = {gcol, "pop", "n_pixels", "count"}
    best = bestmed = None
    for c in df.columns:
        if c in bad: continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5: continue
        med = s.median()
        if 0 < med < 60 and (best is None or abs(med-30) < abs(bestmed-30)):
            best, bestmed = c, med
    return best


def load_metro(code):
    bp, tp = BLOCK.format(code=code), TRACT.format(code=code)
    if not (os.path.exists(bp) and os.path.exists(tp)):
        return None
    b = pd.read_parquet(bp)
    b["block_geoid"] = b["block_geoid"].astype(str).str.zfill(15)
    b = b[np.isfinite(b["lst"]) & (b["pop"] >= 0)].copy()
    b["tract_geoid"] = b["block_geoid"].str[:11]
    b["_nw"] = nonwhite(b)
    b["_wh"] = white(b)
    t = pd.read_parquet(tp)
    tg = next((c for c in ["tract_geoid","GEOID","GEOID20","geoid"] if c in t.columns), None)
    tl = detect_lst(t, tg)
    if tg is None or tl is None:
        return None
    t = t.rename(columns={tg:"tract_geoid", tl:"tract_lst_naive"})
    t["tract_geoid"] = t["tract_geoid"].astype(str).str.zfill(11)
    b = b.merge(t[["tract_geoid","tract_lst_naive"]], on="tract_geoid", how="left")
    # population-weighted tract value (the alternative definition), vectorized and
    # safe for zero-population tracts: fall back to the unweighted block mean there.
    b["_lp"] = b["lst"] * b["pop"].astype(float)
    g = b.groupby("tract_geoid").agg(_s=("_lp", "sum"),
                                     _w=("pop", "sum"),
                                     _m=("lst", "mean"))
    g["tract_lst_popwt"] = np.where(g["_w"] > 0, g["_s"] / g["_w"], g["_m"])
    b = b.merge(g[["tract_lst_popwt"]], on="tract_geoid", how="left")
    b = b.drop(columns="_lp")
    return b


def evaluate(b, k, guard, tract_col):
    cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, k)/k)
    qb = klass(b["lst"].values, cuts)
    qt = klass(b[tract_col].values, cuts)
    delta = b["lst"].values - b[tract_col].values
    pop = b["pop"].values
    top = (qb == k) & (qt < k) & (delta >= guard)
    any_down = (qt < qb) & (delta >= guard)
    nw = b["_nw"].values; wh = b["_wh"].values
    P = pop.sum(); NW = nw.sum(); WH = wh.sum(); share = NW/P if P else np.nan
    tp = pop[top].sum()
    disp = ((nw[top].sum()/tp)/share) if (tp > 0 and share and share > 0) else np.nan
    # per-group rate ratio: (non-white understated / all non-white) over the white analogue
    nw_rate = (nw[top].sum()/NW) if NW > 0 else np.nan
    wh_rate = (wh[top].sum()/WH) if WH > 0 else np.nan
    rr = (nw_rate/wh_rate) if (wh_rate and wh_rate > 0) else np.nan
    return dict(under_top=tp, under_any=pop[any_down].sum(), metro_disp=disp, metro_rr=rr)


def main():
    metros = {c: load_metro(c) for c in codes()}
    metros = {c: b for c, b in metros.items() if b is not None}
    if not metros:
        print("No metros found.", file=sys.stderr); sys.exit(1)
    print(f"{len(metros)} metros loaded.\n")

    rows = []
    configs = ([("naive_zonal", "tract_lst_naive", k, 2.0) for k in K_LIST] +
               [("block_popweighted", "tract_lst_popwt", k, 2.0) for k in K_LIST] +
               [("naive_zonal", "tract_lst_naive", 5, g) for g in GUARDS])
    seen = set()
    for label, col, k, guard in configs:
        key = (label, k, guard)
        if key in seen: continue
        seen.add(key)
        per = [evaluate(b, k, guard, col) for b in metros.values()]
        under_top = sum(p["under_top"] for p in per)
        under_any = sum(p["under_any"] for p in per)
        disps = np.array([p["metro_disp"] for p in per], float)
        rrs = np.array([p["metro_rr"] for p in per], float)
        rows.append(dict(tract_value=label, k=k, guard_c=guard,
                         under_top_M=under_top/1e6, under_any_M=under_any/1e6,
                         rr_top_median=np.nanmedian(rrs),
                         metros_rr_gt1=int(np.nansum(rrs > 1)),
                         disp_top_median=np.nanmedian(disps),
                         metros_disp_gt1=int(np.nansum(disps > 1))))
    d = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    d.to_csv(OUT, index=False)

    def show(sub, title):
        print(title)
        print(f"  {'config':28s}{'top>=2C (M)':>13s}{'any>=2C (M)':>13s}{'rate-ratio med':>15s}{'>1':>5s}{'(comp med)':>12s}")
        for _, r in sub.iterrows():
            cfg = f"{r.tract_value[:6]} k={int(r.k)} g={r.guard_c:g}"
            print(f"  {cfg:28s}{r.under_top_M:13.2f}{r.under_any_M:13.2f}{r.rr_top_median:15.3f}{int(r.metros_rr_gt1):5d}{r.disp_top_median:12.3f}")
        print()

    show(d[(d.tract_value=='naive_zonal') & (d.guard_c==2.0)], "Number of classes (naive tract, >=2C):")
    show(d[(d.tract_value=='block_popweighted') & (d.guard_c==2.0)], "Tract value = block population-weighted (>=2C):")
    show(d[(d.tract_value=='naive_zonal') & (d.k==5)], "Magnitude guard (quintiles, naive tract):")
    print(f"Wrote {OUT}")
    print("\nFor the paper: report the spread of rr_top_median (per-group rate ratio) and under_top_M across\n"
          "these configurations as the robustness statement.")


if __name__ == "__main__":
    main()
