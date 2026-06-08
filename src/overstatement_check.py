r"""
overstatement_check.py - the symmetric error.

Tract averaging compresses block temperatures toward the tract mean, so it both
UNDERSTATES the hottest blocks (assigned a cooler class) and OVERSTATES the
coolest blocks in hot tracts (assigned a hotter class). This reports both
directions on the same 54 metros, with the racial/ethnic disparity ratio for
each, since that is what tells us whether the overstatement complicates or
reinforces the equity finding.

Definitions (population-weighted block quintiles; 2 C and 4 C magnitude guards):
  understated : block in a HOTTER quintile than its tract  (q_block > q_tract),
                block at least k C hotter than the tract mean
  overstated  : block in a COOLER quintile than its tract  (q_block < q_tract),
                block at least k C cooler than the tract mean
  Anchors that mirror the paper headline: top-quintile understated (q_block=5,
  q_tract<5) and its exact mirror, bottom-quintile overstated (q_block=1,
  q_tract>1).

Disparity ratio = group share of the (over/under)stated population divided by
the group's metropolitan share. >1 means that population is enriched for the
group; <1 means depleted.

    python src\overstatement_check.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"
BLOCK = os.path.join(DATA, "cbsa_{code}_block_lst.parquet")
TRACT = os.path.join(DATA, "cbsa_{code}_tract_lst.parquet")
OUT   = os.path.join("outputs", "overstatement_per_metro.csv")
EXCLUDE = {"41980", "46520"}          # San Juan, Honolulu -> paper's 54
NQ = 5
GROUPS = ["nh_black", "hispanic", "nh_asian"]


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


def quint(x, c):
    return np.searchsorted(c, np.asarray(x, float), side="right") + 1


def nonwhite(b):
    if "poc" in b: return b["poc"].clip(lower=0)
    return (b["race_total"] - b["nh_white"]).clip(lower=0)


def white(b):
    return b["nh_white"].clip(lower=0)


def detect_lst(df, gcol):
    bad = {gcol, "pop", "n_pixels", "count"}
    best, bestmed = None, None
    for c in df.columns:
        if c in bad: continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5: continue
        med = s.median()
        if 0 < med < 60 and (best is None or abs(med-30) < abs(bestmed-30)):
            best, bestmed = c, med
    return best


def disp(mask, b, share):
    mp = b.loc[mask, "pop"].sum()
    if mp <= 0 or not (share and share > 0): return np.nan, 0.0
    return (b.loc[mask, "_nw"].sum() / mp) / share, mp


def rr(mask, b, NW, WH):
    # per-group rate ratio: (non-white in mask / all non-white) over the white analogue
    nr = (b.loc[mask, "_nw"].sum() / NW) if NW > 0 else np.nan
    wr = (b.loc[mask, "_wh"].sum() / WH) if WH > 0 else np.nan
    return (nr / wr) if (wr and wr > 0) else np.nan


def main():
    rows = []
    for code in codes():
        bp, tp = BLOCK.format(code=code), TRACT.format(code=code)
        if not (os.path.exists(bp) and os.path.exists(tp)):
            continue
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
            print(f"[{code}] tract LST col not found in {list(t.columns)}", file=sys.stderr); continue
        t = t.rename(columns={tg:"tract_geoid", tl:"tract_lst"})
        t["tract_geoid"] = t["tract_geoid"].astype(str).str.zfill(11)

        cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, NQ)/NQ)
        b["q_block"] = quint(b["lst"].values, cuts)
        b = b.merge(t[["tract_geoid","tract_lst"]], on="tract_geoid", how="left")
        b["q_tract"] = quint(b["tract_lst"].values, cuts)
        b["delta"] = b["lst"] - b["tract_lst"]      # + = block hotter than tract

        pop = b["pop"].sum(); share = b["_nw"].sum()/pop if pop else np.nan
        NW = b["_nw"].sum(); WH = b["_wh"].sum()
        r = {"code": code, "pop": pop, "metro_nw_share": share}

        # broad symmetric pair at 2 C and 4 C
        for k in (2.0, 4.0):
            und = (b.q_block > b.q_tract) & (b.delta >=  k)
            ovr = (b.q_block < b.q_tract) & (b.delta <= -k)
            r[f"under_pop_{int(k)}"] = b.loc[und, "pop"].sum()
            r[f"over_pop_{int(k)}"]  = b.loc[ovr, "pop"].sum()
            if k == 2.0:
                r["under_disp"], _ = disp(und, b, share)
                r["over_disp"],  _ = disp(ovr, b, share)
                r["under_rr"] = rr(und, b, NW, WH)
                r["over_rr"]  = rr(ovr, b, NW, WH)
                for g in GROUPS:
                    if g in b.columns:
                        mp = b.loc[ovr, "pop"].sum()
                        gtot = b[g].sum()/pop if pop else np.nan
                        r[f"over_disp_{g}"] = ((b.loc[ovr, g].sum()/mp)/gtot) if (mp>0 and gtot and gtot>0) else np.nan
        # extreme-tail anchors (mirror the paper headline)
        topU = (b.q_block == NQ) & (b.q_tract < NQ) & (b.delta >= 2)
        botO = (b.q_block == 1)  & (b.q_tract > 1)  & (b.delta <= -2)
        r["topquint_under_pop"] = b.loc[topU, "pop"].sum()
        r["botquint_over_pop"]  = b.loc[botO, "pop"].sum()
        r["botquint_over_disp"], _ = disp(botO, b, share)
        r["topquint_under_rr"] = rr(topU, b, NW, WH)
        r["botquint_over_rr"]  = rr(botO, b, NW, WH)
        rows.append(r)

    if not rows:
        print("No metros found.", file=sys.stderr); sys.exit(1)
    d = pd.DataFrame(rows)
    os.makedirs("outputs", exist_ok=True)
    d.to_csv(OUT, index=False)

    P = d["pop"].sum()
    def M(col): return d[col].sum()/1e6
    print("="*66)
    print(f"Symmetric misclassification | {len(d)} metros, {P/1e6:.1f}M residents")
    print("="*66)
    print(f"{'':30s}{'pop (M)':>10s}{'% pop':>9s}{'med disp':>10s}{'disp>1':>8s}")
    print(f"{'Understated  >=2C':30s}{M('under_pop_2'):10.2f}{100*M('under_pop_2')*1e6/P:9.1f}"
          f"{d.under_disp.median():10.3f}{int((d.under_disp>1).sum()):8d}")
    print(f"{'Overstated   >=2C':30s}{M('over_pop_2'):10.2f}{100*M('over_pop_2')*1e6/P:9.1f}"
          f"{d.over_disp.median():10.3f}{int((d.over_disp>1).sum()):8d}")
    print(f"{'Understated  >=4C':30s}{M('under_pop_4'):10.2f}")
    print(f"{'Overstated   >=4C':30s}{M('over_pop_4'):10.2f}")
    print("-"*66)
    print(f"  top-quintile understated (paper anchor): {M('topquint_under_pop'):.2f}M")
    print(f"  bottom-quintile overstated (mirror)    : {M('botquint_over_pop'):.2f}M"
          f"   disp median {d.botquint_over_disp.median():.3f}")
    print("-"*66)
    print("  Overstated group-specific disparity (median):")
    for g in GROUPS:
        c = f"over_disp_{g}"
        if c in d: print(f"    {g:10s} {d[c].median():.3f}   (>1 in {int((d[c]>1).sum())}/{len(d)})")
    print("-"*66)
    print("  Per-group RATE RATIO (non-white rate / white rate), median across metros:")
    print(f"    understated  >=2C       {d.under_rr.median():.3f}   (>1 in {int((d.under_rr>1).sum())}/{len(d)})")
    print(f"    overstated   >=2C       {d.over_rr.median():.3f}   (>1 in {int((d.over_rr>1).sum())}/{len(d)}; "
          f"below parity in {int((d.over_rr<1).sum())}/{len(d)})")
    print(f"    top-quint understated   {d.topquint_under_rr.median():.3f}   (>1 in {int((d.topquint_under_rr>1).sum())}/{len(d)})")
    print(f"    bot-quint overstated    {d.botquint_over_rr.median():.3f}   (below parity in {int((d.botquint_over_rr<1).sum())}/{len(d)})")
    print("="*66)
    orr = d.over_rr.median()
    if orr < 1:
        print(f"READ: overstated rate ratio {orr:.2f} < 1 -> minority residents are overstated at a")
        print("      LOWER rate than white residents; averaging shifts apparent heat onto whiter blocks.")
        print("      This STRENGTHENS the equity finding.")
    else:
        print(f"READ: overstated rate ratio {orr:.2f} >= 1 -> overstatement also leans minority;")
        print("      the disparity is not one-directional; frame this explicitly in Discussion.")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
