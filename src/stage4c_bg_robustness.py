#!/usr/bin/env python3
r"""
Stage 4c - block-group robustness (the referee answer).

Reruns the missed-population and disparity logic at the block-group scale and
reports it next to the tract result, giving the gradient tract -> block group ->
block. Reads cbsa_<code>_block_lst.parquet and the cbsa_<code>_bg_lst.parquet
written by stage3b. Quintile cutpoints, the magnitude guard, and the disparity
definition match the tract analysis exactly; only the aggregation unit changes.

Missed population follows the paper: residents of top-quintile blocks whose unit
(block group) sits in a lower quintile, with the block-unit LST gap exceeding the
0/2/4 C tiers. The disparity ratio is computed on the >=2 C missed set: its
non-white (poc) share divided by the metro non-white share, with group-specific
ratios for non-Hispanic Black, Hispanic, and non-Hispanic Asian.

    python src\stage4c_bg_robustness.py
    python src\stage4c_bg_robustness.py --only 12060
"""
from __future__ import annotations
import argparse, glob, os, re, sys
import numpy as np
import pandas as pd

DATA = "data"
BLOCK = os.path.join(DATA, "cbsa_{code}_block_lst.parquet")
BG    = os.path.join(DATA, "cbsa_{code}_bg_lst.parquet")
TRACT = os.path.join(DATA, "cbsa_{code}_tract_lst.parquet")
OUT_PER_METRO = os.path.join("outputs", "bg_robustness_per_metro.csv")
OUT_POOLED    = os.path.join("outputs", "bg_robustness_pooled.csv")

N_QUANTILES = 5
TIERS_C = [0.0, 2.0, 4.0]
PRIMARY = 2.0
GROUPS = ["nh_black", "hispanic", "nh_asian"]   # group-specific disparity (Fig 4b)


def discover_codes():
    codes = []
    for f in glob.glob(os.path.join(DATA, "cbsa_*_block_lst.parquet")):
        m = re.search(r"cbsa_(\d+)_block_lst", os.path.basename(f))
        if m:
            codes.append(m.group(1))
    return sorted(set(codes))


def wq(values, weights, q):
    v = np.asarray(values, float); w = np.asarray(weights, float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0)
    v, w = v[m], w[m]
    o = np.argsort(v); v, w = v[o], w[o]
    cw = np.cumsum(w); cw = (cw - 0.5 * w) / w.sum()
    return np.interp(q, cw, v)


def quintile(x, cuts):
    return np.searchsorted(cuts, np.asarray(x, float), side="right") + 1


def nonwhite(df):
    if "poc" in df.columns:
        return df["poc"].clip(lower=0)
    if "race_total" in df.columns and "nh_white" in df.columns:
        return (df["race_total"] - df["nh_white"]).clip(lower=0)
    return pd.Series(np.nan, index=df.index)


def analyze(code):
    bpath, gpath = BLOCK.format(code=code), BG.format(code=code)
    if not (os.path.exists(bpath) and os.path.exists(gpath)):
        print(f"  [{code}] SKIP: block={os.path.exists(bpath)} bg={os.path.exists(gpath)}", file=sys.stderr)
        return None
    b = pd.read_parquet(bpath)
    b["block_geoid"] = b["block_geoid"].astype(str).str.zfill(15)
    b = b[np.isfinite(b["lst"]) & (b["pop"] >= 0)].copy()
    b["bg_geoid"] = b["block_geoid"].str[:12]
    b["_nw"] = nonwhite(b)

    bg = pd.read_parquet(gpath)[["bg_geoid", "bg_lst"]]
    cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, N_QUANTILES) / N_QUANTILES)
    b["q_block"] = quintile(b["lst"].values, cuts)
    b = b.merge(bg, on="bg_geoid", how="left")
    b["q_bg"] = quintile(b["bg_lst"].values, cuts)
    b["delta"] = b["lst"] - b["bg_lst"]
    top = N_QUANTILES

    pop_total = b["pop"].sum()
    nw_share = b["_nw"].sum() / pop_total if pop_total > 0 else np.nan
    row = {"code": code, "pop_total": pop_total, "metro_nonwhite_share": nw_share}

    for tier in TIERS_C:
        missed = (b["q_block"] == top) & (b["q_bg"] < top) & (b["delta"] >= tier)
        row[f"bg_missed_pop_ge{int(tier)}c"] = b.loc[missed, "pop"].sum()

    # disparity on the >=2C missed set (paper definition)
    missed2 = (b["q_block"] == top) & (b["q_bg"] < top) & (b["delta"] >= PRIMARY)
    mpop = b.loc[missed2, "pop"].sum()
    row["bg_missed2_pop"] = mpop
    if mpop > 0 and np.isfinite(nw_share) and nw_share > 0:
        row["bg_disp_ratio"] = (b.loc[missed2, "_nw"].sum() / mpop) / nw_share
        for g in GROUPS:
            if g in b.columns:
                gm = b.loc[missed2, g].sum() / mpop
                gtot = b[g].sum() / pop_total if pop_total > 0 else np.nan
                row[f"bg_disp_{g}"] = gm / gtot if gtot and gtot > 0 else np.nan
    else:
        row["bg_disp_ratio"] = np.nan
    return row


def tract_missed2(code):
    bpath, tpath = BLOCK.format(code=code), TRACT.format(code=code)
    if not (os.path.exists(bpath) and os.path.exists(tpath)):
        return None
    try:
        b = pd.read_parquet(bpath)
        b = b[np.isfinite(b["lst"])].copy()
        b["block_geoid"] = b["block_geoid"].astype(str).str.zfill(15)
        b["tract_geoid"] = b["block_geoid"].str[:11]
        t = pd.read_parquet(tpath)
        tg = next((c for c in ["tract_geoid", "GEOID", "GEOID20"] if c in t.columns), None)
        tl = next((c for c in ["lst", "tract_lst", "lst_mean", "naive_lst"] if c in t.columns), None)
        if tg is None or tl is None:
            return None
        t = t.rename(columns={tg: "tract_geoid", tl: "tract_lst"})
        t["tract_geoid"] = t["tract_geoid"].astype(str).str.zfill(11)
        cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, N_QUANTILES) / N_QUANTILES)
        b["q_block"] = quintile(b["lst"].values, cuts)
        b = b.merge(t[["tract_geoid", "tract_lst"]], on="tract_geoid", how="left")
        b["q_tract"] = quintile(b["tract_lst"].values, cuts)
        missed = (b["q_block"] == N_QUANTILES) & (b["q_tract"] < N_QUANTILES) & ((b["lst"] - b["tract_lst"]) >= PRIMARY)
        return b.loc[missed, "pop"].sum()
    except Exception as e:
        print(f"  [{code}] tract compare skipped: {e}", file=sys.stderr)
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    args = ap.parse_args()
    codes = [args.only] if args.only else discover_codes()
    if not codes:
        print("No cbsa_*_block_lst.parquet found.", file=sys.stderr); sys.exit(1)
    os.makedirs("outputs", exist_ok=True)

    rows = []
    for c in codes:
        r = analyze(c)
        if r is None:
            continue
        tm = tract_missed2(c)
        if tm is not None:
            r["tract_missed2_pop"] = tm
        rows.append(r)
    if not rows:
        print("Nothing analyzed.", file=sys.stderr); sys.exit(1)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_PER_METRO, index=False)
    pooled = {
        "n_metros": len(df), "pop_total": df["pop_total"].sum(),
        "bg_missed_ge2c": df["bg_missed_pop_ge2c"].sum(),
        "bg_missed_ge4c": df["bg_missed_pop_ge4c"].sum(),
        "bg_disp_ratio_median": float(np.nanmedian(df["bg_disp_ratio"])),
        "bg_metros_disp_gt1": int((df["bg_disp_ratio"] > 1).sum()),
    }
    if "tract_missed2_pop" in df.columns:
        pooled["tract_missed_ge2c"] = df["tract_missed2_pop"].sum()
    pd.DataFrame([pooled]).to_csv(OUT_POOLED, index=False)

    print("\n" + "=" * 60)
    print(f"Block-group robustness | {pooled['n_metros']} metro(s), {pooled['pop_total']/1e6:.2f}M")
    print("=" * 60)
    print(f"  >=2C missed (block group): {pooled['bg_missed_ge2c']/1e6:7.2f} M")
    print(f"  >=4C missed (block group): {pooled['bg_missed_ge4c']/1e6:7.2f} M")
    print(f"  disparity ratio (median) : {pooled['bg_disp_ratio_median']:7.3f}")
    print(f"  metros with ratio > 1    : {pooled['bg_metros_disp_gt1']} / {pooled['n_metros']}")
    if "tract_missed_ge2c" in pooled and pooled["tract_missed_ge2c"] > 0:
        t, g = pooled["tract_missed_ge2c"], pooled["bg_missed_ge2c"]
        print("-" * 60)
        print(f"  tract >=2C missed (compare): {t/1e6:6.2f} M")
        print(f"  block group retains {100*g/t:.0f}% of the tract-scale missed population.")
        print("  => SUPPORTS thesis" if 100*g/t >= 40 else
              "  => block group resolves most of it; reframe before submitting.")
    print("=" * 60)
    print(f"Wrote {OUT_PER_METRO}\n      {OUT_POOLED}")


if __name__ == "__main__":
    main()
