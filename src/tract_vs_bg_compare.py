r"""
tract_vs_bg_compare.py - apples-to-apples gradient.

Computes the top-quintile missed population at the 0/2/4 C tiers for BOTH tract
and block group with one identical function, so the only thing that differs is
the aggregation unit. Prints pooled retention (BG missed / tract missed) and the
per-group rate ratio (and composition disparity) at each scale. Reads the same parquets as stage4c plus
cbsa_<code>_tract_lst.parquet; the tract LST column is auto-detected.

    python src\tract_vs_bg_compare.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"
NQ = 5
TIERS = [0.0, 2.0, 4.0]
PRIMARY = 2.0
EXCLUDE = {"41980", "46520"}          # San Juan, Honolulu -> paper's 54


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


def quint(x, c): return np.searchsorted(c, np.asarray(x, float), side="right") + 1


def nonwhite(b):
    if "poc" in b: return b["poc"].clip(lower=0)
    return (b["race_total"] - b["nh_white"]).clip(lower=0)


def white(b):
    return b["nh_white"].clip(lower=0)


def detect_lst_col(df, geoid_col):
    # numeric column, plausible Celsius range, not the geoid/pop/count
    bad = {geoid_col, "pop", "n_pixels", "count"}
    best, best_med = None, None
    for c in df.columns:
        if c in bad: continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5: continue
        med = s.median()
        if 0 < med < 60:           # warm-season LST in C
            if best is None or abs(med - 30) < abs(best_med - 30):
                best, best_med = c, med
    return best


def missed_pop(b, qcol, deltacol, pcol="pop"):
    out = {}
    for t in TIERS:
        msk = (b["q_block"] == NQ) & (b[qcol] < NQ) & (b[deltacol] >= t)
        out[t] = b.loc[msk, pcol].sum()
    msk2 = (b["q_block"] == NQ) & (b[qcol] < NQ) & (b[deltacol] >= PRIMARY)
    return out, msk2


def main():
    rows = []
    for code in codes():
        bp = os.path.join(DATA, f"cbsa_{code}_block_lst.parquet")
        tp = os.path.join(DATA, f"cbsa_{code}_tract_lst.parquet")
        gp = os.path.join(DATA, f"cbsa_{code}_bg_lst.parquet")
        if not all(os.path.exists(p) for p in (bp, tp, gp)):
            continue
        b = pd.read_parquet(bp)
        b["block_geoid"] = b["block_geoid"].astype(str).str.zfill(15)
        b = b[np.isfinite(b["lst"]) & (b["pop"] >= 0)].copy()
        b["tract_geoid"] = b["block_geoid"].str[:11]
        b["bg_geoid"] = b["block_geoid"].str[:12]
        b["_nw"] = nonwhite(b)
        b["_wh"] = white(b)

        t = pd.read_parquet(tp)
        tg = next((c for c in ["tract_geoid", "GEOID", "GEOID20", "geoid"] if c in t.columns), None)
        tl = detect_lst_col(t, tg)
        if tg is None or tl is None:
            print(f"  [{code}] tract LST column not found in {list(t.columns)}", file=sys.stderr); continue
        t = t.rename(columns={tg: "tract_geoid", tl: "tract_lst"})
        t["tract_geoid"] = t["tract_geoid"].astype(str).str.zfill(11)

        g = pd.read_parquet(gp)[["bg_geoid", "bg_lst"]]
        cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, NQ) / NQ)
        b["q_block"] = quint(b["lst"].values, cuts)
        b = b.merge(t[["tract_geoid", "tract_lst"]], on="tract_geoid", how="left").merge(g, on="bg_geoid", how="left")
        b["q_tract"] = quint(b["tract_lst"].values, cuts)
        b["q_bg"] = quint(b["bg_lst"].values, cuts)
        b["d_tract"] = b["lst"] - b["tract_lst"]
        b["d_bg"] = b["lst"] - b["bg_lst"]

        tm, tmsk = missed_pop(b, "q_tract", "d_tract")
        gm, gmsk = missed_pop(b, "q_bg", "d_bg")
        pop = b["pop"].sum(); nw = b["_nw"].sum(); wh = b["_wh"].sum()
        share = nw / pop if pop else np.nan
        def disp(msk):
            mp = b.loc[msk, "pop"].sum()
            return ((b.loc[msk, "_nw"].sum() / mp) / share) if (mp > 0 and share > 0) else np.nan
        def rr(msk):
            # per-group rate ratio: (non-white missed / all non-white) over white analogue
            nr = (b.loc[msk, "_nw"].sum() / nw) if nw > 0 else np.nan
            wr = (b.loc[msk, "_wh"].sum() / wh) if wh > 0 else np.nan
            return (nr / wr) if (wr and wr > 0) else np.nan
        rows.append(dict(code=code, pop=pop,
                         t2=tm[2.0], t4=tm[4.0], g2=gm[2.0], g4=gm[4.0],
                         t_disp=disp(tmsk), g_disp=disp(gmsk),
                         t_rr=rr(tmsk), g_rr=rr(gmsk)))
    if not rows:
        print("No metros with all three parquets present.", file=sys.stderr); sys.exit(1)
    d = pd.DataFrame(rows)
    T2, G2, T4, G4 = d.t2.sum(), d.g2.sum(), d.t4.sum(), d.g4.sum()
    print("=" * 60)
    print(f"Tract vs block group | {len(d)} metros, {d['pop'].sum()/1e6:.1f}M")
    print("=" * 60)
    print(f"{'':22s}{'tract':>12s}{'block group':>14s}{'retained':>10s}")
    print(f"{'>=2C missed (M)':22s}{T2/1e6:12.2f}{G2/1e6:14.2f}{100*G2/T2:9.0f}%")
    print(f"{'>=4C missed (M)':22s}{T4/1e6:12.2f}{G4/1e6:14.2f}{100*G4/T4:9.0f}%")
    print(f"{'rate ratio (median)':22s}{d.t_rr.median():12.3f}{d.g_rr.median():14.3f}")
    print(f"{'metros rr>1':22s}{int((d.t_rr>1).sum()):12d}{int((d.g_rr>1).sum()):14d}")
    print(f"{'comp disp (median)':22s}{d.t_disp.median():12.3f}{d.g_disp.median():14.3f}")
    print(f"{'metros disp>1':22s}{int((d.t_disp>1).sum()):12d}{int((d.g_disp>1).sum()):14d}")
    print("=" * 60)
    d.to_csv("outputs/tract_vs_bg_compare.csv", index=False)
    print("Wrote outputs/tract_vs_bg_compare.csv")


if __name__ == "__main__":
    main()
