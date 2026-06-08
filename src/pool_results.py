"""
pool_results.py - assemble all per-metro crosstab summaries into one table,
report the pooled missed-population numbers, the race-disparity breakdown, and
the cross-metro regression of miss-rate against thermal heterogeneity.

Usage:  python src/pool_results.py
Outputs: outputs/pooled_57.csv  and console summary.
"""
import os
import sys
import glob
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, get_logger


def main():
    cfg = load_config()
    log = get_logger("pool_results", cfg["paths"]["logs"])
    files = glob.glob(os.path.join(cfg["paths"]["data"], "cbsa_*_crosstab_summary.parquet"))
    if not files:
        log.error("no crosstab summaries found")
        return
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)

    df["miss2_pct"] = (100 * df["missed_top_gap_gt_2p0_pop"] / df["total_pop"]).round(2)
    df["miss4_pct"] = (100 * df["missed_top_gap_gt_4p0_pop"] / df["total_pop"]).round(2)

    df = df.sort_values("miss2_pct", ascending=False)
    out_csv = os.path.join(cfg["paths"]["outputs"], "pooled_57.csv")
    df.to_csv(out_csv, index=False)

    # pooled totals
    log.info(f"metros: {len(df)}   total pop: {df.total_pop.sum():,}")
    log.info(f"POOLED missed gap>2C: {df.missed_top_gap_gt_2p0_pop.sum():,}")
    log.info(f"POOLED missed gap>4C: {df.missed_top_gap_gt_4p0_pop.sum():,}")

    # cross-metro regression: miss2_pct ~ thermal heterogeneity
    if "heterogeneity_block_lst_sd" in df.columns:
        x = df["heterogeneity_block_lst_sd"].values
        y = df["miss2_pct"].values
        ok = ~np.isnan(x) & ~np.isnan(y)
        x, y = x[ok], y[ok]
        b1, b0 = np.polyfit(x, y, 1)
        r = np.corrcoef(x, y)[0, 1]
        log.info(f"REGRESSION miss2_pct ~ block-LST SD: "
                 f"slope={b1:.3f}, intercept={b0:.3f}, r={r:.3f}, n={len(x)}")

    # cross-metro regression vs MEAN WITHIN-TRACT LST VARIANCE
    # (the theoretically correct predictor: averaging only hides the spread
    #  that lives *inside* tracts, which is exactly mean tract lst_var)
    import glob as _glob
    wtv = []
    for _, row in df.iterrows():
        slug = f"cbsa_{row['cbsa_geoid']}"
        tp = os.path.join(cfg["paths"]["data"], f"{slug}_tract_lst.parquet")
        bp = os.path.join(cfg["paths"]["data"], f"{slug}_block_lst.parquet")
        mv_unw, mv_pw = np.nan, np.nan
        if os.path.exists(tp):
            t = pd.read_parquet(tp)
            if "lst_var" in t.columns:
                mv_unw = float(t["lst_var"].dropna().mean())
                # population-weight by tract pop, summed from blocks
                if os.path.exists(bp):
                    b = pd.read_parquet(bp)
                    if "pop" in b.columns and "tract_geoid" in b.columns:
                        tpop = b.groupby("tract_geoid")["pop"].sum().rename("tpop")
                        tj = t.merge(tpop, on="tract_geoid", how="left").dropna(
                            subset=["lst_var", "tpop"])
                        if tj["tpop"].sum() > 0:
                            mv_pw = float(np.average(tj["lst_var"], weights=tj["tpop"]))
        wtv.append((row["cbsa_geoid"], mv_unw, mv_pw))
    wtv = pd.DataFrame(wtv, columns=["cbsa_geoid",
                                     "mean_within_tract_var",
                                     "popw_within_tract_var"])
    df = df.merge(wtv, on="cbsa_geoid", how="left")
    df["mean_within_tract_sd"] = np.sqrt(df["mean_within_tract_var"])
    df["popw_within_tract_sd"] = np.sqrt(df["popw_within_tract_var"])

    for predictor, label in [
            ("mean_within_tract_var", "mean within-tract LST variance"),
            ("mean_within_tract_sd", "mean within-tract LST SD (sqrt)"),
            ("popw_within_tract_var", "POP-WEIGHTED within-tract LST variance"),
            ("popw_within_tract_sd", "POP-WEIGHTED within-tract LST SD (sqrt)")]:
        x = df[predictor].values
        y = df["miss2_pct"].values
        ok = ~np.isnan(x) & ~np.isnan(y)
        x, y = x[ok], y[ok]
        if len(x) >= 3:
            b1, b0 = np.polyfit(x, y, 1)
            r = np.corrcoef(x, y)[0, 1]
            log.info(f"REGRESSION miss2_pct ~ {label}: "
                     f"slope={b1:.4f}, intercept={b0:.3f}, r={r:.3f}, "
                     f"r2={r**2:.3f}, n={len(x)}")


    # race disparity, pooled
    if "missed_gap2_poc_share" in df.columns:
        # pooled POC share among gap2-missed vs pooled metro baseline
        # reconstruct counts from shares is lossy; recompute from per-metro counts
        mw = df.get("missed_gap2_nh_white")
        # pooled disparity using population-weighted metro baseline vs missed
        log.info("Per-metro disparity ratio (gap2 POC share / metro POC share):")
        cols = ["city", "metro_poc_share", "missed_gap2_poc_share", "disparity_ratio_gap2"]
        have = [c for c in cols if c in df.columns]
        sub = df[have].sort_values("disparity_ratio_gap2", ascending=False) \
            if "disparity_ratio_gap2" in df.columns else df[have]
        pd.set_option("display.width", 200)
        log.info("\n" + sub.to_string(index=False))
        if "disparity_ratio_gap2" in df.columns:
            log.info(f"median disparity ratio across metros: "
                     f"{df['disparity_ratio_gap2'].median():.3f}  "
                     f"(>1 means the missed population is more POC than the metro)")

    log.info(f"wrote {out_csv}")


if __name__ == "__main__":
    main()
