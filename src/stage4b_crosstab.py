"""
Stage 4b - quantile cross-tabulation (Version C).

Classifies blocks and tracts into temperature quantiles using a SINGLE set of
city-wide cutpoints derived from the population-weighted BLOCK distribution.
Builds the full population-weighted block-quantile x tract-quantile matrix.

The off-diagonal upper-left cells (hot block, cooler tract) are the missed
population. The extreme cell (top-quantile block, bottom-quantile tract) is
called out separately.

Headline = population in top-quantile blocks whose tract is NOT top-quantile.

Config knob: study.n_quantiles (default 5 = quintiles). 4 = quartiles.
Runs off Stage 3 parquet outputs; does not touch Stage 4's SD analysis.

Checkpoint: data/<slug>_crosstab.parquet  and  data/<slug>_crosstab_summary.parquet
"""
import os
import numpy as np
import pandas as pd

from common import load_config, get_logger, city_slug, checkpoint_exists


def weighted_quantile_edges(values, weights, n_bins):
    """Population-weighted quantile cutpoints over block values.
    Returns n_bins-1 interior edges."""
    v = np.asarray(values, float)
    w = np.asarray(weights, float)
    ok = ~np.isnan(v) & (w > 0)
    v, w = v[ok], w[ok]
    order = np.argsort(v)
    v, w = v[order], w[order]
    cum = np.cumsum(w)
    cum = cum / cum[-1]
    qs = [(i + 1) / n_bins for i in range(n_bins - 1)]
    return [float(np.interp(q, cum, v)) for q in qs]


def assign_bin(values, edges):
    """Bin index 1..n_bins from interior edges (np.digitize, 1-indexed)."""
    return np.digitize(np.asarray(values, float), edges, right=False) + 1


def main():
    cfg = load_config()
    log = get_logger("stage4b_crosstab", cfg["paths"]["logs"])
    nq = cfg["study"].get("n_quantiles", 5)
    pop_weighted = cfg["standardization"]["population_weighted"]

    for city in cfg["cities"]:
        geoid = city["cbsa_geoid"]
        slug = city_slug(geoid)
        blk_p = os.path.join(cfg["paths"]["data"], f"{slug}_block_lst.parquet")
        trc_p = os.path.join(cfg["paths"]["data"], f"{slug}_tract_lst.parquet")
        ct_p = os.path.join(cfg["paths"]["data"], f"{slug}_crosstab.parquet")
        sm_p = os.path.join(cfg["paths"]["data"], f"{slug}_crosstab_summary.parquet")
        if checkpoint_exists(ct_p) and checkpoint_exists(sm_p):
            log.info(f"{slug}: crosstab present, skipping")
            continue
        if not (os.path.exists(blk_p) and os.path.exists(trc_p)):
            log.warning(f"{slug}: missing zonal inputs, skipping")
            continue

        blocks = pd.read_parquet(blk_p)
        tracts = pd.read_parquet(trc_p)
        blocks = blocks.merge(tracts[["tract_geoid", "lst_naive"]],
                              on="tract_geoid", how="left")
        blocks = blocks.dropna(subset=["lst", "lst_naive"])

        # city-wide cutpoints from the population-weighted BLOCK distribution
        if pop_weighted:
            edges = weighted_quantile_edges(blocks["lst"], blocks["pop"], nq)
        else:
            edges = weighted_quantile_edges(blocks["lst"],
                                            np.ones(len(blocks)), nq)
        log.info(f"{slug}: {nq}-quantile block-LST edges = "
                 f"{[round(e,2) for e in edges]}")

        # classify each block by its OWN temp and by its TRACT's temp,
        # both against the same city-wide block-derived edges
        blocks["bq"] = assign_bin(blocks["lst"], edges)
        blocks["tq"] = assign_bin(blocks["lst_naive"], edges)

        # population-weighted nq x nq matrix
        mat = (blocks.groupby(["bq", "tq"])["pop"].sum()
               .reset_index()
               .pivot(index="bq", columns="tq", values="pop")
               .reindex(index=range(1, nq + 1), columns=range(1, nq + 1))
               .fillna(0).astype(int))
        mat.index.name = "block_quantile"
        mat.columns.name = "tract_quantile"
        mat.to_parquet(ct_p)

        total = int(blocks["pop"].sum())
        # gap = how much hotter the block is than its tract's naive mean
        blocks["gap"] = blocks["lst"] - blocks["lst_naive"]

        # headline: top-quantile block, tract NOT top-quantile
        top_block = blocks["bq"] == nq
        missed = top_block & (blocks["tq"] < nq)
        extreme = (blocks["bq"] == nq) & (blocks["tq"] == 1)
        # any downward mismatch (block hotter class than tract)
        any_down = blocks["bq"] > blocks["tq"]

        # gap tiers: of the class-missed top-block pop, how much sits in
        # blocks meaningfully hotter than their tract. Tiers from config.
        gap_tiers = cfg["study"].get("gap_tiers_c", [0.0, 2.0, 4.0])
        rec = {
            "cbsa_geoid": geoid,
            "city": city["name"],
            "stratum": city["stratum"],
            "n_quantiles": nq,
            "total_pop": total,
            "top_block_pop": int(blocks.loc[top_block, "pop"].sum()),
            "missed_top_in_lower_tract_pop": int(blocks.loc[missed, "pop"].sum()),
            "missed_pct_of_total": 100 * blocks.loc[missed, "pop"].sum() / total,
            "missed_share_of_top": (
                blocks.loc[missed, "pop"].sum()
                / max(blocks.loc[top_block, "pop"].sum(), 1)),
            "extreme_top_block_bottom_tract_pop": int(blocks.loc[extreme, "pop"].sum()),
            "any_downward_mismatch_pop": int(blocks.loc[any_down, "pop"].sum()),
            "any_downward_pct": 100 * blocks.loc[any_down, "pop"].sum() / total,
            "mean_gap_among_missed_c": round(float(blocks.loc[missed, "gap"].mean()), 3),
        }
        # for each tier g: class-missed AND gap > g  (and the same for any-down)
        for g in gap_tiers:
            mt = missed & (blocks["gap"] > g)
            ad = any_down & (blocks["gap"] > g)
            tag = str(g).replace(".", "p")
            rec[f"missed_top_gap_gt_{tag}_pop"] = int(blocks.loc[mt, "pop"].sum())
            rec[f"anydown_gap_gt_{tag}_pop"] = int(blocks.loc[ad, "pop"].sum())

        # --- per-metro thermal heterogeneity (predictor for the cross-metro regression) ---
        # population-weighted SD of block LST + interquintile range of edges
        wm = np.average(blocks["lst"], weights=blocks["pop"])
        wsd = np.sqrt(np.average((blocks["lst"] - wm) ** 2, weights=blocks["pop"]))
        rec["heterogeneity_block_lst_sd"] = round(float(wsd), 3)
        rec["heterogeneity_iqr_edges"] = round(float(edges[-1] - edges[0]), 3)

        # --- race disparity: composition of the missed vs the whole metro ---
        # only if race columns are present (Stage 2b has run)
        if "poc" in blocks.columns and blocks["poc"].sum() > 0:
            m = missed  # top-quantile block in lower-quantile tract
            m2 = missed & (blocks["gap"] > 2.0)
            metro_tot = blocks["race_total"].sum()
            rec["metro_poc_share"] = round(100 * blocks["poc"].sum() / max(metro_tot, 1), 2)
            for label, msk in [("missed", m), ("missed_gap2", m2)]:
                tot_m = blocks.loc[msk, "race_total"].sum()
                poc_m = blocks.loc[msk, "poc"].sum()
                rec[f"{label}_poc_share"] = round(100 * poc_m / max(tot_m, 1), 2)
                rec[f"{label}_nh_white"] = int(blocks.loc[msk, "nh_white"].sum())
                rec[f"{label}_nh_black"] = int(blocks.loc[msk, "nh_black"].sum())
                rec[f"{label}_hispanic"] = int(blocks.loc[msk, "hispanic"].sum())
                rec[f"{label}_nh_asian"] = int(blocks.loc[msk, "nh_asian"].sum())
            rec["disparity_ratio_gap2"] = round(
                rec["missed_gap2_poc_share"] / max(rec["metro_poc_share"], 0.01), 3)

            # DISAGGREGATED disparity ratio per group, computed on gap2-missed:
            # (group share among gap2-missed population) / (group share of metro)
            tot_m2 = blocks.loc[m2, "race_total"].sum()
            for grp in ["nh_white", "nh_black", "hispanic", "nh_asian"]:
                metro_share = 100 * blocks[grp].sum() / max(metro_tot, 1)
                missed_share = 100 * blocks.loc[m2, grp].sum() / max(tot_m2, 1)
                rec[f"metro_{grp}_share"] = round(metro_share, 2)
                rec[f"missed_gap2_{grp}_share"] = round(missed_share, 2)
                rec[f"disparity_{grp}_gap2"] = round(
                    missed_share / max(metro_share, 0.01), 3)

        summary = pd.DataFrame([rec])
        summary.to_parquet(sm_p)

        gap_msg = "  ".join(
            f">{g}C: {int(blocks.loc[missed & (blocks['gap']>g),'pop'].sum()):,}"
            for g in gap_tiers)
        log.info(f"{slug}: missed top-block by gap tier  {gap_msg}")

        log.info(f"{slug}: top-quantile blocks hold "
                 f"{summary['top_block_pop'].iloc[0]:,}; "
                 f"of those, {summary['missed_top_in_lower_tract_pop'].iloc[0]:,} "
                 f"({summary['missed_share_of_top'].iloc[0]*100:.1f}%) sit in a "
                 f"lower-quantile tract")
        log.info(f"{slug}: any-downward-mismatch pop = "
                 f"{summary['any_downward_mismatch_pop'].iloc[0]:,} "
                 f"({summary['any_downward_pct'].iloc[0]:.1f}%)")
        log.info(f"{slug}: cross-tab (rows=block q, cols=tract q):\n{mat}")


if __name__ == "__main__":
    main()
