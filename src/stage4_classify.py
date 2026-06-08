"""
Stage 4 - standardize within metro, classify, count missed population.

For each metro:
  city_mean, city_sd = population-weighted mean/sd of BLOCK lst
                       (the average resident's exposure distribution)
  block z   = (block_lst   - city_mean) / city_sd     -> truth
  tract z   = (tract_naive - city_mean) / city_sd     -> standard-practice
              assigned uniformly to every block in the tract

For each k in k_sweep:
  truth_high  = block_z  > k
  naive_high  = tract_z  > k   (block inherits its tract's class)
  MISSED      = truth_high & ~naive_high   (hot block, tract says not -> false neg)
  FALSEPOS    = ~truth_high &  naive_high

Population-weight every count. Checkpoint: data/<slug>_results.parquet
"""
import os
import numpy as np
import pandas as pd

from common import load_config, get_logger, city_slug, checkpoint_exists


def weighted_mean_sd(values, weights):
    m = np.array(values, float)
    w = np.array(weights, float)
    ok = ~np.isnan(m) & (w > 0)
    m, w = m[ok], w[ok]
    if w.sum() == 0:
        return np.nan, np.nan
    mean = np.average(m, weights=w)
    var = np.average((m - mean) ** 2, weights=w)
    return mean, np.sqrt(var)


def main():
    cfg = load_config()
    log = get_logger("stage4_classify", cfg["paths"]["logs"])
    pop_weighted = cfg["standardization"]["population_weighted"]

    for city in cfg["cities"]:
        geoid = city["cbsa_geoid"]
        slug = city_slug(geoid)
        blk_p = os.path.join(cfg["paths"]["data"], f"{slug}_block_lst.parquet")
        trc_p = os.path.join(cfg["paths"]["data"], f"{slug}_tract_lst.parquet")
        out_p = os.path.join(cfg["paths"]["data"], f"{slug}_results.parquet")
        if checkpoint_exists(out_p):
            log.info(f"{slug}: results present, skipping")
            continue
        if not (os.path.exists(blk_p) and os.path.exists(trc_p)):
            log.warning(f"{slug}: missing zonal inputs, skipping")
            continue

        blocks = pd.read_parquet(blk_p)
        tracts = pd.read_parquet(trc_p)
        blocks = blocks.merge(tracts[["tract_geoid", "lst_naive"]],
                              on="tract_geoid", how="left")
        blocks = blocks.dropna(subset=["lst", "lst_naive"])

        # city distribution
        if pop_weighted:
            cmean, csd = weighted_mean_sd(blocks["lst"], blocks["pop"])
        else:
            cmean, csd = blocks["lst"].mean(), blocks["lst"].std()
        if not csd or np.isnan(csd):
            log.warning(f"{slug}: degenerate sd, skipping")
            continue

        blocks["z_true"] = (blocks["lst"] - cmean) / csd
        blocks["z_naive"] = (blocks["lst_naive"] - cmean) / csd

        rows = []
        total_pop = blocks["pop"].sum()
        for k in cfg["study"]["k_sweep"]:
            truth_high = blocks["z_true"] > k
            naive_high = blocks["z_naive"] > k
            missed = truth_high & ~naive_high
            falsepos = ~truth_high & naive_high
            rows.append({
                "cbsa_geoid": geoid,
                "city": city["name"],
                "stratum": city["stratum"],
                "k": k,
                "total_pop": int(total_pop),
                "truly_high_pop": int(blocks.loc[truth_high, "pop"].sum()),
                "missed_pop": int(blocks.loc[missed, "pop"].sum()),
                "falsepos_pop": int(blocks.loc[falsepos, "pop"].sum()),
                "missed_pct": 100 * blocks.loc[missed, "pop"].sum() / total_pop,
                "missed_share_of_high": (
                    blocks.loc[missed, "pop"].sum()
                    / max(blocks.loc[truth_high, "pop"].sum(), 1)),
                "city_mean_lst": cmean,
                "city_sd_lst": csd,
            })
        res = pd.DataFrame(rows)
        res.to_parquet(out_p)
        for _, r in res.iterrows():
            log.info(f"{slug} k={r['k']}: missed {r['missed_pop']:,} "
                     f"({r['missed_pct']:.2f}%) of {r['total_pop']:,}")


if __name__ == "__main__":
    main()
