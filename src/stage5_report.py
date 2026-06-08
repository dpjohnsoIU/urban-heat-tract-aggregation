"""
Stage 5 - aggregate across metros, diagnostic regression, write outputs.

  outputs/headline_by_metro.csv   per metro x k: missed pop / pct / falsepos
  outputs/headline_pooled.csv     summed across metros per k
  outputs/diagnostic_regression.txt  missed_pct ~ median within-tract LST variance
  outputs/summary.md              human-readable summary
"""
import os
import glob
import numpy as np
import pandas as pd

from common import load_config, get_logger, city_slug


def main():
    cfg = load_config()
    log = get_logger("stage5_report", cfg["paths"]["logs"])

    res_files = glob.glob(os.path.join(cfg["paths"]["data"], "cbsa_*_results.parquet"))
    if not res_files:
        log.error("no results parquet found; run stages 1-4 first")
        return
    allres = pd.concat([pd.read_parquet(f) for f in res_files], ignore_index=True)
    allres = allres.sort_values(["k", "missed_pct"], ascending=[True, False])

    by_metro = os.path.join(cfg["paths"]["outputs"], "headline_by_metro.csv")
    allres.to_csv(by_metro, index=False)

    # pooled across metros, per k
    pooled = (allres.groupby("k")
              .agg(total_pop=("total_pop", "sum"),
                   truly_high_pop=("truly_high_pop", "sum"),
                   missed_pop=("missed_pop", "sum"),
                   falsepos_pop=("falsepos_pop", "sum"))
              .reset_index())
    pooled["missed_pct"] = 100 * pooled["missed_pop"] / pooled["total_pop"]
    pooled["missed_share_of_high"] = (
        pooled["missed_pop"] / pooled["truly_high_pop"].clip(lower=1))
    pooled.to_csv(os.path.join(cfg["paths"]["outputs"], "headline_pooled.csv"), index=False)

    # diagnostic: does missed_pct scale with within-tract LST variance?
    # join each metro's median tract variance
    tvar = []
    for city in cfg["cities"]:
        slug = city_slug(city["cbsa_geoid"])
        tp = os.path.join(cfg["paths"]["data"], f"{slug}_tract_lst.parquet")
        if os.path.exists(tp):
            t = pd.read_parquet(tp)
            tvar.append({"cbsa_geoid": city["cbsa_geoid"],
                         "median_tract_lst_var": t["lst_var"].median()})
    tvar = pd.DataFrame(tvar)

    reg_txt = []
    for k in cfg["study"]["k_sweep"]:
        sub = allres[allres["k"] == k].merge(tvar, on="cbsa_geoid", how="left").dropna(
            subset=["median_tract_lst_var", "missed_pct"])
        if len(sub) >= 3:
            x = sub["median_tract_lst_var"].values
            y = sub["missed_pct"].values
            b1, b0 = np.polyfit(x, y, 1)
            r = np.corrcoef(x, y)[0, 1]
            reg_txt.append(f"k={k}: missed_pct = {b0:.3f} + {b1:.4f} * tract_var  "
                           f"(r={r:.3f}, n={len(sub)})")
    with open(os.path.join(cfg["paths"]["outputs"], "diagnostic_regression.txt"), "w") as f:
        f.write("Mechanism check: missed population vs within-tract LST variance\n")
        f.write("Positive slope => averaging hides more people where tracts are "
                "internally more heterogeneous.\n\n")
        f.write("\n".join(reg_txt) + "\n")

    # markdown summary
    md = ["# Heat exposure misclassification - summary\n",
          f"Metros: {allres['cbsa_geoid'].nunique()}  |  "
          f"composite {cfg['study']['composite_start_year']}-{cfg['study']['composite_end_year']} "
          f"summer daytime  |  standardization: "
          f"{'population-weighted' if cfg['standardization']['population_weighted'] else 'area-weighted'}\n",
          "\n## Pooled (across all metros)\n",
          pooled.to_markdown(index=False),
          "\n\n## Mechanism check\n", "\n".join(reg_txt),
          "\n\n## Per-metro headline (k=2.0)\n",
          allres[allres["k"] == 2.0][
              ["city", "total_pop", "truly_high_pop", "missed_pop",
               "missed_pct", "falsepos_pop"]].to_markdown(index=False)]
    with open(os.path.join(cfg["paths"]["outputs"], "summary.md"), "w") as f:
        f.write("\n".join(md))

    log.info("wrote headline_by_metro.csv, headline_pooled.csv, "
             "diagnostic_regression.txt, summary.md")
    log.info("\n" + pooled.to_string(index=False))


if __name__ == "__main__":
    main()
