"""
Table 1 - per-metro summary for the 54 CONUS metros.
Writes outputs/table1.csv and outputs/table1.md (publication-ready columns).

Usage:  python figures/table1.py
"""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from common import load_config

DROP = {"41980", "46520"}
cfg = load_config()
df = pd.read_csv(os.path.join(cfg["paths"]["outputs"], "pooled_57.csv"), dtype={"cbsa_geoid": str})
df = df[~df["cbsa_geoid"].isin(DROP)].copy()

df["miss2_pct"] = (100 * df["missed_top_gap_gt_2p0_pop"] / df["total_pop"]).round(2)
out = pd.DataFrame({
    "Metropolitan area": df["city"].str.replace(" Metro Area", "", regex=False),
    "Population": df["total_pop"],
    "Understated ≥2°C": df["missed_top_gap_gt_2p0_pop"],
    "% of metro": df["miss2_pct"],
    "Understated ≥4°C": df["missed_top_gap_gt_4p0_pop"],
    "POC disparity ratio": df["disparity_ratio_gap2"],
})
for c in ["disparity_nh_black_gap2", "disparity_hispanic_gap2", "disparity_nh_asian_gap2"]:
    if c in df.columns:
        nice = {"disparity_nh_black_gap2": "Black ratio",
                "disparity_hispanic_gap2": "Hispanic ratio",
                "disparity_nh_asian_gap2": "Asian ratio"}[c]
        out[nice] = df[c]
out = out.sort_values("% of metro", ascending=False)

out.to_csv(os.path.join(cfg["paths"]["outputs"], "table1.csv"), index=False)
with open(os.path.join(cfg["paths"]["outputs"], "table1.md"), "w", encoding="utf-8") as f:
    f.write("# Table 1. Heat-exposure misclassification by census-tract averaging, "
            "54 largest CONUS metropolitan areas\n\n")
    f.write(out.to_markdown(index=False))
print(f"wrote table1.csv and table1.md  ({len(out)} metros)")
print(out.head(10).to_string(index=False))
