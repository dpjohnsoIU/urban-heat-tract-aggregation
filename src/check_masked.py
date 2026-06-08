"""
check_masked.py - data-quality audit of cloud/water masking in the LST composite.

For each metro, reports the fraction of population living in blocks that got NO
LST value (fully masked across all summer scenes, or outside the raster). High
fractions flag metros whose composite was cloud-starved (humid/coastal) or whose
result may be water-contaminated, so the miss numbers there are less reliable.

Compares blocks present in the boundary file vs blocks that survived into the
block_lst parquet (Stage 3 drops NaN-LST blocks).

Usage:  python src/check_masked.py
"""
import os
import sys
import geopandas as gpd
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, city_slug

cfg = load_config()
data = cfg["paths"]["data"]

rows = []
for city in cfg["cities"]:
    geoid = city["cbsa_geoid"]
    slug = city_slug(geoid)
    blk_gpkg = os.path.join(data, f"{slug}_blocks.gpkg")
    blk_lst = os.path.join(data, f"{slug}_block_lst.parquet")
    if not (os.path.exists(blk_gpkg) and os.path.exists(blk_lst)):
        continue
    # total population from the boundary file
    gdf = gpd.read_file(blk_gpkg)
    total_pop = int(gdf["pop"].sum())
    # population that survived into the LST parquet (had a valid LST)
    bl = pd.read_parquet(blk_lst)
    kept_pop = int(bl["pop"].sum())
    masked_pop = total_pop - kept_pop
    pct = 100 * masked_pop / max(total_pop, 1)
    rows.append({
        "cbsa_geoid": geoid, "city": city["name"][:45],
        "total_pop": total_pop, "kept_pop": kept_pop,
        "masked_pop": masked_pop, "masked_pct": round(pct, 2),
    })

df = pd.DataFrame(rows).sort_values("masked_pct", ascending=False)
pd.set_option("display.width", 200)
print("\n=== Masked-population audit (high % = cloud/water-starved composite) ===\n")
print(df.to_string(index=False))
flag = df[df["masked_pct"] > 5]
if len(flag):
    print(f"\n--- {len(flag)} metros with >5% population masked (scrutinize / widen window) ---")
    for _, r in flag.iterrows():
        print(f"  {r['cbsa_geoid']}  {r['masked_pct']:5.1f}%  {r['city']}")
else:
    print("\nNo metro exceeds 5% masked population.")
df.to_csv(os.path.join(cfg["paths"]["outputs"], "masked_audit.csv"), index=False)
