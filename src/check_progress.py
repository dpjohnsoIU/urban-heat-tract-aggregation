"""
check_progress.py - report which CBSAs have completed Stage 2 (boundaries +
population), how many remain, and flag any with implausibly low population
(likely Connecticut vintage-mismatch casualties).

Usage:  python src/check_progress.py
"""
import os
import sys
import glob
import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, city_slug

cfg = load_config()
data = cfg["paths"]["data"]
cities = {c["cbsa_geoid"]: c["name"] for c in cfg["cities"]}

done, missing, suspicious = [], [], []
for geoid, name in cities.items():
    blk = os.path.join(data, f"{city_slug(geoid)}_blocks.gpkg")
    if os.path.exists(blk) and os.path.getsize(blk) > 0:
        try:
            pop = int(gpd.read_file(blk)["pop"].sum())
        except Exception:
            pop = -1
        done.append((geoid, name, pop))
        if pop < 100000:                 # well under any 1M-CBSA, so broken
            suspicious.append((geoid, name, pop))
    else:
        missing.append((geoid, name))

print(f"\n=== Stage 2 progress: {len(done)}/{len(cities)} CBSAs done ===\n")
for geoid, name, pop in sorted(done, key=lambda x: -x[2]):
    print(f"  {geoid}  {pop:>12,}  {name[:50]}")

if suspicious:
    print(f"\n--- {len(suspicious)} suspicious (pop < 100k, likely broken/CT) ---")
    for geoid, name, pop in suspicious:
        print(f"  {geoid}  {pop:>12,}  {name[:50]}")

if missing:
    print(f"\n--- {len(missing)} not yet done ---")
    for geoid, name in missing:
        print(f"  {geoid}  {name[:50]}")

# also report how many LST tifs are present, for the GEE side
tifs = glob.glob(os.path.join(data, "cbsa_*_lst.tif"))
print(f"\nLST tifs present in data/: {len(tifs)}")
