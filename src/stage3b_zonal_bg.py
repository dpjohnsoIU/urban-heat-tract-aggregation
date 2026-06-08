#!/usr/bin/env python3
r"""
Stage 3b - block-group zonal aggregation (robustness add-on).

Mirrors stage3_zonal.py at the block-group scale: coverage-weighted exact zonal
mean LST per block group over the SAME cbsa_<code>_lst.tif raster, plus the
within-block-group LST SD. Block-group polygons are the dissolve of the existing
cbsa_<code>_blocks.gpkg on the first 12 GEOID digits, so the coverage weighting
is identical to the block and tract passes and no new download is needed.

Writes cbsa_<code>_bg_lst.parquet next to the tract parquet, so stage4c reads it
exactly like the tract table. Metros are discovered from the block_lst parquets
present in data\, so no city-name lookup is involved.

    python src\stage3b_zonal_bg.py
    python src\stage3b_zonal_bg.py --only 12060        # one metro
"""
from __future__ import annotations
import argparse, glob, os, re, sys
import pandas as pd

DATA = "data"
RASTER     = os.path.join(DATA, "cbsa_{code}_lst.tif")
BLOCKGEOM  = os.path.join(DATA, "cbsa_{code}_blocks.gpkg")
BG_OUT     = os.path.join(DATA, "cbsa_{code}_bg_lst.parquet")
GEOID_ALIASES = ["block_geoid", "GEOID20", "GEOID", "geoid"]


def discover_codes():
    codes = []
    for f in glob.glob(os.path.join(DATA, "cbsa_*_block_lst.parquet")):
        m = re.search(r"cbsa_(\d+)_block_lst", os.path.basename(f))
        if m:
            codes.append(m.group(1))
    return sorted(set(codes))


def resolve_geoid(gdf):
    for c in GEOID_ALIASES:
        if c in gdf.columns:
            return c
    raise KeyError(f"No block GEOID column among {GEOID_ALIASES}. Columns: {list(gdf.columns)}")


def zonal_bg(code):
    import geopandas as gpd, rasterio
    from exactextract import exact_extract
    raster, geom = RASTER.format(code=code), BLOCKGEOM.format(code=code)
    if not (os.path.exists(raster) and os.path.exists(geom)):
        print(f"  [{code}] SKIP: missing raster or geometry", file=sys.stderr)
        return None
    blocks = gpd.read_file(geom)
    gcol = resolve_geoid(blocks)
    blocks[gcol] = blocks[gcol].astype(str).str.replace(r"\.0$", "", regex=True).str.zfill(15)
    blocks["bg_geoid"] = blocks[gcol].str[:12]
    bg = blocks.dissolve(by="bg_geoid", as_index=False)[["bg_geoid", "geometry"]]
    with rasterio.open(raster) as src:
        rcrs = src.crs
    if bg.crs is not None and rcrs is not None and bg.crs != rcrs:
        bg = bg.to_crs(rcrs)
    res = exact_extract(raster, bg, ["mean", "stdev", "count"],
                        include_cols=["bg_geoid"], output="pandas")
    res = res.rename(columns={"mean": "bg_lst", "stdev": "bg_lst_sd", "count": "n_pixels"})
    res["bg_lst"] = pd.to_numeric(res["bg_lst"], errors="coerce")
    nbad = int(res["bg_lst"].isna().sum())
    if nbad:
        print(f"  [{code}] {nbad} block groups with no valid LST pixels")
    return res[["bg_geoid", "bg_lst", "bg_lst_sd", "n_pixels"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="single CBSA code")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    codes = [args.only] if args.only else discover_codes()
    if not codes:
        print("No cbsa_*_block_lst.parquet found in data\\.", file=sys.stderr); sys.exit(1)
    print(f"Block-group zonal pass over {len(codes)} metro(s).")
    for code in codes:
        out = BG_OUT.format(code=code)
        if os.path.exists(out) and not args.overwrite:
            print(f"  [{code}] bg parquet exists, skipping (checkpoint).")
            continue
        res = zonal_bg(code)
        if res is None:
            continue
        res.to_parquet(out, index=False)
        print(f"  [{code}] wrote {os.path.basename(out)}  "
              f"({len(res)} BGs, mean LST {res['bg_lst'].mean():.2f} C)")


if __name__ == "__main__":
    main()
