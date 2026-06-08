"""
Stage 3 - zonal aggregation.

  block truth   : area-weighted mean LST per block (all pixels intersecting)
  tract naive   : naive zonal mean LST per tract polygon (standard practice)

Checkpoint: data/<slug>_block_lst.parquet, data/<slug>_tract_lst.parquet
"""
import os
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.mask import mask as rio_mask
from exactextract import exact_extract  # area-weighted exact zonal stats

from common import load_config, get_logger, city_slug, checkpoint_exists


def main():
    cfg = load_config()
    log = get_logger("stage3_zonal", cfg["paths"]["logs"])

    for city in cfg["cities"]:
        geoid = city["cbsa_geoid"]
        slug = city_slug(geoid)
        tif = os.path.join(cfg["paths"]["data"], f"{slug}_lst.tif")
        blk_path = os.path.join(cfg["paths"]["data"], f"{slug}_blocks.gpkg")
        trc_path = os.path.join(cfg["paths"]["data"], f"{slug}_tracts.gpkg")
        out_blk = os.path.join(cfg["paths"]["data"], f"{slug}_block_lst.parquet")
        out_trc = os.path.join(cfg["paths"]["data"], f"{slug}_tract_lst.parquet")

        if checkpoint_exists(out_blk) and checkpoint_exists(out_trc):
            log.info(f"{slug}: zonal outputs present, skipping")
            continue
        if not all(os.path.exists(p) for p in (tif, blk_path, trc_path)):
            log.warning(f"{slug}: missing inputs (tif/blocks/tracts), skipping")
            continue

        blocks = gpd.read_file(blk_path).to_crs(5070)
        tracts = gpd.read_file(trc_path).to_crs(5070)
        blk_id = "GEOID20" if "GEOID20" in blocks.columns else "GEOID"

        # exact_extract: coverage-weighted mean handles partial pixels correctly,
        # which matters for small urban blocks (often sub-pixel).
        log.info(f"{slug}: block-level area-weighted mean LST")
        blocks["lst"] = exact_extract(tif, blocks, "mean", output="pandas")["mean"]

        log.info(f"{slug}: tract-level naive zonal mean LST")
        tracts["lst_naive"] = exact_extract(tif, tracts, "mean", output="pandas")["mean"]
        # also capture within-tract variance for the diagnostic regression
        tracts["lst_var"] = exact_extract(tif, tracts, "stdev", output="pandas")["stdev"] ** 2

        bdf = pd.DataFrame({
            "block_geoid": blocks[blk_id].values,
            "tract_geoid": blocks["tract_geoid"].values,
            "pop": blocks["pop"].values,
            "lst": blocks["lst"].values,
        })
        tract_id = "GEOID" if "GEOID" in tracts.columns else "GEOID20"
        tdf = pd.DataFrame({
            "tract_geoid": tracts[tract_id].values,
            "lst_naive": tracts["lst_naive"].values,
            "lst_var": tracts["lst_var"].values,
        })

        # drop blocks with no LST (fully masked / outside raster) but keep pop note
        n_nolst = bdf["lst"].isna().sum()
        if n_nolst:
            log.info(f"{slug}: {n_nolst} blocks with no LST (masked), "
                     f"{int(bdf.loc[bdf['lst'].isna(),'pop'].sum()):,} pop affected")

        bdf.to_parquet(out_blk)
        tdf.to_parquet(out_trc)
        log.info(f"{slug}: wrote {len(bdf)} blocks, {len(tdf)} tracts")


if __name__ == "__main__":
    main()
