"""
Stage 1 - Landsat 8/9 C2 L2 warm-season daytime LST composite per CBSA.

Exports one 30 m mean-LST GeoTIFF per metro to Google Drive.
Run under YOUR Earth Engine credentials:  earthengine authenticate  first.

Checkpoint: presence of <slug>_lst.tif in data/ (you download exports there),
or the export task list written to data/stage1_tasks.json.
"""
import os
import json
import ee

from common import load_config, get_logger, city_slug


def mask_landsat_c2_l2(img, qa_band):
    """Mask cloud, cloud shadow, dilated cloud, cirrus from QA_PIXEL."""
    qa = img.select(qa_band)
    # QA_PIXEL bits: 1 dilated cloud, 2 cirrus, 3 cloud, 4 cloud shadow
    mask = (qa.bitwiseAnd(1 << 1).eq(0)
            .And(qa.bitwiseAnd(1 << 2).eq(0))
            .And(qa.bitwiseAnd(1 << 3).eq(0))
            .And(qa.bitwiseAnd(1 << 4).eq(0)))
    return img.updateMask(mask)


def st_to_celsius(img, lc):
    st = (img.select(lc["landsat"]["st_band"])
          .multiply(lc["landsat"]["scale_factor"])
          .add(lc["landsat"]["offset"])
          .subtract(lc["landsat"]["kelvin_to_c"]))
    return st.rename("LST_C").copyProperties(img, ["system:time_start"])


def build_composite(geom, cfg):
    lc = cfg
    s, e = cfg["study"]["composite_start_year"], cfg["study"]["composite_end_year"]
    months = cfg["study"]["warm_season_months"]
    qa = cfg["landsat"]["qa_band"]
    cloud = cfg["landsat"]["max_cloud_scene"]

    cols = []
    for col_id in cfg["landsat"]["collections"]:
        c = (ee.ImageCollection(col_id)
             .filterBounds(geom)
             .filterDate(f"{s}-01-01", f"{e}-12-31")
             .filter(ee.Filter.calendarRange(months[0], months[-1], "month"))
             .filter(ee.Filter.lt("CLOUD_COVER", cloud))
             .map(lambda im: mask_landsat_c2_l2(im, qa))
             .map(lambda im: st_to_celsius(im, lc)))
        cols.append(c)
    merged = cols[0]
    for c in cols[1:]:
        merged = merged.merge(c)
    # per-pixel mean over all qualifying scenes
    return merged.select("LST_C").mean().clip(geom)


def main():
    cfg = load_config()
    log = get_logger("stage1_landsat", cfg["paths"]["logs"])
    ee.Initialize()

    # GEE has no native CBSA collection (only States/Counties under TIGER/2018).
    # Drive geometry from the national TIGER CBSA shapefile instead, fetched once.
    # pygris.core_based_statistical_areas() returns all CBSAs; we filter by GEOID
    # and push each polygon to EE as an ee.Geometry.
    import pygris
    cbsa_gdf = pygris.core_based_statistical_areas(year=cfg["census"]["tiger_year"])
    cbsa_gdf = cbsa_gdf.to_crs(4326)  # EE geometries are lon/lat
    geoid_col = "GEOID" if "GEOID" in cbsa_gdf.columns else "CBSAFP"

    def ee_geom_for(geoid):
        row = cbsa_gdf[cbsa_gdf[geoid_col] == geoid]
        if row.empty:
            return None
        gj = row.geometry.iloc[0].__geo_interface__
        return ee.Geometry(gj)

    tasks = {}
    for city in cfg["cities"]:
        geoid = city["cbsa_geoid"]
        slug = city_slug(geoid)
        local_tif = os.path.join(cfg["paths"]["data"], f"{slug}_lst.tif")
        if os.path.exists(local_tif):
            log.info(f"{slug}: composite already present locally, skipping export")
            continue

        geom = ee_geom_for(geoid)
        if geom is None:
            log.warning(f"{slug}: CBSA GEOID {geoid} not found in TIGER, skipping")
            continue
        comp = build_composite(geom, cfg)

        task = ee.batch.Export.image.toDrive(
            image=comp,
            description=f"{slug}_lst",
            folder=cfg["paths"]["gee_export_folder"],
            fileNamePrefix=f"{slug}_lst",
            region=geom,
            scale=cfg["landsat"]["export_scale_m"],
            crs="EPSG:5070",            # CONUS Albers, equal-area for zonal stats
            maxPixels=1e13,
        )
        task.start()
        tasks[slug] = task.id
        log.info(f"{slug}: export task started ({task.id})")

    with open(os.path.join(cfg["paths"]["data"], "stage1_tasks.json"), "w") as f:
        json.dump(tasks, f, indent=2)
    log.info(f"Started {len(tasks)} export tasks. "
             f"Monitor at https://code.earthengine.google.com/tasks "
             f"then download GeoTIFFs from Drive/{cfg['paths']['gee_export_folder']} "
             f"into {cfg['paths']['data']}/")


if __name__ == "__main__":
    main()
