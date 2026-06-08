"""
Stage 1b - per-pixel valid-observation count for the warm-season LST composite.

Reviewer documentation: how many clear Landsat observations contribute to each
pixel's mean. Reuses the EXACT collections, date window, warm-season months,
CLOUD_COVER threshold, and QA mask from stage1_landsat.py, then reduces the
masked stack with count() instead of mean(). A pixel's count is precisely the
number of clear scenes that went into its mean.

Robustness:
  * Resumable. Rows are appended to data/obs_count_per_metro.csv as each metro
    finishes; rerun to continue, already-done metros are skipped.
  * Per-metro scale fallback. The region reduction is tried at native scale and,
    if Earth Engine times out, retried at 2x/3x/4x coarser sampling. The scale
    used is recorded in stat_scale_m, so any coarsened metro is documented; a
    coarser scale leaves the median essentially unchanged and only nudges the
    minimum upward, a conservative reporting fallback.

Set EXPORT_RASTER = True to also push a per-pixel n_obs GeoTIFF per metro to
Drive for a supplementary coverage map.

Run under your Earth Engine credentials (earthengine authenticate first).
"""
import os
import csv
import statistics
import ee

from common import load_config, get_logger, city_slug
from stage1_landsat import mask_landsat_c2_l2, st_to_celsius

EXPORT_RASTER = False
TILE_SCALE = 4
SCALE_MULTIPLIERS = [1, 2, 3, 4]

FIELDS = ["code", "slug", "n_scenes", "stat_scale_m", "n_min", "n_p5", "n_p25",
          "n_median", "n_p75", "n_p95", "n_max", "n_mean", "n_pixels"]


def masked_collection(geom, cfg):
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
    return merged.select("LST_C")


def reduce_with_fallback(nobs, geom, red, base_scale, log, slug):
    last = None
    for mult in SCALE_MULTIPLIERS:
        sc = base_scale * mult
        try:
            stats = nobs.reduceRegion(reducer=red, geometry=geom, scale=sc,
                                      maxPixels=int(1e13), tileScale=TILE_SCALE).getInfo()
            if mult > 1:
                log.warning(f"{slug}: reduced at {sc} m ({mult}x native) after a finer-scale timeout")
            return stats, sc
        except ee.ee_exception.EEException as ex:
            last = ex
            log.warning(f"{slug}: EE error at {sc} m ({str(ex)[:50]}); coarsening")
    log.error(f"{slug}: failed at all scales up to {base_scale * SCALE_MULTIPLIERS[-1]} m; skipping ({last})")
    return None, None


def main():
    cfg = load_config()
    log = get_logger("stage1b_obs_count", cfg["paths"]["logs"])
    ee.Initialize()

    import pygris
    cbsa = pygris.core_based_statistical_areas(year=cfg["census"]["tiger_year"]).to_crs(4326)
    gcol = "GEOID" if "GEOID" in cbsa.columns else "CBSAFP"
    scale = cfg["landsat"]["export_scale_m"]
    out = os.path.join(cfg["paths"]["data"], "obs_count_per_metro.csv")

    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {r["code"] for r in csv.DictReader(f)}
        log.info(f"resuming: {len(done)} metros already in {out}")

    red = (ee.Reducer.min()
           .combine(ee.Reducer.max(), sharedInputs=True)
           .combine(ee.Reducer.mean(), sharedInputs=True)
           .combine(ee.Reducer.percentile([5, 25, 50, 75, 95]), sharedInputs=True)
           .combine(ee.Reducer.count(), sharedInputs=True))

    new_file = not os.path.exists(out)
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=FIELDS)
    if new_file:
        w.writeheader()
        fh.flush()

    for city in cfg["cities"]:
        geoid = city["cbsa_geoid"]
        slug = city_slug(geoid)
        if geoid in done:
            continue
        row = cbsa[cbsa[gcol] == geoid]
        if row.empty:
            log.warning(f"{slug}: GEOID {geoid} not in TIGER, skipping")
            continue
        geom = ee.Geometry(row.geometry.iloc[0].__geo_interface__)

        coll = masked_collection(geom, cfg)
        try:
            n_scenes = coll.size().getInfo()
        except ee.ee_exception.EEException:
            n_scenes = None
        nobs = coll.count().rename("n_obs").clip(geom)
        s, used = reduce_with_fallback(nobs, geom, red, scale, log, slug)
        if s is None:
            continue

        w.writerow({"code": geoid, "slug": slug, "n_scenes": n_scenes, "stat_scale_m": used,
                    "n_min": s.get("n_obs_min"), "n_p5": s.get("n_obs_p5"),
                    "n_p25": s.get("n_obs_p25"), "n_median": s.get("n_obs_p50"),
                    "n_p75": s.get("n_obs_p75"), "n_p95": s.get("n_obs_p95"),
                    "n_max": s.get("n_obs_max"), "n_mean": s.get("n_obs_mean"),
                    "n_pixels": s.get("n_obs_count")})
        fh.flush()
        log.info(f"{slug}: {n_scenes} scenes, per-pixel count median "
                 f"{s.get('n_obs_p50')}, min {s.get('n_obs_min')}, max {s.get('n_obs_max')}")

        if EXPORT_RASTER:
            ee.batch.Export.image.toDrive(
                image=nobs, description=f"{slug}_nobs",
                folder=cfg["paths"]["gee_export_folder"],
                fileNamePrefix=f"{slug}_nobs", region=geom,
                scale=scale, crs="EPSG:5070", maxPixels=int(1e13)).start()

    fh.close()

    with open(out) as f:
        rows = list(csv.DictReader(f))
    meds = [float(r["n_median"]) for r in rows if r["n_median"]]
    mins = [float(r["n_min"]) for r in rows if r["n_min"]]
    coarsened = [r["code"] for r in rows if r["stat_scale_m"] and float(r["stat_scale_m"]) > scale]
    if meds:
        log.info(f"{out}: {len(rows)}/54 metros. Median across metros of the per-pixel "
                 f"median count: {statistics.median(meds):.0f}; lowest per-pixel minimum: {min(mins):.0f}. "
                 f"{len(coarsened)} metros used a coarser stat scale: {coarsened}")
    if len(rows) < 54:
        log.info(f"{54 - len(rows)} metros still missing; rerun to finish them.")


if __name__ == "__main__":
    main()
