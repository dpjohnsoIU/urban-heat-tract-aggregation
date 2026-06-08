"""
Stage 2 - boundaries + population.

Pulls TIGER blocks and tracts for each CBSA's constituent counties, and
2020 decennial block population (P1_001N) from the Census API.

Checkpoint: data/<slug>_blocks.gpkg and data/<slug>_tracts.gpkg
"""
import os
import json
import time
import requests
import pandas as pd
import geopandas as gpd

from common import load_config, get_logger, city_slug, checkpoint_exists

CENSUS_BASE = "https://api.census.gov/data/2020/dec/pl"
# CBSA->county crosswalk (Census delineation file); cached locally on first run.
CBSA_DELIN = ("https://www2.census.gov/programs-surveys/metro-micro/"
              "geographies/reference-files/2023/delineation-files/list1_2023.xls")


def load_cbsa_counties(cfg, log):
    """Counties per CBSA straight from the county layer's own CBSAFP field.
    No spatial join, no delineation download."""
    import pygris
    cache = os.path.join(cfg["paths"]["data"], "cbsa_county_xwalk.csv")
    if checkpoint_exists(cache):
        return pd.read_csv(cache, dtype=str)
    log.info("Building CBSA->county crosswalk from county CBSAFP attribute")
    yr = cfg["census"]["tiger_year"]
    cty = pygris.counties(year=yr, cache=True)
    sub = cty[cty["CBSAFP"].notna()][["CBSAFP", "STATEFP", "COUNTYFP"]].copy()
    df = pd.DataFrame({
        "cbsa": sub["CBSAFP"].astype(str).values,
        "state": sub["STATEFP"].astype(str).values,
        "county": sub["COUNTYFP"].astype(str).values,
    })
    df.to_csv(cache, index=False)
    log.info(f"crosswalk: {df['cbsa'].nunique()} CBSAs, {len(df)} county links")
    return df

def fetch_block_pop(state, county, cfg, log):
    """2020 decennial block population for one county.
    Returns None if the geography has no 2020 data (e.g. CT planning-region
    codes from a 2022+ TIGER vintage that don't exist in 2020 PL data)."""
    params = {
        "get": cfg["census"]["population_var"],
        "for": "block:*",
        "in": f"state:{state} county:{county}",
    }
    key = os.environ.get("CENSUS_API_KEY")
    if key:
        params["key"] = key
    for attempt in range(4):
        r = requests.get(CENSUS_BASE, params=params, timeout=120)
        if r.status_code == 200 and r.text.strip().startswith("["):
            rows = r.json()
            cols, data = rows[0], rows[1:]
            df = pd.DataFrame(data, columns=cols)
            df["pop"] = pd.to_numeric(df[cfg["census"]["population_var"]], errors="coerce").fillna(0)
            df["GEOID20"] = (df["state"] + df["county"] + df["tract"] + df["block"])
            return df[["GEOID20", "pop"]]
        if r.status_code == 204:
            log.warning(f"census {state}{county}: 204 no data "
                        f"(likely vintage mismatch, e.g. CT planning regions); skipping county")
            return None
        log.warning(f"census {state}{county} attempt {attempt}: "
                    f"status={r.status_code} body={r.text[:160]!r}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"census fetch failed {state}{county}")

def fetch_tiger(layer, state, county, year):
    """TIGERweb block (tabblock20) or tract via Census TIGERweb REST."""
    # Using pygris-style direct shapefile pull would be heavier; here we hit
    # the TIGERweb GeoServices REST for the county.
    base = ("https://tigerweb.geo.census.gov/arcgis/rest/services/TIGERweb/"
            f"{'Tracts_Blocks' if layer=='block' else 'Tracts_Blocks'}/MapServer")
    # layer ids: tracts and blocks differ; resolved in calling code.
    raise NotImplementedError  # see note in main(): we use pygris instead


def main():
    cfg = load_config()
    log = get_logger("stage2_boundaries", cfg["paths"]["logs"])

    try:
        import pygris
    except ImportError:
        log.error("pip install pygris  (wraps TIGER block/tract downloads)")
        raise

    xwalk = load_cbsa_counties(cfg, log)
    tiger_year = cfg["census"]["tiger_year"]

    for city in cfg["cities"]:
        geoid = city["cbsa_geoid"]
        slug = city_slug(geoid)
        blk_path = os.path.join(cfg["paths"]["data"], f"{slug}_blocks.gpkg")
        trc_path = os.path.join(cfg["paths"]["data"], f"{slug}_tracts.gpkg")
        if checkpoint_exists(blk_path) and checkpoint_exists(trc_path):
            log.info(f"{slug}: boundaries present, skipping")
            continue

        counties = xwalk[xwalk["cbsa"] == geoid]
        if counties.empty:
            log.warning(f"{slug}: no counties in crosswalk, check CBSA code")
            continue

        blk_frames, trc_frames, pop_frames = [], [], []
        for _, row in counties.iterrows():
            st, co = row["state"], row["county"]
            log.info(f"{slug}: county {st}{co}")
            blk_frames.append(pygris.blocks(state=st, county=co, year=tiger_year, cache=True))
            trc_frames.append(pygris.tracts(state=st, county=co, year=tiger_year, cache=True))
            _pop = fetch_block_pop(st, co, cfg, log)
            if _pop is not None:
                pop_frames.append(_pop)
            else:
                # geography returned no 2020 data; also skip its blocks/tracts
                blk_frames.pop()
                trc_frames.pop()

        if not pop_frames or not blk_frames or not trc_frames:
            log.warning(f"{slug}: no usable county data (all skipped); "
                        f"dropping metro, likely CT vintage issue")
            continue
        blocks = gpd.GeoDataFrame(pd.concat(blk_frames, ignore_index=True))
        tracts = gpd.GeoDataFrame(pd.concat(trc_frames, ignore_index=True))
        pop = pd.concat(pop_frames, ignore_index=True)

        # TIGER 2020-vintage block id column is GEOID20; older is GEOID.
        # Detect it rather than assume, so the population join can't silently fail.
        blk_id = next((c for c in ["GEOID20", "GEOID10", "GEOID"]
                       if c in blocks.columns), None)
        if blk_id is None:
            raise KeyError(f"{slug}: no block GEOID column in {list(blocks.columns)}")

        blocks = blocks.merge(pop, left_on=blk_id, right_on="GEOID20", how="left")
        matched = blocks["pop"].notna().sum()
        if matched == 0:
            raise RuntimeError(
                f"{slug}: population merge matched 0 blocks "
                f"(block key '{blk_id}' vs census GEOID20). Check id formats.")
        if matched < 0.95 * len(blocks):
            log.warning(f"{slug}: only {matched}/{len(blocks)} blocks matched "
                        f"population; check geoid alignment")
        blocks["pop"] = blocks["pop"].fillna(0)
        # parent tract id = first 11 chars of block geoid
        blocks["tract_geoid"] = blocks[blk_id].str[:11]

        # reproject to equal-area to match raster CRS (EPSG:5070)
        blocks = blocks.to_crs(5070)
        tracts = tracts.to_crs(5070)

        blocks.to_file(blk_path, driver="GPKG")
        tracts.to_file(trc_path, driver="GPKG")
        log.info(f"{slug}: {len(blocks)} blocks, {len(tracts)} tracts, "
                 f"pop={int(blocks['pop'].sum()):,}")


if __name__ == "__main__":
    main()
