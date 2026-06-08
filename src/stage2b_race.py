"""
Stage 2b - block-level race/ethnicity (decennial P2) for each metro.

Pulls the P2 table (race by Hispanic origin, 2020 PL 94-171) per county and
merges the group counts onto the block_lst parquet produced by Stage 3, keyed
on block_geoid. Run AFTER Stage 3 (needs <slug>_block_lst.parquet).

P2 groups kept (mutually exclusive, sum to total):
  P2_001N total
  P2_002N Hispanic or Latino (any race)
  P2_005N NH White alone
  P2_006N NH Black alone
  P2_007N NH American Indian/Alaska Native alone
  P2_008N NH Asian alone
  P2_009N NH Native Hawaiian/Pacific Islander alone
  P2_010N NH Some Other Race alone
  P2_011N NH Two or More Races

Derives: white = NH White; poc = total - NH White. (Standard heat-EJ binary.)

Checkpoint: presence of race columns in <slug>_block_lst.parquet
"""
import os
import time
import requests
import pandas as pd

from common import load_config, get_logger, city_slug

P2_URL = "https://api.census.gov/data/2020/dec/pl"
P2_VARS = ["P2_001N", "P2_002N", "P2_005N", "P2_006N", "P2_007N",
           "P2_008N", "P2_009N", "P2_010N", "P2_011N"]
P2_RENAME = {
    "P2_001N": "race_total", "P2_002N": "hispanic", "P2_005N": "nh_white",
    "P2_006N": "nh_black", "P2_007N": "nh_aian", "P2_008N": "nh_asian",
    "P2_009N": "nh_nhpi", "P2_010N": "nh_other", "P2_011N": "nh_multi",
}


def fetch_block_race(state, county, key, log):
    params = {"get": ",".join(P2_VARS), "for": "block:*",
              "in": f"state:{state} county:{county}"}
    if key:
        params["key"] = key
    for attempt in range(4):
        r = requests.get(P2_URL, params=params, timeout=120)
        if r.status_code == 200 and r.text.strip().startswith("["):
            rows = r.json()
            cols, data = rows[0], rows[1:]
            df = pd.DataFrame(data, columns=cols)
            for v in P2_VARS:
                df[v] = pd.to_numeric(df[v], errors="coerce").fillna(0)
            df["GEOID20"] = df["state"] + df["county"] + df["tract"] + df["block"]
            df = df.rename(columns=P2_RENAME)
            return df[["GEOID20"] + list(P2_RENAME.values())]
        log.warning(f"P2 {state}{county} attempt {attempt}: "
                    f"status={r.status_code} body={r.text[:120]!r}")
        time.sleep(2 ** attempt)
    raise RuntimeError(f"P2 fetch failed {state}{county}")


def main():
    cfg = load_config()
    log = get_logger("stage2b_race", cfg["paths"]["logs"])
    key = os.environ.get("CENSUS_API_KEY")

    # reuse the county crosswalk Stage 2 already built
    xwalk_path = os.path.join(cfg["paths"]["data"], "cbsa_county_xwalk.csv")
    if not os.path.exists(xwalk_path):
        log.error("cbsa_county_xwalk.csv missing; run Stage 2 first")
        return
    xwalk = pd.read_csv(xwalk_path, dtype=str)

    for city in cfg["cities"]:
        geoid = city["cbsa_geoid"]
        slug = city_slug(geoid)
        blk_p = os.path.join(cfg["paths"]["data"], f"{slug}_block_lst.parquet")
        if not os.path.exists(blk_p):
            log.warning(f"{slug}: no block_lst parquet (run Stage 3 first), skipping")
            continue
        blocks = pd.read_parquet(blk_p)
        if "nh_white" in blocks.columns:
            log.info(f"{slug}: race already merged, skipping")
            continue

        counties = xwalk[xwalk["cbsa"] == geoid]
        frames = []
        for _, row in counties.iterrows():
            st = str(row["state"]).zfill(2)
            co = str(row["county"]).zfill(3)
            frames.append(fetch_block_race(st, co, key, log))
        race = pd.concat(frames, ignore_index=True)

        merged = blocks.merge(race, left_on="block_geoid", right_on="GEOID20", how="left")
        matched = merged["race_total"].notna().sum()
        if matched == 0:
            raise RuntimeError(f"{slug}: race merge matched 0 blocks; check geoid format")
        if matched < 0.95 * len(merged):
            log.warning(f"{slug}: only {matched}/{len(merged)} blocks matched race")
        for c in P2_RENAME.values():
            merged[c] = merged[c].fillna(0)
        merged["poc"] = merged["race_total"] - merged["nh_white"]
        merged = merged.drop(columns=["GEOID20"])
        merged.to_parquet(blk_p)
        tot = merged["race_total"].sum()
        pocpct = 100 * merged["poc"].sum() / max(tot, 1)
        log.info(f"{slug}: race merged, {matched}/{len(merged)} blocks, "
                 f"metro POC share {pocpct:.1f}%")


if __name__ == "__main__":
    main()
