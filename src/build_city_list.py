"""
build_city_list.py - select all CBSAs with 2020 population over a threshold
and write them into config/config.yaml's `cities:` block automatically.

Reproducible selection rule (state this in methods): every metropolitan/
micropolitan CBSA whose 2020 decennial total population (P1_001N) exceeds
--floor (default 1,000,000), as reported by the Census API at the CBSA
geography level.

Usage:
  python src/build_city_list.py --floor 1000000

Writes the new city list into config.yaml in place, preserving everything
above the `cities:` key and the `paths:` block below it. Sets stratum to
"" (unknown) for auto-added metros; you can hand-label later if you want
the stratified grouping, but the heterogeneity regression does not need it.
"""
import os
import sys
import argparse
import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, get_logger

CBSA_POP_URL = "https://api.census.gov/data/2020/dec/pl"


def fetch_cbsa_pops(key, log):
    params = {"get": "P1_001N,NAME", "for": "metropolitan statistical area/micropolitan statistical area:*"}
    if key:
        params["key"] = key
    r = requests.get(CBSA_POP_URL, params=params, timeout=120)
    if not (r.status_code == 200 and r.text.strip().startswith("[")):
        raise RuntimeError(f"CBSA pop fetch failed: {r.status_code} {r.text[:200]!r}")
    rows = r.json()
    cols, data = rows[0], rows[1:]
    out = []
    geo_col = cols[-1]  # the geography id column name
    for row in data:
        rec = dict(zip(cols, row))
        pop = int(rec["P1_001N"])
        geoid = rec[geo_col]
        name = rec["NAME"]
        out.append((geoid, name, pop))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--floor", type=int, default=1_000_000)
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("build_city_list", cfg["paths"]["logs"])
    key = os.environ.get("CENSUS_API_KEY")
    if not key:
        log.warning("CENSUS_API_KEY not set; CBSA-level call may still work but set it to be safe")

    pops = fetch_cbsa_pops(key, log)
    selected = sorted([p for p in pops if p[2] >= args.floor],
                      key=lambda x: -x[2])
    # keep only metropolitan (name contains 'Metro'); micros won't exceed 1M anyway
    selected = [s for s in selected if "Metro" in s[1] or args.floor < 50000]
    log.info(f"{len(selected)} CBSAs over {args.floor:,}")

    # build the cities: YAML block
    lines = ["cities:"]
    for geoid, name, pop in selected:
        safe = name.replace('"', "'")
        lines.append(f'  - {{name: "{safe}", cbsa_geoid: "{geoid}", stratum: "", pop: {pop}}}')
    cities_block = "\n".join(lines) + "\n"

    # splice into config.yaml: replace from `cities:` up to (but not including) `paths:`
    cfg_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                            "config", "config.yaml")
    with open(cfg_path) as f:
        text = f.read()
    before = text.split("\ncities:")[0]
    after = "\npaths:" + text.split("\npaths:", 1)[1]
    new_text = before + "\n" + cities_block + after
    with open(cfg_path, "w") as f:
        f.write(new_text)
    log.info(f"wrote {len(selected)} cities into {cfg_path}")
    for geoid, name, pop in selected[:5]:
        log.info(f"  e.g. {geoid}  {name}  {pop:,}")


if __name__ == "__main__":
    main()
