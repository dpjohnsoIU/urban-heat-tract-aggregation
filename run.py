"""
run.py - the orchestrator ("agent").

Executes stages 1-5 in order. Each stage skips cities whose checkpoint
outputs already exist, so re-running after a GEE stall or a partial
download resumes instead of recomputing.

Usage:
  python run.py                 # run all stages
  python run.py --from 3        # run stages 3,4,5 only
  python run.py --only 4        # run stage 4 only
  python run.py --status        # report which checkpoints exist per city

Stage 1 (GEE export) and the manual Drive->data/ download are the one
non-automated handoff: stage 1 launches export tasks, you wait for them
to finish and download the GeoTIFFs, then continue from stage 3.
"""
import os
import sys
import glob
import argparse
import subprocess

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
sys.path.insert(0, SRC)
from common import load_config, get_logger, city_slug
STAGES = {
    1: "stage1_landsat.py",
    2: "stage2_boundaries.py",
    3: "stage3_zonal.py",
    4: "stage4_classify.py",
    5: "stage5_report.py",
}


def status(cfg, log):
    checks = {
        "lst.tif": "_lst.tif",
        "blocks": "_blocks.gpkg",
        "tracts": "_tracts.gpkg",
        "block_lst": "_block_lst.parquet",
        "tract_lst": "_tract_lst.parquet",
        "results": "_results.parquet",
    }
    log.info(f"{'city':<28}" + "".join(f"{c:<12}" for c in checks))
    for city in cfg["cities"]:
        slug = city_slug(city["cbsa_geoid"])
        marks = []
        for _, suf in checks.items():
            p = os.path.join(cfg["paths"]["data"], f"{slug}{suf}")
            marks.append("ok" if (os.path.exists(p) and os.path.getsize(p) > 0) else "-")
        log.info(f"{city['name'][:27]:<28}" + "".join(f"{m:<12}" for m in marks))


def run_stage(n, log):
    script = os.path.join(SRC, STAGES[n])
    log.info(f"=== stage {n}: {STAGES[n]} ===")
    r = subprocess.run([sys.executable, script], cwd=SRC)
    if r.returncode != 0:
        log.error(f"stage {n} exited {r.returncode}; stopping")
        sys.exit(r.returncode)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="frm", type=int, default=1)
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--status", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    log = get_logger("run", cfg["paths"]["logs"])

    if args.status:
        status(cfg, log)
        return
    if args.only:
        run_stage(args.only, log)
        return
    for n in range(args.frm, 6):
        run_stage(n, log)
        if n == 1:
            log.info("Stage 1 launched GEE exports. When tasks finish, download "
                     "GeoTIFFs into data/, then: python run.py --from 3")
            log.info("(Stage 2 can run now in parallel; it needs no GEE output.)")


if __name__ == "__main__":
    main()
