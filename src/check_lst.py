"""
check_lst.py - verify the LST tif set against the config city list.

Reports which CBSAs have a usable tif in data/, which are missing, and which
look truncated (suspiciously small file, e.g. a Drive-full partial write).

  python src/check_lst.py            # report only
  python src/check_lst.py --export   # relaunch Stage 1 for the missing ones
                                      # (same as run.py --only 1, which already
                                      #  skips existing tifs; this just scopes
                                      #  the message to what's missing)

A tif is considered "suspicious" if it is much smaller than the median tif,
which usually means the Drive quota filled mid-write and the file is partial.
Delete suspicious tifs and re-export them.
"""
import os
import sys
import glob
import argparse
import subprocess

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_config, city_slug

SRC = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true",
                    help="relaunch Stage 1 for missing tifs")
    ap.add_argument("--min-mb", type=float, default=20.0,
                    help="flag tifs smaller than this many MB as suspicious")
    args = ap.parse_args()

    cfg = load_config()
    data = cfg["paths"]["data"]
    cities = [(c["cbsa_geoid"], c["name"]) for c in cfg["cities"]]

    present, missing, suspicious = [], [], []
    sizes = []
    for geoid, name in cities:
        tif = os.path.join(data, f"{city_slug(geoid)}_lst.tif")
        if os.path.exists(tif) and os.path.getsize(tif) > 0:
            mb = os.path.getsize(tif) / 1e6
            sizes.append(mb)
            present.append((geoid, name, mb))
        else:
            missing.append((geoid, name))

    # median-based truncation check
    if sizes:
        sizes_sorted = sorted(sizes)
        median = sizes_sorted[len(sizes_sorted) // 2]
        for geoid, name, mb in present:
            if mb < args.min_mb or mb < 0.25 * median:
                suspicious.append((geoid, name, mb))

    print(f"\n=== LST tifs: {len(present)}/{len(cities)} present ===")
    if suspicious:
        print(f"\n--- {len(suspicious)} SUSPICIOUS (possibly truncated; "
              f"delete and re-export) ---")
        for geoid, name, mb in suspicious:
            print(f"  {geoid}  {mb:6.1f} MB  {name[:50]}")
    if missing:
        print(f"\n--- {len(missing)} MISSING ---")
        for geoid, name in missing:
            print(f"  {geoid}  {name[:50]}")
    else:
        print("\nAll tifs present.")

    if args.export and missing:
        print(f"\nRelaunching Stage 1 for {len(missing)} missing tifs "
              f"(existing tifs are skipped automatically)...")
        subprocess.run([sys.executable, os.path.join(SRC, "stage1_landsat.py")],
                       cwd=SRC)
    elif args.export:
        print("\nNothing missing; no export needed.")


if __name__ == "__main__":
    main()
