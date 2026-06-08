r"""
group_disaggregation.py - Supplementary Figure S1.

For each of the 54 metros, computes the disparity ratio of the
>=2 C top-quintile understated population for each racial/ethnic group
(NH Black, Hispanic, NH Asian) -- the group's share of the hidden-hottest
population divided by its share of the metro -- and renders a metros-by-groups
heatmap with each metro's leading group marked. Shows that the dominant axis
of disparity varies by metropolitan area.

Reads the same parquets as the rest of the pipeline. Outputs:
  outputs/group_disparity_per_metro.csv
  outputs/figS_group_disaggregation.pdf  (drop into the Figure S1 slot)

    python src\group_disaggregation.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"
EXCLUDE = {"41980", "46520"}                 # San Juan, Honolulu -> 54
GUARD = 2.0
K = 5
GROUPS = [("nh_black", "NH Black"), ("hispanic", "Hispanic"), ("nh_asian", "NH Asian")]


def codes():
    out = []
    for f in glob.glob(os.path.join(DATA, "cbsa_*_block_lst.parquet")):
        m = re.search(r"cbsa_(\d+)_block_lst", os.path.basename(f))
        if m and m.group(1) not in EXCLUDE:
            out.append(m.group(1))
    return sorted(set(out))


def names():
    """Map CBSA code -> short label from config.yaml, if available."""
    for p in ["config.yaml", os.path.join("config", "config.yaml"), "../config.yaml"]:
        if os.path.exists(p):
            txt = open(p, encoding="utf-8").read()
            d = {}
            for m in re.finditer(r'cbsa_geoid:\s*"?(\d{5})"?.*', txt):
                line = m.group(0)
                nm = re.search(r'name:\s*"([^"]+)"', line)
                short = (nm.group(1) if nm else m.group(1))
                short = re.split(r"[,\-/]", short)[0].strip()
                d[m.group(1)] = short
            if d:
                return d
    return {}


def wq(v, w, q):
    v = np.asarray(v, float); w = np.asarray(w, float)
    m = np.isfinite(v) & np.isfinite(w) & (w > 0); v, w = v[m], w[m]
    o = np.argsort(v); v, w = v[o], w[o]
    cw = np.cumsum(w); cw = (cw - 0.5 * w) / w.sum()
    return np.interp(q, cw, v)


def klass(x, cuts):
    return np.searchsorted(cuts, np.asarray(x, float), side="right") + 1


def detect_lst(df, gcol):
    bad = {gcol, "pop", "n_pixels", "count"}
    best = bestmed = None
    for c in df.columns:
        if c in bad: continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5: continue
        med = s.median()
        if 0 < med < 60 and (best is None or abs(med - 30) < abs(bestmed - 30)):
            best, bestmed = c, med
    return best


def metro_row(code):
    bp = os.path.join(DATA, f"cbsa_{code}_block_lst.parquet")
    tp = os.path.join(DATA, f"cbsa_{code}_tract_lst.parquet")
    if not (os.path.exists(bp) and os.path.exists(tp)):
        return None
    b = pd.read_parquet(bp)
    b["block_geoid"] = b["block_geoid"].astype(str).str.zfill(15)
    b = b[np.isfinite(b["lst"]) & (b["pop"] >= 0)].copy()
    b["tract_geoid"] = b["block_geoid"].str[:11]
    t = pd.read_parquet(tp)
    tg = next((c for c in ["tract_geoid", "GEOID", "GEOID20", "geoid"] if c in t.columns), None)
    tl = detect_lst(t, tg)
    if tg is None or tl is None:
        return None
    t = t.rename(columns={tg: "tract_geoid", tl: "tract_lst"})
    t["tract_geoid"] = t["tract_geoid"].astype(str).str.zfill(11)
    b = b.merge(t[["tract_geoid", "tract_lst"]], on="tract_geoid", how="left")

    cuts = wq(b["lst"].values, b["pop"].values, np.arange(1, K) / K)
    qb = klass(b["lst"].values, cuts)
    qt = klass(b["tract_lst"].values, cuts)
    delta = b["lst"].values - b["tract_lst"].values
    hidden = (qb == K) & (qt < K) & (delta >= GUARD)      # top-quintile understated
    pop = b["pop"].values
    Hp = pop[hidden].sum(); P = pop.sum()
    if Hp <= 0 or P <= 0:
        return None
    row = {"code": code, "metro_pop": P, "hidden_pop": Hp}
    for col, _ in GROUPS:
        g = b[col].clip(lower=0).values if col in b else np.zeros(len(b))
        sh_hidden = g[hidden].sum() / Hp
        sh_metro = g.sum() / P
        row[col] = (sh_hidden / sh_metro) if sh_metro > 0 else np.nan
    return row


def main():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm
    except ImportError:
        sys.exit("matplotlib is required: pip install matplotlib  (or conda install matplotlib)")

    nm = names()
    rows = [r for r in (metro_row(c) for c in codes()) if r is not None]
    if not rows:
        sys.exit("No metros found in data/.")
    d = pd.DataFrame(rows)
    gcols = [c for c, _ in GROUPS]
    d["dominant"] = d[gcols].idxmax(axis=1)
    d["label"] = d["code"].map(lambda c: nm.get(c, c))
    os.makedirs("outputs", exist_ok=True)
    d.to_csv(os.path.join("outputs", "group_disparity_per_metro.csv"), index=False)
    print(f"{len(d)} metros. Dominant-group counts:")
    for c, lab in GROUPS:
        print(f"  {lab:10s}: {(d.dominant == c).sum()}")

    # sort: cluster by dominant group, then by that group's ratio (desc)
    order = {c: i for i, (c, _) in enumerate(GROUPS)}
    d["_k"] = d["dominant"].map(order)
    d["_v"] = d.apply(lambda r: r[r["dominant"]], axis=1)
    d = d.sort_values(["_k", "_v"], ascending=[True, False]).reset_index(drop=True)

    M = d[gcols].values.astype(float)
    labels = [lab for _, lab in GROUPS]
    vmax = np.nanpercentile(M, 98)
    norm = TwoSlopeNorm(vmin=min(0.5, np.nanmin(M)), vcenter=1.0, vmax=max(1.6, vmax))

    fig, ax = plt.subplots(figsize=(6.4, 12.5))
    im = ax.imshow(M, aspect="auto", cmap="RdBu_r", norm=norm)
    ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, fontsize=10)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d["label"], fontsize=6.5)
    ax.tick_params(length=0)
    # mark each metro's dominant group
    for i, dom in enumerate(d["dominant"]):
        ax.plot(gcols.index(dom), i, marker="o", ms=3.2,
                mfc="black", mec="white", mew=0.4)
    ax.set_xlabel("Disparity ratio of the $\\geq$2$\\,^{\\circ}$C understated population\n"
                  "(group share of understated / group share of metro)", fontsize=8.5)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.ax.axhline(1.0, color="k", lw=0.8)
    cb.set_label("disparity ratio (1 = parity)", fontsize=8)
    ax.set_title("Group disaggregation of the understated population\n"
                 "(dot = metro's leading group)", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("outputs", f"figS_group_disaggregation.{ext}"),
                    dpi=200, bbox_inches="tight")
    print("Wrote outputs/figS_group_disaggregation.pdf (+ .png) and group_disparity_per_metro.csv")


if __name__ == "__main__":
    main()
