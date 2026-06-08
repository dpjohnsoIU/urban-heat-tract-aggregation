r"""
segregation.py - does residential segregation predict the heat-misclassification
disparity? Computes, per metropolitan area:
  - the disparity ratio of the >=2 C top-quintile understated population
    (non-white share of understated / non-white share of metro), the headline quantity;
  - the block-level dissimilarity index between non-white and NH-white residents
    (the standard evenness measure of segregation), plus Black-white and Hispanic-white
    variants for reference.
Then regresses the disparity ratio on non-white/white dissimilarity across the 54 metros
with OLS and HC1 robust standard errors, and plots it.

Reads the same parquets as the rest of the pipeline. Outputs:
  outputs/segregation_per_metro.csv
  outputs/figS_segregation.pdf  (+ .png)

    python src\segregation.py
"""
import glob, os, re, sys
import numpy as np, pandas as pd

DATA = "data"; EXCLUDE = {"41980", "46520"}; GUARD = 2.0; K = 5


def codes():
    out = []
    for f in glob.glob(os.path.join(DATA, "cbsa_*_block_lst.parquet")):
        m = re.search(r"cbsa_(\d+)_block_lst", os.path.basename(f))
        if m and m.group(1) not in EXCLUDE:
            out.append(m.group(1))
    return sorted(set(out))


def names():
    for p in ["config.yaml", os.path.join("config", "config.yaml"), "../config.yaml"]:
        if os.path.exists(p):
            txt = open(p, encoding="utf-8").read(); d = {}
            for m in re.finditer(r'cbsa_geoid:\s*"?(\d{5})"?.*', txt):
                nm = re.search(r'name:\s*"([^"]+)"', m.group(0))
                d[m.group(1)] = re.split(r"[,\-/]", nm.group(1))[0].strip() if nm else m.group(1)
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
    bad = {gcol, "pop", "n_pixels", "count"}; best = bestmed = None
    for c in df.columns:
        if c in bad: continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() < 0.5: continue
        med = s.median()
        if 0 < med < 60 and (best is None or abs(med - 30) < abs(bestmed - 30)):
            best, bestmed = c, med
    return best


def dissimilarity(a, b):
    """Index of dissimilarity between group counts a and b across blocks (0..1)."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    A, B = a.sum(), b.sum()
    if A <= 0 or B <= 0:
        return np.nan
    return 0.5 * np.abs(a / A - b / B).sum()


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
    qb = klass(b["lst"].values, cuts); qt = klass(b["tract_lst"].values, cuts)
    hidden = (qb == K) & (qt < K) & (b["lst"].values - b["tract_lst"].values >= GUARD)
    pop = b["pop"].values; Hp = pop[hidden].sum(); P = pop.sum()
    if Hp <= 0 or P <= 0:
        return None
    white = b["nh_white"].clip(lower=0).values if "nh_white" in b else np.zeros(len(b))
    nonwhite = (b["poc"].clip(lower=0).values if "poc" in b
                else (b["race_total"] - b["nh_white"]).clip(lower=0).values)
    black = b["nh_black"].clip(lower=0).values if "nh_black" in b else np.zeros(len(b))
    hisp = b["hispanic"].clip(lower=0).values if "hispanic" in b else np.zeros(len(b))
    nw_disp = (nonwhite[hidden].sum() / Hp) / (nonwhite.sum() / P) if nonwhite.sum() > 0 else np.nan
    return {"code": code, "metro_pop": P, "hidden_pop": Hp,
            "nonwhite_disp": nw_disp,
            "D_nonwhite_white": dissimilarity(nonwhite, white),
            "D_black_white": dissimilarity(black, white),
            "D_hispanic_white": dissimilarity(hisp, white)}


def ols_robust(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]; n = len(x)
    X = np.column_stack([np.ones(n), x])
    XtXi = np.linalg.inv(X.T @ X); beta = XtXi @ (X.T @ y)
    resid = y - X @ beta
    meat = (X * resid[:, None]).T @ (X * resid[:, None])
    cov = XtXi @ meat @ XtXi * (n / (n - 2))            # HC1
    se = np.sqrt(np.diag(cov)); r = np.corrcoef(x, y)[0, 1]
    t = beta[1] / se[1]
    try:
        from scipy import stats; p = 2 * stats.t.sf(abs(t), n - 2)
    except Exception:
        p = 2 * 0.5 * np.exp(-0.717 * abs(t) - 0.416 * t * t)
    return dict(slope=beta[1], intercept=beta[0], slope_se=se[1], r2=r * r, p=p, n=n)


def main():
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        sys.exit("matplotlib required: conda install matplotlib")
    nm = names()
    rows = [r for r in (metro_row(c) for c in codes()) if r is not None]
    if not rows:
        sys.exit("No metros found in data/.")
    d = pd.DataFrame(rows); d["label"] = d["code"].map(lambda c: nm.get(c, c))
    os.makedirs("outputs", exist_ok=True)
    d.to_csv(os.path.join("outputs", "segregation_per_metro.csv"), index=False)

    fit = ols_robust(d["D_nonwhite_white"], d["nonwhite_disp"])
    print(f"{len(d)} metros. Disparity ratio vs non-white/white dissimilarity:")
    print(f"  slope = {fit['slope']:.3f} (robust SE {fit['slope_se']:.3f}), "
          f"r2 = {fit['r2']:.3f}, p = {fit['p']:.3g}, n = {fit['n']}")
    print(f"  dissimilarity range {d.D_nonwhite_white.min():.2f}-{d.D_nonwhite_white.max():.2f}, "
          f"disparity range {d.nonwhite_disp.min():.2f}-{d.nonwhite_disp.max():.2f}")

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    ax.axhline(1.0, color="0.7", lw=0.8, ls="--", zorder=1)
    ax.scatter(d["D_nonwhite_white"], d["nonwhite_disp"], s=34, color="#c0392b",
               edgecolor="white", lw=0.5, zorder=3)
    xs = np.linspace(d["D_nonwhite_white"].min(), d["D_nonwhite_white"].max(), 100)
    ax.plot(xs, fit["intercept"] + fit["slope"] * xs, color="0.2", lw=1.4, zorder=2)
    pstr = "p < 0.001" if fit["p"] < 0.001 else f"p = {fit['p']:.3f}"
    ax.text(0.04, 0.96,
            f"slope = {fit['slope']:.2f} $\\pm$ {fit['slope_se']:.2f}\n"
            f"$r^2$ = {fit['r2']:.2f}\n{pstr}\nn = {fit['n']}",
            transform=ax.transAxes, va="top", fontsize=9)
    # label the most segregated metros
    for _, r in d.nlargest(6, "D_nonwhite_white").iterrows():
        ax.annotate(r["label"], (r["D_nonwhite_white"], r["nonwhite_disp"]), fontsize=7,
                    xytext=(4, 3), textcoords="offset points", color="0.2")
    ax.set_xlabel("Block-level non-white / white dissimilarity index", fontsize=9)
    ax.set_ylabel("Non-white disparity ratio ($\\geq$2 $^{\\circ}$C understated)", fontsize=9)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join("outputs", f"figS_segregation.{ext}"), dpi=200, bbox_inches="tight")
    print("Wrote outputs/figS_segregation.pdf (+ .png) and segregation_per_metro.csv")


if __name__ == "__main__":
    main()
