r"""
spatial_segregation.py - is the disparity segregation-driven where segregation is
strong, even though the population-weighted national pool hides it?

Reads the two per-metro CSVs already produced (delta_hot_per_metro.csv,
segregation_per_metro.csv), merges them, and:
  1. maps each metro's hidden-rate ratio (non-white hidden / all non-white, over the
     white analogue) so regional structure is visible rather than averaged away;
  2. decomposes that ratio multiplicatively into exposure (over-representation in hot
     blocks) and conditional dilution (per-block hiding, non-white vs white), and
     regresses the ratio and each component on the non-white/white dissimilarity index,
     every metro weighted equally, with HC1 robust standard errors.

    python src\spatial_segregation.py
"""
import os, sys
import numpy as np, pandas as pd

OUT = "outputs"
TIGER_YEAR = 2023
NONCONUS = {"02", "15", "60", "66", "69", "72", "78"}


def ols_robust(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    m = np.isfinite(x) & np.isfinite(y); x, y = x[m], y[m]; n = len(x)
    X = np.column_stack([np.ones(n), x])
    XtXi = np.linalg.inv(X.T @ X); beta = XtXi @ (X.T @ y)
    resid = y - X @ beta
    meat = (X * resid[:, None]).T @ (X * resid[:, None])
    cov = XtXi @ meat @ XtXi * (n / (n - 2))
    se = np.sqrt(np.diag(cov)); r = np.corrcoef(x, y)[0, 1]; t = beta[1] / se[1]
    try:
        from scipy import stats; p = 2 * stats.t.sf(abs(t), n - 2)
    except Exception:
        p = 2 * 0.5 * np.exp(-0.717 * abs(t) - 0.416 * t * t)
    return dict(slope=beta[1], se=se[1], r2=r * r, p=p, n=n, b0=beta[0])


def geocode(codes_list):
    import pygris
    cb = pygris.core_based_statistical_areas(year=TIGER_YEAR)
    col = "GEOID" if "GEOID" in cb.columns else "CBSAFP"
    cb = cb[cb[col].isin(codes_list)].to_crs(5070)
    cen = cb.geometry.centroid
    pts = {g: (x, y) for g, x, y in zip(cb[col], cen.x, cen.y)}
    st = pygris.states(year=TIGER_YEAR, cb=True)
    sf = "STATEFP" if "STATEFP" in st.columns else "GEOID"
    st = st[~st[sf].str[:2].isin(NONCONUS)].to_crs(5070)
    return pts, st


def main():
    try:
        import matplotlib; matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import TwoSlopeNorm
    except ImportError:
        sys.exit("matplotlib required")
    dh = os.path.join(OUT, "delta_hot_per_metro.csv")
    sg = os.path.join(OUT, "segregation_per_metro.csv")
    for f in (dh, sg):
        if not os.path.exists(f):
            sys.exit(f"missing {f}; run delta_hot.py and segregation.py first")
    a = pd.read_csv(dh, dtype={"code": str}); a["code"] = a["code"].str.zfill(5)
    b = pd.read_csv(sg, dtype={"code": str}); b["code"] = b["code"].str.zfill(5)
    d = a.merge(b[["code", "D_nonwhite_white", "D_black_white", "hidden_pop", "label"]],
                on="code", how="inner")
    d["dilution_ratio"] = d["nw_und_rate_hot"] / d["wh_und_rate_hot"]
    d = d.replace([np.inf, -np.inf], np.nan)

    print(f"{len(d)} metros, every metro weighted equally.")
    print(f"  hidden-rate ratio: median {d.hidden_ratio.median():.2f}, "
          f"range {d.hidden_ratio.min():.2f}-{d.hidden_ratio.max():.2f}, "
          f"above 1 in {(d.hidden_ratio>1).sum()}/{len(d)}")
    print("Unweighted OLS on non-white/white dissimilarity (HC1 robust SE):")
    for col, lab in [("hidden_ratio", "hidden-rate ratio "),
                     ("exposure_ratio", "exposure ratio    "),
                     ("dilution_ratio", "dilution ratio    ")]:
        f = ols_robust(d["D_nonwhite_white"], d[col])
        ps = "p<0.001" if f["p"] < 0.001 else f"p={f['p']:.3f}"
        print(f"  {lab} ~ D: slope {f['slope']:+.2f} (SE {f['se']:.2f}), r2 {f['r2']:.3f}, {ps}, n {f['n']}")

    try:
        pts, states = geocode(d["code"].tolist())
    except Exception as e:
        sys.exit(f"pygris geocoding failed ({e}); CSVs merged but no map.")
    d["xy"] = d["code"].map(pts); d = d[d["xy"].notna()].copy()
    d["x"] = d["xy"].map(lambda t: t[0]); d["y"] = d["xy"].map(lambda t: t[1])

    # MAP: per-metro hidden-rate ratio, diverging at parity
    fig, ax = plt.subplots(figsize=(9, 5.8))
    states.boundary.plot(ax=ax, color="0.8", linewidth=0.5)
    pm = d["hidden_pop"].fillna(d["hidden_pop"].median())
    size = 30 + 300 * np.sqrt(pm / pm.max())
    vmax = max(1.6, np.nanpercentile(d["hidden_ratio"], 95))
    norm = TwoSlopeNorm(vmin=min(0.6, d["hidden_ratio"].min()), vcenter=1.0, vmax=vmax)
    sc = ax.scatter(d["x"], d["y"], s=size, c=d["hidden_ratio"], cmap="RdBu_r", norm=norm,
                    edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_axis_off(); ax.set_aspect("equal")
    cb = fig.colorbar(sc, ax=ax, fraction=0.03, pad=0.02); cb.ax.axhline(1.0, color="k", lw=0.8)
    cb.set_label("hidden-rate ratio, non-white / white (1 = parity)", fontsize=8)
    ax.set_title("Per-metro disparity in being hidden by tract averaging\n"
                 "(marker size scales with the number of residents hidden)", fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig5_disparity_map.{ext}"), dpi=200, bbox_inches="tight")

    # DECOMPOSITION scatters vs dissimilarity
    fig2, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    for ax, (col, lab) in zip(axes, [("hidden_ratio", "hidden-rate ratio"),
                                      ("exposure_ratio", "exposure ratio"),
                                      ("dilution_ratio", "dilution ratio")]):
        f = ols_robust(d["D_nonwhite_white"], d[col])
        ax.axhline(1.0, color="0.8", lw=0.8, ls="--")
        ax.scatter(d["D_nonwhite_white"], d[col], s=24, color="#c0392b", edgecolor="white", lw=0.4)
        xs = np.linspace(d["D_nonwhite_white"].min(), d["D_nonwhite_white"].max(), 50)
        ax.plot(xs, f["b0"] + f["slope"] * xs, color="0.2", lw=1.3)
        ps = "p<0.001" if f["p"] < 0.001 else f"p={f['p']:.3f}"
        ax.text(0.04, 0.96, f"slope {f['slope']:+.2f}\n$r^2$ {f['r2']:.2f}\n{ps}",
                transform=ax.transAxes, va="top", fontsize=8)
        ax.set_xlabel("non-white/white dissimilarity", fontsize=8.5)
        ax.set_title(lab, fontsize=9)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    fig2.tight_layout()
    for ext in ("pdf", "png"):
        fig2.savefig(os.path.join(OUT, f"figS_segregation_decomp.{ext}"), dpi=200, bbox_inches="tight")
    print("Wrote fig5_disparity_map (main text) and figS_segregation_decomp (SI) (pdf+png).")


if __name__ == "__main__":
    main()
