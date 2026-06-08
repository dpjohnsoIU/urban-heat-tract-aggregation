r"""
build_si_allmetros.py - build the per-metro disparity tables on the per-group RATE RATIO
(minority residents understated / all minority residents, over the white analogue), the
metric used throughout the paper. Merges understated counts (topquint_under_pop, pop from
overstatement_per_metro.csv) with the per-metro rate ratio (hidden_ratio from
delta_hot_per_metro.csv) and names from config.yaml. Writes:
  table1_selected.tex     - main-text Table 1 (selected metros)
  si_table_allmetros.tex  - Supplementary Table S5 (all 54), a longtable

    python src\build_si_allmetros.py
"""
import csv, os, re, sys

def find(name):
    for p in [os.path.join("outputs", name), name, os.path.join("data", name)]:
        if os.path.exists(p):
            return p
    sys.exit(f"could not find {name} (looked in outputs/, ./, data/)")

def names():
    for p in ["config.yaml", os.path.join("config", "config.yaml")]:
        if os.path.exists(p):
            txt = open(p, encoding="utf-8", errors="replace").read()
            geos = re.findall(r'cbsa_geoid:\s*"?(\d{5})"?', txt)
            nms = re.findall(r'name:\s*"([^"]+)"', txt)
            return {g: nms[i + 1] for i, g in enumerate(geos) if i + 1 < len(nms)}
    return {}

def short(nm):
    city, rest = (nm.split(",", 1) + [" "])[:2] if "," in nm else (nm, " ")
    city = city.split("-")[0].strip()
    rest = rest.replace("Metro Area", "").replace("Micropolitan Statistical Area", "").strip()
    return (f"{city}, {rest.replace('-', '--')}".strip().rstrip(",")).strip()

def C(x):
    return f"{int(round(x)):,}".replace(",", "{,}")

over = {r["code"].zfill(5): r for r in csv.DictReader(open(find("overstatement_per_metro.csv")))}
rate = {r["code"].zfill(5): r for r in csv.DictReader(open(find("delta_hot_per_metro.csv")))}
nm = names()
rows = []
for code, o in over.items():
    if code not in rate:
        continue
    pop = float(o["pop"]); u = float(o["topquint_under_pop"]); rr = float(rate[code]["hidden_ratio"])
    rows.append((short(nm.get(code, code)), pop, u, 100 * u / pop, rr))
if not rows:
    sys.exit("no overlap between overstatement_per_metro.csv and delta_hot_per_metro.csv on code")
rows.sort(key=lambda x: -x[3])  # by understated share desc
tp = sum(r[1] for r in rows); tu = sum(r[2] for r in rows)
import statistics; med = statistics.median(r[4] for r in rows)
above = sum(1 for r in rows if r[4] > 1)
HDR = (r"Metropolitan area & Population & Understated $\geq$\SI{2}{\celsius} & "
       r"\% of metro & Rate ratio \\")

def line(r):
    return f"{r[0]} & {C(r[1])} & {C(r[2])} & {r[3]:.1f} & {r[4]:.2f} \\\\"

# main-text Table 1: top 6 by understated share, an ellipsis, the lowest-rate-ratio metro, pooled
sel = rows[:6]
low = min(rows, key=lambda r: r[4])
t1 = (
r"""\begin{table}[h]\centering
\caption{Heat-exposure understatement by census-tract averaging for selected metropolitan
areas, ordered by understated share. Understated population is the count living in blocks at
least \SI{2}{\celsius} hotter than their tract classification; the \emph{rate ratio} is the
rate at which non-white residents are understated (understated non-white residents divided by
all non-white residents) divided by the same rate for white residents, so values above 1 mean
minority residents are understated more often than white residents. The complete 54-metro
table appears as Supplementary Table~S5 and as machine-readable Supplementary Data.}
\label{tab:permetro}
\small
\begin{tabular}{lrrrr}
\toprule
""" + HDR + r"""
\midrule
""" + "\n".join(line(r) for r in sel) + r"""
\multicolumn{5}{c}{\textit{$\ldots$ remaining """ + str(len(rows) - 7) + r""" metropolitan areas $\ldots$}} \\
""" + line(low) + r"""
\midrule
\textbf{All """ + str(len(rows)) + r""" (pooled)} & """ + C(tp) + " & " + C(tu) +
f" & {100*tu/tp:.1f} & {med:.2f} (median) " + r"""\\
\bottomrule
\end{tabular}
\end{table}""")
open("table1_selected.tex", "w").write(t1)

# Supplementary Table S5: all metros
body = "\n".join(line(r) for r in rows)
s5 = (
r"""\begin{longtable}{lrrrr}
\caption{\textbf{Heat-exposure understatement by census-tract averaging, all """ + str(len(rows)) +
r""" metropolitan areas}, ordered by understated share. Rate ratio as defined in Table~1.
Complete version of main-text Table~1.}\label{stab:allmetros}\\
\toprule """ + HDR + r"""
\midrule
\endfirsthead
\multicolumn{5}{l}{\textit{Table~\ref{stab:allmetros}, continued}}\\
\toprule """ + HDR + r"""
\midrule
\endhead
\midrule \multicolumn{5}{r}{\textit{continued on next page}}\\
\endfoot
\bottomrule
\endlastfoot
""" + body + r"""
\midrule
\textbf{All """ + str(len(rows)) + r""" (pooled)} & """ + C(tp) + " & " + C(tu) +
f" & {100*tu/tp:.1f} & {med:.2f} (median) " + r"""\\
\end{longtable}""")
open("si_table_allmetros.tex", "w").write(s5)
print(f"wrote table1_selected.tex and si_table_allmetros.tex: {len(rows)} metros, "
      f"median rate ratio {med:.2f}, above 1 in {above}/{len(rows)}, "
      f"pooled understated {C(tu)} ({100*tu/tp:.1f}%)")
