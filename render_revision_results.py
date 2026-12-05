"""Build manuscript tables and figures from revision_analysis.py outputs."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq, minimize_scalar

from revision_analysis import delta

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
ROWS = json.loads((TABLES/"revision_fits.json").read_text())
if len(ROWS) != 8:
    raise ValueError("The source data must contain eight configurations")
ROWS.sort(key=lambda row: (row["j_ref"] != .9, row["family"], row["q"]))
WIDTHS = ("0.0", "0.02", "0.05")


def name(row):
    label = "Bardeen" if row["family"] == "B" else "Kerr--Newman"
    return label if row["j_ref"] == .9 else label+r"$^\ast$"


def fit(row, width="0.0"):
    return row["joint"][width]["0.01"]


def write_rows(file, lines):
    (TABLES/file).write_text(" \\\\\n".join(lines)+" \\\\\n")


hot_rows, wide_rows, fixed_rows, mass_rows = [], [], [], []
for row in ROWS:
    family, q = name(row), row["q"]
    if row["j_ref"] == .9:
        spin, error = row["windows"]["hot_1601"]["stable"]
        hot_rows.append(f"{family} & {q:.3f} & {row['j']:.4f} & {spin:.4f} & {error:.3f}")
    result = row["windows"]["wide_1601"]
    jf, ef = result["free"]
    js, es = result["stable"]
    marker = r"$^\dagger$" if result["boundary_active"] else ""
    wide_rows.append(f"{family} & {q:.3f} & {result['xmax']:.5f} & {jf:.4f} & {ef:.3f} & {js:.4f}{marker} & {es:.3f}")
    fixed = fit(row)
    fixed_rows.append(f"{family} & {q:.3f} & {fixed['E']['j']:.4f} & {fixed['C']['chi2']:.4f} & "
                      f"{fixed['E']['chi2']:.4f} & {fixed['delta_chi2']:.4f} & {fixed['sensitivity_ratio']:.3f}")

    def cell(width):
        values = fit(row, width)
        a, b = values["C"]["psi_residual_pct"]
        return f"{values['delta_chi2']:.4f} & ({a:+.2f}, {b:+.2f})"
    mass_rows.append(f"{family} & {q:.3f} & " + " & ".join(cell(width) for width in WIDTHS))

for file, lines in [("revision_hot.tex", hot_rows), ("revision_wide.tex", wide_rows),
                    ("revision_fixed.tex", fixed_rows), ("revision_mass.tex", mass_rows)]:
    write_rows(file, lines)

def limits(width):
    changes = [fit(row, width)["delta_chi2"] for row in ROWS]
    return f"{min(changes):.3f}--{max(changes):.3f}"

largest = max(ROWS, key=lambda row: fit(row, "0.05")["delta_chi2"])
fixed = fit(largest)
free = fit(largest, "0.05")
(TABLES/"revision_mass_text.tex").write_text(
    f"Table~\\ref{{tab:free_mass}} gives the incremental mismatch and the signed spin-holonomy residuals "
    f"at the fit that excludes those observables. At 1 percent shadow weight, $\\Delta\\chi^2$ ranges "
    f"over {limits('0.0')} with fixed mass, {limits('0.02')} with a 2 percent mass range, and "
    f"{limits('0.05')} with a 5 percent range. For the Bardeen-type target with $g/M=0.425$, "
    f"the 5 percent mass range lowers the orbital-only mismatch from {fixed['C']['chi2']:.2f} "
    f"to {free['C']['chi2']:.2f} and the full mismatch from {fixed['E']['chi2']:.2f} to "
    f"{free['E']['chi2']:.2f}. The difference grows because the orbital-only fit gains more from "
    f"the extra mass freedom. This difference describes model separation under the chosen weights "
    f"and mass bounds.\n")
(TABLES/"revision_abstract.tex").write_text(
    r"Different rotating compact-object geometries can have the same shadow area. For a one-function "
    r"class of stationary axisymmetric metrics containing Kerr, Kerr--Newman and a rotating Bardeen-type "
    r"geometry, the proper-time rotation frequency of a symmetry-adapted orbital frame obeys "
    r"$\omega_{\rm s}=\Omega/(1-a\Omega)$ for prograde circular equatorial geodesics. We identify the "
    r"metric cancellation that produces this relation and show how changing the radial component "
    r"breaks it. The accumulated spin holonomy remains sensitive to the deformation through the redshift. "
    r"A fixed-frequency expansion gives the effective Kerr spin shift that absorbs this dependence at "
    r"a single frequency. In eight shadow-area-matched configurations, adding spin holonomy to shadow, "
    r"ISCO and epicyclic observables increases the minimum weighted squared mismatch by "
    f"{limits('0.0')} at fixed mass and {limits('0.05')} when the Kerr mass may vary by 5 percent "
    r"at fixed distance, under illustrative weights. Large wide-window holonomy residuals arise when the "
    r"requirement of a stable high-frequency orbit bounds the Kerr spin. An observational interpretation "
    "requires a model linking these quantities to measurements.\n")
(TABLES/"revision_conclusion_text.tex").write_text(
    f"At 1 percent shadow weight, the incremental mismatch from spin holonomy is {limits('0.0')} "
    f"at fixed mass and {limits('0.05')} with a 5 percent range in the Kerr mass at fixed distance. "
    r"The local fixed-mass sensitivity to squared deformation, after projecting out the spin, rises by "
    r"approximately 1--5 percent. These results are conditional on the adopted diagonal covariance and "
    "the bounds on the fitted parameters.\n")

feasibility = json.loads((TABLES/"fixed_scale_feasibility.json").read_text())
threshold_lines = []
for family in ("B", "KN"):
    for spin in (.3, .5, .7, .9):
        group = [case for case in feasibility if case["family"] == family and case["spin"] == spin]
        fields = []
        for case in group:
            roots = case["brackets"]
            first_grid = next((row["q"] for row in case["samples"] if row["mismatch"] > 1), None)
            q = f"{roots[0]['q']:.4f}" if roots else r"\textemdash"
            sample = f"{first_grid:.2f}" if first_grid is not None else r"\textemdash"
            fields.append(f"{sample} & {q}")
        label = "Bardeen" if family == "B" else "Kerr--Newman"
        threshold_lines.append(f"{label} & {spin:.1f} & " + " & ".join(fields))
write_rows("revision_threshold.tex", threshold_lines)
max_brackets = max(len(case["brackets"]) for case in feasibility)
(TABLES/"revision_threshold_text.tex").write_text(
    r"\paragraph{Refined fixed-scale check.} At fixed mass and inclination we minimized the "
    r"weighted maximum residual over continuous Kerr spin in $[0,0.998]$. We checked the subextremal "
    r"deformation domain on a $0.005$ grid and refined all bracketed crossings. "
    f"The finer scan bracketed at most {max_brackets} crossing per case. "
    r"At the two cap-limited crossings ($j_{\rm def}=0.9$, 5 and 10 percent shadow tolerance), "
    r"raising the Kerr spin cap to 0.9999 lowers the mismatch to 0.588 and 0.420, respectively. "
    r"The other crossings are insensitive to this increase in the cap. Table~\ref{tab:refined_feasibility} gives the refined crossings and the first incompatible points on the coarser 0.02 grid."
    + "\n"
    + r"""\begin{table}[htbp]\centering\small
\caption{Fixed-mass feasibility results after continuous Kerr spin minimization. The grid columns use a 0.02 step in $q$, and the crossing columns use roots bracketed on a 0.005 grid. Dashes indicate compatibility at all sampled subextremal targets.}\label{tab:refined_feasibility}
\begin{tabular}{lrrrrrrr}
\toprule
 & & \multicolumn{2}{c}{1 percent shadow} & \multicolumn{2}{c}{5 percent shadow} & \multicolumn{2}{c}{10 percent shadow}\\
Family & $j_{\rm def}$ & Grid & Crossing & Grid & Crossing & Grid & Crossing\\
\midrule
\tablerows{tables/revision_threshold.tex}
\bottomrule
\end{tabular}
\end{table}
""")

positions = np.arange(len(ROWS))
labels = [f"{row['family']} {row['q']:.3g}"+("*" if row["j_ref"] != .9 else "")
          for row in ROWS]
for figure, fields, ylabel in [
    ("joint_mismatch.pdf", ("C", "E"), "Minimum weighted squared mismatch"),
    ("joint_sensitivity.pdf", ("sensitivity_C", "sensitivity_E"), "Projected deformation sensitivity"),
]:
    fig, ax = plt.subplots(figsize=(8, 3.4), layout="constrained")
    for offset, field, label, color in zip((-.19, .19), fields,
            ("Without spin holonomy", "With spin holonomy"), ("#355b80", "#b95a32")):
        values = [fit(row)[field] for row in ROWS]
        if field in ("C", "E"):
            values = [value["chi2"] for value in values]
        ax.bar(positions+offset, values, width=.38, label=label, color=color)
    ax.set_xticks(positions, labels, rotation=23, ha="right")
    ax.set_ylabel(ylabel)
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(ROOT/"figs"/figure)
    plt.close(fig)


fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), sharey=True, layout="constrained")
for ax, family, title in zip(axes, ("B", "KN"), ("Bardeen-type", "Kerr–Newman")):
    spins = np.linspace(.3, .9, 120)
    if family == "B":
        def horizon_limit(j):
            def minimum_delta(q):
                return minimize_scalar(lambda r: delta(r, j, q, "B")[0],
                                       bounds=(.65, 2.), method="bounded").fun
            return brentq(minimum_delta, 0., .85)
        upper = np.array([horizon_limit(j) for j in spins])
    else:
        upper = np.sqrt(1-spins**2)

    ax.plot(spins, np.minimum(upper, .7), color="#242424", lw=1, label="Horizon / scan limit")
    for eps, marker, color, size in zip((.01, .05, .1), ("o", "s", "^"), ("#355b80", "#b95a32", "#468268"), (5, 5, 8)):
        cases = [c for c in feasibility if c["family"] == family and c["shadow_error"] == eps]
        crossings = [c["brackets"][0]["q"] if c["brackets"] else np.nan for c in cases]
        ax.plot([c["spin"] for c in cases], crossings, marker=marker, color=color, ls="none",
                markerfacecolor="none", markersize=size, label=f"{100*eps:.0f}%")
    ax.set(xlabel=r"$j_{\mathrm{def}}$", title=title, ylim=(.245,.73))
    ax.legend(frameon=False, loc="best", fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
axes[0].set_ylabel(r"Feasibility crossing $q$")
fig.savefig(ROOT/"figs"/"fig7_threshold.pdf")
plt.close(fig)
