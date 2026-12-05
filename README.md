# Numerical source for the spin-holonomy study

This package contains the Python scripts and numerical data for *Orbital-frame universality and spin holonomy in shadow-area-matched rotating black-hole geometries* by Paulami Majumder.

## Install the dependencies

Use Python 3 and run the following command from the repository root.

```bash
python -m pip install "numpy>=2" scipy matplotlib
```

## Generate Tables 1–2 and Figures 1–4

```bash
python scripts/reproduce_tables_1_2_figures_1_4.py
```

The script reads the model configurations in `tables/table1.csv` and `tables/table2.csv`, then recomputes the matched spins and orbital quantities. It writes `tables/reproduced_table1.csv`, `tables/reproduced_table2.csv`, and the curve data for Figures 2–3. The four figure PDFs are written to `figs/`. The recomputed tables agree with the archived values at the displayed precision. The plots are reconstructed from the equations and may differ in layout from the manuscript graphics.

## Generate Tables 3, 4, 6, 7, and 8 and Figures 5–7

```bash
python scripts/revision_analysis.py
python scripts/render_revision_results.py
```

The analysis saves the fit and scan outputs in `tables/revision_fits.json` and `tables/fixed_scale_feasibility.json`. The renderer writes five LaTeX table fragments to `tables/` and three figure PDFs to `figs/`.

| Manuscript item | Output |
| --- | --- |
| Table 3 — Hot-spot window fits | `tables/revision_hot.tex` |
| Table 4 — Wide-window stability comparison | `tables/revision_wide.tex` |
| Table 6 — Fixed-mass feasibility crossings | `tables/revision_threshold.tex` |
| Table 7 — Fixed-mass joint fits | `tables/revision_fixed.tex` |
| Table 8 — Mass-profiled joint fits | `tables/revision_mass.tex` |
| Figure 5 — Fixed-mass feasibility crossings | `figs/fig7_threshold.pdf` |
| Figure 6 — Joint mismatch | `figs/joint_mismatch.pdf` |
| Figure 7 — Projected deformation sensitivity | `figs/joint_sensitivity.pdf` |

The additional archived CSVs keep their original file numbering. The values for the mass and inclination scan and the ISCO-period comparison are supplied in `tables/table5.csv` and `tables/table7.csv`, respectively.
