"""Reconstruct Tables 1–2 and Figures 1–4 from the manuscript equations."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from revision_analysis import (
    FREQUENCIES, circular, horizon, isco, kerr_at, minimum, shadow, target_at,
    visible_shadow_branch,
)

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
FIGURES = ROOT / "figs"
REFERENCES = (0.3, 0.6, 0.9)


def input_configurations(filename):
    """Use the archived table only to select its family, reference spin and q."""
    with (TABLES / filename).open(newline="") as source:
        return [(row["family"], float(row["j_ref"]), float(row["q"]))
                for row in csv.DictReader(source)]


def save_csv(filename, rows):
    with (TABLES / filename).open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def matched_spin(reference, q, family):
    """Find the spin that matches the Kerr area radius at 17 degrees."""
    if q == 0:
        return reference
    if horizon(0., q, family) is None:
        return None
    radius = shadow(reference, 0., "KN")
    def error(spin):
        return shadow(spin, q, family) - radius

    if error(0.) < 0:
        return None
    upper = reference
    if horizon(upper, q, family) is None:
        lower = 0.
        for _ in range(36):
            midpoint = (lower + upper)/2
            if horizon(midpoint, q, family) is None:
                upper = midpoint
            else:
                lower = midpoint
        upper = lower - 1e-8
    if error(upper) > 0:
        return None
    return brentq(error, 0., upper, xtol=2e-12)


def spin_for(reference, q, family):
    spin = matched_spin(reference, q, family)
    if spin is None:
        raise ValueError(f"No match for {family}, reference={reference}, q={q}")
    return spin


def percentage(new, baseline):
    return 100*(new/baseline-1)


def reproduce_table_1():
    rows = []
    for family, reference, q in input_configurations("table1.csv"):
        j = spin_for(reference, q, family)
        x = 0.05
        psi_reference = kerr_at(x, reference)[0]
        psi_control = kerr_at(x, j)[0]
        psi_target = target_at(x, j, q, family)[0]
        isco_reference = isco(reference, 0., "KN")[1]
        isco_control = isco(j, 0., "KN")[1]
        isco_target = isco(j, q, family)[1]
        rows.append(dict(
            family=family, j_ref=reference, q=q, j=j,
            psi_spin_pct=percentage(psi_control, psi_reference),
            psi_direct_pct=percentage(psi_target, psi_control),
            psi_net_pct=percentage(psi_target, psi_reference),
            isco_spin_pct=percentage(isco_control, isco_reference),
            isco_direct_pct=percentage(isco_target, isco_control),
            isco_net_pct=percentage(isco_target, isco_reference),
        ))
    save_csv("reproduced_table1.csv", rows)


def kerr_ratios(j):
    psi, radial, vertical = kerr_at(FREQUENCIES, j)
    if np.any(radial <= 0) or np.any(vertical <= 0):
        return None
    return np.column_stack((psi, np.sqrt(radial), np.sqrt(vertical)))


def reproduce_table_2():
    rows = []
    for family, reference, q in input_configurations("table2.csv"):
        j = spin_for(reference, q, family)
        target = np.array([target_at(x, j, q, family) for x in FREQUENCIES])

        def chi_squared(spin):
            values = kerr_ratios(spin)
            if values is None:
                return np.inf
            orbital_residual = (values[:, 1:]/target[:, 1:]-1)/0.01
            return np.sum(orbital_residual**2)

        fit_spin, _ = minimum(chi_squared)
        max_residual = np.max(np.abs(percentage(kerr_ratios(fit_spin), target)))
        psi, r1, r2 = percentage(target[1, :], kerr_ratios(reference)[1, :])
        rows.append(dict(family=family, j_ref=reference, q=q, j=j,
                         shift_R1_pct=r1, shift_R2_pct=r2, shift_Psi_pct=psi,
                         j_fit=fit_spin, max_pct=max_residual))
    save_csv("reproduced_table2.csv", rows)


def shadow_outline(j, q, family, inclination):
    outer = horizon(j, q, family)
    angle, project, left, right = visible_shadow_branch(j, q, family, inclination, outer)
    radii = (left+right)/2 + (right-left)/2*np.sin(np.linspace(-np.pi/2, np.pi/2, 1001))
    xi, beta_squared, _ = project(radii)
    beta_squared[[0, -1]] = 0
    alpha = -xi/np.sin(angle)
    beta = np.sqrt(np.maximum(0, beta_squared))
    return np.r_[alpha, alpha[::-1]], np.r_[beta, -beta[::-1]]


def save_plot(fig, filename):
    fig.savefig(FIGURES / filename)
    plt.close(fig)


def plot_outlines(configurations):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(8.5, 3.8), layout="constrained")
    for ax, inclination in zip(axes, (17, 90)):
        for (family, j, q, label), style in zip(configurations, ("k-", "C0--", "C3:")):
            ax.plot(*shadow_outline(j, q, family, inclination), style, label=label)
        ax.set(title=rf"$\theta_o={inclination}^\circ$", xlabel=r"$\alpha/M$", aspect="equal")
    axes[0].set_ylabel(r"$\beta/M$")
    axes[1].legend(loc="center", fontsize=8)
    save_plot(fig, "fig1_shadows.pdf")


def plot_degeneracies_and_shifts():
    data = []
    spin_fig, spin_ax = plt.subplots(figsize=(6, 4), layout="constrained")
    shifts_fig, (psi_ax, isco_ax) = plt.subplots(1, 2, figsize=(8.5, 3.5), layout="constrained")
    for index, reference in enumerate(REFERENCES):
        color = f"C{index}"
        group = []
        for q in np.arange(107)*0.005:
            j = matched_spin(reference, q, "B")
            if j is None:
                break
            psis = [percentage(target_at(x, j, q, "B")[0], kerr_at(x, reference)[0])
                    for x in (0.03, 0.05)]
            shift = percentage(isco(j, q, "B")[1], isco(reference, 0., "KN")[1])
            group.append(dict(j_ref=reference, q=q, j=j, psi_shift_x003_pct=psis[0],
                              psi_shift_x005_pct=psis[1], isco_shift_pct=shift))
        data.extend(group)
        charges = [point["q"] for point in group]
        label = rf"$a_K/M={reference}$"
        spin_ax.plot(charges, [p["j"] for p in group], color=color, label=label)
        for freq, key, style in [(0.05, "psi_shift_x005_pct", "-"), (0.03, "psi_shift_x003_pct", "--")]:
            psi_ax.plot(charges, [p[key] for p in group], ls=style, color=color,
                        label=rf"{reference}, {freq}")
        isco_ax.plot(charges, [p["isco_shift_pct"] for p in group], color=color, label=label)
    spin_ax.set(xlabel=r"$g/M$", ylabel=r"$a/M$")
    spin_ax.legend()
    psi_ax.set(xlabel=r"$g/M$", ylabel=r"$\delta\Psi/\Psi_{\rm Kerr}$ [%]")
    psi_ax.legend(title=r"$a_K/M,\ M\Omega$", fontsize=8)
    isco_ax.set(xlabel=r"$g/M$", ylabel=r"$\delta\Omega_{\rm ISCO}/\Omega_{\rm ISCO}^{\rm Kerr}$ [%]")
    isco_ax.legend()
    save_csv("reproduced_fig2_fig3_curves.csv", data)
    save_plot(spin_fig, "fig2_degeneracy.pdf")
    save_plot(shifts_fig, "fig3_precession.pdf")


def plot_holonomy(configurations):
    fig, ax = plt.subplots(figsize=(6, 4), layout="constrained")
    for (family, j, q, _), style in zip(configurations, ("k-", "C0--", "C3:")):
        r_isco, x_isco = isco(j, q, family)
        frequency = np.linspace(0.01, x_isco*(1-1e-9), 400)
        psi = [target_at(x, j, q, family)[0] for x in frequency]
        label = rf"{'Kerr' if q == 0 else 'Bardeen'}, $a/M={j:.3f}$, $q={q}$"
        line, = ax.plot(frequency, psi, style, label=label)
        ax.plot(x_isco, circular(r_isco, j, q, family)[1], color=line.get_color(),
                marker="o", ls="none", markersize=4)
    ax.set(xlabel=r"$M\Omega$", ylabel=r"$\Psi$")
    ax.legend()
    save_plot(fig, "fig4_Psi.pdf")


def main():
    FIGURES.mkdir(exist_ok=True)
    reproduce_table_1()
    reproduce_table_2()
    configurations = [("KN", 0.9, 0., "Kerr")]
    configurations.extend(("B", spin_for(0.9, q, "B"), q, f"Bardeen, $g/M={q}$")
                          for q in (0.3, 0.425))
    plot_outlines(configurations)
    plot_degeneracies_and_shifts()
    plot_holonomy(configurations)


if __name__ == "__main__":
    main()
