"""First failed grid point; NaN denotes no failure within the horizon and scan bounds."""
import numpy as np
from geometry import charge_limit, isco, kerr_psi, psi, radius

SPINS = np.r_[np.arange(200)*0.005, 0.998]
FREQUENCIES = np.array([0.03, 0.05])
BOXES = [(0,0), (5,0), (10,0), (0,2), (0,5), (5,2), (10,5)]


def threshold_scan():
    kisco = np.array([isco("K", j, 0)[1] for j in SPINS])
    angles = np.arange(7, 28)
    radii = np.array([[radius("K", j, 0, angle) for j in SPINS] for angle in angles])
    # Precalculate the Kerr candidates. Mass scale s rescales all three observables.
    candidates = {}
    for width, percent in BOXES:
        mass = 1 + 0.001*np.arange(-10*percent, 10*percent+1)
        angles_in_box = radii[abs(angles-17) <= width]
        candidates[width, percent] = (
            angles_in_box, mass, kisco[None,:]/mass[:,None],
            kerr_psi(SPINS[None,:,None], mass[:,None,None]*FREQUENCIES)
        )

    thresholds, nuisance = [], []
    for family in ("B", "KN"):
        for spin in (0.3, 0.5, 0.7, 0.9):
            first = np.full(3, np.nan)
            box_first = np.full(len(BOXES), np.nan)
            limit = charge_limit(family, spin)
            for q in np.arange(36)*0.02:
                if q >= limit:
                    break
                target = radius(family, spin, q)
                omega = isco(family, spin, q)[1]
                prec = [psi(family, spin, q, x) for x in FREQUENCIES]
                for idx, box in enumerate(BOXES):
                    if idx and (spin not in (0.5, 0.7) or np.isfinite(box_first[idx])):
                        continue
                    r_grid, mass, k_omega, k_psi = candidates[box]
                    orbit_ok = (abs(k_omega/omega-1) <= 0.05) & np.all(abs(k_psi/prec-1) <= 0.01, axis=2)
                    # A single spin and mass must pass every constraint; angle affects only the shadow.
                    allowed_mass, allowed_spin = np.nonzero(orbit_ok)
                    best = np.inf
                    if len(allowed_mass):
                        best = np.min(abs(r_grid[:,allowed_spin]*mass[allowed_mass]/target-1))
                    if best > 0.01 and np.isnan(box_first[idx]):
                        box_first[idx] = q
                    if idx == 0:
                        for k,tol in enumerate((0.01,0.05,0.10)):
                            if best > tol and np.isnan(first[k]):
                                first[k] = q
            thresholds.append([family, spin, *first])
            if spin in (0.5, 0.7):
                assert box_first[0] == first[0]
                nuisance.append([family, spin, *box_first])
    return thresholds, nuisance
