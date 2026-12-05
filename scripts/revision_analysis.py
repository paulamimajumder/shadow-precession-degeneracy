"""Regenerate the orbital-window, joint-fit, and fixed-scale feasibility results.

Run from any directory with Python 3, NumPy, and SciPy.
All radii and frequencies use units of the target mass unless stated otherwise.
"""
import argparse
import csv
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, minimize_scalar

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "tables"
SPIN_MAX = 0.998
FREQUENCIES = np.array([0.03, 0.05])
ORBITAL = [0, 1, 4, 5, 6, 7]
SUBSETS = {"A": [0], "B": [0, 1], "C": ORBITAL, "D": [0, 1, 2, 3], "E": list(range(8))}
NODES, WEIGHTS = np.polynomial.legendre.leggauss(80)


def mass(r, q, family):
    if family == "B":
        z = r*r + q*q
        return (r**3/z**1.5, 3*q*q*r*r/z**2.5,
                3*q*q*r*(2*q*q-3*r*r)/z**3.5)
    return 1-q*q/(2*r), q*q/(2*r*r), -q*q/r**3


def delta(r, j, q, family):
    m, mp, mpp = mass(r, q, family)
    return r*r-2*m*r+j*j, 2*r-2*m-2*r*mp, 2-4*mp-2*r*mpp


@lru_cache(maxsize=None)
def horizon(j, q, family):
    if family == "KN" or q == 0:
        d = 1-j*j-q*q
        return 1+np.sqrt(d) if d >= 0 else None
    minimum = minimize_scalar(lambda r: delta(r, j, q, family)[0],
                              bounds=(0.65, 2), method="bounded").x
    if delta(minimum, j, q, family)[0] >= 0:
        return None
    return brentq(lambda r: delta(r, j, q, family)[0], minimum, 3)


@lru_cache(maxsize=None)
def shadow(j, q, family, inclination=17.0):
    return shadow_geometry(j, q, family, inclination)[0]


def shadow_geometry(j, q, family, inclination=17.0, shape=False):
    outer = horizon(j, q, family)
    if outer is None:
        raise ValueError("No horizon")
    if j < 1e-6:
        r = brentq(lambda r: r*delta(r, 0, q, family)[1]
                   -4*delta(r, 0, q, family)[0], outer+1e-7, 5)
        return r*r/np.sqrt(delta(r, 0, q, family)[0]), 0.
    angle, projected, left, right = visible_shadow_branch(j, q, family, inclination, outer)
    half_width = (right-left)/2
    u = (np.pi/2)*NODES
    xi, beta2, alpha_prime = projected((left+right)/2+half_width*np.sin(u))
    integrand = np.sqrt(np.maximum(beta2, 0))*alpha_prime*np.cos(u)
    area = np.pi*half_width*np.dot(WEIGHTS, integrand)
    if not shape:
        return np.sqrt(area/np.pi), None
    centroid = np.dot(WEIGHTS, -xi/np.sin(angle)*integrand)/np.dot(WEIGHTS, integrand)
    r = (left+right)/2+half_width*np.sin(np.linspace(-np.pi/2, np.pi/2, 4097))
    xi, beta2, _ = projected(r)
    beta2[[0, -1]] = 0.
    alpha = -xi/np.sin(angle)-centroid
    beta = np.sqrt(np.maximum(beta2, 0))
    phi = np.arctan2(beta, alpha)[::-1]
    rho = np.hypot(alpha, beta)[::-1]
    mean = np.trapezoid(rho, phi)/np.pi
    circularity = np.sqrt(np.trapezoid((rho-mean)**2, phi)/np.pi)/mean
    return np.sqrt(area/np.pi), circularity



def visible_shadow_branch(j, q, family, inclination, outer):
    """Return the projection and radial bounds of the visible photon branch."""
    angle = np.deg2rad(inclination)

    def projected(r):
        d, dp, dpp = delta(r, j, q, family)
        xi = (r*r+j*j-4*r*d/dp)/j
        beta2 = 16*r*r*d/dp**2-(xi-j)**2+j*j*np.cos(angle)**2-xi**2/np.tan(angle)**2
        alpha_prime = (2*r+4*d/dp-4*r*d*dpp/dp**2)/(j*np.sin(angle))
        return xi, beta2, alpha_prime

    center = brentq(lambda r: projected(r)[0], outer+1e-8, 6, xtol=1e-14)
    left = brentq(lambda r: projected(r)[1], outer+1e-8, center, xtol=1e-14)
    right = brentq(lambda r: projected(r)[1], center, 6, xtol=1e-14)
    d, dp, dpp = delta(np.linspace(left, right, 32), j, q, family)
    # At fixed photon constants, R'' = 8r² + 4(r²+a²-a xi) - Delta''[(xi-a)²+eta].
    r = np.linspace(left, right, 32)
    if np.any(8*r*r+16*r*d/dp-16*r*r*d*dpp/dp**2 <= 0):
        raise ValueError("Photon branch contains stable orbits")
    return angle, projected, left, right


def circular(r, j, q, family):
    m, mp, _ = mass(r, q, family)
    w2 = (m-r*mp)/r**3
    if w2 <= 0:
        return np.nan, np.nan, np.nan, np.nan
    w = np.sqrt(w2)
    x = w/(1+j*w)
    n = 2*m/r
    psi2 = 1-n+2*j*w-r*r*w2
    if psi2 <= 0:
        return x, np.nan, np.nan, np.nan
    psi = np.sqrt(psi2)
    e = (1-n+j*w)/psi
    ell = (w*(r*r+j*j)-j*n)/psi
    d, dp, dpp = delta(r, j, q, family)
    l = ell-j*e
    t = e*r*r-j*l
    radial_second = 8*e*e*r*r+4*e*t-dpp*(r*r+l*l)-4*r*dp-2*d
    denominator = r**4*(w/psi)**2
    return x, psi, -radial_second/(2*denominator), (ell*ell+j*j*(1-e*e))/denominator


@lru_cache(maxsize=None)
def isco(j, q, family):
    outer = horizon(j, q, family)
    if outer is None:
        raise ValueError("No horizon")
    if q == 0:
        r = brentq(lambda r: r*r-6*r+8*j*np.sqrt(r)-3*j*j, outer, 7)
        return r, 1/(r**1.5+j)
    radii = np.linspace(12, outer+1e-7, 420)
    previous = radii[0]
    for r in radii[1:]:
        if circular(r, j, q, family)[2] < 0:
            root = brentq(lambda r: circular(r, j, q, family)[2], r, previous)
            if circular(root, j, q, family)[3] <= 0:
                raise ValueError("Vertical instability at the radial stability boundary")
            return root, circular(root, j, q, family)[0]
        previous = r
    raise ValueError("No exterior marginal orbit found")


def target_at(x, j, q, family):
    r_isco, x_isco = isco(j, q, family)
    if x >= x_isco:
        raise ValueError("Frequency outside stable target interval")
    r = brentq(lambda r: circular(r, j, q, family)[0]-x, r_isco, 100)
    _, psi, radial, vertical = circular(r, j, q, family)
    if min(radial, vertical) <= 0:
        raise ValueError("Target orbit is unstable")
    return psi, np.sqrt(radial), np.sqrt(vertical)


def kerr_at(x, j):
    y = x/(1-j*x)
    r = y**(-2/3)
    psi = np.sqrt(1-3/r+2*j*y)
    radial = 1-6/r+8*j*y-3*j*j/r**2
    vertical = 1-4*j*y+3*j*j/r**2
    return psi, radial, vertical


@lru_cache(maxsize=None)
def target_vector(j, q, family):
    values = np.array([target_at(x, j, q, family) for x in FREQUENCIES])
    return np.r_[shadow(j, q, family), isco(j, q, family)[1], values.T.ravel()]


def kerr_vector(j, s):
    psi, radial, vertical = kerr_at(s*FREQUENCIES, j)
    if min(np.min(radial), np.min(vertical)) <= 0:
        return None
    return np.r_[s*shadow(j, 0., "KN"), isco(j, 0., "KN")[1]/s,
                 psi, np.sqrt(radial), np.sqrt(vertical)]


def minimum(function, low=0., high=SPIN_MAX, samples=33):
    """Refine each bracketed grid minimum and compare the domain endpoints."""
    if low == high:
        return low, function(low)
    grid = np.linspace(low, high, samples)
    vals = [function(v) for v in grid]
    best = min(zip(grid, vals), key=lambda point: point[1])
    for i in range(1, len(grid)-1):
        if vals[i] <= min(vals[i-1], vals[i+1]) and vals[i] < np.inf:
            fit = minimize_scalar(function, bounds=(grid[i-1], grid[i+1]),
                                  method="bounded", options={"xatol": 2e-11})
            if fit.fun < best[1]:
                best = fit.x, fit.fun
    # A minimum can occur in an edge interval even if its endpoint is best on the grid.
    for lo, hi in [(grid[0], grid[1]), (grid[-2], grid[-1])]:
        fit = minimize_scalar(function, bounds=(lo, hi), method="bounded",
                              options={"xatol": 2e-11})
        if fit.fun < best[1]:
            best = fit.x, fit.fun
    return best


def windows(j, q, family):
    x_isco = isco(j, q, family)[1]
    limits = [(0.034, 0.067, "hot")]
    limits.extend((0.03, min(0.15, fraction*x_isco), name)
                  for fraction, name in [(1-1e-6, "wide"), (0.9, "90pct"), (0.8, "80pct")])
    results = {}
    for lo, hi, name in limits:
        minimum_spin = 0. if hi < isco(0., 0., "KN")[1] else brentq(
            lambda a: isco(a, 0., "KN")[1]-hi, 0., SPIN_MAX)
        for n in (14, 401, 1601):
            xs = np.linspace(lo, hi, n)
            psi = np.array([target_at(x, j, q, family)[0] for x in xs])
            def cost(a):
                return 100*np.max(np.abs(kerr_at(xs, a)[0]/psi-1))
            free = minimum(cost)
            stable = minimum(cost, minimum_spin)
            results[f"{name}_{n}"] = dict(xmax=hi, stability_spin=minimum_spin,
                                          free=free, stable=stable,
                                          boundary_active=bool(abs(stable[0]-minimum_spin)<1e-6))
    return results


def joint(target, width, shadow_error, indices):
    scales = np.array([shadow_error, .05, .01, .01, .01, .01, .01, .01])
    def objective(j, s):
        vector = kerr_vector(j, s)
        if vector is None:
            return np.inf
        return np.sum(((vector/target-1)[indices]/scales[indices])**2)
    def spin_fit(s):
        return minimum(lambda j: objective(j, s), samples=21)
    s, _ = minimum(lambda s: spin_fit(s)[1], 1-width, 1+width, samples=13)
    j, cost = spin_fit(s)
    return dict(j=j, mass_ratio=s, chi2=cost,
                psi_residual_pct=(100*(kerr_vector(j, s)/target-1)[2:4]).tolist())


def sensitivity(j, q, family, target, shadow_error):
    h = 1e-5
    scales = target*np.array([shadow_error, .05, .01, .01, .01, .01, .01, .01])
    vj = (target_vector(j+h, q, family)-target_vector(j-h, q, family))/(2*h*scales)
    vp = (target_vector(j, np.sqrt(q*q+h), family)
          -target_vector(j, np.sqrt(q*q-h), family))/(2*h*scales)
    def project(indices):
        a, b = vj[indices], vp[indices]
        return np.linalg.norm(b-a*np.dot(a, b)/np.dot(a, a))
    return project(ORBITAL), project(list(range(8)))


def feasibility():
    results = []
    indices = [0, 1, 2, 3]
    for family in ("B", "KN"):
        for spin in (.3, .5, .7, .9):
            for eps in (.01, .05, .1):
                def score(q, upper=SPIN_MAX):
                    target = target_vector(spin, q, family)[indices]
                    scales = np.array([eps, .05, .01, .01])
                    def distance(j):
                        vector = kerr_vector(j, 1.)
                        if vector is None:
                            return np.inf
                        return np.max(np.abs(vector[indices]/target-1)/scales)
                    return minimum(distance, high=upper)
                fine_samples = []
                for q in np.linspace(0, .7, 141):
                    if horizon(spin, q, family) is None:
                        break
                    j, mismatch = score(q)
                    fine_samples.append(dict(q=q, spin_fit=j, mismatch=mismatch))
                samples = fine_samples[::4]
                brackets = []
                for left, right in zip(fine_samples, fine_samples[1:]):
                    if (left["mismatch"]-1)*(right["mismatch"]-1) < 0:
                        root = brentq(lambda q: score(q)[1]-1, left["q"], right["q"], xtol=1e-8)
                        fit, _ = score(root)
                        brackets.append(dict(q=root, spin_fit=fit,
                                             relaxed_cap_score=score(root, .9999)[1]))
                results.append(dict(family=family, spin=spin, shadow_error=eps,
                                    samples=samples, fine_samples=fine_samples, brackets=brackets))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feasibility-only", action="store_true")
    args = parser.parse_args()
    if args.feasibility_only:
        (TABLES/"fixed_scale_feasibility.json").write_text(json.dumps(feasibility(), indent=2, allow_nan=False)+"\n")
        return
    with (TABLES/"table2.csv").open() as source:
        rows = list(csv.DictReader(source))
    results = []
    for row in rows:
        family, j, q, j_ref = row["family"], float(row["j"]), float(row["q"]), float(row["j_ref"])
        target = target_vector(j, q, family)
        if abs(target[0]-shadow(j_ref, 0., "KN")) > 4e-6:
            raise ValueError("Shadow target fails the area match")
        print(f"{family} q={q:.3f}, reference spin={j_ref:.1f}", flush=True)
        widths = {}
        for width in (0., .02, .05):
            widths[str(width)] = {}
            for err in (.01, .05, .10):
                fits = {name: joint(target, width, err, idx) for name, idx in SUBSETS.items()}
                fits["delta_chi2"] = fits["E"]["chi2"]-fits["C"]["chi2"]
                if width == 0.:
                    sc, se = sensitivity(j, q, family, target, err)
                    fits.update(sensitivity_C=sc, sensitivity_E=se, sensitivity_ratio=se/sc)
                widths[str(width)][str(err)] = fits
        window_results = windows(j, q, family)
        results.append(dict(family=family, q=q, j=j, j_ref=j_ref, target=target.tolist(),
                            circularity=shadow_geometry(j, q, family, shape=True)[1],
                            reference_circularity=shadow_geometry(j_ref, 0., "KN", shape=True)[1],
                            area_radius_error=target[0]-shadow(j_ref, 0., "KN"),
                            windows=window_results, joint=widths))
        (TABLES/"revision_fits.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    (TABLES/"fixed_scale_feasibility.json").write_text(json.dumps(feasibility(), indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
