"""Dimensionless quantities (M=1), using the analytical metric in the supplied joint.py."""
from functools import lru_cache

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq, minimize_scalar

from joint import delta, horizon, isco, nvals

isco = lru_cache(None)(isco)
horizon = lru_cache(None)(horizon)


def charge_limit(family, spin):
    if family == "KN":
        return np.sqrt(1-spin**2)
    def min_delta(q):
        return minimize_scalar(lambda r: delta("B", r, spin, q)[0],
                               bounds=(0.3, 2), method="bounded").fun
    return brentq(min_delta, 0, 1)


def contour(family, spin, q, angle, samples=1400):
    theta = np.deg2rad(angle)
    h = horizon(family, spin, q)
    if not np.isfinite(h):
        raise ValueError("Target has no subextremal horizon")
    if spin == 0:
        def photon_eq(r):
            n, dn, _ = nvals(family, r, q)
            return 2*(1-n) + r*dn
        r = brentq(photon_eq, h, 6)
        radius = r / np.sqrt(1-nvals(family, r, q)[0])
        phi = np.linspace(0, np.pi, samples)
        return -radius*np.cos(phi), radius*np.sin(phi)

    def sky(r):
        d, dp, _ = delta(family, r, spin, q)
        xi = (r*r + spin**2 - 4*r*d/dp)/spin
        b2 = 16*r*r*d/dp**2 - (xi-spin)**2 + spin**2*np.cos(theta)**2 - (xi/np.tan(theta))**2
        return -xi/np.sin(theta), b2

    center = brentq(lambda r: sky(r)[0], h, 7)
    lo = brentq(lambda r: sky(r)[1], h, center)
    hi = brentq(lambda r: sky(r)[1], center, 7)
    r = lo + (hi-lo)*(1-np.cos(np.linspace(0, np.pi, samples)))/2
    alpha, b2 = sky(r)
    return alpha, np.sqrt(np.maximum(b2, 0))


@lru_cache(None)
def radius(family, spin, q, angle=17):
    alpha, beta = contour(family, spin, q, angle)
    return np.sqrt(abs(2*trapezoid(beta, alpha))/np.pi)


@lru_cache(None)
def matched(family, ref, q):
    if q == 0:
        return ref
    # Only subextremal spins need be searched. Delta = Delta(a=0) + a^2.
    minimum = minimize_scalar(lambda r: delta(family, r, 0, q)[0],
                              bounds=(0.3, 2), method="bounded").fun
    upper = min(ref, np.sqrt(max(0, -minimum))*(1-1e-6))
    def difference(j):
        return radius(family, j, q) - radius("K", ref, 0)
    if upper <= 0 or difference(0)*difference(upper) > 0:
        return None
    return brentq(difference, 0, upper, xtol=1e-10)


def kerr_psi(spin, x):
    w = x/(1-spin*x)
    return np.sqrt(1-3*w**(2/3)+2*spin*w)


def psi(family, spin, q, x):
    if family == "K":
        return kerr_psi(spin, x)
    w = x/(1-spin*x)
    # Start at the maximum of the squared orbital rate to select the outer root.
    peak = 2*q if family == "B" else 4*q*q/3
    lo = max(horizon(family, spin, q), peak)
    r = brentq(lambda r: -nvals(family, r, q)[1]/(2*r)-w*w, lo, 100)
    return np.sqrt(1-nvals(family, r, q)[0]+2*spin*w-r*r*w*w)
