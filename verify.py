"""Checks of the generated tables, benchmark geometries and threshold witnesses."""
import csv
from pathlib import Path

import numpy as np

from geometry import isco, kerr_psi, matched, psi, radius

ROOT = Path(__file__).resolve().parent / "generated"


def rows(n):
    with (ROOT/"tables"/f"table{n}.csv").open() as stream:
        return list(csv.DictReader(stream))


def verify():
    assert len(list((ROOT/"figs").glob("*.pdf"))) == 7
    assert [len(rows(n)) for n in range(1,8)] == [9,8,7,8,4,8,6]
    assert abs(radius("K",0,0)-np.sqrt(27)) < 5e-6
    rp = (3+np.sqrt(9-8*.5**2))/2
    assert abs(radius("KN",0,.5)-rp/np.sqrt(1-2/rp+.5**2/rp**2)) < 5e-6
    for row in rows(1):
        j,q,ref = (float(row[k]) for k in ("j","q","j_ref"))
        assert abs(radius(row["family"],j,q)-radius("K",ref,0)) < 1e-8
        for prefix in ("psi","isco"):
            a,b,c = [float(row[f"{prefix}_{k}_pct"])/100 for k in ("spin","direct","net")]
            assert np.isclose((1+a)*(1+b),1+c)
    for row in rows(7)[1:]:
        period, omega = [float(row[k])/100 for k in ("period_shift_pct","omega_shift_pct")]
        assert abs((1+period)*(1+omega)-1)<1e-12
    for row in rows(6):
        assert np.isclose(float(row["chi2_E"])-float(row["chi2_C"]),float(row["delta_chi2"]))
    print("Shadow, decomposition, joint mismatch and period checks passed.")
    print("family  j_target  q  Kerr_spin  residuals in %: Ravg, ISCO, Psi(.03), Psi(.05)")
    for f,j,q,a in [("B",.9,.24,.97),("KN",.5,.28,.57),("KN",.7,.28,.76)]:
        xs = np.array([.03,.05])
        target = np.r_[radius(f,j,q),isco(f,j,q)[1],[psi(f,j,q,x) for x in xs]]
        kerr = np.r_[radius("K",a,0),isco("K",a,0)[1],kerr_psi(a,xs)]
        pct = 100*(kerr/target-1)
        assert np.all(abs(pct) <= [1,5,1,1])
        print(f,j,q,a,np.round(pct,5))


if __name__ == "__main__":
    with np.errstate(invalid="ignore"):
        verify()
