"""Run python reproduce.py [--out DIRECTORY] to generate figures and numeric table bodies."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize_scalar

from geometry import charge_limit, contour, isco, kerr_psi, matched, psi
from thresholds import threshold_scan

HERE = Path(__file__).resolve().parent
REFS = (0.3, 0.6, 0.9)
MODELS = [("B",0.3,0.15), ("B",0.6,0.30)] + [
    (f,0.9,q) for f,charges in (("B",(0.10,0.20,0.30,0.425)), ("KN",(0.15,0.30,0.45))) for q in charges]


def read_data(name):
    return json.loads((HERE / name).read_text())


def write_table(out, number, names, rows, formats):
    stem = out / "tables" / f"table{number}"
    with stem.with_suffix(".csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(names.split())
        writer.writerows(rows)
    with stem.with_suffix(".tex").open("w") as stream:
        for row in rows:
            fields = ["--" if isinstance(v,float) and np.isnan(v) else format(v,fmt)
                      for v,fmt in zip(row,formats.split(),strict=True)]
            fields[0] = {"B":"Bardeen","KN":"Kerr--Newman","K":"Kerr"}.get(fields[0],fields[0])
            if number in (1, 3):
                fields.insert(4 if number == 1 else 3, "")
            if number == 1 and row[1] <= 0.6:
                fields[0] += r"$^\dagger$"
            if number == 7:
                family, charge, spin = fields[:3]
                symbol = "g" if row[0] == "B" else "Q"
                description = f"Kerr $a={spin}$" if row[0] == "K" else f"{family} ${symbol}={charge}$ ($a={spin}$)"
                fields = [description, *fields[3:]]
            stream.write(" & ".join(fields) + r" \\" + "\n")


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(out/"figs"/(name+".pdf"), bbox_inches="tight")
    plt.close(fig)


def orbital_figures(out):
    models = [("K",0,0.9), *(("B",q,matched("B",0.9,q)) for q in (0.30,0.425))]
    fig, axes = plt.subplots(1,2,figsize=(9,4),sharey=True)
    for ax, angle in zip(axes,(17,90)):
        for (family,q,j),style in zip(models,("k-","C0--","C3:")):
            x,y = contour(family,j,q,angle)
            label = "Kerr" if not q else f"Bardeen, g/M={q:g}"
            ax.plot(np.r_[x,x[::-1]],np.r_[y,-y[::-1]],style,label=label)
        ax.set(aspect="equal", xlabel=r"$\alpha/M$",title=fr"$\theta_o={angle}^\circ$")
    axes[0].set_ylabel(r"$\beta/M$")
    axes[1].legend(fontsize=8)
    save(fig,out,"fig1_shadows")

    curves = {}
    for ref in REFS:
        curve = []
        for q in np.arange(111)*0.005:
            j = matched("B",ref,q)
            if j is None:
                break
            curve.append((q,j))
        curves[ref] = np.array(curve).T
    fig, ax = plt.subplots(figsize=(5.4,4))
    for ref,(q,j) in curves.items():
        ax.plot(q,j,label=fr"$a_K/M={ref}$")
    ax.set(xlabel=r"$g/M$",ylabel=r"$a/M$")
    ax.legend()
    save(fig,out,"fig2_degeneracy")

    fig,(left,right) = plt.subplots(1,2,figsize=(10,4))
    for idx,(ref,(qs,js)) in enumerate(curves.items()):
        color = f"C{idx}"
        for freq,ls in ((0.05,"-"),(0.03,"--")):
            values = [psi("B",j,q,freq) for q,j in zip(qs,js)]
            left.plot(qs,100*(np.array(values)/kerr_psi(ref,freq)-1),ls,color=color,
                      label=f"{ref}, {freq}")
        omegas = [isco("B",j,q)[1] for q,j in zip(qs,js)]
        right.plot(qs,100*(np.array(omegas)/isco("K",ref,0)[1]-1),color=color,label=f"{ref}")
    left.set_ylabel(r"$\delta\Psi/\Psi_{\rm Kerr}$ [%]")
    right.set_ylabel(r"$\delta\Omega_{\rm ISCO}/\Omega_{\rm ISCO}^{\rm Kerr}$ [%]")
    for ax,title in ((left,r"$a_K/M, M\Omega$"),(right,r"$a_K/M$")):
        ax.set_xlabel(r"$g/M$")
        ax.legend(title=title,fontsize=8)
    save(fig,out,"fig3_precession")

    fig,ax = plt.subplots(figsize=(6,4))
    for (f,q,j),style in zip(models,("k-","C0--","C3:")):
        high = isco(f,j,q)[1]
        xs = np.linspace(0.01,high,160)
        values = [psi(f,j,q,x) for x in xs]
        ax.plot(xs,values,style,label=f"{f}, a/M={j:.3f}, q={q:g}")
        ax.plot(high,values[-1],"o",color=ax.lines[-1].get_color(),ms=4)
    ax.set(xlabel=r"$M\Omega$",ylabel=r"$\Psi$")
    ax.legend()
    save(fig,out,"fig4_Psi")


def orbital_tables(out):
    decomp, residuals, periods = [], [], []
    omega_ref = isco("K",0.9,0)[1]
    # Solar gravitational time unit in seconds. Use the unrounded mass specified in Sec. 8.
    minutes = 2*np.pi*4.297e6*4.92549095e-6/60
    periods.append(["K",0.,0.9,omega_ref,minutes/omega_ref,np.nan,np.nan])
    for family,ref,q in MODELS:
        j = matched(family,ref,q)
        orbit = isco(family,j,q)[1]
        row = [family,ref,q,j]
        for base,spun,target in [(kerr_psi(ref,.05),kerr_psi(j,.05),psi(family,j,q,.05)),
                                 (isco("K",ref,0)[1],isco("K",j,0)[1],orbit)]:
            row.extend(100*(np.array([spun/base,target/spun,target/base])-1))
        decomp.append(row)
        if ref != 0.9:
            continue
        fits = [family,q,j]
        for low,high in ((.034,.067),(.03,.15)):
            xs = np.linspace(low,high,14)
            target = [psi(family,j,q,x) for x in xs]
            def objective(spin):
                values = kerr_psi(spin,xs)
                return np.max(abs(values/target-1)) if np.all(np.isfinite(values)) else np.inf
            fit = minimize_scalar(objective,bounds=(0,.998),method="bounded",options={"xatol":1e-11})
            fits.extend([fit.x,100*fit.fun])
        residuals.append(fits)
        if q <= 0.30:
            periods.append([family,q,j,orbit,minutes/orbit,100*(omega_ref/orbit-1),100*(orbit/omega_ref-1)])
    write_table(out,1,"family j_ref q j psi_spin_pct psi_direct_pct psi_net_pct isco_spin_pct isco_direct_pct isco_net_pct",
                decomp,"s .1f .3f .3f +.2f +.2f +.2f +.1f +.1f +.1f")
    write_table(out,3,"family q j hot_j hot_max_pct wide_j wide_max_pct",residuals,"s .3f .3f .3f .3f .3f .3f")
    write_table(out,7,"family q j M_Omega_ISCO period_min period_shift_pct omega_shift_pct",periods,"s .3f .3f .3f .2f +.1f +.1f")


def threshold_outputs(out):
    rows, nuisance = threshold_scan()
    write_table(out,5,"family j baseline angle5 angle10 mass2 mass5 angle5_mass2 angle10_mass5",
                nuisance,"s .1f .2f .2f .2f .2f .2f .2f .2f")
    with (out/"tables"/"figure5_points.csv").open("w",newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["family","j","tol_1pct","tol_5pct","tol_10pct"])
        writer.writerows(rows)
    fig,axes = plt.subplots(1,2,figsize=(10,4),sharey=True)
    for ax,family in zip(axes,("B","KN")):
        spins,*values = np.array([row[1:] for row in rows if row[0]==family]).T
        for val,fmt,tol in zip(values,("o-","s--","^:"),(1,5,10)):
            ax.plot(spins,val,fmt,label=f"{tol}%")
        js = np.linspace(.3,.9,90)
        ax.plot(js,[min(.7,charge_limit(family,j)) for j in js],"k-",lw=.8,label="Horizon / scan limit")
        ax.set(title=family,xlabel=r"$a/M$",ylabel=(r"$g_*/M$" if family=="B" else r"$Q_*/M$"))
        ax.legend(fontsize=8)
    save(fig,out,"fig7_threshold")


def archived_results(out):
    rows = sorted(read_data("epi_results.json"),key=lambda r:(r["fam"],-r["aK"],r["p"]))
    epi = [[r["fam"],r["aK"],r["p"],r["a"],*r["dR"][3:],r["fitorb"],max(abs(np.array(r["resorb"])))] for r in rows]
    write_table(out,2,"family j_ref q j shift_R1_pct shift_R2_pct shift_Psi_pct j_fit max_pct",epi,
                "s .1f .3f .3f +.2f +.2f +.2f .3f .2f")
    stable = [[f,q,hi,jfit,err] for f,q,j,hi,jfit,err in read_data("stable_windows.json")]
    write_table(out,4,"family q xmax j_fit max_pct",stable,"s .3f .5f .4f .3f")
    joint = read_data("joint_results.json")
    rows, mismatch, sensitivity, labels = [], [], [], []
    for r in joint:
        fit = next(item for item in r["fits"] if item["tol"]==.01)
        c,e = fit["fit"][2],fit["fit"][4]
        sc,se = fit["sens"]
        rows.append([r["f"],r["q"],e[0],c[1],e[1],e[1]-c[1],se/sc])
        mismatch.append([c[1],e[1]])
        sensitivity.append([sc,se])
        labels.append(f"{r['f']} {r['q']:g}"+("*" if r["j0"]==.6 else ""))
    write_table(out,6,"family q j_E chi2_C chi2_E delta_chi2 S_ratio",rows,"s .3f .4f .4f .4f .4f .3f")
    for data,label,name in [(mismatch,r"$\chi^2_{\min}$","joint_mismatch"),
                            (sensitivity,r"$\mathcal{S}_p$","joint_sensitivity")]:
        fig,ax = plt.subplots(figsize=(7,3.5))
        x = np.arange(len(labels))
        for idx,series in enumerate(np.array(data).T):
            ax.bar(x+(idx-.5)*.36,series,.36,label=("Without spin","With spin")[idx])
        ax.set_xticks(x,labels,rotation=30,ha="right")
        ax.set_ylabel(label)
        ax.legend()
        save(fig,out,name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=HERE/"generated")
    out = parser.parse_args().out
    for sub in ("figs","tables"):
        (out/sub).mkdir(parents=True,exist_ok=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        orbital_figures(out)
        orbital_tables(out)
        threshold_outputs(out)
        archived_results(out)


if __name__ == "__main__":
    main()
