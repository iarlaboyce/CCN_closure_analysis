"""
make_fig_si_multiyear.py -- SI figure: multi-year closure deficit (supporting).

Per-season delta_kappa distributions for the evaluation-grade UHSAS kappa product
(2017-2019), with the routine SMPS 2023 primary result marked for comparison.
Mirrors src/multi_year_closure.py exactly. Saves PDF + PNG.
"""
import os, glob
import numpy as np
import pandas as pd
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT_DIR = os.path.dirname(__file__)
BASE = os.path.abspath(os.path.join(OUT_DIR, "..", ".."))
ACSM_DIR = os.path.join(BASE, "ccn_data", "enaacsmcdceC1.c2")
CCN_DIR  = os.path.join(BASE, "ccn_data", "enaaosccnuhsaskappaC1.c1")

RHO = {"SO4": 1.70, "ORG": 1.35, "NO3": 1.73, "CL": 1.52}
K   = {"SO4": 0.61, "ORG": 0.10, "NO3": 0.67, "CL": 1.28}
COL = {"SO4": "sulfate_CDCE", "ORG": "total_organics_CDCE",
       "NO3": "nitrate_CDCE", "CL": "chloride_CDCE"}
YEARS = [2017, 2018, 2019]
SS_LO, SS_HI, FCL_MAX = 0.15, 0.25, 0.20
SMPS_2023 = -0.154           # routine primary result
BLUE, RED, GREY = "#1f77b4", "#d62728", "0.5"

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "axes.linewidth": 0.5, "legend.fontsize": 6, "legend.frameon": False,
    "savefig.dpi": 300, "pdf.fonttype": 42,
})


def _dec(f):
    return pd.to_datetime(int(f.variables["base_time"].data)
                          + np.array(f.variables["time_offset"].data, float), unit="s")


def _qc(f, v):
    d = np.array(f.variables[v].data, float)
    m = d != -9999.0
    if "qc_" + v in f.variables:
        m &= (np.array(f.variables["qc_" + v].data, int) & 2) == 0
    return m


def _load():
    af = []
    for fp in sorted(glob.glob(os.path.join(ACSM_DIR, "*.nc"))):
        if os.path.basename(fp).split(".c2.")[1][:4] not in {str(y) for y in YEARS}:
            continue
        with sio.netcdf_file(fp, "r", mmap=False) as f:
            t = _dec(f); c = {}
            for v in COL.values():
                d = np.array(f.variables[v].data, float); d[~_qc(f, v)] = np.nan; c[v] = d
            af.append(pd.DataFrame(c, index=t))
    acsm = pd.concat(af).sort_index(); acsm = acsm[~acsm.index.duplicated()]
    cf = []
    for fp in sorted(glob.glob(os.path.join(CCN_DIR, "*.nc"))):
        if os.path.basename(fp).split(".c1.")[1][:4] not in {str(y) for y in YEARS}:
            continue
        with sio.netcdf_file(fp, "r", mmap=False) as f:
            t = _dec(f)
            k = np.array(f.variables["kappa"].data, float)
            s = np.array(f.variables["supersaturation_calculated"].data, float)
            k[~_qc(f, "kappa")] = np.nan
            k[~((s >= SS_LO) & (s <= SS_HI))] = np.nan
            cf.append(pd.DataFrame({"kappa": k}, index=t))
    ccn = pd.concat(cf).sort_index(); ccn = ccn[~ccn.index.duplicated()]
    df = acsm.resample("30min").mean().join(ccn.resample("30min").mean(), how="inner")
    df = df.dropna(subset=["kappa", "sulfate_CDCE", "total_organics_CDCE"])
    for s, col in COL.items():
        df["V_" + s] = df[col].fillna(0.0) / (RHO[s] * 1e6)
    df["Vt"] = df[[f"V_{s}" for s in COL]].sum(axis=1); df = df[df["Vt"] > 0]
    df["kpred"] = sum(df[f"V_{s}"] * K[s] for s in COL) / df["Vt"]
    df["dk"] = df["kappa"] - df["kpred"]
    df["fcl"] = df["V_CL"] / df["Vt"]
    df = df[df.index.month.isin([4, 5, 6, 7])]
    df = df[df["fcl"] < FCL_MAX].copy()
    df["year"] = df.index.year
    return df


def main():
    df = _load()
    groups = [df.loc[df["year"] == y, "dk"].dropna().values for y in YEARS]
    pooled = df["dk"].dropna()

    fig, ax = plt.subplots(figsize=(3.4, 2.6))
    bp = ax.boxplot(groups, patch_artist=True, widths=0.55, showfliers=False,
                    medianprops=dict(color="k", lw=1.0), whiskerprops=dict(lw=0.6),
                    capprops=dict(lw=0.6))
    for patch in bp["boxes"]:
        patch.set_facecolor(BLUE); patch.set_alpha(0.55)

    # primary SMPS 2023 reference band
    ax.axhline(SMPS_2023, color=RED, lw=1.0, ls="-",
               label=f"SMPS 2023 (primary) = {SMPS_2023:.3f}")
    ax.axhline(pooled.median(), color="k", lw=0.8, ls="--",
               label=f"UHSAS pooled = {pooled.median():.3f}")
    ax.axhline(0, color=GREY, lw=0.5, ls=":")

    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f"{y}\n(n={len(g):,})" for y, g in zip(YEARS, groups)])
    ax.set_ylabel(r"$\delta\kappa = \kappa_\mathrm{obs}-\kappa_\mathrm{pred}$")
    ax.set_title("Multi-year April–July closure deficit (UHSAS, evaluation-grade)",
                 fontsize=6.5)
    ax.legend(loc="lower left", fontsize=5.5)
    fig.tight_layout()

    for ext in ("pdf", "png"):
        p = os.path.join(OUT_DIR, f"figS_multiyear_closure.{ext}")
        fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"  -> figS_multiyear_closure.pdf/.png  "
          f"(pooled median {pooled.median():.3f}, n={len(pooled):,})")


if __name__ == "__main__":
    main()
