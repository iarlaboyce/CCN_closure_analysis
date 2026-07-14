"""
multi_year_closure.py -- Multi-year kappa-closure robustness check (SUPPORTING).

Primary observational result in the paper is the ROUTINE SMPS-kappa product for
Apr-Jul 2023 (enaaosccnsmpskappaC1.c1, DOI 10.5439/1729907; delta_kappa=-0.154).

This script produces the SUPPORTING multi-year evidence using:
  - composition : enaacsmcdceC1.c2   (CDCE ACSM, ends 2023)
  - kappa_obs   : enaaosccnuhsaskappaC1.c1  (EVALUATION-grade UHSAS kappa,
                                            DOI 10.5439/1984049)

Why only 2017-2019:
  * 2020, 2021 : insufficient ACSM/CCN overlap (instrument gaps)
  * 2022       : UHSAS kappa_obs ~0.7 season-wide, inconsistent with co-located
                 ACSM composition (f_Cl~0.01) -> evaluation-grade artefact,
                 excluded and disclosed.
  * 2023       : UHSAS coverage partial; routine SMPS used as primary instead.

Reporting choices (defensible, disclosed):
  * condition on a single supersaturation band 0.15-0.25% (~0.2%): UHSAS kappa is
    SS-dependent and the setpoint schedule varies between years; averaging across
    setpoints aliases the schedule into a spurious interannual signal.
  * exclude sea-salt-dominated records (f_Cl >= 0.2), matching the Aug-Sep
    chloride-regime exclusion in the primary analysis.

Files are NETCDF3 big-endian -> scipy.io.netcdf_file (not netCDF4/xarray default).
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.stats as stats

BASE = Path(__file__).parent.parent
ACSM_DIR = BASE / "ccn_data" / "enaacsmcdceC1.c2"
CCN_DIR  = BASE / "ccn_data" / "enaaosccnuhsaskappaC1.c1"
OUT_CSV  = BASE / "ccn_data" / "final_analysis" / "multi_year_closure.csv"

# identical constants to ccn_closure.py
RHO = {"SO4": 1.70, "ORG": 1.35, "NO3": 1.73, "CL": 1.52}
K   = {"SO4": 0.61, "ORG": 0.10, "NO3": 0.67, "CL": 1.28}
COL = {"SO4": "sulfate_CDCE", "ORG": "total_organics_CDCE",
       "NO3": "nitrate_CDCE", "CL": "chloride_CDCE"}

YEARS = [2017, 2018, 2019]
SS_LO, SS_HI = 0.15, 0.25      # supersaturation band (~0.2%)
FCL_MAX = 0.20                 # sea-salt exclusion
KAPPA_ORG_SWEEP = np.arange(0.05, 0.151, 0.01)


def _dec(f):
    return pd.to_datetime(int(f.variables["base_time"].data)
                          + np.array(f.variables["time_offset"].data, float), unit="s")


def _qc(f, v):
    d = np.array(f.variables[v].data, float)
    m = d != -9999.0
    if "qc_" + v in f.variables:
        m &= (np.array(f.variables["qc_" + v].data, int) & 2) == 0
    return m


def _load_acsm():
    frames = []
    for fp in sorted(ACSM_DIR.glob("*.nc")):
        if fp.name.split(".c2.")[1][:4] not in {str(y) for y in YEARS}:
            continue
        with sio.netcdf_file(str(fp), "r", mmap=False) as f:
            t = _dec(f); c = {}
            for v in COL.values():
                d = np.array(f.variables[v].data, float); d[~_qc(f, v)] = np.nan; c[v] = d
            frames.append(pd.DataFrame(c, index=t))
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()]


def _load_ccn():
    frames = []
    for fp in sorted(CCN_DIR.glob("*.nc")):
        if fp.name.split(".c1.")[1][:4] not in {str(y) for y in YEARS}:
            continue
        with sio.netcdf_file(str(fp), "r", mmap=False) as f:
            t = _dec(f)
            k = np.array(f.variables["kappa"].data, float)
            s = np.array(f.variables["supersaturation_calculated"].data, float)
            k[~_qc(f, "kappa")] = np.nan
            k[~((s >= SS_LO) & (s <= SS_HI))] = np.nan   # SS-band conditioning
            frames.append(pd.DataFrame({"kappa": k}, index=t))
    df = pd.concat(frames).sort_index()
    return df[~df.index.duplicated()]


def main():
    acsm = _load_acsm().resample("30min").mean()
    ccn  = _load_ccn().resample("30min").mean()
    df = acsm.join(ccn, how="inner").dropna(
        subset=["kappa", "sulfate_CDCE", "total_organics_CDCE"])

    for s, col in COL.items():
        df["V_" + s] = df[col].fillna(0.0) / (RHO[s] * 1e6)
    df["Vt"] = df[[f"V_{s}" for s in COL]].sum(axis=1)
    df = df[df["Vt"] > 0].copy()
    df["kpred"] = sum(df[f"V_{s}"] * K[s] for s in COL) / df["Vt"]
    df["dk"]   = df["kappa"] - df["kpred"]
    df["fcl"]  = df["V_CL"] / df["Vt"]
    df["forg"] = df["V_ORG"] / df["Vt"]

    df = df[df.index.month.isin([4, 5, 6, 7])]
    df = df[df["fcl"] < FCL_MAX].copy()        # sea-salt exclusion
    df["year"] = df.index.year

    print("=" * 70)
    print("  SUPPORTING multi-year closure (UHSAS, evaluation-grade)")
    print("  Apr-Jul | SS 0.15-0.25% | f_Cl<0.2 | kappa_org=0.10")
    print("=" * 70)
    print(f"  {'year':>6} {'n':>6} {'median dk':>11} {'frac<0':>8} {'kobs':>8}")
    rows = []
    for y in YEARS:
        s = df[df["year"] == y]
        rows.append(dict(year=y, n=len(s), median_dk=s["dk"].median(),
                         frac_neg=(s["dk"] < 0).mean(), kobs=s["kappa"].median()))
        print(f"  {y:>6} {len(s):>6} {s['dk'].median():>11.3f} "
              f"{(s['dk']<0).mean():>8.2f} {s['kappa'].median():>8.3f}")

    # pooled irreducible residual
    best = None
    for k in KAPPA_ORG_SWEEP:
        kp = (df.V_SO4*K["SO4"] + df.V_ORG*k + df.V_NO3*K["NO3"] + df.V_CL*K["CL"]) / df.Vt
        m = (df["kappa"] - kp).median()
        if best is None or abs(m) < abs(best):
            best = m

    def _resid(y, x):
        X = np.column_stack([np.ones(len(x)), x]); c, *_ = np.linalg.lstsq(X, y, rcond=None)
        return y - X @ c
    sub = df.dropna(subset=["dk", "total_organics_CDCE", "forg"])
    rp, pp = stats.pearsonr(_resid(sub["dk"].values, sub["forg"].values),
                            _resid(sub["total_organics_CDCE"].values, sub["forg"].values))

    print("  " + "-" * 68)
    print(f"  POOLED  n={len(df):,}  median dk={df['dk'].median():.3f}  "
          f"frac<0={(df['dk']<0).mean():.2f}")
    print(f"  pooled irreducible (best kappa_org): {best:.3f}")
    print(f"  partial r(dk, org_mass | f_org): {rp:.3f}  (p={pp:.1e})")
    print("=" * 70)

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
    print(f"\nSaved -> {OUT_CSV}")


if __name__ == "__main__":
    main()
