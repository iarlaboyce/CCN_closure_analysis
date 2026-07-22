"""
korg_sensitivity_and_volfrac.py -- two checks on the ACSM composition-predicted
kappa_pred:

 1. kappa_org sensitivity sweep (0.05, 0.10, 0.20, 0.30) on the deficit at
    the S=0.16% setpoint: does the deficit survive realistic uncertainty in
    the assumed organic hygroscopicity?
 2. Organic volume fraction needed at 142nm to bring kappa_pred down to the
    observed kappa_obs=0.184, holding NO3/Cl fixed and trading SO4 for
    organics -- a plausibility check on the size-dependent-composition
    mechanism against the campaign's own observed range of ACSM organic
    fractions.
"""
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
NC = ROOT / "ccn_data/ccn_acsm_merged.nc"
RHO = {"SO4": 1.70, "ORG": 1.35, "NO3": 1.73, "CL": 1.52}
KAPPA_SO4, KAPPA_NO3, KAPPA_CL = 0.61, 0.67, 1.28
kobs_016 = 0.184  # median at S=0.16% setpoint, from lowss_accum_kappa.py

ds = xr.open_dataset(NC); df = ds.to_dataframe(); ds.close()
if not isinstance(df.index, pd.DatetimeIndex):
    df.index = pd.to_datetime(df.index)
df = df[df.index.month.isin([4, 5, 6, 7])]
df = df.dropna(subset=["sulfate_CDCE", "total_organics_CDCE"])

V_SO4 = df["sulfate_CDCE"] / (RHO["SO4"] * 1e6)
V_ORG = df["total_organics_CDCE"] / (RHO["ORG"] * 1e6)
V_NO3 = df["nitrate_CDCE"].fillna(0) / (RHO["NO3"] * 1e6)
V_CL  = df["chloride_CDCE"].fillna(0) / (RHO["CL"] * 1e6)
Vt = V_SO4 + V_ORG + V_NO3 + V_CL
m = Vt > 0
V_SO4, V_ORG, V_NO3, V_CL, Vt = V_SO4[m], V_ORG[m], V_NO3[m], V_CL[m], Vt[m]
f_SO4, f_ORG, f_NO3, f_CL = (V_SO4/Vt).values, (V_ORG/Vt).values, (V_NO3/Vt).values, (V_CL/Vt).values

print(f"kappa_org sensitivity sweep, campaign median kappa_pred, n={m.sum():,}\n")
for korg in [0.05, 0.10, 0.20, 0.30]:
    kpred = np.median(f_SO4*KAPPA_SO4 + f_ORG*korg + f_NO3*KAPPA_NO3 + f_CL*KAPPA_CL)
    dk = kpred - kobs_016
    print(f"  kappa_org={korg:.2f}: kappa_pred={kpred:.3f}  "
          f"delta_kappa(vs kobs@0.16%={kobs_016})={dk:+.3f}")

print("\nOrganic volume fraction needed at 142nm to reach kappa_obs=0.184")
print("(trade SO4<->ORG, hold median f_NO3, f_CL fixed, kappa_org=0.10)\n")
f_NO3_med, f_CL_med = np.median(f_NO3), np.median(f_CL)
f_SO4_med, f_ORG_med = np.median(f_SO4), np.median(f_ORG)
kappa_pred_med = f_SO4_med*KAPPA_SO4 + f_ORG_med*0.10 + f_NO3_med*KAPPA_NO3 + f_CL_med*KAPPA_CL
print(f"  Baseline (median) composition: f_SO4={f_SO4_med:.3f}, f_ORG={f_ORG_med:.3f}, "
      f"f_NO3={f_NO3_med:.3f}, f_CL={f_CL_med:.3f}  -> kappa_pred={kappa_pred_med:.3f}")

# Solve: (f_SO4_med - x)*KAPPA_SO4 + (f_ORG_med + x)*0.10 + f_NO3_med*KAPPA_NO3 + f_CL_med*KAPPA_CL = kobs_016
# => x*(0.10 - KAPPA_SO4) = kobs_016 - kappa_pred_med
x = (kobs_016 - kappa_pred_med) / (0.10 - KAPPA_SO4)
f_ORG_needed = f_ORG_med + x
f_SO4_needed = f_SO4_med - x
print(f"  Volume shift needed (SO4->ORG): x={x:.3f}")
print(f"  f_ORG needed = {f_ORG_needed:.3f} (from baseline {f_ORG_med:.3f}); "
      f"f_SO4 drops to {f_SO4_needed:.3f} (from baseline {f_SO4_med:.3f})")
print(f"  Check: kappa_pred at needed composition = "
      f"{f_SO4_needed*KAPPA_SO4 + f_ORG_needed*0.10 + f_NO3_med*KAPPA_NO3 + f_CL_med*KAPPA_CL:.3f}")

print("\n  How often does the observed f_ORG already reach this level?")
frac_above = np.mean(f_ORG >= f_ORG_needed)
print(f"  P(observed f_ORG >= {f_ORG_needed:.3f}) = {frac_above*100:.1f}% of Apr-Jul 2023 hours "
      f"(95th percentile of observed f_ORG = {np.percentile(f_ORG,95):.3f}, max={np.max(f_ORG):.3f})")
