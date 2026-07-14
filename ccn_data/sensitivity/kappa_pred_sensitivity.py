"""
kappa_pred_sensitivity.py -- Does the ENA closure deficit survive realistic
composition choices, or is it a kappa_pred (bookkeeping) artifact?

Audit finding: surfactant physics can't produce the negative deficit. The leading
mundane explanations are kappa_pred overestimates. Two were flagged:
  - kappa_Cl = 1.28 (pure NaCl) vs measured sea-salt ~1.1 (Zieger 2017)
    -> lowering it REDUCES kappa_pred, SHRINKS the deficit.
  - kappa_SO4 = 0.61 (neutralized (NH4)2SO4) but ammonium is below detection;
    acidic sulfate (bisulfate 0.74, H2SO4 ~0.90) is plausible
    -> raising it INCREASES kappa_pred, DEEPENS the deficit.

Sweep both on the real Apr-Jul 2023 merged data; stratify by chloride fraction.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
NC = ROOT / "ccn_data/ccn_acsm_merged.nc"

RHO = {"SO4": 1.70, "ORG": 1.35, "NO3": 1.73, "CL": 1.52}
KAPPA_ORG, KAPPA_NO3 = 0.10, 0.67

ds = xr.open_dataset(NC)
df = ds.to_dataframe()
ds.close()
if not isinstance(df.index, pd.DatetimeIndex):
    df.index = pd.to_datetime(df.index)
df = df[df.index.month.isin([4, 5, 6, 7])]
df = df.dropna(subset=["sulfate_CDCE", "total_organics_CDCE", "kappa"])

# volume concentrations
V_SO4 = df["sulfate_CDCE"]        / (RHO["SO4"] * 1e6)
V_ORG = df["total_organics_CDCE"] / (RHO["ORG"] * 1e6)
V_NO3 = df["nitrate_CDCE"].fillna(0) / (RHO["NO3"] * 1e6)
V_CL  = df["chloride_CDCE"].fillna(0) / (RHO["CL"]  * 1e6)
Vt = V_SO4 + V_ORG + V_NO3 + V_CL
df = df[Vt > 0]
V_SO4, V_ORG, V_NO3, V_CL, Vt = [v[Vt > 0] for v in (V_SO4, V_ORG, V_NO3, V_CL, Vt)]
f_cl = (V_CL / Vt).values
kobs = df["kappa"].values

def kpred(kSO4, kCl):
    return ((V_SO4*kSO4 + V_ORG*KAPPA_ORG + V_NO3*KAPPA_NO3 + V_CL*kCl) / Vt).values

def med_dk(kSO4, kCl, mask=None):
    dk = kobs - kpred(kSO4, kCl)
    if mask is not None:
        dk = dk[mask]
    return np.median(dk)

print("=" * 72)
print(f"  ENA Apr-Jul 2023 kappa_pred sensitivity (n={len(df):,})")
print(f"  baseline (kSO4=0.61, kCl=1.28): median dk = {med_dk(0.61,1.28):+.3f}")
print("=" * 72)
print("  median delta_kappa over composition grid:")
print(f"  {'kSO4 \\ kCl':>12}", end="")
for kCl in [1.10, 1.20, 1.28]:
    print(f"{('kCl='+format(kCl,'.2f')):>10}", end="")
print()
for kSO4 in [0.61, 0.74, 0.90]:
    lbl = {0.61: "0.61 neutral", 0.74: "0.74 bisulf", 0.90: "0.90 H2SO4"}[kSO4]
    print(f"  {lbl:>12}", end="")
    for kCl in [1.10, 1.20, 1.28]:
        print(f"{med_dk(kSO4,kCl):>+10.3f}", end="")
    print()

print("\n  Stratify by chloride fraction (baseline kSO4=0.61):")
print(f"  {'f_Cl bin':>14} {'n':>6} {'med dk (kCl=1.28)':>18} {'med dk (kCl=1.10)':>18}")
for lo, hi in [(0.0, 0.05), (0.05, 0.15), (0.15, 0.4), (0.4, 1.0)]:
    m = (f_cl >= lo) & (f_cl < hi)
    if m.sum() < 5:
        continue
    print(f"  [{lo:.2f},{hi:.2f}) {m.sum():>6} "
          f"{med_dk(0.61,1.28,m):>+18.3f} {med_dk(0.61,1.10,m):>+18.3f}")

print("\n  Where the deficit is LARGEST (most negative dk), what is f_Cl?")
dk_base = kobs - kpred(0.61, 1.28)
q = np.argsort(dk_base)[:int(0.25*len(dk_base))]   # most-negative quartile
print(f"    most-negative-dk quartile (n={len(q)}): median dk={np.median(dk_base[q]):+.3f}, "
      f"median f_Cl={np.median(f_cl[q]):.3f}, median f_SO4={np.median((V_SO4/Vt).values[q]):.3f}")
print("=" * 72)
print("  READ: sea-salt correction (kCl 1.28->1.10) only helps in high-f_Cl records;")
print("  acidic sulfate (kSO4 up) DEEPENS the deficit. Net effect on headline below.")
