"""
kappa_obs_climatology.py -- Multi-year (2022-2026) structure of RETRIEVED kappa_obs.
NO chemistry needed -- SMPS-CCN product only. Tests whether:
  (a) the SS-dependence of kappa_obs is persistent year-to-year, and
  (b) there is a seasonal cycle in retrieved kappa (e.g. lower in biogenic summer).
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd
from scipy.io import netcdf_file
ROOT=Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
recs=[]
for f in sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.nc"))):
    b=os.path.basename(f); yr=int(b[24:28]); mo=int(b[28:30])
    nc=netcdf_file(f,'r',mmap=False)
    ss=nc.variables['supersaturation_calculated'][:].astype(float);k=nc.variables['kappa'][:].astype(float)
    dc=nc.variables['critical_diameter'][:].astype(float)
    q=(nc.variables['qc_kappa'][:]==0)&(nc.variables['qc_critical_diameter'][:]==0)&(nc.variables['qc_supersaturation_calculated'][:]==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(k>0)
    for i in np.where(q)[0]: recs.append((yr,mo,ss[i],k[i],dc[i]))
    nc.close()
df=pd.DataFrame(recs,columns=["yr","mo","SS","kappa","Dc"])
print(f"Total QC-passed records 2022-2026: {len(df):,}\n")

print("(a) kappa_obs at each SS setpoint, BY YEAR  (persistence check)")
print(f"{'SS bin':>12}", *[f"{y:>8}" for y in [2022,2023,2024,2025,2026]])
for lo,hi,lab in [(0.04,0.08,"0.07%"),(0.12,0.18,"0.16%"),(0.25,0.45,"0.35%"),(0.45,0.75,"0.60%")]:
    row=[]
    for y in [2022,2023,2024,2025,2026]:
        s=df[(df.yr==y)&(df.SS>=lo)&(df.SS<hi)]
        row.append(f"{s.kappa.median():>8.3f}" if len(s)>=30 else f"{'--':>8}")
    print(f"  S~{lab:>8}", *row)

print("\n(b) SEASONAL cycle of kappa_obs (pooled all years) at low SS (~0.16%, accumulation)")
print(f"{'month':>7} {'n':>6} {'med kappa':>10} {'med Dc':>8}")
s16=df[(df.SS>=0.12)&(df.SS<0.18)]
for mo in range(1,13):
    s=s16[s16.mo==mo]
    if len(s)<30: continue
    print(f"{mo:>7} {len(s):>6} {s.kappa.median():>10.3f} {s.Dc.median():>8.0f}")
# summer vs winter contrast
summer=s16[s16.mo.isin([6,7,8])]; winter=s16[s16.mo.isin([12,1,2])]
import scipy.stats as st
if len(summer)>30 and len(winter)>30:
    u,p=st.mannwhitneyu(summer.kappa,winter.kappa)
    print(f"\n  Summer(JJA) median kappa={summer.kappa.median():.3f} (n={len(summer)})  vs  "
          f"Winter(DJF)={winter.kappa.median():.3f} (n={len(winter)})  Mann-Whitney p={p:.1e}")

# DECISIVE: is the seasonal cycle consistent ACROSS independent years (not a 2023 artifact)?
print("\n(c) Seasonal cycle PER YEAR at S~0.35-0.60% (bins with multi-year data)")
big=df[(df.SS>=0.25)&(df.SS<0.75)]
print(f"{'year':>6} {'JFM':>7} {'AMJ':>7} {'JAS':>7} {'OND':>7}  (median kappa_obs by quarter)")
for y in [2022,2023,2024,2025,2026]:
    s=big[big.yr==y]; row=[]
    for q in [(1,2,3),(4,5,6),(7,8,9),(10,11,12)]:
        sq=s[s.mo.isin(q)]
        row.append(f"{sq.kappa.median():>7.3f}" if len(sq)>=30 else f"{'--':>7}")
    print(f"{y:>6}", *row)
print("  -> if JAS(summer) < OND/JFM(cool season) repeats across 2024 & 2025 (no chem, independent")
print("     of 2023), the seasonal cycle is a robust recurring feature, not a 2023 fluke.")
