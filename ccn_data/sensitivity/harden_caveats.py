"""
harden_caveats.py
(1) UHSAS cross-check: does an INDEPENDENT sizing instrument reproduce the SMPS
    size-resolved kappa pattern? (hardens kappa_obs as the activation anchor)
(2) Organic-fraction correlation: does the deficit track bulk organic fraction?
    (suggestive pointer to mechanism, controlling for SS)
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd, xarray as xr
from scipy.io import netcdf_file
import scipy.stats as st
ROOT=Path("C:/Users/ib541/PI_VAE_Project/CCN_case")

def kappa_vs_ss(dirpat, midx):
    files=[f for f in sorted(glob.glob(str(ROOT/dirpat))) if os.path.basename(f)[midx:midx+2] in("04","05","06","07")]
    SS,K,DC=[],[],[]
    for f in files:
        nc=netcdf_file(f,'r',mmap=False)
        s=nc.variables['supersaturation_calculated'][:].astype(float);k=nc.variables['kappa'][:].astype(float)
        dc=nc.variables['critical_diameter'][:].astype(float)
        q=(nc.variables['qc_kappa'][:]==0)&(nc.variables['qc_critical_diameter'][:]==0)&(nc.variables['qc_supersaturation_calculated'][:]==0)&np.isfinite(s)&np.isfinite(k)&(s>0)&(k>0)
        SS.append(s[q]);K.append(k[q]);DC.append(dc[q]);nc.close()
    return np.concatenate(SS),np.concatenate(K),np.concatenate(DC)

print("="*64)
print(" (1) UHSAS (optical sizing) vs SMPS (mobility) -- kappa_obs(SS), 2023")
print("="*64)
print(f"  {'SS bin %':>11} | {'SMPS: n  Dc  kappa':>22} | {'UHSAS: n  Dc  kappa':>22}")
sm_ss,sm_k,sm_dc=kappa_vs_ss("ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc",28)
uh_ss,uh_k,uh_dc=kappa_vs_ss("ccn_data/enaaosccnuhsaskappaC1.c1/*.2023????.*.nc",29)
for lo,hi in [(0.04,0.08),(0.12,0.18),(0.25,0.45),(0.45,0.75)]:
    a=(sm_ss>=lo)&(sm_ss<hi); b=(uh_ss>=lo)&(uh_ss<hi)
    sa=f"{a.sum():>5} {np.median(sm_dc[a]):>4.0f} {np.median(sm_k[a]):>6.3f}" if a.sum()>=20 else "   -- "
    sb=f"{b.sum():>5} {np.median(uh_dc[b]):>4.0f} {np.median(uh_k[b]):>6.3f}" if b.sum()>=20 else "   -- "
    print(f"  [{lo:.2f},{hi:.2f}) | {sa:>22} | {sb:>22}")
print("  -> if UHSAS reproduces the high-at-low-SS, falling-with-SS pattern,")
print("     the size-resolved kappa structure is NOT an SMPS retrieval artifact.")

print("\n"+"="*64)
print(" (2) Does the deficit track bulk ORGANIC fraction? (control for SS)")
print("="*64)
ds=xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc");df=ds.to_dataframe();ds.close()
df.index=pd.to_datetime(df.index);df=df[df.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52};KK={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
df=df.dropna(subset=["sulfate_CDCE","total_organics_CDCE","kappa","supersaturation_calculated"])
comp={"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}
mass={s:df[comp[s]].fillna(0) for s in comp}; mtot=sum(mass.values())
df=df[mtot>0].copy(); mtot=mtot[mtot>0]
df["f_org"]=mass["ORG"][mtot.index]/mtot
V={s:mass[s]/(RHO[s]*1e6) for s in comp}; Vt=sum(V.values())
df["kpred"]=sum(V[s]*KK[s] for s in comp)[Vt.index]/Vt
df["dk"]=df["kpred"]-df["kappa"]; df["SS"]=df["supersaturation_calculated"]
df=df[(df.SS>0)&(df.SS<1.5)]
print(f"  {'SS bin %':>11} {'n':>6} {'med f_org':>10} {'Spearman r(dk,f_org)':>22} {'p':>9}")
for lo,hi in [(0.10,0.25),(0.25,0.45),(0.45,0.75)]:
    s=df[(df.SS>=lo)&(df.SS<hi)]
    if len(s)<30: continue
    r,p=st.spearmanr(s.f_org,s.dk)
    print(f"  [{lo:.2f},{hi:.2f}) {len(s):>6} {s.f_org.median():>10.2f} {r:>+22.3f} {p:>9.1e}")
print("  (positive r => more-organic periods show a LARGER deficit; suggestive, not causal)")
