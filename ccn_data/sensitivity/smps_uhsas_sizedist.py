"""
smps_uhsas_sizedist.py -- Compare COINCIDENT SMPS (mobility) vs UHSAS (optical)
dry number size distributions, independent of CCN. Decides whether the kappa
discrepancy is a uniform optical-undersizing offset (=> resolvable, SMPS correct)
or a deeper inconsistency.
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd
from scipy.io import netcdf_file

ROOT=Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
def load_spectra(dirpat, midx):
    files=[f for f in sorted(glob.glob(str(ROOT/dirpat))) if os.path.basename(f)[midx:midx+2] in("04","05","06","07") and os.path.basename(f)[midx-4:midx]=="2023"]
    Dp=None; recs=[]
    for f in files:
        nc=netcdf_file(f,'r',mmap=False)
        dkey='diameter_mobility' if 'diameter_mobility' in nc.variables else 'diameter_optical'
        if Dp is None: Dp=nc.variables[dkey][:].astype(float)
        bt=float(nc.variables['base_time'].getValue()); to=nc.variables['time_offset'][:].astype(float)
        dN=nc.variables['dN_dlogDp'][:].astype(float); qd=nc.variables['qc_dN_dlogDp'][:].astype(float)
        dN=np.where(qd==0,dN,np.nan); dN[(dN<0)|(dN>1e5)]=np.nan
        t=pd.to_datetime(bt+to,unit='s')
        for i in range(len(t)):
            if np.isfinite(dN[i]).sum()>10: recs.append((t[i].floor("h"),dN[i]))
        nc.close()
    return Dp, recs
def hourly(Dp,recs):
    d=pd.DataFrame({"hour":[r[0] for r in recs]}); arr=np.vstack([r[1] for r in recs])
    out={}
    for h in pd.unique(d.hour):
        m=(d.hour==h).values; out[h]=np.nanmean(arr[m],axis=0)
    return out

Dp_s,rs=load_spectra("ccn_data/enaaosccnsmpskappaC1.c1/*.nc",28)
Dp_u,ru=load_spectra("ccn_data/enaaosccnuhsaskappaC1.c1/*.nc",29)
hs=hourly(Dp_s,rs); hu=hourly(Dp_u,ru)
common=sorted(set(hs)&set(hu))
print(f"Coincident hours with both size distributions: {len(common)}")
S=np.nanmean(np.vstack([hs[h] for h in common]),axis=0)
U=np.nanmean(np.vstack([hu[h] for h in common]),axis=0)

def mode_dia(Dp,spec,lo=80,hi=400):
    m=(Dp>=lo)&(Dp<=hi)&np.isfinite(spec); 
    return Dp[m][np.argmax(spec[m])]
def integ(Dp,spec,lo,hi):
    m=(Dp>=lo)&(Dp<=hi)&np.isfinite(spec)
    return np.trapz(spec[m],np.log10(Dp[m]))
print(f"\nAccumulation-mode peak diameter:  SMPS {mode_dia(Dp_s,S):.0f} nm   UHSAS {mode_dia(Dp_u,U):.0f} nm")
print(f"Number integral 100-300nm:        SMPS {integ(Dp_s,S,100,300):.0f}    UHSAS {integ(Dp_u,U,100,300):.0f} cm-3")
# overlap-range size offset: at matched cumulative-number percentiles
def cdf_dia(Dp,spec,pct,lo=60,hi=400):
    m=(Dp>=lo)&(Dp<=hi)&np.isfinite(spec); x=Dp[m];y=spec[m]
    c=np.cumsum(y)/np.sum(y); return np.interp(pct,c,x)
print("\nDiameter at matched cumulative-number percentiles (60-400nm), SMPS vs UHSAS:")
print(f"{'pct':>5} {'SMPS nm':>8} {'UHSAS nm':>9} {'UHSAS/SMPS':>11}")
for p in [0.25,0.5,0.75]:
    ds=cdf_dia(Dp_s,S,p); du=cdf_dia(Dp_u,U,p)
    print(f"{p:>5.2f} {ds:>8.0f} {du:>9.0f} {du/ds:>11.2f}")
print("\n-> uniform UHSAS/SMPS ratio ~0.75-0.85 across percentiles => systematic optical")
print("   undersizing (resolvable, SMPS more reliable). Ratio ~1 => no size offset (deeper issue).")
