"""
smps_uhsas_paired.py -- time-matched SMPS vs UHSAS kappa.
Compares the two sizing instruments on coincident air (same hour, same SS
setpoint), so the only difference is mobility vs optical sizing, not the
sampled period. Checks whether the sign flip between the two products holds
up once sampling-period differences are ruled out.
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd
from scipy.io import netcdf_file

ROOT=Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
def load(dirpat, midx):
    files=[f for f in sorted(glob.glob(str(ROOT/dirpat))) if os.path.basename(f)[midx:midx+2] in ("04","05","06","07") and os.path.basename(f)[midx-4:midx]=="2023"]
    recs=[]
    for f in files:
        nc=netcdf_file(f,'r',mmap=False)
        bt=float(nc.variables['base_time'][()] if hasattr(nc.variables['base_time'],'__getitem__') else nc.variables['base_time'].getValue())
        to=nc.variables['time_offset'][:].astype(float)
        ss=nc.variables['supersaturation_calculated'][:].astype(float)
        k=nc.variables['kappa'][:].astype(float); dc=nc.variables['critical_diameter'][:].astype(float)
        q=(nc.variables['qc_kappa'][:]==0)&(nc.variables['qc_critical_diameter'][:]==0)&(nc.variables['qc_supersaturation_calculated'][:]==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(k>0)
        t=pd.to_datetime(bt+to,unit='s')
        for i in np.where(q)[0]: recs.append((t[i],ss[i],k[i],dc[i]))
        nc.close()
    d=pd.DataFrame(recs,columns=["time","SS","kappa","Dc"])
    d["hour"]=d.time.dt.floor("h")
    d["sp"]=np.round(d.SS/0.1)*0.1   # nearest 0.1% setpoint
    return d

sm=load("ccn_data/enaaosccnsmpskappaC1.c1/*.nc",28)
uh=load("ccn_data/enaaosccnuhsaskappaC1.c1/*.nc",29)
print(f"SMPS records: {len(sm):,}   UHSAS records: {len(uh):,}")
# average to (hour, setpoint) cells, then inner-join => coincident air
smg=sm.groupby(["hour","sp"]).agg(k_smps=("kappa","median"),dc_smps=("Dc","median")).reset_index()
uhg=uh.groupby(["hour","sp"]).agg(k_uhsas=("kappa","median"),dc_uhsas=("Dc","median")).reset_index()
m=pd.merge(smg,uhg,on=["hour","sp"],how="inner")
print(f"Time+setpoint-matched coincident cells: {len(m):,}\n")
print(f"{'setpoint%':>9} {'n':>5} {'k_SMPS':>7} {'k_UHSAS':>8} {'diff':>7} {'Dc_SMPS':>8} {'Dc_UHSAS':>9}")
for sp in sorted(m.sp.unique()):
    s=m[m.sp==sp]
    if len(s)<10 or sp<=0: continue
    print(f"{sp:>9.1f} {len(s):>5} {s.k_smps.median():>7.3f} {s.k_uhsas.median():>8.3f} "
          f"{(s.k_uhsas-s.k_smps).median():>+7.3f} {s.dc_smps.median():>8.0f} {s.dc_uhsas.median():>9.0f}")
# paired correlation at low setpoints (cloud-relevant)
lo=m[(m.sp>0)&(m.sp<=0.2)]
if len(lo)>20:
    r=np.corrcoef(lo.k_smps,lo.k_uhsas)[0,1]
    print(f"\nPaired (coincident) kappa correlation, setpoints <=0.2%: r={r:.2f}, n={len(lo)}")
    print(f"median paired diff (UHSAS-SMPS): {(lo.k_uhsas-lo.k_smps).median():+.3f}")
