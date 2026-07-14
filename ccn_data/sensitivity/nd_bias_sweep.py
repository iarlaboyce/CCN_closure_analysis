"""
nd_bias_sweep.py -- Sensitivity band on the ~+20% Nd overestimate.

Reuses the ARG-feedback, SS-matched machinery (nd_bias_argfeedback.py) and varies the
aerosol size-distribution params one at a time over plausible ENA marine ranges:
  Dg (modal dry diameter), N (number conc), sigma_g (geometric SD).
Reports the composition-vs-CCN Nd overestimate across marine-Sc updrafts w=0.1-0.3 m/s.
"""
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from scipy.special import erfc
from scipy.interpolate import interp1d

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
ds = xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc"); df = ds.to_dataframe(); ds.close()
df.index = pd.to_datetime(df.index); df = df[df.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}; K={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
df = df.dropna(subset=["sulfate_CDCE","total_organics_CDCE","kappa","supersaturation_calculated"])
V={s:df[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt=sum(V.values()); df=df[Vt>0].copy(); Vt=Vt[Vt>0]
df["kpred"]=sum(V[s]*K[s] for s in RHO)[Vt.index]/Vt
df["SS"]=df["supersaturation_calculated"]; df=df[(df.SS>0)&(df.SS<1.5)]
edges=np.array([0.05,0.10,0.15,0.25,0.45,0.75,1.5]); mids,kobs_m,kpred_m=[],[],[]
for lo,hi in zip(edges[:-1],edges[1:]):
    s=df[(df.SS>=lo)&(df.SS<hi)]
    if len(s)<10: continue
    mids.append(s.SS.median()); kobs_m.append(s.kappa.median()); kpred_m.append(s.kpred.median())
mids=np.array(mids)/100.0
kobs_f =interp1d(mids,kobs_m, bounds_error=False, fill_value=(kobs_m[0],kobs_m[-1]))
kpred_f=interp1d(mids,kpred_m,bounds_error=False, fill_value=(kpred_m[0],kpred_m[-1]))

g,Mw,Ma=9.81,0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072
Dv,ka=2.5e-5,0.024; T,P=288.15,1.0e5
es=611.2*np.exp(17.67*(T-273.15)/(T-29.65)); A_code=4*Mw*sig/(Rg*T*rhow); A_rad=A_code/2
alpha=g*Mw*L/(cp*Rg*T**2)-g*Ma/(Rg*T); gamma=Rg*T/(es*Mw)+Mw*L**2/(cp*P*Ma*T)
G=1.0/(rhow*Rg*T/(es*Dv*Mw)+rhow*L/(ka*T)*(L*Mw/(Rg*T)-1.0))
def modal_Sc(k,Dg): return np.sqrt(4*A_code**3/(27*k*Dg**3))
def arg_smax(k,Dg,sg,N,w):
    Sm=modal_Sc(k,Dg); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
    zeta=(2*A_rad/3)*np.sqrt(alpha*w/G); eta=(alpha*w/G)**1.5/(2*np.pi*rhow*gamma*N)
    return 1/np.sqrt((1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75))
def AF(k,Dg,sg,Smax): return 0.5*erfc(2*np.log(modal_Sc(k,Dg)/Smax)/(3*np.sqrt(2)*np.log(sg)))
def world(kfun,Dg,sg,N,w):
    Smax=0.002
    for _ in range(40):
        k=float(kfun(np.clip(Smax,mids[0],mids[-1]))); Sn=arg_smax(k,Dg,sg,N*1e6,w)
        if abs(Sn-Smax)<1e-7: Smax=Sn; break
        Smax=Sn
    k=float(kfun(np.clip(Smax,mids[0],mids[-1]))); return AF(k,Dg,sg,Smax)*N
def bias_band(Dg,sg,N,ws=(0.1,0.2,0.3)):
    b=[(world(kpred_f,Dg,sg,N,w)-world(kobs_f,Dg,sg,N,w))/world(kobs_f,Dg,sg,N,w)*100 for w in ws]
    return min(b),max(b)

B=dict(Dg=151e-9,sg=1.52,N=250.0)
print("="*72); print(" Nd overestimate sensitivity (composition vs CCN kappa), w=0.1-0.3 m/s")
print(f" Baseline: Dg={B['Dg']*1e9:.0f}nm, sigma_g={B['sg']}, N={B['N']:.0f} cm-3"); print("="*72)
lo,hi=bias_band(**B); print(f" BASELINE                         -> +{lo:.0f} to +{hi:.0f}%")
print(" "+"-"*70)
print(f" {'parameter':>14} {'value':>8}  {'Nd overestimate band':>22}")
for Dg in [120e-9,140e-9,160e-9,180e-9]:
    l,h=bias_band(Dg,B['sg'],B['N']); print(f" {'Dg (nm)':>14} {Dg*1e9:>8.0f}  +{l:>9.0f} to +{h:.0f}%")
for sg in [1.4,1.5,1.6,1.7]:
    l,h=bias_band(B['Dg'],sg,B['N']); print(f" {'sigma_g':>14} {sg:>8.2f}  +{l:>9.0f} to +{h:.0f}%")
for N in [100.0,250.0,400.0,600.0]:
    l,h=bias_band(B['Dg'],B['sg'],N); print(f" {'N (cm-3)':>14} {N:>8.0f}  +{l:>9.0f} to +{h:.0f}%")
print("="*72)
# overall envelope across all combinations
allb=[]
for Dg in [120e-9,151e-9,180e-9]:
    for sg in [1.4,1.52,1.7]:
        for N in [100.0,250.0,600.0]:
            l,h=bias_band(Dg,sg,N); allb+=[l,h]
print(f" FULL ENVELOPE over all combinations: +{min(allb):.0f}% to +{max(allb):.0f}%")
print("="*72)
