"""
nd_bias_regime.py -- Where does the Nd bias reach ~20%? Regime map over updraft x cleanliness.
Uses the data-driven kappa_obs(SS) deficit and two-mode ARG (same machinery as nd_bias_FINAL.py).
kappa_pred fixed at the data-pinned 0.283 (NO sea-salt push -- the 183nm agreement forbids it).
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd
from scipy.io import netcdf_file
from scipy.special import erfc
from scipy.interpolate import interp1d
ROOT=Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
files=[f for f in sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc"))) if os.path.basename(f)[28:30] in("04","05","06","07")]
SS,K=[],[]
for f in files:
    nc=netcdf_file(f,'r',mmap=False)
    s=nc.variables['supersaturation_calculated'][:].astype(float);k=nc.variables['kappa'][:].astype(float)
    q=(nc.variables['qc_kappa'][:]==0)&(nc.variables['qc_critical_diameter'][:]==0)&(nc.variables['qc_supersaturation_calculated'][:]==0)&np.isfinite(s)&np.isfinite(k)&(s>0)&(k>0)
    SS.append(s[q]);K.append(k[q]);nc.close()
SS=np.concatenate(SS);K=np.concatenate(K)
ed=np.array([0.05,0.10,0.15,0.25,0.45,0.75,1.5]);mids,km=[],[]
for lo,hi in zip(ed[:-1],ed[1:]):
    m=(SS>=lo)&(SS<hi)
    if m.sum()<10:continue
    mids.append(np.median(SS[m]));km.append(np.median(K[m]))
mids=np.array(mids)/100;kobs_f=interp1d(mids,km,bounds_error=False,fill_value=(km[0],km[-1]))
kpred=0.283
# ARG (two-mode); Aitken fixed, accumulation N varied for cleanliness
g,Mw,Ma=9.81,0.018015,0.02897;L,cp,Rg=2.5e6,1005.,8.314;rhow,sig=1000.,0.072;Dv,ka=2.5e-5,0.024;T,P=288.15,1.0e5
es=611.2*np.exp(17.67*(T-273.15)/(T-29.65));Ac=4*Mw*sig/(Rg*T*rhow);Ar=Ac/2
al=g*Mw*L/(cp*Rg*T**2)-g*Ma/(Rg*T);ga=Rg*T/(es*Mw)+Mw*L**2/(cp*P*Ma*T)
G=1/(rhow*Rg*T/(es*Dv*Mw)+rhow*L/(ka*T)*(L*Mw/(Rg*T)-1))
def Sc(k,D):return np.sqrt(4*Ac**3/(27*k*D**3))
def smax(ks,MD,w):
    z=(2*Ar/3)*np.sqrt(al*w/G);inv=0
    for (N,D,s),k in zip(MD,ks):
        Sm=Sc(k,D);f=.5*np.exp(2.5*np.log(s)**2);h=1+.25*np.log(s);e=(al*w/G)**1.5/(2*np.pi*rhow*ga*N*1e6)
        inv+=(1/Sm**2)*(f*(z/e)**1.5+h*(Sm**2/(e+3*z))**.75)
    return 1/np.sqrt(inv)
def Nd(ks,Sm,MD):return sum(N*.5*erfc(2*np.log(Sc(k,D)/Sm)/(3*np.sqrt(2)*np.log(s))) for (N,D,s),k in zip(MD,ks))
def bias(w,Nacc):
    MD=[(769,45e-9,1.69),(Nacc,171e-9,1.41)]
    Sm=0.0015
    for _ in range(60):
        kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1])));Sn=smax([kv,kv],MD,w)
        if abs(Sn-Sm)<1e-8:Sm=Sn;break
        Sm=Sn
    kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1])))
    no=Nd([kv,kv],Sm,MD);npd=Nd([kpred,kpred],smax([kpred,kpred],MD,w),MD)
    return Sm*100,(npd-no)/no*100
print("Nd overestimate (%) -- rows=updraft w, cols=accumulation loading")
print(f"{'w (m/s)':>8} | {'clean N=120':>14} {'typical N=408':>14} {'polluted N=700':>14}")
for w in [0.1,0.2,0.3,0.4,0.5]:
    cells=[]
    for Nacc in [120,408,700]:
        sm,b=bias(w,Nacc);cells.append(f"{b:+5.0f}% (Sm{sm:.2f})")
    print(f"{w:>8.1f} | {cells[0]:>14} {cells[1]:>14} {cells[2]:>14}")
print("\n(Smax in %; kappa_pred=0.283 data-pinned, no sea-salt push)")
