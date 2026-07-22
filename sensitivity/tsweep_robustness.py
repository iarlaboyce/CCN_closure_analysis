"""Is the Nd bias robust to temperature? Re-run typical & clean regimes across marine BL T.
Aitken N=235 is the direct trapezoidal-integration value (see nd_bias_arg_closure.py),
not the raw fitted-lognormal amplitude (769), which extrapolates below the 15nm data cutoff."""
import numpy as np, glob, os
from scipy.io import netcdf_file
from scipy.special import erfc
from scipy.interpolate import interp1d
from pathlib import Path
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
mids=np.array(mids)/100;kobs_f=interp1d(mids,km,bounds_error=False,fill_value=(km[0],km[-1]));kpred=0.283
g_,Mw,Ma=9.81,0.018015,0.02897;L,cp,Rg=2.5e6,1005.,8.314;rhow,sig=1000.,0.072;Dv,ka=2.5e-5,0.024;P=1.0e5;gg=0.85
def bias(w,Nacc,T):
    es=611.2*np.exp(17.67*(T-273.15)/(T-29.65));Ac=4*Mw*sig/(Rg*T*rhow);Ar=Ac/2
    al=g_*Mw*L/(cp*Rg*T**2)-g_*Ma/(Rg*T);ga=Rg*T/(es*Mw)+Mw*L**2/(cp*P*Ma*T)
    G=1/(rhow*Rg*T/(es*Dv*Mw)+rhow*L/(ka*T)*(L*Mw/(Rg*T)-1))
    MD=[(235,45e-9,1.69),(Nacc,171e-9,1.41)]
    Sc=lambda k,D:np.sqrt(4*Ac**3/(27*k*D**3))
    def smax(ks):
        z=(2*Ar/3)*np.sqrt(al*w/G);inv=0
        for (N,D,s),k in zip(MD,ks):
            Sm=Sc(k,D);f=.5*np.exp(2.5*np.log(s)**2);h=1+.25*np.log(s);e=(al*w/G)**1.5/(2*np.pi*rhow*ga*N*1e6)
            inv+=(1/Sm**2)*(f*(z/e)**1.5+h*(Sm**2/(e+3*z))**.75)
        return 1/np.sqrt(inv)
    Nd=lambda ks,Sm:sum(N*.5*erfc(2*np.log(Sc(k,D)/Sm)/(3*np.sqrt(2)*np.log(s))) for (N,D,s),k in zip(MD,ks))
    Sm=0.0015
    for _ in range(60):
        kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1])));Sn=smax([kv,kv])
        if abs(Sn-Sm)<1e-8:Sm=Sn;break
        Sm=Sn
    kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1])))
    return (Nd([kpred,kpred],smax([kpred,kpred]))-Nd([kv,kv],Sm))/Nd([kv,kv],Sm)*100
print("Nd overestimate (%) vs temperature, at w=0.2 m/s")
print(f"{'T (K)':>7} {'clean N=120':>12} {'typical N=200':>14}")
for T in [278,283,288,293,298]:
    print(f"{T:>7} {bias(0.2,120,T):>11.1f}% {bias(0.2,200,T):>13.1f}%")
