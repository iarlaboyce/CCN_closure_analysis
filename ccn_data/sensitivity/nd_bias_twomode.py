"""
nd_bias_twomode.py -- Final, data-constrained Nd bias from kappa-retrieval bias.

Removes the last assumed inputs:
  1. kappa_obs(SS) built from RAW enaaosccnsmpskappaC1.c1, QC-screened (qc==0).
  2. Aerosol size distribution fit as a BIMODAL lognormal (Aitken + accumulation)
     to the QC-screened dN_dlogDp spectra (Apr-Jul 2023).
  3. Two-mode Abdul-Razzak-Ghan activation: modes compete for Smax (solved from
     updraft w); each mode's kappa is SS-matched to the SS at which that mode
     activates (via its modal critical supersaturation).

Bias sign: reference = CCN measurement (kappa_obs). Positive => composition-based
kappa OVERESTIMATES Nd vs the CCN retrieval.
"""
from pathlib import Path
import numpy as np, glob, os, xarray as xr
from scipy.io import netcdf_file
from scipy.optimize import curve_fit
from scipy.special import erfc
from scipy.interpolate import interp1d

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
files = sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc")))
files = [f for f in files if os.path.basename(f)[28:30] in ("04","05","06","07")]

# ---- 1. QC-screened kappa_obs(SS) and 2. spectra, from raw SMPS files ----
SS_all, K_all, Dp, specs = [], [], None, []
for f in files:
    nc = netcdf_file(f,'r',mmap=False)
    if Dp is None: Dp = nc.variables['diameter_mobility'][:].astype(float)
    ss = nc.variables['supersaturation_calculated'][:].astype(float)
    k  = nc.variables['kappa'][:].astype(float)
    qk = nc.variables['qc_kappa'][:].astype(float)
    qc = nc.variables['qc_critical_diameter'][:].astype(float)
    qs = nc.variables['qc_supersaturation_calculated'][:].astype(float)
    good = (qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(ss<1.5)&(k>0)
    SS_all.append(ss[good]); K_all.append(k[good])
    dN = nc.variables['dN_dlogDp'][:].astype(float)
    qd = nc.variables['qc_dN_dlogDp'][:].astype(float)
    dN = np.where(qd==0,dN,np.nan); dN[(dN<0)|(dN>1e5)]=np.nan
    specs.append(np.nanmean(dN,axis=0))
    nc.close()
SS_all=np.concatenate(SS_all); K_all=np.concatenate(K_all)
print(f"QC-screened CCN scans: {len(SS_all):,}  (Apr-Jul 2023)")

# kappa_obs(SS) lookup from QC-screened bin medians
edges=np.array([0.05,0.10,0.15,0.25,0.45,0.75,1.5]); mids,kobs_m=[],[]
print(f"  {'SS bin %':>12} {'n':>6} {'med kobs(QC)':>13}")
for lo,hi in zip(edges[:-1],edges[1:]):
    m=(SS_all>=lo)&(SS_all<hi)
    if m.sum()<10: continue
    mids.append(np.median(SS_all[m])); kobs_m.append(np.median(K_all[m]))
    print(f"  [{lo:.2f},{hi:.2f}) {m.sum():>6} {kobs_m[-1]:>13.3f}")
mids=np.array(mids)/100.0
kobs_f=interp1d(mids,kobs_m,bounds_error=False,fill_value=(kobs_m[0],kobs_m[-1]))

# kappa_pred (bulk composition) -- flat in SS; take median from merged file
mds=xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc"); mdf=mds.to_dataframe(); mds.close()
mdf.index=__import__('pandas').to_datetime(mdf.index); mdf=mdf[mdf.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}; KK={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
mdf=mdf.dropna(subset=["sulfate_CDCE","total_organics_CDCE"])
Vv={s:mdf[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt=sum(Vv.values()); kpred=float((sum(Vv[s]*KK[s] for s in RHO)[Vt>0]/Vt[Vt>0]).median())
print(f"  kappa_pred (bulk, flat): {kpred:.3f}")

# ---- bimodal lognormal fit ----
S=np.nanmedian(np.vstack(specs),axis=0); m=np.isfinite(S)&(Dp>15)&(Dp<500)
Dpf,Sf=Dp[m],S[m]
def ln1(d,N,Dg,lnsg): return N/(np.sqrt(2*np.pi)*lnsg)*np.exp(-(np.log(d)-np.log(Dg))**2/(2*lnsg**2))
def ln2(d,N1,D1,s1,N2,D2,s2): return ln1(d,N1,D1,s1)+ln1(d,N2,D2,s2)
p,_=curve_fit(ln2,Dpf,Sf,p0=[300,45,np.log(1.5),200,160,np.log(1.5)],
              bounds=([0,20,np.log(1.2),0,90,np.log(1.2)],[2000,90,np.log(2.0),2000,300,np.log(2.0)]),maxfev=60000)
N1,D1,s1,N2,D2,s2=p
modes=[(N1,D1*1e-9,np.exp(s1),'Aitken'),(N2,D2*1e-9,np.exp(s2),'accum')]
print("\nBimodal fit:")
for N,Dg,sg,nm in modes: print(f"  {nm:6s}: N={N:5.0f} cm-3  Dg={Dg*1e9:5.0f} nm  sigma_g={sg:.2f}")

# ---- two-mode ARG ----
g,Mw,Ma=9.81,0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072
Dv,ka=2.5e-5,0.024; T,P=288.15,1.0e5
es=611.2*np.exp(17.67*(T-273.15)/(T-29.65)); A_code=4*Mw*sig/(Rg*T*rhow); A_rad=A_code/2
alpha=g*Mw*L/(cp*Rg*T**2)-g*Ma/(Rg*T); gamma=Rg*T/(es*Mw)+Mw*L**2/(cp*P*Ma*T)
G=1.0/(rhow*Rg*T/(es*Dv*Mw)+rhow*L/(ka*T)*(L*Mw/(Rg*T)-1.0))
def Sc(k,Dg): return np.sqrt(4*A_code**3/(27*k*Dg**3))
def smax_multi(ks,w):
    zeta=(2*A_rad/3)*np.sqrt(alpha*w/G); inv=0.0
    for (N,Dg,sg,_),k in zip(modes,ks):
        Sm=Sc(k,Dg); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
        eta=(alpha*w/G)**1.5/(2*np.pi*rhow*gamma*N*1e6)
        inv+=(1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75)
    return 1/np.sqrt(inv)
def Nd(ks,Smax):
    tot=0.0
    for (N,Dg,sg,_),k in zip(modes,ks): tot+=N*0.5*erfc(2*np.log(Sc(k,Dg)/Smax)/(3*np.sqrt(2)*np.log(sg)))
    return tot
# mode kappa: SS-matched via each mode's characteristic Sc (ref kappa=0.2 to break circularity)
def mode_kappas(kfun):
    out=[]
    for (N,Dg,sg,_) in modes:
        ss_char=Sc(0.2,Dg)
        out.append(float(kfun(np.clip(ss_char,mids[0],mids[-1]))))
    return out
kobs_modes=mode_kappas(kobs_f); kpred_modes=[kpred,kpred]
print(f"  mode kappa_obs (Aitken/accum): {kobs_modes[0]:.3f} / {kobs_modes[1]:.3f}")

print("\n"+"="*70)
print(" Two-mode ARG Nd bias (composition vs CCN-retrieved kappa), data-constrained")
print("="*70)
print(f" {'w(m/s)':>7} {'Smax%obs':>9} {'Smax%prd':>9} {'Nd_obs':>8} {'Nd_prd':>8} {'overest':>9}")
for w in [0.1,0.2,0.3,0.5]:
    Smo=smax_multi(kobs_modes,w); Smp=smax_multi(kpred_modes,w)
    no=Nd(kobs_modes,Smo); npd=Nd(kpred_modes,Smp)
    print(f" {w:>7.1f} {Smo*100:>9.3f} {Smp*100:>9.3f} {no:>8.1f} {npd:>8.1f} {(npd-no)/no*100:>+8.1f}%")
print("="*70)

# ---- ROBUSTNESS: (a) accum kappa matched to REALIZED Smax; (b) Aitken loading halved ----
print("\n ROBUSTNESS CHECKS")
print(" (a) accum-mode kappa matched to realized Smax (not characteristic Sc):")
for w in [0.1,0.2,0.3]:
    # iterate: accum kappa = kobs(realized Smax)
    Sm=0.0015
    for _ in range(40):
        ka_acc=float(kobs_f(np.clip(Sm,mids[0],mids[-1])))
        ks=[kobs_modes[0],ka_acc]; Sn=smax_multi(ks,w)
        if abs(Sn-Sm)<1e-7: Sm=Sn; break
        Sm=Sn
    ka_acc=float(kobs_f(np.clip(Sm,mids[0],mids[-1]))); ks=[kobs_modes[0],ka_acc]
    Smp=smax_multi(kpred_modes,w)
    no=Nd(ks,Sm); npd=Nd(kpred_modes,Smp)
    print(f"     w={w:.1f}: Smax={Sm*100:.3f}%  accum kobs={ka_acc:.3f}  overest={(npd-no)/no*100:+.1f}%")
print(" (b) Aitken loading halved (tests sensitivity to small-particle count):")
modes_b=[(N1*0.5,D1*1e-9,np.exp(s1),'Aitken'),(N2,D2*1e-9,np.exp(s2),'accum')]
modes_save=modes
for w in [0.1,0.2,0.3]:
    modes=modes_b
    no=Nd(kobs_modes,smax_multi(kobs_modes,w)); npd=Nd(kpred_modes,smax_multi(kpred_modes,w))
    print(f"     w={w:.1f}: overest={(npd-no)/no*100:+.1f}%")
modes=modes_save
