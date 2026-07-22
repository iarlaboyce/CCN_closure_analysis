"""
nd_bias_arg_closure.py -- two-mode ARG Nd-bias estimate.

Composition kappa_pred vs CCN-retrieved kappa_obs -> Nd overestimate. Each
mode's kappa is evaluated at the realized peak supersaturation Smax rather
than a fixed characteristic-Sc lookup, so the condensational feedback isn't
lost. Two-mode ARG with the QC-screened, data-fitted ENA size-distribution
shape, plus a sea-salt kappa_pred correction (bulk ACSM misses refractory
NaCl at a marine site).

Mode number concentrations are direct trapezoidal integrals of the measured
spectra (15-90nm Aitken, 90-500nm accumulation), not the raw fitted-lognormal
amplitude: that amplitude reproduces the visible 15-500nm data well but
represents the full analytic lognormal integral, including the tail
extrapolated below the 15nm fit cutoff where there is no data. For the broad
Aitken mode (sigma_g=1.69) that tail is substantial and not a real particle
count -- the fitted total (Aitken N=769, accum N=408) is ~2.3x the directly
integrated total, confirmed independently by the CCN instrument's own CPC
channel. Dg, sigma_g shape parameters are unaffected and kept from the fit.
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd, xarray as xr
from scipy.io import netcdf_file
from scipy.optimize import curve_fit
from scipy.special import erfc
from scipy.interpolate import interp1d

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
files = sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc")))
files = [f for f in files if os.path.basename(f)[28:30] in ("04","05","06","07")]
SS_all,K_all,Dp,specs=[],[],None,[]
for f in files:
    nc=netcdf_file(f,'r',mmap=False)
    if Dp is None: Dp=nc.variables['diameter_mobility'][:].astype(float)
    ss=nc.variables['supersaturation_calculated'][:].astype(float); k=nc.variables['kappa'][:].astype(float)
    qk=nc.variables['qc_kappa'][:].astype(float); qc=nc.variables['qc_critical_diameter'][:].astype(float)
    qs=nc.variables['qc_supersaturation_calculated'][:].astype(float)
    g=(qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(ss<1.5)&(k>0)
    SS_all.append(ss[g]); K_all.append(k[g])
    dN=nc.variables['dN_dlogDp'][:].astype(float); qd=nc.variables['qc_dN_dlogDp'][:].astype(float)
    dN=np.where(qd==0,dN,np.nan); dN[(dN<0)|(dN>1e5)]=np.nan; specs.append(np.nanmean(dN,axis=0)); nc.close()
SS_all=np.concatenate(SS_all); K_all=np.concatenate(K_all)
edges=np.array([0.05,0.10,0.15,0.25,0.45,0.75,1.5]); mids,kobs_m=[],[]
for lo,hi in zip(edges[:-1],edges[1:]):
    m=(SS_all>=lo)&(SS_all<hi)
    if m.sum()<10: continue
    mids.append(np.median(SS_all[m])); kobs_m.append(np.median(K_all[m]))
mids=np.array(mids)/100.0
kobs_f=interp1d(mids,kobs_m,bounds_error=False,fill_value=(kobs_m[0],kobs_m[-1]))

# bimodal fit -- shape only (Dg, sigma_g); amplitude is corrected below
S=np.nanmedian(np.vstack(specs),axis=0); mm=np.isfinite(S)&(Dp>15)&(Dp<500); Dpf,Sf=Dp[mm],S[mm]
def ln1(d,N,Dg,lnsg): return N/(np.sqrt(2*np.pi)*lnsg)*np.exp(-(np.log(d)-np.log(Dg))**2/(2*lnsg**2))
def ln2(d,N1,D1,s1,N2,D2,s2): return ln1(d,N1,D1,s1)+ln1(d,N2,D2,s2)
p,_=curve_fit(ln2,Dpf,Sf,p0=[300,45,np.log(1.5),200,160,np.log(1.5)],
              bounds=([0,20,np.log(1.2),0,90,np.log(1.2)],[2000,90,np.log(2.0),2000,300,np.log(2.0)]),maxfev=60000)
N1_fit,D1,s1,N2_fit,D2,s2=p

# direct trapezoidal integration (per hour, then median) -- the corrected N
logDp=np.log10(Dp); mA=(Dp>=15)&(Dp<90); mB=(Dp>=90)&(Dp<=500)
N1_hourly,N2_hourly=[],[]
for f in files:
    nc=netcdf_file(f,'r',mmap=False)
    dN=nc.variables['dN_dlogDp'][:].astype(float); qd=nc.variables['qc_dN_dlogDp'][:].astype(float)
    dN=np.where(qd==0,dN,np.nan); dN[(dN<0)|(dN>1e5)]=np.nan
    for row in dN:
        if np.isfinite(row[mA]).sum()<5 or np.isfinite(row[mB]).sum()<5: continue
        n1=np.trapz(np.nan_to_num(row[mA]),logDp[mA]); n2=np.trapz(np.nan_to_num(row[mB]),logDp[mB])
        if n1>0 and n2>0: N1_hourly.append(n1); N2_hourly.append(n2)
    nc.close()
N1_direct=float(np.median(N1_hourly))
print(f"Fitted-lognormal amplitude (extrapolated, NOT used below): Aitken N={N1_fit:.0f}, accum N={N2_fit:.0f}")
print(f"Direct trapezoidal median: Aitken N={N1_direct:.0f}, accum N={float(np.median(N2_hourly)):.0f} "
      f"(IQR {np.percentile(N2_hourly,25):.0f}-{np.percentile(N2_hourly,75):.0f})\n")

# two illustrative loading scenarios: clean ~= campaign 25th pctile, typical ~= median
modes_clean=[(N1_direct,D1*1e-9,np.exp(s1)),(120,D2*1e-9,np.exp(s2))]
modes_typical=[(N1_direct,D1*1e-9,np.exp(s1)),(200,D2*1e-9,np.exp(s2))]
modes=modes_typical  # default used by the single-mode cross-check below

# kappa_pred (bulk ACSM)
mds=xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc"); mdf=mds.to_dataframe(); mds.close()
mdf.index=pd.to_datetime(mdf.index); mdf=mdf[mdf.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}; KK={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
mdf=mdf.dropna(subset=["sulfate_CDCE","total_organics_CDCE"])
Vv={s:mdf[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt=sum(Vv.values()); kpred_acsm=float((sum(Vv[s]*KK[s] for s in RHO)[Vt>0]/Vt[Vt>0]).median())

# ARG
g,Mw,Ma=9.81,0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072; Dv,ka=2.5e-5,0.024; T,P=288.15,1.0e5
es=611.2*np.exp(17.67*(T-273.15)/(T-29.65)); A_code=4*Mw*sig/(Rg*T*rhow); A_rad=A_code/2
alpha=g*Mw*L/(cp*Rg*T**2)-g*Ma/(Rg*T); gamma=Rg*T/(es*Mw)+Mw*L**2/(cp*P*Ma*T)
G=1.0/(rhow*Rg*T/(es*Dv*Mw)+rhow*L/(ka*T)*(L*Mw/(Rg*T)-1.0))
def Sc(k,Dg): return np.sqrt(4*A_code**3/(27*k*Dg**3))
def smax(ks,w,MD):
    zeta=(2*A_rad/3)*np.sqrt(alpha*w/G); inv=0.0
    for (N,Dg,sg),k in zip(MD,ks):
        Sm=Sc(k,Dg); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
        eta=(alpha*w/G)**1.5/(2*np.pi*rhow*gamma*N*1e6); inv+=(1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75)
    return 1/np.sqrt(inv)
def Nd(ks,Sm,MD): return sum(N*0.5*erfc(2*np.log(Sc(k,Dg)/Sm)/(3*np.sqrt(2)*np.log(sg))) for (N,Dg,sg),k in zip(MD,ks))

def obs_world(w,MD):
    """Self-consistent: iterate Smax; both modes' kappa_obs evaluated at realized Smax
       (accum activates ~Smax; Aitken's high Sc means it barely activates anyway)."""
    Sm=0.0015
    for _ in range(60):
        kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1]))); ks=[kv,kv]; Sn=smax(ks,w,MD)
        if abs(Sn-Sm)<1e-8: Sm=Sn; break
        Sm=Sn
    kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1]))); return Sm,Nd([kv,kv],Sm,MD)
def pred_world(w,kp,MD):
    Sm=smax([kp,kp],w,MD); return Sm,Nd([kp,kp],Sm,MD)

print("Nd-overestimate estimate (self-consistent kappa, two-mode ARG)")
print(f" kappa_pred (bulk ACSM, no sea salt) = {kpred_acsm:.3f}\n")
for label, MD in [("clean (N_acc=120)", modes_clean), ("typical (N_acc=200)", modes_typical)]:
    print(f" {label}:")
    print(f" {'w(m/s)':>7} {'Smax%obs':>9} {'kobs@Smax':>10} {'Nd_obs':>8} {'Nd_pred':>8} {'overestimate':>13}")
    for w in [0.1,0.2,0.3,0.5]:
        Smo,no=obs_world(w,MD); Smp,npd=pred_world(w,kpred_acsm,MD)
        ko=float(kobs_f(np.clip(Smo,mids[0],mids[-1])))
        print(f" {w:>7.1f} {Smo*100:>9.3f} {ko:>10.3f} {no:>8.1f} {npd:>8.1f} {(npd-no)/no*100:>+12.1f}%")
    print()

print("\nSea-salt kappa_pred correction (bulk ACSM misses refractory NaCl; kappa_NaCl=1.1):")
print(f" {'f_seasalt':>10} {'kappa_pred':>11}  Nd overestimate @ w=0.1 / 0.2 / 0.3 m/s")
for fss in [0.0,0.05,0.10,0.15]:
    kp=(1-fss)*kpred_acsm+fss*1.1; row=[]
    for w in [0.1,0.2,0.3]:
        Smo,no=obs_world(w,modes); Smp,npd=pred_world(w,kp,modes); row.append((npd-no)/no*100)
    print(f" {fss*100:>9.0f}% {kp:>11.3f}   +{row[0]:.0f}% / +{row[1]:.0f}% / +{row[2]:.0f}%")

print("\nSingle-mode cross-check (accum only, no Aitken Smax sink):")
single=[modes[1]]
for w in [0.1,0.2,0.3]:
    Smo,no=obs_world(w,single); Smp,npd=pred_world(w,kpred_acsm,single)
    print(f"   w={w:.1f}: Smax={Smo*100:.3f}%  overestimate={(npd-no)/no*100:+.1f}%")
