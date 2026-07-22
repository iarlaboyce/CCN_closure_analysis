"""
hourly_nd_bias_distribution.py -- time-resolved Nd bias.

nd_bias_arg_closure.py uses a single campaign-median bimodal size
distribution and two illustrative loading points; this repeats the same
self-consistent ARG Smax closure (kappa_obs(S) interpolation, sea-salt-
corrected kappa_pred) hour by hour instead, to see whether the case-study
result holds up under the campaign's actual hour-to-hour variability.

Per-hour lognormal refits are too unstable on single-hour SMPS scans, so
each mode's shape (Dg, sigma_g) is held at the campaign-median fit while
each mode's number concentration is taken from that hour's own dN/dlogDp
spectrum via trapezoidal integration over the Aitken/accumulation size
windows. Loading is the dominant driver of Smax variability at fixed w, so
this isolates the hour-to-hour effect without the noise of unstable
single-hour shape fits.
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

SS_all,K_all,Dp = [],[],None
hourly_N1, hourly_N2 = [], []   # per-hour Aitken / accum number conc (cm-3)
for f in files:
    nc = netcdf_file(f,'r',mmap=False)
    if Dp is None: Dp = nc.variables['diameter_mobility'][:].astype(float)
    ss = nc.variables['supersaturation_calculated'][:].astype(float)
    k  = nc.variables['kappa'][:].astype(float)
    qk = nc.variables['qc_kappa'][:].astype(float); qc = nc.variables['qc_critical_diameter'][:].astype(float)
    qs = nc.variables['qc_supersaturation_calculated'][:].astype(float)
    g = (qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(ss<1.5)&(k>0)
    SS_all.append(ss[g]); K_all.append(k[g])
    dN = nc.variables['dN_dlogDp'][:].astype(float); qd = nc.variables['qc_dN_dlogDp'][:].astype(float)
    dN = np.where(qd==0, dN, np.nan); dN[(dN<0)|(dN>1e5)] = np.nan
    # per-hour Aitken (15-90nm) and accumulation (90-500nm) number conc by trapz in log10(Dp)
    logDp = np.log10(Dp)
    mA = (Dp>=15)&(Dp<90); mB = (Dp>=90)&(Dp<=500)
    for row in dN:
        if np.all(np.isnan(row[mA])) or np.all(np.isnan(row[mB])): continue
        N1 = np.trapz(np.nan_to_num(row[mA]), logDp[mA])
        N2 = np.trapz(np.nan_to_num(row[mB]), logDp[mB])
        if N1>0 and N2>0 and N1<5000 and N2<2000:
            hourly_N1.append(N1); hourly_N2.append(N2)
    nc.close()
SS_all=np.concatenate(SS_all); K_all=np.concatenate(K_all)
hourly_N1, hourly_N2 = np.array(hourly_N1), np.array(hourly_N2)
print(f"Hourly loading records retained: {len(hourly_N1):,}")

edges=np.array([0.05,0.10,0.15,0.25,0.45,0.75,1.5]); mids,kobs_m=[],[]
for lo,hi in zip(edges[:-1],edges[1:]):
    m=(SS_all>=lo)&(SS_all<hi)
    if m.sum()<10: continue
    mids.append(np.median(SS_all[m])); kobs_m.append(np.median(K_all[m]))
mids=np.array(mids)/100.0
kobs_f=interp1d(mids,kobs_m,bounds_error=False,fill_value=(kobs_m[0],kobs_m[-1]))

# campaign-median mode shape (Dg, sigma_g) from nd_bias_arg_closure.py's bimodal fit -- reused, not refit
D1_shape, s1_shape = 45e-9, 1.69   # Aitken
D2_shape, s2_shape = 171e-9, 1.41  # accumulation

# kappa_pred (bulk ACSM, campaign median, as in nd_bias_arg_closure.py)
mds=xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc"); mdf=mds.to_dataframe(); mds.close()
mdf.index=pd.to_datetime(mdf.index); mdf=mdf[mdf.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}; KK={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
mdf=mdf.dropna(subset=["sulfate_CDCE","total_organics_CDCE"])
Vv={s:mdf[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt=sum(Vv.values()); kpred_acsm=float((sum(Vv[s]*KK[s] for s in RHO)[Vt>0]/Vt[Vt>0]).median())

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
    Sm=0.0015
    for _ in range(60):
        kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1]))); ks=[kv,kv]; Sn=smax(ks,w,MD)
        if abs(Sn-Sm)<1e-8: Sm=Sn; break
        Sm=Sn
    kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1]))); return Sm,Nd([kv,kv],Sm,MD)
def pred_world(w,kp,MD):
    Sm=smax([kp,kp],w,MD); return Sm,Nd([kp,kp],Sm,MD)

w = 0.2
overestimates = []
for N1, N2 in zip(hourly_N1, hourly_N2):
    modes = [(N1, D1_shape, s1_shape), (N2, D2_shape, s2_shape)]
    try:
        Smo, no = obs_world(w, modes)
        Smp, npd = pred_world(w, kpred_acsm, modes)
        if no > 1e-6:
            overestimates.append(((npd-no)/no*100, N2))
    except Exception:
        continue
overestimates = np.array(overestimates)
print(f"\nHourly Nd-overestimate distribution at w={w} m/s (n={len(overestimates):,} hours):")
pcts = np.percentile(overestimates[:,0], [5,25,50,75,95])
print(f"  5th/25th/median/75th/95th percentile: {pcts[0]:+.1f}% / {pcts[1]:+.1f}% / {pcts[2]:+.1f}% / {pcts[3]:+.1f}% / {pcts[4]:+.1f}%")
print(f"  fraction of hours with positive (overestimate) bias: {np.mean(overestimates[:,0]>0)*100:.1f}%")

# clean vs typical loading split (accum-mode N2 as the loading proxy).
# Thresholds are the actual 25th percentile (clean) and a band around the
# actual median (typical) of the campaign's own N2 distribution -- not
# arbitrary round numbers.
p25, p50 = np.percentile(hourly_N2, [25, 50])
clean = overestimates[overestimates[:,1] < p25]
typical = overestimates[(overestimates[:,1] >= p50*0.8) & (overestimates[:,1] < p50*1.2)]
print(f"\n  N_acc 25th percentile = {p25:.0f} cm-3, median = {p50:.0f} cm-3")
print(f"  Clean-loading hours (N_acc<{p25:.0f} cm-3, n={len(clean):,}): median bias = {np.median(clean[:,0]):+.1f}%, "
      f"IQR=[{np.percentile(clean[:,0],25):+.1f}, {np.percentile(clean[:,0],75):+.1f}]%")
print(f"  Typical-loading hours ({p50*0.8:.0f}<=N_acc<{p50*1.2:.0f} cm-3, n={len(typical):,}): median bias = {np.median(typical[:,0]):+.1f}%, "
      f"IQR=[{np.percentile(typical[:,0],25):+.1f}, {np.percentile(typical[:,0],75):+.1f}]%")
