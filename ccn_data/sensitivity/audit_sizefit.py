"""
audit_sizefit.py -- Adversarial audit of the ENA Apr-Jul 2023 size-distribution fit.

Independent re-load of raw SMPS spectra; multiple defensible aggregation +
fit strategies; per-day fits; bounds/initial-guess sensitivity; ARG propagation
of each alternative accumulation mode to a Nd overestimate.

Trust nothing: re-implements load + fit, reuses ONLY the ARG physics constants
(verified against nd_bias_FINAL.py) to keep the propagation comparable.
"""
from pathlib import Path
import numpy as np, glob, os, warnings
from scipy.io import netcdf_file
from scipy.optimize import curve_fit
from scipy.special import erfc
from scipy.interpolate import interp1d
warnings.filterwarnings("ignore")

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
files = sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc")))
files = [f for f in files if os.path.basename(f)[28:30] in ("04","05","06","07")]
print(f"# Apr-Jul 2023 files: {len(files)}")

# ---------------------------------------------------------------- load raw
Dp=None
daily_mean=[]      # per-file nanmean spectrum (the FINAL recipe)
all_scans=[]       # every QC-screened scan (pooled)
daily_scan_lists=[]# list of per-day scan arrays for per-scan fits
# also collect kappa(SS) so obs_world is identical to FINAL
SS_all,K_all=[],[]
for f in files:
    nc=netcdf_file(f,'r',mmap=False)
    if Dp is None: Dp=nc.variables['diameter_mobility'][:].astype(float)
    dN=nc.variables['dN_dlogDp'][:].astype(float)
    qd=nc.variables['qc_dN_dlogDp'][:].astype(float)
    dN=np.where(qd==0,dN,np.nan); dN[(dN<0)|(dN>1e5)]=np.nan
    # per-scan: keep scans with enough finite bins
    good=np.isfinite(dN).sum(axis=1)>50
    scans=dN[good]
    if scans.shape[0]>0:
        all_scans.append(scans)
        daily_scan_lists.append(scans)
    daily_mean.append(np.nanmean(dN,axis=0))
    # kappa(SS)
    ss=nc.variables['supersaturation_calculated'][:].astype(float); k=nc.variables['kappa'][:].astype(float)
    qk=nc.variables['qc_kappa'][:].astype(float); qc=nc.variables['qc_critical_diameter'][:].astype(float)
    qs=nc.variables['qc_supersaturation_calculated'][:].astype(float)
    g=(qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(ss<1.5)&(k>0)
    SS_all.append(ss[g]); K_all.append(k[g])
    nc.close()
daily_mean=np.vstack(daily_mean)           # (ndays, 192)
all_scans=np.vstack(all_scans)             # (Nscans, 192)
SS_all=np.concatenate(SS_all); K_all=np.concatenate(K_all)
print(f"# days={daily_mean.shape[0]}  pooled scans={all_scans.shape[0]}")

# ---------------------------------------------------------------- kappa(SS) (identical to FINAL)
edges=np.array([0.05,0.10,0.15,0.25,0.45,0.75,1.5]); mids,kobs_m=[],[]
for lo,hi in zip(edges[:-1],edges[1:]):
    m=(SS_all>=lo)&(SS_all<hi)
    if m.sum()<10: continue
    mids.append(np.median(SS_all[m])); kobs_m.append(np.median(K_all[m]))
mids=np.array(mids)/100.0
kobs_f=interp1d(mids,kobs_m,bounds_error=False,fill_value=(kobs_m[0],kobs_m[-1]))

# ---------------------------------------------------------------- lognormal model + fit
def ln1(d,N,Dg,lnsg): return N/(np.sqrt(2*np.pi)*lnsg)*np.exp(-(np.log(d)-np.log(Dg))**2/(2*lnsg**2))
def ln2(d,N1,D1,s1,N2,D2,s2): return ln1(d,N1,D1,s1)+ln1(d,N2,D2,s2)

# FINAL bounds/guess
P0_F=[300,45,np.log(1.5),200,160,np.log(1.5)]
LO_F=[0,20,np.log(1.2),0,90,np.log(1.2)]
HI_F=[2000,90,np.log(2.0),2000,300,np.log(2.0)]

def fit_spec(spec,p0=P0_F,lo=LO_F,hi=HI_F,dmin=15,dmax=500):
    mm=np.isfinite(spec)&(Dp>dmin)&(Dp<dmax)
    if mm.sum()<8: return None
    try:
        p,_=curve_fit(ln2,Dp[mm],spec[mm],p0=p0,bounds=(lo,hi),maxfev=80000)
    except Exception:
        return None
    N1,D1,s1,N2,D2,s2=p
    # canonicalize: mode with larger Dg = accumulation
    a=(N1,D1,np.exp(s1)); b=(N2,D2,np.exp(s2))
    ait,acc=(a,b) if a[1]<b[1] else (b,a)
    return dict(ait=ait,acc=acc)

# integrate total number from a spectrum (trapz in log space) above a cutoff
logDp=np.log10(Dp)
def integ_N(spec,dmin):
    mm=np.isfinite(spec)&(Dp>dmin)
    if mm.sum()<3: return np.nan
    return np.trapz(spec[mm],logDp[mm])

# ===================================================================
# Q1 + Q2: alternative central fits
# ===================================================================
central={}
# A. FINAL recipe: median across daily-mean spectra
central['median_of_dailymean (FINAL)']=fit_spec(np.nanmedian(daily_mean,axis=0))
# B. mean across daily-mean spectra
central['mean_of_dailymean']=fit_spec(np.nanmean(daily_mean,axis=0))
# C. single fit to pooled-mean of ALL scans
central['mean_of_allscans (pooled)']=fit_spec(np.nanmean(all_scans,axis=0))
central['median_of_allscans (pooled)']=fit_spec(np.nanmedian(all_scans,axis=0))

# D. per-scan fits then aggregate (median of params)
ps_acc=[]; ps_ait=[]
for s in all_scans:
    r=fit_spec(s)
    if r is None: continue
    # sanity: reject degenerate
    if r['acc'][0]<=1 or r['acc'][1]<90.001: continue
    ps_acc.append(r['acc']); ps_ait.append(r['ait'])
ps_acc=np.array(ps_acc); ps_ait=np.array(ps_ait)
print(f"# per-scan converged fits: {len(ps_acc)} / {all_scans.shape[0]}")

# E. concentration-weighted mean spectrum (weight each scan by its total integrated N)
w_scan=np.array([np.nansum(s) for s in all_scans]); w_scan/=w_scan.sum()
cw=np.nansum(all_scans*w_scan[:,None],axis=0)
central['conc_weighted_mean']=fit_spec(cw)

print("\n"+"="*92)
print("Q1/Q2  ALTERNATIVE CENTRAL FITS  (accumulation mode is the Smax driver)")
print("="*92)
print(f"{'strategy':38} {'Dg_ac':>7} {'N_ac':>7} {'sg_ac':>6}  {'Dg_ai':>7} {'N_ai':>7} {'sg_ai':>6}")
rows={}
for name,r in central.items():
    if r is None: print(f"{name:38}  FAILED"); continue
    Na,Da,sa=r['acc']; Ni,Di,si=r['ait']
    rows[name]=r
    print(f"{name:38} {Da:7.1f} {Na:7.0f} {sa:6.3f}  {Di:7.1f} {Ni:7.0f} {si:6.3f}")
# per-scan aggregate
if len(ps_acc):
    Da,Na,sa=np.median(ps_acc[:,1]),np.median(ps_acc[:,0]),np.median(ps_acc[:,2])
    Di,Ni,si=np.median(ps_ait[:,1]),np.median(ps_ait[:,0]),np.median(ps_ait[:,2])
    print(f"{'per-scan fit, then median':38} {Da:7.1f} {Na:7.0f} {sa:6.3f}  {Di:7.1f} {Ni:7.0f} {si:6.3f}")
    rows['per_scan_median']=dict(acc=(Na,Da,sa),ait=(Ni,Di,si))

# ---- Q2: bounds / initial-guess sensitivity on the FINAL central spectrum
print("\n"+"-"*92)
print("Q2  BOUNDS / INITIAL-GUESS SENSITIVITY (refit FINAL median-of-dailymean spectrum)")
print("-"*92)
spec_F=np.nanmedian(daily_mean,axis=0)
variants={
 'FINAL bounds (accDg[90,300])':(P0_F,LO_F,HI_F),
 'accDg lower=70':            ([300,45,np.log(1.5),200,160,np.log(1.5)],[0,20,np.log(1.2),0,70,np.log(1.2)],HI_F),
 'accDg lower=110':           ([300,45,np.log(1.5),200,180,np.log(1.5)],[0,20,np.log(1.2),0,110,np.log(1.2)],HI_F),
 'accDg lower=130':           ([300,45,np.log(1.5),200,200,np.log(1.5)],[0,20,np.log(1.2),0,130,np.log(1.2)],HI_F),
 'wide sg [1.1,2.5]':         ([300,45,np.log(1.5),200,160,np.log(1.5)],[0,20,np.log(1.1),0,90,np.log(1.1)],[2000,90,np.log(2.5),2000,300,np.log(2.5)]),
 'init accDg=120':            ([300,45,np.log(1.5),200,120,np.log(1.5)],LO_F,HI_F),
 'init accDg=220':            ([300,45,np.log(1.5),200,220,np.log(1.5)],LO_F,HI_F),
 'init aitDg=60 accDg=150':   ([300,60,np.log(1.6),200,150,np.log(1.6)],LO_F,HI_F),
 'no upper accDg cap (=500)': ([300,45,np.log(1.5),200,160,np.log(1.5)],LO_F,[2000,90,np.log(2.0),2000,500,np.log(2.0)]),
}
for name,(p0,lo,hi) in variants.items():
    r=fit_spec(spec_F,p0,lo,hi)
    if r is None: print(f"{name:30} FAILED"); continue
    Na,Da,sa=r['acc']; Ni,Di,si=r['ait']
    print(f"{name:30} accum Dg={Da:6.1f} N={Na:6.0f} sg={sa:5.3f} | ait Dg={Di:5.1f} N={Ni:5.0f} sg={si:5.3f}")
    rows['bnd:'+name]=r

# ===================================================================
# Q4: Aitken number robustness to lower size cutoff
# ===================================================================
print("\n"+"-"*92)
print("Q4  Aitken N from integrated spectrum vs lower cutoff (FINAL median spectrum)")
print("-"*92)
for dmin in [10,12,15,20,25,30]:
    print(f"  cutoff {dmin:2d}nm: integrated N(>{dmin}nm) = {integ_N(spec_F,dmin):7.0f} cm-3")

# ===================================================================
# ARG physics (verified identical constants to nd_bias_FINAL.py)
# ===================================================================
g_,Mw,Ma=9.81,0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072
Dv,ka=2.5e-5,0.024; T,P=288.15,1.0e5
es=611.2*np.exp(17.67*(T-273.15)/(T-29.65)); A_code=4*Mw*sig/(Rg*T*rhow); A_rad=A_code/2
alpha=g_*Mw*L/(cp*Rg*T**2)-g_*Ma/(Rg*T); gamma=Rg*T/(es*Mw)+Mw*L**2/(cp*P*Ma*T)
G=1.0/(rhow*Rg*T/(es*Dv*Mw)+rhow*L/(ka*T)*(L*Mw/(Rg*T)-1.0))
def Sc(k,Dg): return np.sqrt(4*A_code**3/(27*k*Dg**3))
def smax(ks,w,MD):
    zeta=(2*A_rad/3)*np.sqrt(alpha*w/G); inv=0.0
    for (N,Dg,sg),k in zip(MD,ks):
        Sm=Sc(k,Dg); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
        eta=(alpha*w/G)**1.5/(2*np.pi*rhow*gamma*N*1e6); inv+=(1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75)
    return 1/np.sqrt(inv)
def Nd_(ks,Sm,MD): return sum(N*0.5*erfc(2*np.log(Sc(k,Dg)/Sm)/(3*np.sqrt(2)*np.log(sg))) for (N,Dg,sg),k in zip(MD,ks))

# kappa_pred used by FINAL (recompute from ACSM merged the same way) -- but to keep
# this audit self-contained and focused on the SIZE lever, hold kappa_pred fixed at
# the FINAL value and vary ONLY the size distribution. Read it from FINAL's recompute:
import xarray as xr, pandas as pd
mds=xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc"); mdf=mds.to_dataframe(); mds.close()
mdf.index=pd.to_datetime(mdf.index); mdf=mdf[mdf.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}; KK={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
mdf=mdf.dropna(subset=["sulfate_CDCE","total_organics_CDCE"])
Vv={s:mdf[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt=sum(Vv.values()); kpred=float((sum(Vv[s]*KK[s] for s in RHO)[Vt>0]/Vt[Vt>0]).median())
print(f"\n# kappa_pred (bulk ACSM, FINAL value, held fixed) = {kpred:.3f}")

def obs_world(w,MD):
    Sm=0.0015
    for _ in range(60):
        kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1]))); Sn=smax([kv]*len(MD),w,MD)
        if abs(Sn-Sm)<1e-8: Sm=Sn; break
        Sm=Sn
    kv=float(kobs_f(np.clip(Sm,mids[0],mids[-1]))); return Sm,Nd_([kv]*len(MD),Sm,MD)
def pred_world(w,kp,MD):
    Sm=smax([kp]*len(MD),w,MD); return Sm,Nd_([kp]*len(MD),Sm,MD)

def overest(MD,ws=(0.1,0.2,0.3)):
    out=[]
    for w in ws:
        _,no=obs_world(w,MD); _,npd=pred_world(w,kpred,MD); out.append((npd-no)/no*100)
    return out

def two_mode(r):
    return [(r['ait'][0],r['ait'][1]*1e-9,r['ait'][2]),(r['acc'][0],r['acc'][1]*1e-9,r['acc'][2])]

# ===================================================================
# Q3: propagate every alternative fit through ARG
# ===================================================================
print("\n"+"="*92)
print("Q3  Nd OVERESTIMATE for each alternative SIZE fit  (kappa_pred fixed; w=0.1/0.2/0.3)")
print("="*92)
print(f"{'fit':40} {'accDg':>6} {'accN':>6} {'Smax%@.3':>9}  {'overest @ w=0.1/0.2/0.3':>28}")
results={}
for name,r in rows.items():
    MD=two_mode(r)
    oe=overest(MD)
    Smo,_=obs_world(0.3,MD)
    results[name]=oe
    Na,Da,sa=r['acc']
    print(f"{name:40} {Da:6.1f} {Na:6.0f} {Smo*100:9.3f}  +{oe[0]:.1f}% / +{oe[1]:.1f}% / +{oe[2]:.1f}%")

# Q4: Aitken suppression test -- take FINAL fit, scale Aitken N up/down + remove it
print("\n"+"-"*92)
print("Q4  Does high Aitken loading suppress Smax / shrink bias?  (FINAL accum mode held)")
print("-"*92)
rF=rows['median_of_dailymean (FINAL)']
accF=(rF['acc'][0],rF['acc'][1]*1e-9,rF['acc'][2])
aitF=rF['ait']
for label,scale in [("Aitken x0 (accum only)",0.0),("x0.5",0.5),("x1 (FINAL)",1.0),("x1.5",1.5),("x2",2.0)]:
    if scale==0.0: MD=[accF]
    else: MD=[(aitF[0]*scale,aitF[1]*1e-9,aitF[2]),accF]
    oe=overest(MD); Smo,_=obs_world(0.3,MD)
    print(f"  {label:24} aitN={aitF[0]*scale:6.0f}  Smax@.3={Smo*100:.3f}%  overest +{oe[0]:.1f}/+{oe[1]:.1f}/+{oe[2]:.1f}%")

# ===================================================================
# Q5: per-day fits -> per-day overestimate, aggregate
# ===================================================================
print("\n"+"="*92)
print("Q5  PER-DAY fits: spread of accum Dg/N, and per-day Nd overestimate")
print("="*92)
day_acc=[]; day_oe=[]
for i in range(daily_mean.shape[0]):
    r=fit_spec(daily_mean[i])
    if r is None: continue
    if r['acc'][0]<=1 or r['acc'][1]<90.001 or r['acc'][1]>299.9: continue
    day_acc.append(r['acc'])
    oe=overest(two_mode(r),ws=(0.2,)); day_oe.append(oe[0])
day_acc=np.array(day_acc); day_oe=np.array(day_oe)
print(f"# days with valid bimodal fit: {len(day_acc)} / {daily_mean.shape[0]}")
def pct(a): return np.percentile(a,[10,25,50,75,90])
print(f"  accum Dg (nm)  p10/25/50/75/90 = {pct(day_acc[:,1])}")
print(f"  accum N  (cm-3) p10/25/50/75/90 = {pct(day_acc[:,0])}")
print(f"  accum sg        p10/25/50/75/90 = {pct(day_acc[:,2])}")
print(f"\n  PER-DAY Nd overestimate @ w=0.2:")
print(f"    p10/25/50/75/90 = {pct(day_oe)}")
print(f"    mean = {day_oe.mean():+.1f}%   median = {np.median(day_oe):+.1f}%")
print(f"    fraction of days with overest>20% = {(day_oe>20).mean()*100:.0f}%")
print(f"    fraction of days with overest<5%  = {(day_oe<5).mean()*100:.0f}%")

# summary of Q3 range
allo=np.array([v for v in results.values()])
print("\n"+"="*92)
print("SUMMARY  range of Nd overestimate across DEFENSIBLE alternative central fits")
print("="*92)
for j,w in enumerate([0.1,0.2,0.3]):
    col=allo[:,j]
    print(f"  w={w}: min={col.min():+.1f}%  median={np.median(col):+.1f}%  max={col.max():+.1f}%")
print("="*92)
