"""
lowss_accum_kappa.py -- Direct accumulation-mode kappa at cloud-relevant supersaturation.

At the LOWEST CCN-counter SS setpoints, the activating particles are the ~150-200nm
accumulation mode -- exactly the population that activates in marine stratocumulus.
This extracts kappa_obs there WITH uncertainty (day-block bootstrap SE on the median,
robust to within-day autocorrelation) and the retrieval-reliability diagnostics
(activated fraction, N_CCN counts), then asks: is the deficit
(kappa_pred - kappa_obs) at cloud-relevant S distinguishable from zero?

NOTE: kappa_pred is the campaign (Apr-Jul 2023) ACSM median, NOT temporally
matched to the CCN low-SS sample hours. If composition covaries with CCN
sampling times this introduces residual confounding; state this in methods.
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd, xarray as xr
from scipy.io import netcdf_file

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
files = sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc")))
files = [f for f in files if os.path.basename(f)[28:30] in ("04","05","06","07")]

rows=[]; setpoints=None
for fi, f in enumerate(files):
    nc=netcdf_file(f,'r',mmap=False)
    if setpoints is None: setpoints=nc.variables['setpoint'][:].astype(float)
    ss=nc.variables['supersaturation_calculated'][:].astype(float)
    k =nc.variables['kappa'][:].astype(float)
    dc=nc.variables['critical_diameter'][:].astype(float)
    nccn=nc.variables['N_CCN'][:].astype(float)
    ntot=nc.variables['aerosol_number_concentration'][:].astype(float)
    qk=nc.variables['qc_kappa'][:].astype(float); qc=nc.variables['qc_critical_diameter'][:].astype(float)
    qs=nc.variables['qc_supersaturation_calculated'][:].astype(float)
    good=(qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(k>0)
    for i in np.where(good)[0]:
        # N_CCN carries -9999 fills; mask before the AF ratio downstream
        nccn_i = nccn[i] if nccn[i] >= 0 else np.nan
        ntot_i = ntot[i] if ntot[i] > 0 else np.nan
        rows.append((ss[i],k[i],dc[i],nccn_i,ntot_i,fi))
    nc.close()
df=pd.DataFrame(rows,columns=["SS","kappa","Dc","NCCN","Ntot","day"])
print("Discrete CCN setpoints (%):", np.round(np.unique(np.round(setpoints,3)),3))
print(f"Total QC-passed records (Apr-Jul 2023): {len(df):,}\n")

rng = np.random.default_rng(42)
def block_boot_se(x, blocks, n=2000):
    """Day-block bootstrap SE of the median (autocorrelation-robust)."""
    x=np.asarray(x); blocks=np.asarray(blocks)
    ub=np.unique(blocks)
    idx={b:np.where(blocks==b)[0] for b in ub}
    meds=[]
    for _ in range(n):
        sel=rng.choice(ub,size=len(ub),replace=True)
        meds.append(np.median(np.concatenate([x[idx[b]] for b in sel])))
    return np.std(meds)

print(f"{'SS bin %':>12} {'n':>6} {'medDc nm':>9} {'med kappa':>10} {'+/-SE':>7} {'IQR':>15} {'med AF':>7} {'medNCCN':>8}")
bins=[(0.04,0.08),(0.08,0.12),(0.12,0.18)]
res={}
for lo,hi in bins:
    s=df[(df.SS>=lo)&(df.SS<hi)]
    if len(s)<20: continue
    af=(s.NCCN/s.Ntot).replace([np.inf,-np.inf],np.nan).dropna()
    se=block_boot_se(s.kappa.values, s.day.values)
    q1,q3=s.kappa.quantile([.25,.75])
    print(f"[{lo:.2f},{hi:.2f}) {len(s):>6} {s.Dc.median():>9.0f} {s.kappa.median():>10.3f} {se:>7.3f} "
          f"[{q1:.2f},{q3:.2f}]{'':>4} {af.median():>7.2f} {s.NCCN.median():>8.0f}")
    res[(lo,hi)]=(s.kappa.median(),se)

# kappa_pred (bulk ACSM), campaign median (Apr-Jul 2023).
# NOT temporally matched to CCN sample hours -- see module docstring.
mds=xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc"); mdf=mds.to_dataframe(); mds.close()
mdf.index=pd.to_datetime(mdf.index); mdf=mdf[mdf.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}; KK={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
mdf=mdf.dropna(subset=["sulfate_CDCE","total_organics_CDCE"])
Vv={s:mdf[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt=sum(Vv.values())
kpred=(sum(Vv[s]*KK[s] for s in RHO)[Vt>0]/Vt[Vt>0])
kp_days=pd.to_datetime(kpred.index).date
kp_med=float(kpred.median())
kp_se=float(block_boot_se(kpred.values, kp_days))
print(f"\nkappa_pred (bulk ACSM): {kp_med:.3f} +/- {kp_se:.3f} (day-block bootstrap SE)")

print("\n--- DEFICIT AT CLOUD-RELEVANT S (kappa_pred - kappa_obs) ---")
for (lo,hi),(ko,se) in res.items():
    dk=kp_med-ko; dk_se=np.sqrt(se**2+kp_se**2)
    z=dk/dk_se if dk_se>0 else np.nan
    verdict = "DISTINGUISHABLE from 0" if abs(z)>2 else "NOT distinguishable from 0"
    print(f"  SS[{lo:.2f},{hi:.2f}): deltakappa = {dk:+.3f} +/- {dk_se:.3f}  (z={z:+.1f})  -> {verdict}")
print("="*70)
