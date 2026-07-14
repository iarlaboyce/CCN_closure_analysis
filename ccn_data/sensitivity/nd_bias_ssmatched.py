"""
nd_bias_ssmatched.py -- Nd bias from kappa-retrieval bias, SS-matched (mechanism-agnostic).

Question: a cloud reaches some peak supersaturation Smax. If you drive activation
with the RETRIEVED kappa_obs instead of the bulk-composition kappa_pred, how biased
is the resulting droplet number Nd?

Key fix vs arg_smax_closure.py: kappa_obs and kappa_pred are taken at the SS that
MATCHES the cloud's Smax (the same particles activate), not an SS-averaged kappa.
"""
from pathlib import Path
import numpy as np, pandas as pd, xarray as xr
from scipy.special import erfc

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
ds = xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc"); df = ds.to_dataframe(); ds.close()
df.index = pd.to_datetime(df.index); df = df[df.index.month.isin([4,5,6,7])]
RHO={"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}; K={"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
df = df.dropna(subset=["sulfate_CDCE","total_organics_CDCE","kappa","supersaturation_calculated"])
V={s:df[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt=sum(V.values()); df=df[Vt>0].copy(); Vt=Vt[Vt>0]
df["kpred"]=sum(V[s]*K[s] for s in RHO)[Vt.index]/Vt
df["SS"]=df["supersaturation_calculated"]; df=df[(df.SS>0)&(df.SS<1.5)]

# ARG single-mode activation
g,Mw,Ma=9.81,0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072
T=288.15; A=4*Mw*sig/(Rg*T*rhow)
def modal_Sc(k,Dg): return np.sqrt(4*A**3/(27*k*Dg**3))
def AF(k,Dg,sg,Smax): return 0.5*erfc(2*np.log(modal_Sc(k,Dg)/Smax)/(3*np.sqrt(2)*np.log(sg)))

Dg,sg,N = 151e-9,1.52,250.0   # ENA modal aerosol
print("="*70)
print(" Nd bias from kappa-retrieval bias, SS-matched to cloud Smax")
print(" (Nd driven by retrieved kappa_obs vs bulk kappa_pred at the SAME SS)")
print("="*70)
print(f" {'cloud Smax%':>11} {'kobs':>6} {'kpred':>6} {'dk':>7} {'AF':>5} "
      f"{'Nd_obs':>7} {'Nd_pred':>8} {'Nd bias':>8}")
for Smax_pct in [0.10,0.15,0.20,0.30]:
    lo,hi = Smax_pct*0.7/100, Smax_pct*1.4/100   # SS bin bracketing this Smax (as fraction)
    binm = (df.SS>=lo*100)&(df.SS<hi*100)
    if binm.sum()<10: continue
    s=df[binm]; kobs=s.kappa.median(); kpred=s.kpred.median()
    Smax=Smax_pct/100
    nd_obs = AF(kobs,Dg,sg,Smax)*N; nd_pred = AF(kpred,Dg,sg,Smax)*N
    bias = (nd_obs-nd_pred)/nd_pred*100   # bias of using kobs relative to kpred-truth
    print(f" {Smax_pct:>11.2f} {kobs:>6.3f} {kpred:>6.3f} {kobs-kpred:>+7.3f} "
          f"{AF(kobs,Dg,sg,Smax):>5.2f} {nd_obs:>7.1f} {nd_pred:>8.1f} {bias:>+7.1f}%")
print("-"*70)
print(" Nd bias = (Nd from retrieved kobs - Nd from bulk kpred)/Nd_pred.")
print(" Negative => retrieved kappa UNDERESTIMATES Nd at that cloud Smax.")
print("="*70)
