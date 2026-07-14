"""
nd_bias_argfeedback.py -- Nd bias from kappa-retrieval bias, SS-matched WITH ARG Smax feedback.

Improves on nd_bias_ssmatched.py (which pinned Smax): here Smax is solved from updraft w
via Abdul-Razzak & Ghan (2000), so kappa feeds back on the supersaturation balance
(lower kappa -> weaker condensational sink -> higher Smax -> partial compensation).

Self-consistent SS-matching: the realized Smax sets which SS the activating particles
correspond to, so kappa is drawn at that SS. Solved by fixed-point iteration on Smax
(separately for the obs-world and the composition/pred-world, same updraft & aerosol).

Reference frame = CCN measurement (kappa_obs). Positive bias => composition-based kappa
OVERESTIMATES Nd relative to the CCN retrieval (the atmospherically meaningful direction).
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

# kappa(SS) lookups from fine-bin medians (SS as FRACTION), flat-extrapolated at edges
edges=np.array([0.05,0.10,0.15,0.25,0.45,0.75,1.5])
mids,kobs_m,kpred_m=[],[],[]
for lo,hi in zip(edges[:-1],edges[1:]):
    s=df[(df.SS>=lo)&(df.SS<hi)]
    if len(s)<10: continue
    mids.append(s.SS.median()); kobs_m.append(s.kappa.median()); kpred_m.append(s.kpred.median())
mids=np.array(mids)/100.0
kobs_f =interp1d(mids,kobs_m, bounds_error=False, fill_value=(kobs_m[0],kobs_m[-1]))
kpred_f=interp1d(mids,kpred_m,bounds_error=False, fill_value=(kpred_m[0],kpred_m[-1]))

# ARG single-mode (constants as in arg_smax_closure.py)
g,Mw,Ma=9.81,0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072
Dv,ka=2.5e-5,0.024; T,P=288.15,1.0e5
def esat(T): return 611.2*np.exp(17.67*(T-273.15)/(T-29.65))
A_code=4*Mw*sig/(Rg*T*rhow); A_rad=A_code/2; es=esat(T)
alpha=g*Mw*L/(cp*Rg*T**2)-g*Ma/(Rg*T)
gamma=Rg*T/(es*Mw)+Mw*L**2/(cp*P*Ma*T)
G=1.0/(rhow*Rg*T/(es*Dv*Mw)+rhow*L/(ka*T)*(L*Mw/(Rg*T)-1.0))
def modal_Sc(k,Dg): return np.sqrt(4*A_code**3/(27*k*Dg**3))
def arg_smax(k,Dg,sg,N,w):
    Sm=modal_Sc(k,Dg); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
    zeta=(2*A_rad/3)*np.sqrt(alpha*w/G); eta=(alpha*w/G)**1.5/(2*np.pi*rhow*gamma*N)
    inv=(1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75); return 1/np.sqrt(inv)
def AF(k,Dg,sg,Smax): return 0.5*erfc(2*np.log(modal_Sc(k,Dg)/Smax)/(3*np.sqrt(2)*np.log(sg)))

def solve_world(kfun,Dg,sg,N,w,niter=30):
    """Fixed-point: Smax solved from w, with kappa drawn at the realized Smax."""
    Smax=0.002
    for _ in range(niter):
        k=float(kfun(np.clip(Smax,mids[0],mids[-1])))
        Smax_new=arg_smax(k,Dg,sg,N*1e6,w)
        if abs(Smax_new-Smax)<1e-7: Smax=Smax_new; break
        Smax=Smax_new
    k=float(kfun(np.clip(Smax,mids[0],mids[-1])))
    return Smax,k,AF(k,Dg,sg,Smax)*N

Dg,sg,N=151e-9,1.52,250.0
print("="*86)
print(" Nd bias WITH ARG Smax feedback, SS-matched kappa  (ENA: N=250 cm-3, Dg=151nm, sg=1.52)")
print(" Positive bias => composition-based kappa OVERESTIMATES Nd vs CCN-retrieved kappa")
print("="*86)
print(f" {'w(m/s)':>7} {'Smax%obs':>9} {'Smax%prd':>9} {'kobs':>6} {'kprd':>6} "
      f"{'Nd_obs':>7} {'Nd_prd':>7} {'Nd overest':>11}")
for w in [0.1,0.2,0.3,0.5,1.0]:
    Smo,ko,ndo=solve_world(kobs_f, Dg,sg,N,w)
    Smp,kp,ndp=solve_world(kpred_f,Dg,sg,N,w)
    bias=(ndp-ndo)/ndo*100
    print(f" {w:>7.1f} {Smo*100:>9.3f} {Smp*100:>9.3f} {ko:>6.3f} {kp:>6.3f} "
          f"{ndo:>7.1f} {ndp:>7.1f} {bias:>+10.1f}%")
print("-"*86)
print(" (kappa_obs drawn at the realized Smax; kappa_pred ~flat in SS so its SS-match is minor)")
print("="*86)
