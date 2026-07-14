import pandas as pd, numpy as np
df=pd.read_pickle('ccn_data/_audit/raw_aprjul.pkl')
scr=(df['qc_k']==0)&(df['qc_cd']==0)&(df['qc_ss']==0)
d=df[scr].copy()
d=d[np.isfinite(d['kappa'])&np.isfinite(d['cd'])&np.isfinite(d['ss'])]
d=d[(d['kappa']>0)&(d['kappa']<2)&(d['cd']>0)&(d['ss']>0)]
# kappa-Kohler: at critical point, Sc = exp( sqrt( 4 A^3 / (27 kappa Dc^3) ) )  (approx)
# A = 4 sigma Mw /(R T rho_w). Use sigma_w=0.072 J/m2, T=298.15
sigma=0.0728; Mw=0.018015; R=8.314; T=298.15; rho=997.0
A=4*sigma*Mw/(R*T*rho)  # meters
Dc=d['cd'].values*1e-9  # nm->m
Sc=d['ss'].values/100.0 + 1.0   # supersaturation% -> S
lnSc=np.log(Sc)
# kappa implied: kappa = 4 A^3 /(27 Dc^3 ln^2 Sc)
kappa_kohler = 4*A**3/(27*Dc**3*lnSc**2)
d['k_kohler']=kappa_kohler
r=np.corrcoef(d['kappa'], d['k_kohler'])[0,1]
print('A (m)=',A)
print('corr(kappa_obs, kappa_kohler) =', round(r,4))
print('median kappa_obs', d['kappa'].median(), 'median k_kohler', np.median(kappa_kohler))
# residual: is there independent info? regress log
from numpy.polynomial import polynomial as P
lr=np.corrcoef(np.log(d['kappa']), np.log(d['k_kohler']))[0,1]
print('corr in log space', round(lr,4))
# ratio
ratio=d['kappa']/d['k_kohler']
print('ratio kappa_obs/k_kohler median', np.median(ratio), 'std', np.std(ratio))
# Is kappa EXACTLY a function of (Dc,SS)? Check if reported kappa reproducible:
err=(d['kappa']-d['k_kohler'])/d['kappa']
print('rel error median', np.median(err.abs()) if hasattr(err,'abs') else np.median(np.abs(err)))
