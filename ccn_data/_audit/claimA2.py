import pandas as pd, numpy as np
df=pd.read_pickle('ccn_data/_audit/raw_aprjul.pkl')
scr=(df['qc_k']==0)&(df['qc_cd']==0)&(df['qc_ss']==0)
d=df[scr].copy()
d=d[np.isfinite(d['kappa'])&np.isfinite(d['cd'])&np.isfinite(d['ss'])]
d=d[(d['kappa']>0)&(d['kappa']<2)&(d['cd']>0)&(d['ss']>0)]
# Fit best sigma so kappa_obs = c/(Dc^3 lnSc^2): solve for effective A^3 scaling per row, see spread
Dc=d['cd'].values*1e-9; lnSc=np.log(d['ss'].values/100+1)
implied_const = d['kappa'].values*(27*Dc**3*lnSc**2)/4.0  # = A^3 if exact
print('implied A^3 distribution: median', np.median(implied_const), 'IQR', np.percentile(implied_const,[25,75]))
A3=np.median(implied_const); print('=> effective A', A3**(1/3), 'm; implied sigma=', A3**(1/3)*8.314*298.15*997/(4*0.018015))
# How tight: coefficient of variation of implied const = how non-deterministic
cv=np.std(implied_const)/np.mean(implied_const)
print('CV of implied constant', cv)
# robust: per-row predict kappa from MEDIAN const, corr
kpred=A3*4/(27*Dc**3*lnSc**2)
print('corr using fitted const', np.corrcoef(d['kappa'],kpred)[0,1])
print('R2', 1-np.sum((d['kappa']-kpred)**2)/np.sum((d['kappa']-d['kappa'].mean())**2))
