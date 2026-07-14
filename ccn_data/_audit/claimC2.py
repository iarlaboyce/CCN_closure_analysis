import xarray as xr, numpy as np, pandas as pd
ds=xr.open_dataset('ccn_data/ccn_acsm_merged.nc')
df=ds.to_dataframe().reset_index()
kap=dict(SO4=0.61,ORG=0.10,NO3=0.67,Cl=1.28)
rho=dict(SO4=1.77,ORG=1.4,NO3=1.72,Cl=2.16)
comp={'SO4':'sulfate_CDCE','ORG':'total_organics_CDCE','NO3':'nitrate_CDCE','Cl':'chloride_CDCE'}

# Variant 1: require all 4 present (intersection) - what I did
# Variant 2: treat NaN as 0 (fill missing species with zero mass)
def kpred(df, fillzero):
    V=0; num=0
    for s in ['SO4','ORG','NO3','Cl']:
        m=df[comp[s]].copy()
        if fillzero: m=m.fillna(0)
        m=m.clip(lower=0)
        v=m/rho[s]
        V=V+v; num=num+kap[s]*v
    return num/V.replace(0,np.nan)

for fz in [False,True]:
    kp=kpred(df,fz)
    print(f'fillzero={fz}: median kappa_pred={kp.median():.4f} n={kp.notna().sum()}')

# sensitivity to kappa_ORG (the big lever, since ORG dominates mass)
for korg in [0.05,0.10,0.20]:
    kap['ORG']=korg
    kp=kpred(df,True)
    print(f'  k_ORG={korg}: median kpred={kp.median():.4f}')
kap['ORG']=0.10
# sensitivity to densities (set all rho=1.77 i.e. mass-weighted)
for label,rr in [('massweight',dict(SO4=1,ORG=1,NO3=1,Cl=1))]:
    rho.update(rr); kp=kpred(df,True); print(f'  {label}: median kpred={kp.median():.4f}')

# sea salt: chloride present? refractory NaCl invisible to ACSM. fraction with Cl>0
print('chloride>0 frac', (df['chloride_CDCE']>0).mean())
