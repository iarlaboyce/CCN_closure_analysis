import xarray as xr, numpy as np, pandas as pd
ds=xr.open_dataset('ccn_data/ccn_acsm_merged.nc')
df=ds.to_dataframe().reset_index()
print('composition vars stats (ug/m3):')
for c in ['sulfate_CDCE','total_organics_CDCE','nitrate_CDCE','ammonium_CDCE','chloride_CDCE','acsm_vol_conc_CDCE']:
    print(f'  {c}: median={df[c].median():.4g} n>0={ (df[c]>0).sum()} nNaN={df[c].isna().sum()}')

# Component kappas (claim C) and densities
kap=dict(SO4=0.61,ORG=0.10,NO3=0.67,Cl=1.28,NH4=0.67)
rho=dict(SO4=1.77,ORG=1.4,NO3=1.72,Cl=2.16,NH4=1.75)  # g/cm3 typical
comp={'SO4':'sulfate_CDCE','ORG':'total_organics_CDCE','NO3':'nitrate_CDCE','Cl':'chloride_CDCE','NH4':'ammonium_CDCE'}
# volume-weighted kappa using mass/density -> volume fraction
def kpred(row, species):
    vols={s: max(row[comp[s]],0)/rho[s] for s in species}
    V=sum(vols.values())
    if V<=0 or not np.isfinite(V): return np.nan
    return sum(kap[s]*vols[s] for s in species)/V

# Claim C used SO4,ORG,NO3,Cl (NOT ammonium). Test both.
for label, sp in [('SO4,ORG,NO3,Cl (claim C)',['SO4','ORG','NO3','Cl']),
                  ('+NH4',['SO4','ORG','NO3','Cl','NH4'])]:
    kp=df.apply(lambda r: kpred(r,sp),axis=1)
    print(f'{label}: median kappa_pred = {kp.median():.4f}  mean={kp.mean():.4f} n={kp.notna().sum()}')
    df['_kp']=kp
    # flat in SS?
    for lo,hi,lab in [(-1,0.10,'SS<0.10'),(0.15,0.25,'0.15-0.25'),(0.25,0.45,'0.25-0.45'),(0.75,9,'>0.75')]:
        m=(df['supersaturation_calculated']>lo)&(df['supersaturation_calculated']<hi)
        print(f'    {lab}: median kpred={df.loc[m,"_kp"].median():.4f} n={m.sum()}')
