import pandas as pd, numpy as np
df=pd.read_pickle('ccn_data/_audit/raw_aprjul.pkl')
print('N raw', len(df))
# QC flag value distribution
for c in ['qc_k','qc_cd','qc_ss','qc_nccn']:
    print(c, 'value counts:', dict(df[c].value_counts().head(8)))
# screening mask per claim D
scr=(df['qc_k']==0)&(df['qc_cd']==0)&(df['qc_ss']==0)
print('screened fraction', scr.mean(), 'n_screened', scr.sum())

def med_by_ss(d,label):
    print('---',label,'n=',len(d))
    bins=[(-1,0.10,'SS<0.10'),(0.10,0.15,'0.10-0.15'),(0.15,0.25,'0.15-0.25'),(0.25,0.45,'0.25-0.45'),(0.45,0.75,'0.45-0.75'),(0.75,9,'>0.75')]
    for lo,hi,lab in bins:
        m=(d['ss']>lo)&(d['ss']<hi)
        x=d.loc[m,'kappa'].dropna()
        x=x[np.isfinite(x)]
        print(f'  {lab:10s} n={len(x):5d} median={x.median():.4f} mean={x.mean():.4f}')

med_by_ss(df,'UNSCREENED (all raw Apr-Jul)')
med_by_ss(df[scr],'SCREENED (qc_k=qc_cd=qc_ss=0)')
