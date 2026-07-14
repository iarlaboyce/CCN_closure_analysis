import pandas as pd, numpy as np
df=pd.read_pickle('ccn_data/_audit/raw_aprjul.pkl')
lo=df[df['ss']<0.10]
print('LOW SS (<0.10) raw n=',len(lo))
print('kappa describe:'); print(lo['kappa'].describe())
print('n negative kappa', (lo['kappa']<0).sum(), 'n < -1000', (lo['kappa']<-1000).sum())
print('unique large-neg values', sorted(lo.loc[lo['kappa']<-100,'kappa'].unique())[:5])
# what does QC remove at low SS specifically
scr=(df['qc_k']==0)&(df['qc_cd']==0)&(df['qc_ss']==0)
print('\nlow-SS removed by QC n=', (~scr & (df.ss<0.10)).sum())
rem=df[(~scr)&(df.ss<0.10)]
print('removed low-SS kappa values:', sorted(rem['kappa'].round(3).tolist())[:10],'...')
# Does naive median WITHOUT dropping fills differ? (i.e. analyst who forgot fill handling)
print('\nlow-SS median INCLUDING fill values (no NaN mask):', lo['kappa'].median())
# fill value detection
print('min kappa overall', df['kappa'].min(), 'count==min', (df['kappa']==df['kappa'].min()).sum())
