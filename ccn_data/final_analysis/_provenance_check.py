import pandas as pd, numpy as np
df = pd.read_csv("ccn_data/final_analysis/ena_nd_propagation.csv")
print(f"CSV rows: {len(df)}")
print(f"Mean rel error:   {df['rel_error_pct'].mean():+.2f}%")
print(f"Median rel error: {df['rel_error_pct'].median():+.2f}%")
print(f"90th pct:         {df['rel_error_pct'].quantile(0.90):+.2f}%")
org_75 = df["total_organics_CDCE"].quantile(0.75)
print(f"Org 75th pct: {org_75:.2f} ug/m3")
print(f"High-org mean: {df.loc[df['total_organics_CDCE']>org_75,'rel_error_pct'].mean():+.2f}%")
lowk  = df[df["kappa"] < 0.05]
highk = df[df["kappa"] >= 0.30]
print(f"kappa<0.05:  n={len(lowk)}, median err={lowk['rel_error_pct'].median():+.2f}%")
print(f"kappa>=0.30: n={len(highk)}, median err={highk['rel_error_pct'].median():+.2f}%")
print(f"Fraction using fallback Dg: {df['use_median_Dg'].mean()*100:.1f}%")
