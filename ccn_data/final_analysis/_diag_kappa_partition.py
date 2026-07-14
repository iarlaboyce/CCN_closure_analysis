import pandas as pd, numpy as np, xarray as xr

df = pd.read_csv("C:/Users/ib541/PI_VAE_Project/CCN_case/ccn_data/final_analysis/ena_nd_propagation.csv")
lo = df[df["kappa"] < 0.3]
hi = df[df["kappa"] >= 0.3]

print("f_obs distribution by kappa regime:")
print(f"  kappa<0.3:  median f_obs={lo['f_obs'].median():.3f}  mean={lo['f_obs'].mean():.3f}")
print(f"  kappa>=0.3: median f_obs={hi['f_obs'].median():.3f}  mean={hi['f_obs'].mean():.3f}")
print()

ceil_lo = (lo["f_obs"] > 0.95).mean()
ceil_hi = (hi["f_obs"] > 0.95).mean()
print("Fraction with f_obs > 0.95 (ceiling effect):")
print(f"  kappa<0.3:  {ceil_lo*100:.1f}%")
print(f"  kappa>=0.3: {ceil_hi*100:.1f}%")
print()

# Match supersaturation from merged dataset
ds = xr.open_dataset("C:/Users/ib541/PI_VAE_Project/CCN_case/ccn_data/ccn_acsm_merged.nc")
t_all = pd.to_datetime(ds["time"].values, utc=True)
s_all = ds["supersaturation_calculated"].values
ds.close()
df_ts = pd.to_datetime(df["timestamp"], utc=True)
S_matched = np.array([s_all[int(np.argmin(np.abs((t_all - t).total_seconds())))]
                      for t in df_ts])
df["S_pct"] = S_matched

print("Supersaturation distribution by kappa regime:")
print(f"  kappa<0.3:  median S={df.loc[df['kappa']<0.3, 'S_pct'].median():.3f}%")
print(f"  kappa>=0.3: median S={df.loc[df['kappa']>=0.3, 'S_pct'].median():.3f}%")
print()

# Finer partition: median error by kappa decile
print("Median rel_error_pct by kappa decile:")
df["k_decile"] = pd.qcut(df["kappa"], 10, labels=False)
grp = df.groupby("k_decile").agg(
    k_med=("kappa","median"), rel_err_med=("rel_error_pct","median"),
    f_obs_med=("f_obs","median"), n=("kappa","count")).reset_index()
for _, row in grp.iterrows():
    print(f"  k_median={row['k_med']:.3f}  n={int(row['n']):4d}  "
          f"f_obs_med={row['f_obs_med']:.3f}  median_err={row['rel_err_med']:+.1f}%")
