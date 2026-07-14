import pandas as pd, numpy as np, xarray as xr
from scipy.special import erf

MW, R_GAS, RHO_W, T = 0.018015, 8.314, 1000.0, 288.15
sigma = max(0.0761 - 1.55e-4*(T-273.15), 1e-3)
A = (4*MW*sigma)/(R_GAS*T*RHO_W)

def f_ideal(S, Dg, sg, kappa):
    Dc = (4*A**3/(27*kappa*S**2))**(1/3)
    ln_sg = np.log(sg)
    return float(np.clip(0.5*(1.0 - erf((np.log(Dc)-np.log(Dg))/(np.sqrt(2.0)*ln_sg))), 0, 1))

print("=== Step 2 independent audit ===\n")

# ── Audit 1: kappa bias value ─────────────────────────────────────────────────
print("Audit 1: kappa bias value used vs documented closure deficit")
print("  output.txt Diag C (Apr-Jul):  median delta_kappa = -0.154, mean = -0.149")
print("  Task specified KAPPA_BIAS = 0.118")
print("  Check: 0.118 in output.txt appears at line 4a as Spearman rho = 0.118")
print("         (correlation of delta_kappa vs organics), NOT the closure magnitude")
print("  *** MISMATCH: script used wrong quantity ***\n")

# ── Audit 2: N_d sensitivity at ENA median conditions ────────────────────────
print("Audit 2: N_d sensitivity at ENA median kappa=0.149, S=0.3%, Dg=150 nm")
kappa_med = 0.149; S = 0.003; Dg = 150e-9; sg = 1.52
f0 = f_ideal(S, Dg, sg, kappa_med)
f_118 = f_ideal(S, Dg, sg, kappa_med + 0.118)
f_154 = f_ideal(S, Dg, sg, kappa_med + 0.154)
print(f"  f(kappa=0.149)       = {f0:.4f}")
print(f"  f(kappa+0.118=0.267) = {f_118:.4f}  rel err = {(f_118-f0)/f0*100:+.1f}%")
print(f"  f(kappa+0.154=0.303) = {f_154:.4f}  rel err = {(f_154-f0)/f0*100:+.1f}%\n")

# ── Audit 3: spot-check f_obs in CSV ─────────────────────────────────────────
print("Audit 3: spot-check f_obs recomputation from CSV (first 5 rows)")
df = pd.read_csv("C:/Users/ib541/PI_VAE_Project/CCN_case/ccn_data/final_analysis/ena_nd_propagation.csv")
ds = xr.open_dataset("C:/Users/ib541/PI_VAE_Project/CCN_case/ccn_data/ccn_acsm_merged.nc")
t_all = pd.to_datetime(ds["time"].values, utc=True)
s_all = ds["supersaturation_calculated"].values / 100.0
ds.close()
ok_count = 0
for _, row in df.head(5).iterrows():
    t_row = pd.to_datetime(row["timestamp"], utc=True)
    idx = int(np.argmin(np.abs((t_all - t_row).total_seconds())))
    S_i = s_all[idx]
    f_check = f_ideal(S_i, row["D_g"], row["sigma_g"], row["kappa"])
    diff = abs(f_check - row["f_obs"])
    ok = diff < 0.002
    if ok: ok_count += 1
    print(f"  f_obs={row['f_obs']:.4f}  recomputed={f_check:.4f}  diff={diff:.5f}  OK={ok}")
print(f"  {ok_count}/5 match within tolerance 0.002\n")

# ── Audit 4: monotonicity ─────────────────────────────────────────────────────
print("Audit 4: monotonicity (higher kappa -> higher f -> Nd_biased >= Nd_obs)")
n_mono = (df["f_biased"] >= df["f_obs"]).mean()
print(f"  Fraction f_biased >= f_obs: {n_mono*100:.2f}%  (expect ~100%)")
n_pos = (df["rel_error_pct"] >= 0).mean()
print(f"  Fraction rel_error >= 0:    {n_pos*100:.2f}%\n")

print("=== AUDIT COMPLETE ===")
