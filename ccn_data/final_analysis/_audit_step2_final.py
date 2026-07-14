"""
Independent audit of step2_ena_nd_propagation.py final output.
Checks: KAPPA_BIAS value, formula correctness, CSV internal consistency,
partition logic, paragraph numbers match CSV.
"""
import pandas as pd, numpy as np, xarray as xr
from scipy.special import erf
from pathlib import Path

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
CSV  = ROOT / "ccn_data/final_analysis/ena_nd_propagation.csv"
NC   = ROOT / "ccn_data/ccn_acsm_merged.nc"
PARA = ROOT / "ccn_data/final_analysis/step2_section5_paragraph.txt"

MW, R_GAS, RHO_W, T = 0.018015, 8.314, 1000.0, 288.15
sigma = max(0.0761 - 1.55e-4*(T - 273.15), 1e-3)
A = (4*MW*sigma) / (R_GAS*T*RHO_W)
KAPPA_BIAS = 0.154  # expected value

PASS = []
FAIL = []

def check(label, cond, detail=""):
    if cond:
        PASS.append(label)
        print(f"  PASS  {label}")
    else:
        FAIL.append(label)
        print(f"  FAIL  {label}  {detail}")

def f_ideal(S, Dg, sg, kappa):
    Dc = (4*A**3 / (27*kappa*S**2))**(1/3)
    ln_sg = np.log(sg)
    return float(np.clip(0.5*(1.0 - erf((np.log(Dc)-np.log(Dg))/(np.sqrt(2.0)*ln_sg))), 0, 1))

print("=" * 60)
print("AUDIT: step2_ena_nd_propagation.py (KAPPA_BIAS=0.154)")
print("=" * 60)

df = pd.read_csv(CSV)

# ── 1. Row count ──────────────────────────────────────────────────────────────
print("\n1. Row count and column presence")
check("n rows > 5000", len(df) > 5000, str(len(df)))
required_cols = ["timestamp","kappa","D_g","sigma_g","f_obs","f_biased",
                 "Nd_obs","Nd_biased","rel_error_pct","use_median_Dg",
                 "total_organics_CDCE","low_kappa_regime"]
check("all columns present", all(c in df.columns for c in required_cols),
      str([c for c in required_cols if c not in df.columns]))

# ── 2. KAPPA_BIAS: verify f_biased uses +0.154 not +0.118 ────────────────────
print("\n2. Verify KAPPA_BIAS = 0.154 (not 0.118)")
ds = xr.open_dataset(NC)
t_all = pd.to_datetime(ds["time"].values, utc=True)
s_all = ds["supersaturation_calculated"].values / 100.0
ds.close()
df_ts = pd.to_datetime(df["timestamp"], utc=True)

mismatches_154, mismatches_118 = 0, 0
for _, row in df.sample(20, random_state=42).iterrows():
    idx = int(np.argmin(np.abs((t_all - pd.to_datetime(row["timestamp"], utc=True)).total_seconds())))
    S_i = s_all[idx]
    f_check_154 = f_ideal(S_i, row["D_g"], row["sigma_g"], row["kappa"] + 0.154)
    f_check_118 = f_ideal(S_i, row["D_g"], row["sigma_g"], row["kappa"] + 0.118)
    if abs(f_check_154 - row["f_biased"]) > 0.002:
        mismatches_154 += 1
    if abs(f_check_118 - row["f_biased"]) > 0.002:
        mismatches_118 += 1
check("f_biased matches kappa+0.154 (20 rows)", mismatches_154 == 0,
      f"{mismatches_154} mismatches")
check("f_biased does NOT match kappa+0.118", mismatches_118 > 0,
      "would mean old value still used")

# ── 3. f_obs spot-check (20 rows) ────────────────────────────────────────────
print("\n3. f_obs recomputation (20 random rows)")
n_ok = 0
for _, row in df.sample(20, random_state=7).iterrows():
    idx = int(np.argmin(np.abs((t_all - pd.to_datetime(row["timestamp"], utc=True)).total_seconds())))
    S_i = s_all[idx]
    f_check = f_ideal(S_i, row["D_g"], row["sigma_g"], row["kappa"])
    if abs(f_check - row["f_obs"]) < 0.002:
        n_ok += 1
check("f_obs matches recomputed (20/20)", n_ok == 20, f"{n_ok}/20")

# ── 4. Nd = f * N_aer ────────────────────────────────────────────────────────
print("\n4. Nd_obs = f_obs * N_aer consistency")
# Load N_aer
ds2 = xr.open_dataset(NC)
t2  = pd.to_datetime(ds2["time"].values, utc=True)
n2  = ds2["aerosol_number_concentration"].values
ds2.close()
nd_ok = 0
for _, row in df.sample(20, random_state=99).iterrows():
    idx = int(np.argmin(np.abs((t2 - pd.to_datetime(row["timestamp"], utc=True)).total_seconds())))
    nd_check = row["f_obs"] * n2[idx]
    if abs(nd_check - row["Nd_obs"]) < 0.5:
        nd_ok += 1
check("Nd_obs = f_obs * N_aer (20/20)", nd_ok == 20, f"{nd_ok}/20")

# ── 5. rel_error formula ─────────────────────────────────────────────────────
print("\n5. rel_error_pct = (Nd_biased - Nd_obs) / Nd_obs * 100")
rel_recomputed = (df["Nd_biased"] - df["Nd_obs"]) / df["Nd_obs"] * 100
max_diff = (rel_recomputed - df["rel_error_pct"]).abs().max()
check("rel_error_pct formula correct", max_diff < 0.001, f"max diff={max_diff:.6f}")

# ── 6. Monotonicity ───────────────────────────────────────────────────────────
print("\n6. Monotonicity: f_biased >= f_obs always (higher kappa -> lower Dc -> more activation)")
frac_mono = (df["f_biased"] >= df["f_obs"]).mean()
check("f_biased >= f_obs (100%)", frac_mono == 1.0, f"{frac_mono*100:.2f}%")
frac_pos = (df["rel_error_pct"] >= 0).mean()
check("rel_error_pct >= 0 (100%)", frac_pos == 1.0, f"{frac_pos*100:.2f}%")

# ── 7. low_kappa_regime flag ─────────────────────────────────────────────────
print("\n7. low_kappa_regime flag = (kappa < 0.05)")
flag_recomputed = df["kappa"] < 0.05
flag_match = (flag_recomputed == df["low_kappa_regime"]).all()
check("low_kappa_regime == (kappa<0.05)", flag_match,
      f"{(~flag_match).sum()} mismatches" if not flag_match else "")
n_lowk  = df["low_kappa_regime"].sum()
n_highk = (df["kappa"] >= 0.30).sum()
med_lowk  = df.loc[df["low_kappa_regime"], "rel_error_pct"].median()
med_highk = df.loc[df["kappa"] >= 0.30, "rel_error_pct"].median()
check("low-kappa median error > high-kappa median error",
      med_lowk > med_highk,
      f"low={med_lowk:.2f}% vs high={med_highk:.2f}%")

# ── 8. Key stats match paragraph ─────────────────────────────────────────────
print("\n8. Paragraph numbers match CSV")
para = PARA.read_text(encoding="utf-8")
med_err = df["rel_error_pct"].median()
mean_err = df["rel_error_pct"].mean()
p90_err  = df["rel_error_pct"].quantile(0.90)
check(f"median {med_err:.1f}% in paragraph",
      f"{med_err:.1f}" in para, f"searching for {med_err:.1f}")
check(f"mean {mean_err:.1f}% in paragraph",
      f"{mean_err:.1f}" in para, f"searching for {mean_err:.1f}")
check(f"n={len(df):,} in paragraph",
      str(len(df)) in para.replace(",",""), f"n={len(df)}")
org_75 = df["total_organics_CDCE"].quantile(0.75)
mean_high_org = df.loc[df["total_organics_CDCE"] > org_75, "rel_error_pct"].mean()
check(f"high-organic mean {mean_high_org:.1f}% in paragraph",
      f"{mean_high_org:.1f}" in para, f"searching for {mean_high_org:.1f}")

# ── 9. use_median_Dg fraction ────────────────────────────────────────────────
print("\n9. use_median_Dg fraction reasonable")
frac_median = df["use_median_Dg"].mean()
check("fraction using median Dg < 5%", frac_median < 0.05, f"{frac_median*100:.1f}%")

# ── Summary ───────────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"AUDIT RESULT: {len(PASS)} PASS / {len(FAIL)} FAIL")
if FAIL:
    print("FAILED CHECKS:")
    for f in FAIL:
        print(f"  - {f}")
print(f"{'='*60}")
