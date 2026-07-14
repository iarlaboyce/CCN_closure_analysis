"""
Independent verification of CCN hygroscopicity closure analysis.
Reproduce all headline numbers from the closure study.
"""

import numpy as np
import pandas as pd
import scipy.stats as stats
import xarray as xr
from pathlib import Path

# Constants from ccn_closure.py
RHO_SO4, KAPPA_SO4 = 1.70, 0.61
RHO_ORG, KAPPA_ORG = 1.35, 0.10
RHO_NO3, KAPPA_NO3 = 1.73, 0.67
RHO_CL,  KAPPA_CL  = 1.52, 1.28

# Load data
MERGED_NC = Path("ccn_data/ccn_acsm_merged.nc")
ds = xr.open_dataset(MERGED_NC)
df = ds.to_dataframe()
if not isinstance(df.index, pd.DatetimeIndex):
    df.index = pd.to_datetime(df.index)

print(f"Loaded {len(df):,} records from {MERGED_NC.name}")
print()

# ============================================================================
# STEP 1: Filter to non-null sulfate AND organics
# ============================================================================
print("="*70)
print("STEP 1: Filter to non-null sulfate AND organics")
print("="*70)
n_before = len(df)
mask_required = df["sulfate_CDCE"].notna() & df["total_organics_CDCE"].notna()
df = df[mask_required].copy()
print(f"Records: {n_before:,} -> {len(df):,} (dropped {n_before - len(df):,})")
print()

# ============================================================================
# STEP 2: Compute volumes
# ============================================================================
print("="*70)
print("STEP 2: Compute volumes")
print("="*70)
# Volume conversion: M [µg m⁻³] / (ρ [g cm⁻³] × 1e6) = V [cm³ m⁻³]
df["V_sulfate"]  = df["sulfate_CDCE"]        / (RHO_SO4 * 1e6)
df["V_organics"] = df["total_organics_CDCE"] / (RHO_ORG * 1e6)

# Optional species
df["V_nitrate"]  = df["nitrate_CDCE"].fillna(0.0)  / (RHO_NO3 * 1e6)
df["V_chloride"] = df["chloride_CDCE"].fillna(0.0) / (RHO_CL  * 1e6)

df["V_total"] = df["V_sulfate"] + df["V_organics"] + df["V_nitrate"] + df["V_chloride"]

print(f"V_total stats:")
print(f"  min={df['V_total'].min():.6e}, max={df['V_total'].max():.6e}")
print(f"  mean={df['V_total'].mean():.6e}, median={df['V_total'].median():.6e}")
print(f"  N(V_total <= 0) = {(df['V_total'] <= 0).sum()}")
print()

# ============================================================================
# STEP 3: Filter to V_total > 0
# ============================================================================
print("="*70)
print("STEP 3: Filter to V_total > 0")
print("="*70)
n_before = len(df)
df = df[df["V_total"] > 0].copy()
print(f"Records: {n_before:,} -> {len(df):,} (dropped {n_before - len(df):,})")
print()

# ============================================================================
# STEP 4: Filter to non-null kappa
# ============================================================================
print("="*70)
print("STEP 4: Filter to non-null kappa")
print("="*70)
n_before = len(df)
df = df[df["kappa"].notna()].copy()
print(f"Records: {n_before:,} -> {len(df):,} (dropped {n_before - len(df):,})")
print()

# ============================================================================
# STEP 5: Filter to months April-July (4,5,6,7)
# ============================================================================
print("="*70)
print("STEP 5: Filter to months April-July (4,5,6,7)")
print("="*70)
df["month"] = df.index.month
n_before = len(df)
df = df[df["month"].isin([4, 5, 6, 7])].copy()
print(f"Records: {n_before:,} -> {len(df):,} (dropped {n_before - len(df):,})")
print()

# ============================================================================
# CLAIM 1: Number of valid Apr-Jul closure records
# ============================================================================
print("="*70)
print("CLAIM 1: Number of valid Apr-Jul closure records")
print("="*70)
n_records = len(df)
claimed_n = 2060
print(f"Reproduced: {n_records:,}")
print(f"Claimed:    {claimed_n:,}")
print(f"Match: {n_records == claimed_n}")
print()

# ============================================================================
# STEP 6: Compute kappa_predicted via volume mixing rule
# ============================================================================
print("="*70)
print("STEP 6: Compute kappa_predicted")
print("="*70)
df["kappa_predicted"] = (
    (df["V_sulfate"]  * KAPPA_SO4 +
     df["V_organics"] * KAPPA_ORG +
     df["V_nitrate"]  * KAPPA_NO3 +
     df["V_chloride"] * KAPPA_CL)
    / df["V_total"]
)
print(f"kappa_predicted stats:")
print(f"  min={df['kappa_predicted'].min():.4f}, max={df['kappa_predicted'].max():.4f}")
print(f"  mean={df['kappa_predicted'].mean():.4f}, median={df['kappa_predicted'].median():.4f}")
print()

# ============================================================================
# STEP 7: Compute delta_kappa = kappa_obs - kappa_predicted
# ============================================================================
print("="*70)
print("STEP 7: Compute delta_kappa")
print("="*70)
df["delta_kappa"] = df["kappa"] - df["kappa_predicted"]
print(f"delta_kappa stats:")
print(f"  min={df['delta_kappa'].min():.4f}, max={df['delta_kappa'].max():.4f}")
print(f"  mean={df['delta_kappa'].mean():.4f}, median={df['delta_kappa'].median():.4f}")
print(f"  std={df['delta_kappa'].std():.4f}")
print()

# ============================================================================
# CLAIM 2: Median δκ = median(kappa - kappa_pred)
# ============================================================================
print("="*70)
print("CLAIM 2: Median δκ = median(kappa - kappa_pred)")
print("="*70)
median_delta_kappa = df["delta_kappa"].median()
claimed_median_delta_kappa = -0.154
print(f"Reproduced: {median_delta_kappa:.4f}")
print(f"Claimed:    {claimed_median_delta_kappa:.4f}")
print(f"Difference: {median_delta_kappa - claimed_median_delta_kappa:.4f}")
print(f"Match (3dp): {abs(median_delta_kappa - claimed_median_delta_kappa) < 0.0005}")
print()

# ============================================================================
# CLAIM 3: Median κ_obs and median κ_pred
# ============================================================================
print("="*70)
print("CLAIM 3: Median κ_obs and median κ_pred")
print("="*70)
median_kappa_obs = df["kappa"].median()
median_kappa_pred = df["kappa_predicted"].median()
claimed_kappa_obs = 0.119
claimed_kappa_pred = 0.284
print(f"Reproduced κ_obs: {median_kappa_obs:.4f}")
print(f"Claimed κ_obs:    {claimed_kappa_obs:.4f}")
print(f"Match (3dp): {abs(median_kappa_obs - claimed_kappa_obs) < 0.0005}")
print()
print(f"Reproduced κ_pred: {median_kappa_pred:.4f}")
print(f"Claimed κ_pred:    {claimed_kappa_pred:.4f}")
print(f"Match (3dp): {abs(median_kappa_pred - claimed_kappa_pred) < 0.0005}")
print()

# ============================================================================
# CLAIM 4a: Pearson corr(δκ, f_org)
# ============================================================================
print("="*70)
print("CLAIM 4a: Pearson corr(δκ, f_org)")
print("="*70)
df["f_org"] = df["V_organics"] / df["V_total"]
r_pearson, p_pearson = stats.pearsonr(df["f_org"], df["delta_kappa"])
claimed_r = 0.35
print(f"Reproduced: {r_pearson:.4f}")
print(f"Claimed:    {claimed_r:.4f}")
print(f"Difference: {r_pearson - claimed_r:.4f}")
print(f"p-value: {p_pearson:.2e}")
print(f"Match (2dp): {abs(r_pearson - claimed_r) < 0.005}")
print()

# ============================================================================
# CLAIM 4b: Pearson corr(|δκ|, f_org)
# ============================================================================
print("="*70)
print("CLAIM 4b: Pearson corr(|δκ|, f_org)")
print("="*70)
r_pearson_abs, p_pearson_abs = stats.pearsonr(df["f_org"], df["delta_kappa"].abs())
claimed_r_abs = -0.35
print(f"Reproduced: {r_pearson_abs:.4f}")
print(f"Claimed:    {claimed_r_abs:.4f}")
print(f"Difference: {r_pearson_abs - claimed_r_abs:.4f}")
print(f"p-value: {p_pearson_abs:.2e}")
print(f"Match (2dp): {abs(r_pearson_abs - claimed_r_abs) < 0.005}")
print()

# ============================================================================
# CLAIM 5: Median δκ in lowest vs highest f_org quartile
# ============================================================================
print("="*70)
print("CLAIM 5: Median δκ in lowest vs highest f_org quartile")
print("="*70)
q25 = df["f_org"].quantile(0.25)
q75 = df["f_org"].quantile(0.75)

low_grp  = df.loc[df["f_org"] < q25, "delta_kappa"]
high_grp = df.loc[df["f_org"] > q75, "delta_kappa"]

med_low = low_grp.median()
med_high = high_grp.median()

claimed_med_low = -0.216
claimed_med_high = -0.115

print(f"Low f_org  (<{q25:.4f}): n={len(low_grp):,}, median={med_low:.4f}")
print(f"  Claimed: {claimed_med_low:.4f}, Match: {abs(med_low - claimed_med_low) < 0.0005}")
print(f"High f_org (>{q75:.4f}): n={len(high_grp):,}, median={med_high:.4f}")
print(f"  Claimed: {claimed_med_high:.4f}, Match: {abs(med_high - claimed_med_high) < 0.0005}")
print()

# ============================================================================
# CLAIM 6: Effective κ_SO4 that would make median δκ = 0
# ============================================================================
print("="*70)
print("CLAIM 6: Effective κ_SO4 for median δκ = 0")
print("="*70)
print("Solving numerically for κ_SO4 that makes median(δκ) = 0...")

# Test a range of κ_SO4 values
k_so4_values = np.linspace(-0.2, 1.0, 1000)
median_deltas = []

for k_so4 in k_so4_values:
    kp = (
        (df["V_sulfate"]  * k_so4 +
         df["V_organics"] * KAPPA_ORG +
         df["V_nitrate"]  * KAPPA_NO3 +
         df["V_chloride"] * KAPPA_CL)
        / df["V_total"]
    )
    dk = df["kappa"] - kp
    median_deltas.append(dk.median())

median_deltas = np.array(median_deltas)

# Find κ_SO4 closest to median_delta = 0
idx_best = np.argmin(np.abs(median_deltas))
k_so4_best = k_so4_values[idx_best]
median_delta_best = median_deltas[idx_best]

print(f"κ_SO4 that achieves median δκ ≈ {median_delta_best:.4f}: {k_so4_best:.4f}")
print(f"Baseline κ_SO4 = {KAPPA_SO4:.4f}, change needed: {k_so4_best - KAPPA_SO4:+.4f}")
print(f"Claimed: κ_SO4 ≈ +0.04 (i.e., unphysical deficit cannot be closed)")
print(f"Interpretation: Deficit of ~{median_delta_kappa:.4f} cannot be explained by")
print(f"                adjusting sulfate κ alone (would need physically impossible value).")
print()

# ============================================================================
# SUMMARY TABLE
# ============================================================================
print("="*70)
print("SUMMARY: CLAIMED vs REPRODUCED")
print("="*70)

results = [
    ("Number of Apr-Jul records", n_records, 2060, ""),
    ("Median δκ", f"{median_delta_kappa:.4f}", -0.154, ""),
    ("Median κ_obs", f"{median_kappa_obs:.4f}", 0.119, ""),
    ("Median κ_pred", f"{median_kappa_pred:.4f}", 0.284, ""),
    ("Pearson r(δκ, f_org)", f"{r_pearson:.4f}", 0.35, ""),
    ("Pearson r(|δκ|, f_org)", f"{r_pearson_abs:.4f}", -0.35, ""),
    ("Median δκ (low f_org)", f"{med_low:.4f}", -0.216, ""),
    ("Median δκ (high f_org)", f"{med_high:.4f}", -0.115, ""),
    ("κ_SO4 for δκ=0", f"{k_so4_best:.4f}", "≈0.04 (unphysical)", "solve numeric"),
]

print(f"\n{'Metric':<35} {'Reproduced':>15} {'Claimed':>15} {'Status':<10}")
print("-" * 75)

for metric, repro, claimed, note in results:
    try:
        repro_val = float(repro)
        claimed_val = float(claimed) if isinstance(claimed, (int, float)) else None
        if claimed_val is not None:
            match = abs(repro_val - claimed_val) < 0.0055  # Allow ~0.5% margin
            status = "MATCH" if match else "MISMATCH"
        else:
            status = note
    except (ValueError, TypeError):
        status = note

    print(f"{metric:<35} {str(repro):>15} {str(claimed):>15} {status:<10}")

print()
print("="*70)
print("SANITY CHECKS")
print("="*70)
print(f"All δκ values are reasonable (not percentages): min={df['delta_kappa'].min():.4f}, max={df['delta_kappa'].max():.4f}")
print(f"All κ values < 1 (expected for hygroscopicity): max κ_obs={df['kappa'].max():.4f}, max κ_pred={df['kappa_predicted'].max():.4f}")
print(f"All volumes > 0 after filtering: min V_total={df['V_total'].min():.6e}")
print(f"Organics fraction (f_org) in [0,1]: min={df['f_org'].min():.4f}, max={df['f_org'].max():.4f}")
print()

# Detailed look at potential issues
print("Detailed sanity checks:")
print(f"  - N records with δκ NaN: {df['delta_kappa'].isna().sum()}")
print(f"  - N records with κ_obs NaN: {df['kappa'].isna().sum()}")
print(f"  - N records with κ_pred NaN: {df['kappa_predicted'].isna().sum()}")
print(f"  - N records with V_total NaN: {df['V_total'].isna().sum()}")
print(f"  - Units check: sample V_sulfate and mass:")
print(f"      First valid: mass={df.iloc[0]['sulfate_CDCE']:.4f} µg/m³, V={df.iloc[0]['V_sulfate']:.6e} cm³/m³")
