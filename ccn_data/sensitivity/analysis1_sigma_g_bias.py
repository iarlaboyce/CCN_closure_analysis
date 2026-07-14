"""
Analysis 1 — σ_g sensitivity on κ closure residual
====================================================
Quantifies the κ bias introduced by assuming σ_g = 1.75 (synthetic training
value) rather than the ENA-observed σ_g ≈ 1.52 in the ARM CCN κ retrieval.

Input:  ccn_data/ccn_acsm_merged.nc  (fallback: merged_dataset.csv missing)
Output: ccn_data/sensitivity/sigma_g_bias.csv
        ccn_data/sensitivity/analysis1_summary.txt
"""

import time as _time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import erf
from scipy.optimize import brentq

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT      = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
CSV_PATH  = ROOT / "ccn_data/merged_dataset.csv"
NC_PATH   = ROOT / "ccn_data/ccn_acsm_merged.nc"
OUT_DIR   = ROOT / "ccn_data/sensitivity"
OUT_CSV   = OUT_DIR / "sigma_g_bias.csv"
OUT_TXT   = OUT_DIR / "analysis1_summary.txt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants (verbatim from ccn_nd_error_propagation.py) ────────────────────
MW        = 0.018015
R         = 8.314
RHO_W     = 1000.0
SIGMA_MIN = 1e-3

# ── Analysis parameters ───────────────────────────────────────────────────────
T_REF       = 288.15          # K  — fixed reference temperature for A
DG_MEDIAN   = 150.5e-9        # m  — Apr-Jul SMPS median
SG_175      = 1.75
SG_152      = 1.52
IRRED_RES   = 0.118           # irreducible residual (best-case κ_org = 0.05)

# ── Physics (verbatim from ccn_nd_error_propagation.py) ──────────────────────
def kohler_A(T: float) -> float:
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def get_activation_fraction_ideal(S: float, Dg: float, sigma_g: float,
                                   kappa: float, T: float) -> float:
    """Ideal Köhler activation using effective kappa."""
    A  = kohler_A(T)
    Dc = np.cbrt(4.0 * A**3 / (27.0 * kappa * S**2))
    ln_sg = np.log(sigma_g)
    return float(0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg))))

# ── κ solver ─────────────────────────────────────────────────────────────────
def kappa_from_f_and_S(f_target: float, S: float, Dg: float,
                        sigma_g: float, T: float,
                        kappa_lo: float = 0.001,
                        kappa_hi: float = 2.0) -> float:
    """
    Solve for κ such that get_activation_fraction_ideal(S, Dg, σ_g, κ, T) = f_target.
    Returns NaN if the target is outside the achievable range.
    """
    f_lo = get_activation_fraction_ideal(S, Dg, sigma_g, kappa_lo, T)
    f_hi = get_activation_fraction_ideal(S, Dg, sigma_g, kappa_hi, T)

    # Activation fraction increases monotonically with κ
    if not (min(f_lo, f_hi) <= f_target <= max(f_lo, f_hi)):
        return float("nan")

    def residual(k: float) -> float:
        return get_activation_fraction_ideal(S, Dg, sigma_g, k, T) - f_target

    try:
        return brentq(residual, kappa_lo, kappa_hi, xtol=1e-8, maxiter=200)
    except (ValueError, RuntimeError):
        return float("nan")

# ── Load data ─────────────────────────────────────────────────────────────────
t0 = _time.time()
print("=" * 70)
print("ANALYSIS 1 — σ_g sensitivity on κ closure residual")
print("=" * 70)

if CSV_PATH.exists():
    print(f"  Loading {CSV_PATH.name}")
    raw = pd.read_csv(CSV_PATH, parse_dates=["time"])
    raw = raw.rename(columns={"time": "timestamp"})
else:
    print(f"  WARNING: {CSV_PATH.name} missing — falling back to {NC_PATH.name}")
    if not NC_PATH.exists():
        print("  FATAL: neither source file found. Aborting Analysis 1.")
        sys.exit(1)
    ds = xr.open_dataset(NC_PATH)
    raw = pd.DataFrame({
        "timestamp":                pd.to_datetime(ds["time"].values, utc=True),
        "kappa":                    ds["kappa"].values,
        "critical_diameter":        ds["critical_diameter"].values,
        "supersaturation_calculated": ds["supersaturation_calculated"].values,
    })
    ds.close()

n_raw = len(raw)
print(f"  Loaded {n_raw:,} total records")

# ── Filter to Apr–Jul, non-null required columns ──────────────────────────────
ts = pd.to_datetime(raw["timestamp"], utc=True)
apr_jul = ts.dt.month.isin([4, 5, 6, 7])
raw = raw[apr_jul].copy()
print(f"  After Apr–Jul filter:          {len(raw):,}  (dropped {n_raw - len(raw):,})")

required = ["kappa", "critical_diameter", "supersaturation_calculated"]
before = len(raw)
raw = raw.dropna(subset=required)
print(f"  After dropping nulls:          {len(raw):,}  (dropped {before - len(raw):,})")

# Convert supersaturation to fraction if stored as percentage
S_vals = raw["supersaturation_calculated"].values
if S_vals.mean() > 0.1:          # stored as %, e.g. 0.3 means 0.3%
    S_vals = S_vals / 100.0
    print("  Supersaturation converted from % to fraction")

# Guard: positive supersaturation and reasonable κ
valid_S     = S_vals > 0
valid_kappa = (raw["kappa"].values > 0) & (raw["kappa"].values < 3.0)
valid_Dc    = raw["critical_diameter"].values > 0
mask        = valid_S & valid_kappa & valid_Dc
before      = len(raw)
raw         = raw[mask].copy()
S_vals      = S_vals[mask]
print(f"  After physics guards:          {len(raw):,}  (dropped {before - sum(mask):,})")
n_valid = len(raw)

kappa_obs   = raw["kappa"].values
Dc_raw      = raw["critical_diameter"].values
# Convert critical_diameter to metres (stored in nm: median ~120, range 12–384)
if Dc_raw.mean() > 1e-3:
    Dc_obs = Dc_raw * 1e-9
    print("  critical_diameter converted from nm to m")
else:
    Dc_obs = Dc_raw

# ── Compute f_target at σ_g = 1.75 using ARM Dc ──────────────────────────────
A_ref   = kohler_A(T_REF)
ln_sg175 = np.log(SG_175)
ln_sg152 = np.log(SG_152)
ln_Dg    = np.log(DG_MEDIAN)

f_target = 0.5 * (1.0 - erf((np.log(Dc_obs) - ln_Dg) / (np.sqrt(2.0) * ln_sg175)))

print(f"\n  f_target (activation fraction at σ_g=1.75):")
print(f"    mean={f_target.mean():.4f}  median={np.median(f_target):.4f}  "
      f"[{np.percentile(f_target,5):.4f}, {np.percentile(f_target,95):.4f}]")

# ── Solve for κ at each σ_g ───────────────────────────────────────────────────
print(f"\n  Solving for κ_fitted at σ_g=1.75 and 1.52 for {n_valid:,} records ...")

kappa_175 = np.empty(n_valid)
kappa_152 = np.empty(n_valid)

for i in range(n_valid):
    kappa_175[i] = kappa_from_f_and_S(
        f_target[i], S_vals[i], DG_MEDIAN, SG_175, T_REF)
    kappa_152[i] = kappa_from_f_and_S(
        f_target[i], S_vals[i], DG_MEDIAN, SG_152, T_REF)

# ── Filter NaN solutions ──────────────────────────────────────────────────────
solved = np.isfinite(kappa_175) & np.isfinite(kappa_152)
n_solved = solved.sum()
print(f"  Converged solutions:           {n_solved:,}  (failed: {n_valid - n_solved:,})")

kappa_175s = kappa_175[solved]
kappa_152s = kappa_152[solved]
delta_kappa = kappa_175s - kappa_152s   # positive = σ_g=1.75 gives higher κ

# ── Results ───────────────────────────────────────────────────────────────────
mean_dk   = float(np.mean(delta_kappa))
median_dk = float(np.median(delta_kappa))
pcts      = np.percentile(delta_kappa, [5, 25, 50, 75, 95])
frac_irred = abs(mean_dk) / IRRED_RES * 100.0

print(f"\n  ── Δκ_σg = κ_fitted(1.75) − κ_fitted(1.52) ──")
print(f"    Mean:               {mean_dk:+.4f}")
print(f"    Median:             {median_dk:+.4f}")
print(f"    Percentiles [5,25,50,75,95]: "
      f"[{pcts[0]:+.4f}, {pcts[1]:+.4f}, {pcts[2]:+.4f}, {pcts[3]:+.4f}, {pcts[4]:+.4f}]")
print(f"\n    Fraction of −0.118 irreducible residual accounted for:")
print(f"    |mean Δκ| / 0.118 = {abs(mean_dk):.4f} / 0.118 = {frac_irred:.1f}%")

# ── Save CSV ──────────────────────────────────────────────────────────────────
ts_solved = raw["timestamp"].values[solved]
df_out = pd.DataFrame({
    "timestamp":             ts_solved,
    "kappa_obs":             kappa_obs[solved],
    "kappa_fitted_175":      kappa_175s,
    "kappa_fitted_152":      kappa_152s,
    "delta_kappa_sigma_g":   delta_kappa,
})
df_out.to_csv(OUT_CSV, index=False)
print(f"\n  Saved {len(df_out):,} rows to {OUT_CSV.relative_to(ROOT)}")

# ── Manuscript paragraph ──────────────────────────────────────────────────────
if frac_irred >= 50:
    honesty_clause = (
        f"This accounts for {frac_irred:.0f}\\% of the −0.118 irreducible residual "
        f"and represents a dominant source of bias in the reported closure gap."
    )
else:
    honesty_clause = (
        f"This accounts for {frac_irred:.0f}\\% of the −0.118 irreducible residual "
        f"and does not by itself explain the closure gap."
    )

para = (
    f"The assumption of \\sigma_g = 1.75 in the synthetic training dataset, "
    f"compared with the ENA Apr\\textendash Jul SMPS-derived median "
    f"\\sigma_g \\approx 1.52, introduces a systematic bias in the inferred "
    f"\\kappa_{{\\mathrm{{obs}}}}. Holding the ARM-measured critical diameter "
    f"D_c and supersaturation S fixed, the \\kappa retrieval at \\sigma_g = 1.75 "
    f"returns a mean value {abs(mean_dk):.4f} higher than the retrieval at "
    f"\\sigma_g = 1.52 (median bias {abs(median_dk):.4f}; 5th\\textendash 95th "
    f"percentile range {abs(pcts[0]):.4f}\\textendash {abs(pcts[4]):.4f}; "
    f"n = {n_solved:,}). {honesty_clause} "
    f"The direction of the bias is such that the published "
    f"\\delta\\kappa = \\kappa_{{\\mathrm{{obs}}}} - \\kappa_{{\\mathrm{{pred}}}} = -0.154 "
    f"{'under' if mean_dk > 0 else 'over'}estimates the true closure gap, "
    f"because the ARM \\kappa_{{\\mathrm{{obs}}}} is "
    f"{'inflated' if mean_dk > 0 else 'deflated'} by the \\sigma_g mismatch."
)

print(f"\n  ── §2 manuscript paragraph ──")
print(para)

# ── Save text summary ─────────────────────────────────────────────────────────
summary = f"""ANALYSIS 1 — σ_g SENSITIVITY ON κ CLOSURE RESIDUAL
====================================================
Data source:      {NC_PATH.name}  (merged_dataset.csv absent — fallback used)
n raw records:    {n_raw:,}
n Apr-Jul:        {n_valid + (before - sum(mask)):,}
n after guards:   {n_valid:,}
n solved:         {n_solved:,}

Δκ_σg = κ_fitted(σ_g=1.75) − κ_fitted(σ_g=1.52)
  Mean:    {mean_dk:+.4f}
  Median:  {median_dk:+.4f}
  P05:     {pcts[0]:+.4f}
  P25:     {pcts[1]:+.4f}
  P50:     {pcts[2]:+.4f}
  P75:     {pcts[3]:+.4f}
  P95:     {pcts[4]:+.4f}

Fraction of −0.118 irreducible residual: {frac_irred:.1f}%

Manuscript paragraph:
{para}
"""

OUT_TXT.write_text(summary, encoding="utf-8")
print(f"\n  Saved summary to {OUT_TXT.relative_to(ROOT)}")

elapsed = _time.time() - t0
print(f"\n  ANALYSIS 1 COMPLETE  |  wall time {elapsed:.1f}s")
