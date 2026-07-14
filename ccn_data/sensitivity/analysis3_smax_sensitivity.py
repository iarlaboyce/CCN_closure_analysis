"""
Analysis 3 — S_max sensitivity table for N_d propagation
=========================================================
Reruns the ENA N_d propagation at three supersaturations:
  S_MAX in [0.001, 0.002, 0.004]  (0.1%, 0.2%, 0.4%)

Input:  ccn_data/ccn_acsm_merged.nc  (merged_dataset.csv absent)
        ccn_data/final_analysis/ena_nd_propagation.csv  (D_g lookup)
Output: ccn_data/sensitivity/smax_sensitivity.csv
        ccn_data/sensitivity/analysis3_summary.txt
"""

import time as _time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import erf

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
CSV_PATH    = ROOT / "ccn_data/merged_dataset.csv"
NC_PATH     = ROOT / "ccn_data/ccn_acsm_merged.nc"
ENA_ND_CSV  = ROOT / "ccn_data/final_analysis/ena_nd_propagation.csv"
OUT_DIR     = ROOT / "ccn_data/sensitivity"
OUT_CSV     = OUT_DIR / "smax_sensitivity.csv"
OUT_TXT     = OUT_DIR / "analysis3_summary.txt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants (verbatim from ccn_nd_error_propagation.py) ────────────────────
MW          = 0.018015
R           = 8.314
RHO_W       = 1000.0
SIGMA_MIN   = 1e-3
A_EFF_FLOOR = 0.50

# ── Analysis parameters ───────────────────────────────────────────────────────
SG_ENA      = 1.52          # ENA Apr-Jul SMPS median
DG_FALLBACK = 150.5e-9      # m — fallback if ENA csv absent
# Two κ-bias scenarios:
#   0.118 = irreducible (surfactant-attributable) residual — defensible headline
#   0.154 = full observed Apr-Jul median closure deficit    — upper bound
KAPPA_BIAS_LIST = [0.118, 0.154]
N_TOT       = 250.0         # cm⁻³
S_MAX_LIST  = [0.001, 0.002, 0.004]   # 0.1%, 0.2%, 0.4%
S_OBSERVED  = 0.0038        # ARM CCN median supersaturation (~0.38%) — observed regime
T_REF       = 288.15        # K

# ── Physics (verbatim from ccn_nd_error_propagation.py) ──────────────────────
def kohler_A(T: float) -> float:
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def get_activation_fraction_ideal(S: float, Dg: float, sigma_g: float,
                                   kappa: float, T: float) -> float:
    A = kohler_A(T)
    Dc = np.cbrt(4.0 * A**3 / (27.0 * kappa * S**2))
    ln_sg = np.log(sigma_g)
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg)))

# vectorised wrapper
def activation_fraction_vec(S: float, Dg: np.ndarray, sigma_g: np.ndarray,
                             kappa: np.ndarray, T: float) -> np.ndarray:
    A = kohler_A(T)
    Dc = np.cbrt(4.0 * A**3 / (27.0 * kappa * S**2))
    ln_sg = np.log(sigma_g)
    return np.clip(
        0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg))),
        0.0, 1.0
    )

# ── Load ENA observations ─────────────────────────────────────────────────────
t0 = _time.time()
print("=" * 70)
print("ANALYSIS 3 — S_max sensitivity table for N_d propagation")
print("=" * 70)

if CSV_PATH.exists():
    print(f"  Loading {CSV_PATH.name}")
    raw = pd.read_csv(CSV_PATH, parse_dates=["time"])
    raw = raw.rename(columns={"time": "timestamp"})
else:
    print(f"  WARNING: {CSV_PATH.name} missing — falling back to {NC_PATH.name}")
    if not NC_PATH.exists():
        print("  FATAL: neither source file found. Aborting Analysis 3.")
        sys.exit(1)
    ds = xr.open_dataset(NC_PATH)
    raw = pd.DataFrame({
        "timestamp": pd.to_datetime(ds["time"].values, utc=True),
        "kappa":     ds["kappa"].values,
    })
    ds.close()

n_raw = len(raw)
print(f"  Loaded {n_raw:,} total records")

# ── Apr-Jul filter ────────────────────────────────────────────────────────────
ts = pd.to_datetime(raw["timestamp"], utc=True)
apr_jul = ts.dt.month.isin([4, 5, 6, 7])
raw = raw[apr_jul].copy()
print(f"  After Apr-Jul filter:          {len(raw):,}  (dropped {n_raw - len(raw):,})")

# ── Drop null κ ───────────────────────────────────────────────────────────────
before = len(raw)
raw = raw.dropna(subset=["kappa"])
print(f"  After dropping null kappa:     {len(raw):,}  (dropped {before - len(raw):,})")

# ── Physics guards ────────────────────────────────────────────────────────────
valid_k = (raw["kappa"].values > 0) & (raw["kappa"].values < 3.0)
before = len(raw)
raw = raw[valid_k].copy()
print(f"  After kappa physics guard:     {len(raw):,}  (dropped {before - len(raw):,})")

# ── Attach D_g from ena_nd_propagation.csv where available ───────────────────
DG_MEDIAN_USED = DG_FALLBACK
if ENA_ND_CSV.exists():
    ena_df = pd.read_csv(ENA_ND_CSV, parse_dates=["timestamp"])
    ena_df["timestamp"] = pd.to_datetime(ena_df["timestamp"], utc=True)

    # median of D_g column (stored in metres in that csv)
    dg_median_from_csv = float(ena_df["D_g"].median())
    DG_MEDIAN_USED = dg_median_from_csv
    print(f"  D_g median from ena_nd_propagation.csv: {DG_MEDIAN_USED*1e9:.1f} nm")

    # merge per-record D_g on nearest timestamp (within 30 min)
    raw["timestamp_utc"] = pd.to_datetime(raw["timestamp"], utc=True)
    ena_sub = ena_df[["timestamp", "D_g", "sigma_g"]].rename(
        columns={"timestamp": "timestamp_utc"}
    )
    raw = pd.merge_asof(
        raw.sort_values("timestamp_utc"),
        ena_sub.sort_values("timestamp_utc"),
        on="timestamp_utc",
        tolerance=pd.Timedelta("30min"),
        direction="nearest",
    )
    n_matched = raw["D_g"].notna().sum()
    print(f"  Per-record D_g matched:        {n_matched:,}  "
          f"(fallback to median for {len(raw)-n_matched:,})")
    raw["D_g"]    = raw["D_g"].fillna(DG_MEDIAN_USED)
    raw["sigma_g"] = raw["sigma_g"].fillna(SG_ENA)
else:
    print(f"  WARNING: {ENA_ND_CSV.name} missing — using D_g = {DG_FALLBACK*1e9:.1f} nm "
          f"and sigma_g = {SG_ENA} for all records")
    raw["D_g"]    = DG_FALLBACK
    raw["sigma_g"] = SG_ENA

n_valid = len(raw)
print(f"  n records entering propagation: {n_valid:,}")

kappa_true   = raw["kappa"].values.astype(float)
Dg_arr       = raw["D_g"].values.astype(float)
sg_arr       = raw["sigma_g"].values.astype(float)

# ── Run propagation at each (κ-bias, S_max) ──────────────────────────────────
# Headline metric is ABSOLUTE ΔN_d (cm⁻³); relative % is reported with median +
# IQR only.  The mean relative error is deliberately NOT used as a headline
# statistic: it is dominated by a small tail of near-zero-activation records
# (division by ≈0) and inflates to physically meaningless values (>300%).
results: list[dict] = []
all_rows: list[pd.DataFrame] = []

for kappa_bias in KAPPA_BIAS_LIST:
    kappa_biased = kappa_true + kappa_bias
    tag = "irreducible" if abs(kappa_bias - 0.118) < 1e-6 else "full deficit"
    print(f"\n  ── κ-bias = +{kappa_bias:.3f}  ({tag}) ──")

    for s_max in S_MAX_LIST:
        f_obs    = activation_fraction_vec(s_max, Dg_arr, sg_arr, kappa_true,   T_REF)
        f_biased = activation_fraction_vec(s_max, Dg_arr, sg_arr, kappa_biased, T_REF)

        Nd_obs    = f_obs    * N_TOT
        Nd_biased = f_biased * N_TOT
        dNd       = Nd_biased - Nd_obs

        # Filter: Nd_obs > 1 cm⁻³ to avoid division noise in the relative metric
        valid = Nd_obs > 1.0
        n_valid_s = int(valid.sum())

        rel_err = (dNd[valid] / Nd_obs[valid]) * 100.0

        # absolute ΔN_d statistics (headline)
        dNd_med = float(np.median(dNd[valid]))
        dNd_q25 = float(np.percentile(dNd[valid], 25))
        dNd_q75 = float(np.percentile(dNd[valid], 75))
        Nd_obs_med = float(np.median(Nd_obs[valid]))
        # relative statistics (median + IQR; mean retained for transparency only)
        median_re = float(np.median(rel_err))
        q25_re    = float(np.percentile(rel_err, 25))
        q75_re    = float(np.percentile(rel_err, 75))
        mean_re   = float(np.mean(rel_err))

        print(f"    S_max={s_max*100:4.1f}%  n={n_valid_s:5,}  "
              f"Nd_obs(med)={Nd_obs_med:6.1f}  "
              f"ΔNd(med)={dNd_med:+6.1f} cm⁻³ [{dNd_q25:+.1f},{dNd_q75:+.1f}]  "
              f"rel(med)={median_re:+6.1f}%  (mean={mean_re:+.0f}%, artifact)")

        results.append({
            "kappa_bias":    kappa_bias,
            "tag":           tag,
            "S_max_pct":     s_max * 100,
            "n":             n_valid_s,
            "Nd_obs_med":    Nd_obs_med,
            "dNd_med":       dNd_med,
            "dNd_q25":       dNd_q25,
            "dNd_q75":       dNd_q75,
            "median_rel_err": median_re,
            "q25_rel_err":   q25_re,
            "q75_rel_err":   q75_re,
            "mean_rel_err":  mean_re,
        })

        ts_valid = raw["timestamp_utc"].values[valid] if "timestamp_utc" in raw.columns \
                   else raw["timestamp"].values[valid]
        df_s = pd.DataFrame({
            "timestamp":      ts_valid,
            "kappa_bias":     kappa_bias,
            "S_max_pct":      s_max * 100,
            "kappa_true":     kappa_true[valid],
            "kappa_biased":   kappa_biased[valid],
            "Dg_m":           Dg_arr[valid],
            "sigma_g":        sg_arr[valid],
            "f_obs":          f_obs[valid],
            "f_biased":       f_biased[valid],
            "Nd_obs":         Nd_obs[valid],
            "Nd_biased":      Nd_biased[valid],
            "dNd_cm3":        dNd[valid],
            "rel_error_pct":  rel_err,
        })
        all_rows.append(df_s)

# ── Formatted table (absolute ΔN_d headline) ─────────────────────────────────
def _table(res_subset, title):
    lines = [
        title,
        "S_max (%) |   n   | Nd_obs med | median ΔNd (cm⁻³)  | median ΔNd/Nd",
        "----------|-------|------------|--------------------|--------------",
    ]
    for r in res_subset:
        lines.append(
            f"  {r['S_max_pct']:4.1f} %  | {r['n']:5,} | {r['Nd_obs_med']:9.1f}  | "
            f"{r['dNd_med']:+6.1f} [{r['dNd_q25']:+.0f}, {r['dNd_q75']:+.0f}] | "
            f"{r['median_rel_err']:+8.1f} %"
        )
    return "\n".join(lines)

res_irr  = [r for r in results if r["tag"] == "irreducible"]
res_full = [r for r in results if r["tag"] == "full deficit"]

print()
print(_table(res_irr,  "  IRREDUCIBLE (κ-bias +0.118) — defensible headline:"))
print()
print(_table(res_full, "  FULL DEFICIT (κ-bias +0.154) — upper bound:"))

# ── §5 sentence (irreducible scenario, observed-regime headline) ─────────────
def _get(res, s_pct):
    return next(r for r in res if abs(r["S_max_pct"] - s_pct) < 1e-6)

irr_02, irr_04, irr_01 = _get(res_irr, 0.2), _get(res_irr, 0.4), _get(res_irr, 0.1)
full_02, full_04        = _get(res_full, 0.2), _get(res_full, 0.4)

para = (
    f"Propagating the irreducible, surfactant-attributable closure deficit "
    f"(\\delta\\kappa = +0.118) through Kohler activation, the median cloud "
    f"droplet number is overestimated by {irr_04['dNd_med']:+.0f} cm$^{{-3}}$ "
    f"({irr_04['median_rel_err']:+.0f}\\%) at S = 0.4\\% and "
    f"{irr_02['dNd_med']:+.0f} cm$^{{-3}}$ ({irr_02['median_rel_err']:+.0f}\\%) "
    f"at S = 0.2\\%, spanning the supersaturation range sampled by the ARM CCN "
    f"counter (median S \\approx 0.38\\%). The bias grows toward lower "
    f"supersaturation, reaching a median {irr_01['dNd_med']:+.0f} cm$^{{-3}}$ "
    f"({irr_01['median_rel_err']:+.0f}\\%) when extrapolated to S = 0.1\\% "
    f"(weak marine-stratocumulus updrafts), where the critical diameter exceeds "
    f"the accumulation-mode median and activation occupies the upper tail of the "
    f"size distribution, so a fixed \\kappa bias rescales a small activated "
    f"fraction by a large multiple of itself (the inverse-Mills ratio of the "
    f"lognormal). Adopting the full observed deficit (\\delta\\kappa = +0.154) "
    f"raises these estimates to {full_04['dNd_med']:+.0f} and "
    f"{full_02['dNd_med']:+.0f} cm$^{{-3}}$ respectively (upper bound). "
    f"We report medians throughout: the mean relative error is dominated by a "
    f"small tail of near-zero-activation records and is not a meaningful "
    f"summary statistic."
)
print(f"\n  §5 sentence:")
print(f"  {para}")

# ── Save CSV ──────────────────────────────────────────────────────────────────
df_all = pd.concat(all_rows, ignore_index=True)
df_all.to_csv(OUT_CSV, index=False)
print(f"\n  Saved {len(df_all):,} rows to {OUT_CSV.relative_to(ROOT)}")

# ── Save text summary ─────────────────────────────────────────────────────────
summary = f"""ANALYSIS 3 — S_max SENSITIVITY TABLE FOR N_d PROPAGATION
==========================================================
Data source:      {NC_PATH.name}  (merged_dataset.csv absent)
D_g source:       {ENA_ND_CSV.name if ENA_ND_CSV.exists() else 'fallback median'}
n raw records:    {n_raw:,}
n Apr-Jul valid:  {n_valid:,}
kappa_bias:       +0.118 (irreducible, surfactant-attributable) and +0.154 (full deficit)
sigma_g:          {SG_ENA}  (ENA Apr-Jul SMPS median)
T_ref:            {T_REF} K
N_tot:            {N_TOT} cm-3

{_table(res_irr,  "IRREDUCIBLE (kappa-bias +0.118) -- defensible headline:")}

{_table(res_full, "FULL DEFICIT (kappa-bias +0.154) -- upper bound:")}

NOTE: Headline metric is absolute dNd (cm-3), median [IQR]. Relative % is
median only. Mean relative error is NOT reported as a headline -- it is
dominated by a small tail of near-zero-activation records (division by ~0)
and inflates to physically meaningless values.

S=0.1% is an EXTRAPOLATION below the ARM CCN measurement regime (median
S ~ 0.38%); it represents weak marine-stratocumulus updrafts and is the
upper-bound (largest-effect) end of the supersaturation range.

§5 manuscript sentence:
{para}
"""

OUT_TXT.write_text(summary, encoding="utf-8")
print(f"  Saved summary to {OUT_TXT.relative_to(ROOT)}")

elapsed = _time.time() - t0
print(f"\n  ANALYSIS 3 COMPLETE  |  wall time {elapsed:.1f}s")
