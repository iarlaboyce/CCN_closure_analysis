"""
ccn_smps_dg.py

Fit lognormal to the accumulation mode (80-400 nm) of SMPS dN/dlogDp
for each timestep. Extract D_g and sigma_g.

Reports:
  - Fraction of fits that converged
  - Median D_g and 10th-90th percentile range (all records)
  - Same restricted to Apr-Jul
"""

from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import netcdf_file
from scipy.optimize import curve_fit

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = Path(__file__).parent.parent / "ccn_data" / "enaaosccnsmpskappaC1.c1"

# ---------------------------------------------------------------------------
# Lognormal model
# ---------------------------------------------------------------------------
def lognormal(d: np.ndarray, N: float, D_g: float, sigma_g: float) -> np.ndarray:
    """
    Lognormal number size distribution: dN/dlogDp.
    N     : total number concentration (cm-3)
    D_g   : geometric mean diameter (nm)
    sigma_g: geometric standard deviation (dimensionless, > 1)
    """
    log_term = np.log(d / D_g) / np.log(sigma_g)
    return (N / (np.sqrt(2 * np.pi) * np.log(sigma_g))) * np.exp(-0.5 * log_term**2)


# ---------------------------------------------------------------------------
# Single-timestep fit
# ---------------------------------------------------------------------------
def fit_accumulation_mode(
    dN_dlogDp: np.ndarray,   # shape (192,)
    diameter_nm: np.ndarray, # shape (192,)
    d_min: float = 80.0,
    d_max: float = 400.0,
) -> tuple[float, float]:
    """
    Fit lognormal to accumulation mode (80-400 nm window).
    Returns (D_g_nm, sigma_g). Returns (np.nan, np.nan) on failure.
    """
    mask = (diameter_nm >= d_min) & (diameter_nm <= d_max) & (dN_dlogDp > 0)
    if mask.sum() < 5:
        return np.nan, np.nan

    d_fit  = diameter_nm[mask]
    dn_fit = dN_dlogDp[mask]

    # Initial guesses: N from sum*dlogD, D_g at peak, sigma_g = 1.5
    peak_idx = np.argmax(dn_fit)
    N0    = np.trapezoid(dn_fit, np.log10(d_fit))
    D_g0  = d_fit[peak_idx]
    sg0   = 1.5

    try:
        popt, _ = curve_fit(
            lognormal, d_fit, dn_fit,
            p0=[N0, D_g0, sg0],
            bounds=([0, d_min, 1.01], [1e6, d_max, 4.0]),
            maxfev=5000,
        )
        N_fit, D_g_fit, sigma_g_fit = popt
        # Sanity: D_g must be within window, sigma_g physically reasonable
        if not (d_min <= D_g_fit <= d_max) or not (1.01 <= sigma_g_fit <= 4.0):
            return np.nan, np.nan
        return float(D_g_fit), float(sigma_g_fit)
    except (RuntimeError, ValueError):
        return np.nan, np.nan


# ---------------------------------------------------------------------------
# Load all SMPS files and decode timestamps
# ---------------------------------------------------------------------------
def load_smps_files(data_dir: Path) -> pd.DataFrame:
    """
    Load all SMPS netCDF files, apply QC mask, fit lognormal per timestep.
    Returns DataFrame with columns: D_g, sigma_g, converged.
    Index: DatetimeIndex (UTC).
    """
    files = sorted(data_dir.glob("*.nc"))
    print(f"Found {len(files)} SMPS files")

    records: list[dict] = []

    for fpath in files:
        f = netcdf_file(str(fpath), "r", mmap=False)

        # Decode timestamps (same ARM encoding as ACSM)
        base  = int(f.variables["base_time"].data)
        t_off = np.array(f.variables["time_offset"].data)
        times = pd.to_datetime(base + t_off, unit="s", utc=True)

        diam   = np.array(f.variables["diameter_mobility"].data)   # (192,)
        dn_raw = np.array(f.variables["dN_dlogDp"].data)           # (n_t, 192)
        qc     = np.array(f.variables["qc_dN_dlogDp"].data)        # (n_t, 192)

        # Mask fill values and bad QC (bit-0 = 1 means indeterminate/bad in this product)
        dn = dn_raw.copy().astype(float)
        dn[dn == -9999.0]      = np.nan
        dn[(qc & 1) != 0]      = np.nan   # bit-0 set = indeterminate/bad in this product

        f.close()

        for i, t in enumerate(times):
            row = dn[i]
            # Require at least some valid data in the accumulation window
            acc_mask = (diam >= 80) & (diam <= 400)
            valid_acc = np.sum(~np.isnan(row[acc_mask]) & (row[acc_mask] > 0))
            if valid_acc < 5:
                records.append(dict(time=t, D_g=np.nan, sigma_g=np.nan,
                                    converged=False))
                continue

            # Replace NaN with 0 for fitting (masked already excluded)
            row_fit = np.where(np.isnan(row), 0.0, row)
            D_g, sg = fit_accumulation_mode(row_fit, diam)
            records.append(dict(time=t, D_g=D_g, sigma_g=sg,
                                converged=not np.isnan(D_g)))

    df = pd.DataFrame(records).set_index("time")
    df.index = df.index.tz_localize(None)   # strip UTC for consistency
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df = load_smps_files(DATA_DIR)
    total = len(df)

    print(f"\nTotal timesteps processed : {total:,}")

    # --- All records ---
    conv = df[df["converged"]]
    frac_conv = len(conv) / total
    print(f"Converged fits            : {len(conv):,} / {total:,}  ({frac_conv:.1%})")
    print(f"\nD_g statistics (all records, converged only):")
    print(f"  median     : {conv['D_g'].median():.1f} nm")
    print(f"  10th pct   : {conv['D_g'].quantile(0.10):.1f} nm")
    print(f"  90th pct   : {conv['D_g'].quantile(0.90):.1f} nm")
    print(f"  mean       : {conv['D_g'].mean():.1f} nm")
    print(f"  std        : {conv['D_g'].std():.1f} nm")
    print(f"  sigma_g median : {conv['sigma_g'].median():.3f}")

    # --- Apr-Jul only ---
    df["month"] = df.index.month
    apj = df[df["month"].isin([4, 5, 6, 7])]
    apj_conv = apj[apj["converged"]]
    frac_apj = len(apj_conv) / len(apj) if len(apj) else 0.0

    print(f"\nApr-Jul subset:")
    print(f"  total timesteps  : {len(apj):,}")
    print(f"  converged fits   : {len(apj_conv):,}  ({frac_apj:.1%})")
    print(f"  D_g median       : {apj_conv['D_g'].median():.1f} nm")
    print(f"  D_g 10th pct     : {apj_conv['D_g'].quantile(0.10):.1f} nm")
    print(f"  D_g 90th pct     : {apj_conv['D_g'].quantile(0.90):.1f} nm")
    print(f"  sigma_g median   : {apj_conv['sigma_g'].median():.3f}")

    # --- Monthly breakdown ---
    print(f"\nMonthly D_g breakdown (converged fits):")
    MONTH_NAMES = {4:"Apr", 5:"May", 6:"Jun", 7:"Jul",
                   8:"Aug", 9:"Sep", 10:"Oct", 11:"Nov", 12:"Dec",
                   1:"Jan", 2:"Feb", 3:"Mar"}
    print(f"  {'Month':<6} {'n':>6}  {'med D_g':>8}  {'p10':>6}  {'p90':>6}  {'med sg':>7}")
    print(f"  {'-'*6}  {'-'*6}  {'-'*8}  {'-'*6}  {'-'*6}  {'-'*7}")
    for m in sorted(df["month"].unique()):
        sub = df[(df["month"] == m) & df["converged"]]
        if len(sub) == 0:
            continue
        print(f"  {MONTH_NAMES.get(m, str(m)):<6} {len(sub):>6,}  "
              f"{sub['D_g'].median():>8.1f}  "
              f"{sub['D_g'].quantile(0.10):>6.1f}  "
              f"{sub['D_g'].quantile(0.90):>6.1f}  "
              f"{sub['sigma_g'].median():>7.3f}")
