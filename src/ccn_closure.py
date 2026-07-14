"""
ccn_closure.py -- κ closure residual analysis for ARM ENA merged dataset.

Steps:
  1. Volume fractions from ACSM mass concentrations
  2. κ_predicted via volume mixing rule
  3. Closure residual δκ = κ_obs − κ_pred
  4. Correlation / KDE / monthly / chemistry-split figures
  5. Summary table

Built incrementally; each step function is self-contained.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import scipy.stats as stats
import xarray as xr

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "ccn_data"
MERGED_NC = DATA_DIR / "ccn_acsm_merged.nc"
OUT_DIR = DATA_DIR / "closure"

# ---------------------------------------------------------------------------
# Physical constants -- densities (g cm⁻³) and κ values
# ---------------------------------------------------------------------------
# SO4: assumes fully neutralised ammonium sulfate (NH4)2SO4.
# Ammonium is 100% missing at ENA, so neutralisation state cannot be verified.
# This is the standard ENA assumption; flag if ammonium ever becomes available.
RHO_SO4, KAPPA_SO4 = 1.70, 0.61
RHO_ORG, KAPPA_ORG = 1.35, 0.10   # marine SOA literature mid-range
RHO_NO3, KAPPA_NO3 = 1.73, 0.67
RHO_CL,  KAPPA_CL  = 1.52, 1.28   # NaCl proxy for sea-salt chloride

# ---------------------------------------------------------------------------
# Plot style -- match ccn_eda_figures.py
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "figure.dpi": 150,
})

MONTH_COLORS = {
    4: "tab:blue",
    5: "tab:cyan",
    6: "tab:green",
    7: "tab:orange",
    8: "tab:red",
    9: "tab:purple",
}
MONTH_NAMES = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}


# ---------------------------------------------------------------------------
# Data loader
# ---------------------------------------------------------------------------
def load_merged(path: Path = MERGED_NC) -> pd.DataFrame:
    """Load ccn_acsm_merged.nc and return as a flat DataFrame with a DatetimeIndex."""
    ds = xr.open_dataset(path)
    df = ds.to_dataframe()
    ds.close()
    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    print(f"Loaded {len(df):,} records from {path.name}")
    return df


# ---------------------------------------------------------------------------
# Step 1 -- Volume fractions
# ---------------------------------------------------------------------------
def compute_volume_fractions(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert ACSM mass concentrations to volume concentrations (cm³ m⁻³) and
    compute volume fractions.

    Requires both sulfate_CDCE and total_organics_CDCE to be non-null.
    Nitrate and chloride are optional; partial_chemistry=True where either is NaN.

    Returns df with added columns:
        V_sulfate, V_organics, V_nitrate, V_chloride,
        V_total, partial_chemistry
    """
    n_in = len(df)

    # Require sulfate + organics
    mask_required = df["sulfate_CDCE"].notna() & df["total_organics_CDCE"].notna()
    df = df[mask_required].copy()
    print(f"Step 1 | dropped {n_in - len(df):,} rows missing sulfate or organics "
          f"-> {len(df):,} remaining")

    # Volume conversion: M [µg m⁻³] / (ρ [g cm⁻³] × 1e6) = V [cm³ m⁻³]
    df["V_sulfate"]  = df["sulfate_CDCE"]        / (RHO_SO4 * 1e6)
    df["V_organics"] = df["total_organics_CDCE"] / (RHO_ORG * 1e6)

    # Optional species -- fill NaN with 0 for summation, flag partial records
    no3_present = df["nitrate_CDCE"].notna()
    cl_present  = df["chloride_CDCE"].notna()
    df["partial_chemistry"] = ~(no3_present & cl_present)

    df["V_nitrate"]  = df["nitrate_CDCE"].fillna(0.0)  / (RHO_NO3 * 1e6)
    df["V_chloride"] = df["chloride_CDCE"].fillna(0.0) / (RHO_CL  * 1e6)

    df["V_total"] = df["V_sulfate"] + df["V_organics"] + df["V_nitrate"] + df["V_chloride"]

    n_partial = df["partial_chemistry"].sum()
    print(f"Step 1 | partial_chemistry (missing NO3 or Cl): {n_partial:,} "
          f"({100*n_partial/len(df):.1f}%)")

    return df


# ---------------------------------------------------------------------------
# Step 2 -- kappa_predicted via volume mixing rule
# ---------------------------------------------------------------------------
def compute_kappa_predicted(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute kappa_predicted = sum(f_i * kappa_i) where f_i = V_i / V_total.

    Drops rows where V_total <= 0 or kappa is null.
    Logs n dropped at each filter stage.
    """
    n_in = len(df)

    # Guard: V_total > 0 (should always be true after Step 1, but be explicit)
    df = df[df["V_total"] > 0].copy()
    n_after_vtotal = len(df)
    if n_in - n_after_vtotal:
        print(f"Step 2 | dropped {n_in - n_after_vtotal:,} rows with V_total <= 0")

    # Drop rows without observed kappa
    df = df[df["kappa"].notna()].copy()
    print(f"Step 2 | dropped {n_after_vtotal - len(df):,} rows with null kappa "
          f"-> {len(df):,} remaining")

    # Volume mixing rule
    df["kappa_predicted"] = (
        (df["V_sulfate"]  * KAPPA_SO4 +
         df["V_organics"] * KAPPA_ORG +
         df["V_nitrate"]  * KAPPA_NO3 +
         df["V_chloride"] * KAPPA_CL)
        / df["V_total"]
    )

    return df


# ---------------------------------------------------------------------------
# Step 3 -- Closure residual
# ---------------------------------------------------------------------------
def compute_closure_residual(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute delta_kappa = kappa_obs - kappa_predicted.

    Positive: obs higher than predicted (unresolved hygroscopic mass).
    Negative: obs lower than predicted (consistent with surfactant suppression).
    """
    df = df.copy()
    df["delta_kappa"] = df["kappa"] - df["kappa_predicted"]
    return df


# ---------------------------------------------------------------------------
# Step 4 helpers
# ---------------------------------------------------------------------------
def bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    stat_fn: callable,
    n: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Return (lower, upper) 95% bootstrap CI for stat_fn(x, y)."""
    vals = np.empty(n)
    idx = np.arange(len(x))
    for i in range(n):
        s = rng.choice(idx, size=len(idx), replace=True)
        vals[i] = stat_fn(x[s], y[s])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ---------------------------------------------------------------------------
# Step 4a -- Scatter: delta_kappa vs organics
# ---------------------------------------------------------------------------
def plot_closure_scatter(df: pd.DataFrame, out_dir: Path) -> dict:
    """
    Scatter delta_kappa vs total_organics_CDCE, coloured by month.
    Reports Pearson r and Spearman rho with 95% bootstrap CIs.
    Saves closure_scatter.pdf.
    Returns dict of statistics.
    """
    x = df["total_organics_CDCE"].values
    y = df["delta_kappa"].values
    months = df.index.month

    rng = np.random.default_rng(42)

    r_pearson, p_pearson   = stats.pearsonr(x, y)
    rho_spearman, p_spear  = stats.spearmanr(x, y)

    r_lo,   r_hi   = bootstrap_ci(x, y, lambda a, b: stats.pearsonr(a, b)[0],  1000, rng)
    rho_lo, rho_hi = bootstrap_ci(x, y, lambda a, b: stats.spearmanr(a, b)[0], 1000, rng)

    # OLS regression line
    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)

    fig, ax = plt.subplots(figsize=(7, 5))
    for m, color in MONTH_COLORS.items():
        mask = months == m
        ax.scatter(x[mask], y[mask], c=color, s=6, alpha=0.4,
                   label=MONTH_NAMES[m], rasterized=True)

    ax.plot(x_line, slope * x_line + intercept, "k-", lw=1.2, label="OLS fit")
    ax.axhline(0, color="0.5", lw=0.8, ls="--")

    stats_text = (
        f"r = {r_pearson:.3f} [{r_lo:.3f}, {r_hi:.3f}]\n"
        f"$\\rho$ = {rho_spearman:.3f} [{rho_lo:.3f}, {rho_hi:.3f}]\n"
        f"n = {len(x):,}"
    )
    ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax.set_xlabel("Organic mass concentration ($\\mu$g m$^{-3}$)")
    ax.set_ylabel("$\\Delta\\kappa$ = $\\kappa_{obs}$ $-$ $\\kappa_{pred}$")
    ax.set_title("$\\kappa$ closure residual vs organic loading")
    ax.legend(fontsize=7, ncol=3, loc="lower right")
    fig.tight_layout()
    fig.savefig(out_dir / "closure_scatter.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"4a | r={r_pearson:.3f} (95% CI [{r_lo:.3f}, {r_hi:.3f}])  "
          f"rho={rho_spearman:.3f} (95% CI [{rho_lo:.3f}, {rho_hi:.3f}])  n={len(x):,}")

    return dict(r_pearson=r_pearson, r_lo=r_lo, r_hi=r_hi,
                rho_spearman=rho_spearman, rho_lo=rho_lo, rho_hi=rho_hi,
                n=len(x), slope=slope, intercept=intercept)


# ---------------------------------------------------------------------------
# Step 4b -- KDE by organic quartile group
# ---------------------------------------------------------------------------
def plot_kde_groups(df: pd.DataFrame, out_dir: Path) -> dict:
    """
    KDE of delta_kappa for organic-high (>75th pct) and organic-low (<25th pct).
    Reports median difference and Mann-Whitney U p-value.
    Saves closure_kde_groups.pdf.
    """
    q25 = df["total_organics_CDCE"].quantile(0.25)
    q75 = df["total_organics_CDCE"].quantile(0.75)

    low_grp  = df.loc[df["total_organics_CDCE"] <  q25, "delta_kappa"].dropna()
    high_grp = df.loc[df["total_organics_CDCE"] >  q75, "delta_kappa"].dropna()

    mw_stat, mw_p = stats.mannwhitneyu(high_grp, low_grp, alternative="two-sided")
    med_diff = high_grp.median() - low_grp.median()

    # KDE
    dk_range = np.linspace(
        min(low_grp.min(), high_grp.min()) - 0.05,
        max(low_grp.max(), high_grp.max()) + 0.05,
        500,
    )
    kde_low  = stats.gaussian_kde(low_grp,  bw_method="scott")(dk_range)
    kde_high = stats.gaussian_kde(high_grp, bw_method="scott")(dk_range)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(dk_range, kde_low,  color="tab:blue",   lw=1.5,
            label=f"Low organics (<{q25:.2f} $\\mu$g m$^{{-3}}$, n={len(low_grp):,})")
    ax.plot(dk_range, kde_high, color="tab:orange",  lw=1.5,
            label=f"High organics (>{q75:.2f} $\\mu$g m$^{{-3}}$, n={len(high_grp):,})")
    ax.axvline(low_grp.median(),  color="tab:blue",  ls="--", lw=1.0,
               label=f"Median low = {low_grp.median():.3f}")
    ax.axvline(high_grp.median(), color="tab:orange", ls="--", lw=1.0,
               label=f"Median high = {high_grp.median():.3f}")
    ax.axvline(0, color="0.5", lw=0.8, ls=":")

    stats_text = (
        f"Median diff = {med_diff:.3f}\n"
        f"MWU p = {mw_p:.2e}"
    )
    ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax.set_xlabel("$\\Delta\\kappa$")
    ax.set_ylabel("Density")
    ax.set_title("$\\Delta\\kappa$ distribution by organic loading group")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "closure_kde_groups.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"4b | n_low={len(low_grp):,}  n_high={len(high_grp):,}  "
          f"med_low={low_grp.median():.3f}  med_high={high_grp.median():.3f}  "
          f"med_diff={med_diff:.3f}  MWU_p={mw_p:.2e}")

    return dict(n_low=len(low_grp), n_high=len(high_grp),
                median_low=low_grp.median(), median_high=high_grp.median(),
                median_diff=med_diff, mannwhitney_p=mw_p)


# ---------------------------------------------------------------------------
# Step 4c -- Monthly box plots
# ---------------------------------------------------------------------------
def plot_monthly_boxplots(df: pd.DataFrame, out_dir: Path) -> None:
    """Monthly box plots of delta_kappa. Saves closure_monthly.pdf."""
    df = df.copy()
    df["month"] = df.index.month
    months_present = sorted(df["month"].unique())

    groups = [df.loc[df["month"] == m, "delta_kappa"].dropna().values
              for m in months_present]
    labels = [f"{MONTH_NAMES[m]}\n(n={len(g):,})" for m, g in zip(months_present, groups)]
    colors = [MONTH_COLORS[m] for m in months_present]

    fig, ax = plt.subplots(figsize=(8, 4))
    bp = ax.boxplot(groups, patch_artist=True, notch=False,
                    medianprops=dict(color="black", lw=1.5),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                    flierprops=dict(marker=".", ms=2, alpha=0.3))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax.axhline(0, color="0.5", lw=0.8, ls="--")
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_xlabel("Month")
    ax.set_ylabel("$\\Delta\\kappa$")
    ax.set_title("Monthly $\\kappa$ closure residual -- ARM ENA 2023")
    fig.tight_layout()
    fig.savefig(out_dir / "closure_monthly.pdf", bbox_inches="tight")
    plt.close(fig)

    print("4c | Monthly medians:")
    for m, g in zip(months_present, groups):
        print(f"     {MONTH_NAMES[m]}: median={np.median(g):.3f}  n={len(g):,}")


# ---------------------------------------------------------------------------
# Step 4d -- Chemistry split scatter
# ---------------------------------------------------------------------------
def plot_chemistry_split_scatter(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Repeat scatter + correlations for complete vs partial chemistry subsets.
    Flags if |r_complete - r_partial| > 0.1.
    Saves closure_scatter.pdf (already saved in 4a; this prints stats only,
    with a two-panel figure saved as closure_chemistry_split.pdf).
    """
    for label, subset in [("complete", df[~df["partial_chemistry"]]),
                           ("partial",  df[df["partial_chemistry"]])]:
        if len(subset) < 10:
            print(f"4d | {label}: too few records ({len(subset)}) -- skipping")
            continue
        x = subset["total_organics_CDCE"].values
        y = subset["delta_kappa"].values
        r, _   = stats.pearsonr(x, y)
        rho, _ = stats.spearmanr(x, y)
        print(f"4d | {label:8s}: n={len(subset):,}  r={r:.3f}  rho={rho:.3f}  "
              f"mean_organics={x.mean():.3f}")

    r_comp,  _ = stats.pearsonr(
        df.loc[~df["partial_chemistry"], "total_organics_CDCE"].values,
        df.loc[~df["partial_chemistry"], "delta_kappa"].values,
    )
    r_part,  _ = stats.pearsonr(
        df.loc[df["partial_chemistry"], "total_organics_CDCE"].values,
        df.loc[df["partial_chemistry"], "delta_kappa"].values,
    )
    if abs(r_comp - r_part) > 0.1:
        print(f"4d | WARNING: |r_complete - r_partial| = {abs(r_comp - r_part):.3f} > 0.1 "
              f"-- missingness may be confounding the result")
    else:
        print(f"4d | |r_complete - r_partial| = {abs(r_comp - r_part):.3f} <= 0.1 -- OK")

    # Two-panel figure
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    xlim = (0, df["total_organics_CDCE"].quantile(0.99))

    for ax, (label, subset) in zip(axes, [
        ("Complete chemistry", df[~df["partial_chemistry"]]),
        ("Partial chemistry",  df[df["partial_chemistry"]]),
    ]):
        x = subset["total_organics_CDCE"].values
        y = subset["delta_kappa"].values
        r, _   = stats.pearsonr(x, y)
        rho, _ = stats.spearmanr(x, y)
        slope, intercept = np.polyfit(x, y, 1)
        x_line = np.linspace(xlim[0], xlim[1], 200)

        ax.scatter(x, y, s=5, alpha=0.3, color="tab:gray", rasterized=True)
        ax.plot(x_line, slope * x_line + intercept, "k-", lw=1.2)
        ax.axhline(0, color="0.5", lw=0.8, ls="--")
        ax.set_xlim(xlim)
        ax.set_xlabel("Organic mass ($\\mu$g m$^{-3}$)")
        ax.set_ylabel("$\\Delta\\kappa$")
        ax.set_title(f"{label} (n={len(subset):,})")
        ax.text(0.97, 0.97, f"r = {r:.3f}\n$\\rho$ = {rho:.3f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=8,
                bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    fig.suptitle("$\\kappa$ closure: complete vs partial chemistry records", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "closure_chemistry_split.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Step 5 -- Summary table
# ---------------------------------------------------------------------------
def print_summary(df: pd.DataFrame, stats_4a: dict, stats_4b: dict) -> None:
    """Print a concise summary table of all closure analysis findings."""
    sep = "-" * 72

    def _corr_stats(sub: pd.DataFrame) -> dict:
        x = sub["total_organics_CDCE"].values
        y = sub["delta_kappa"].values
        r, _   = stats.pearsonr(x, y)
        rho, _ = stats.spearmanr(x, y)
        return dict(n=len(sub), r=r, rho=rho,
                    med_dk=sub["delta_kappa"].median(),
                    frac_neg=(y < 0).mean())

    s_all  = _corr_stats(df)
    s_comp = _corr_stats(df[~df["partial_chemistry"]])
    s_part = _corr_stats(df[df["partial_chemistry"]])

    med_high = stats_4b["median_high"]
    med_low  = stats_4b["median_low"]
    mwu_p    = stats_4b["mannwhitney_p"]

    dk = df["delta_kappa"]

    print("\n" + sep)
    print("  KAPPA CLOSURE RESIDUAL -- ARM ENA Apr-Sep 2023")
    print(sep)

    # -- delta_kappa distribution --
    print(f"\n  {'Statistic':<35} {'Value':>10}")
    print(f"  {'-'*35}  {'-'*10}")
    print(f"  {'n records':<35} {s_all['n']:>10,}")
    print(f"  {'mean delta_kappa':<35} {dk.mean():>10.3f}")
    print(f"  {'median delta_kappa':<35} {dk.median():>10.3f}")
    print(f"  {'std delta_kappa':<35} {dk.std():>10.3f}")
    print(f"  {'fraction < 0':<35} {(dk < 0).mean():>10.3f}")

    # -- organics correlation --
    print(f"\n  {'Correlation (delta_kappa vs organics)':<35} {'r':>6}  {'rho':>6}  {'95% CI (r)':>18}")
    print(f"  {'-'*35}  {'-'*6}  {'-'*6}  {'-'*18}")
    print(f"  {'All records':<35} {s_all['r']:>6.3f}  {s_all['rho']:>6.3f}"
          f"  [{stats_4a['r_lo']:.3f}, {stats_4a['r_hi']:.3f}]")
    print(f"  {'Complete chemistry (n=967)':<35} {s_comp['r']:>6.3f}  {s_comp['rho']:>6.3f}")
    print(f"  {'Partial chemistry  (n=1829)':<35} {s_part['r']:>6.3f}  {s_part['rho']:>6.3f}")

    # -- organic quartile groups --
    print(f"\n  {'Organic group':<35} {'median dk':>10}  {'n':>6}")
    print(f"  {'-'*35}  {'-'*10}  {'-'*6}")
    print(f"  {'High organics (>75th pct)':<35} {med_high:>10.3f}  {stats_4b['n_high']:>6,}")
    print(f"  {'Low  organics (<25th pct)':<35} {med_low:>10.3f}  {stats_4b['n_low']:>6,}")
    print(f"  {'Median difference (high - low)':<35} {med_high - med_low:>10.3f}")
    print(f"  {'Mann-Whitney U p-value':<35} {mwu_p:>10.2e}")

    # -- monthly medians --
    df2 = df.copy()
    df2["month"] = df2.index.month
    print(f"\n  {'Month':<10} {'median dk':>10}  {'n':>6}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*6}")
    for m in sorted(df2["month"].unique()):
        g = df2.loc[df2["month"] == m, "delta_kappa"].dropna()
        print(f"  {MONTH_NAMES[m]:<10} {g.median():>10.3f}  {len(g):>6,}")

    print("\n" + sep)



# ---------------------------------------------------------------------------
# Diagnostic A -- kappa_org sensitivity sweep
# ---------------------------------------------------------------------------
def diag_kappa_org_sensitivity(df_vol_kappa: pd.DataFrame, out_dir: Path) -> None:
    """
    Sweep kappa_org from 0.05 to 0.15. For each value recompute kappa_predicted,
    delta_kappa, and report: median delta_kappa, fraction < 0, and Pearson r
    with organics. Also find the kappa_org that minimises |median delta_kappa|
    (i.e. achieves the best closure).

    Saves closure_kappa_org_sensitivity.pdf.
    """
    sweep = np.arange(0.05, 0.155, 0.01)
    results = []

    for k_org in sweep:
        kp = (
            (df_vol_kappa["V_sulfate"]  * KAPPA_SO4 +
             df_vol_kappa["V_organics"] * k_org      +
             df_vol_kappa["V_nitrate"]  * KAPPA_NO3  +
             df_vol_kappa["V_chloride"] * KAPPA_CL)
            / df_vol_kappa["V_total"]
        )
        dk = df_vol_kappa["kappa"] - kp
        r, _ = stats.pearsonr(df_vol_kappa["total_organics_CDCE"].values, dk.values)
        results.append(dict(
            kappa_org=k_org,
            median_dk=dk.median(),
            mean_dk=dk.mean(),
            frac_neg=(dk < 0).mean(),
            r_pearson=r,
        ))

    res = pd.DataFrame(results)
    best_idx = res["median_dk"].abs().idxmin()
    best_k   = res.loc[best_idx, "kappa_org"]

    sep = "-" * 68
    print("\n" + sep)
    print("  DIAGNOSTIC A -- kappa_org sensitivity sweep")
    print(sep)
    print(f"\n  {'kappa_org':>10}  {'median dk':>10}  {'mean dk':>8}  "
          f"{'frac<0':>7}  {'r(dk,org)':>10}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*7}  {'-'*10}")
    for _, row in res.iterrows():
        marker = " <-- best closure" if abs(row["kappa_org"] - best_k) < 1e-9 else ""
        print(f"  {row['kappa_org']:>10.2f}  {row['median_dk']:>10.3f}  "
              f"{row['mean_dk']:>8.3f}  {row['frac_neg']:>7.3f}  "
              f"{row['r_pearson']:>10.3f}{marker}")
    print(f"\n  Baseline (kappa_org=0.10):  "
          f"median dk = {res.loc[res['kappa_org'].round(2)==0.10, 'median_dk'].values[0]:.3f}")
    print(f"  Best closure at kappa_org = {best_k:.2f}:  "
          f"median dk = {res.loc[best_idx, 'median_dk']:.3f}")
    print(sep)

    # Figure: median delta_kappa and r vs kappa_org
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 5), sharex=True)

    ax1.plot(res["kappa_org"], res["median_dk"], "o-", color="tab:blue", lw=1.5, ms=4)
    ax1.axhline(0, color="0.5", lw=0.8, ls="--")
    ax1.axvline(best_k, color="tab:red", lw=0.8, ls=":", label=f"best closure ({best_k:.2f})")
    ax1.axvline(0.10,   color="0.4",     lw=0.8, ls=":", label="baseline (0.10)")
    ax1.set_ylabel("Median $\\Delta\\kappa$")
    ax1.legend(fontsize=7)

    ax2.plot(res["kappa_org"], res["r_pearson"], "s-", color="tab:orange", lw=1.5, ms=4)
    ax2.axhline(0, color="0.5", lw=0.8, ls="--")
    ax2.set_ylabel("Pearson r ($\\Delta\\kappa$ vs organics)")
    ax2.set_xlabel("$\\kappa_{org}$ assumption")

    fig.suptitle("$\\kappa_{org}$ sensitivity: effect on closure gap and correlation",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "closure_kappa_org_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Diagnostic B -- August reversal
# ---------------------------------------------------------------------------
def diag_august_reversal(df: pd.DataFrame) -> None:
    """
    Diagnose the Aug median delta_kappa = +0.231 (n=103).
    Reports: time coverage, kappa_obs distribution, kappa_predicted distribution,
    outlier contribution (IQR fences), and comparison with Jul.
    """
    df2 = df.copy()
    df2["month"] = df2.index.month

    sep = "-" * 68
    print("\n" + sep)
    print("  DIAGNOSTIC B -- August reversal (median dk = +0.231, n=103)")
    print(sep)

    for m, label in [(7, "July (reference)"), (8, "August (anomalous)"),
                     (9, "September")]:
        sub = df2[df2["month"] == m]
        dk  = sub["delta_kappa"].dropna()
        ko  = sub["kappa"].dropna()
        kp  = sub["kappa_predicted"].dropna()

        q1, q3 = dk.quantile(0.25), dk.quantile(0.75)
        iqr = q3 - q1
        n_outliers_hi = (dk > q3 + 1.5 * iqr).sum()
        n_outliers_lo = (dk < q1 - 1.5 * iqr).sum()

        # time coverage
        t_start = sub.index.min().strftime("%Y-%m-%d")
        t_end   = sub.index.max().strftime("%Y-%m-%d")

        print(f"\n  {label}")
        print(f"    n={len(sub):,}  period: {t_start} to {t_end}")
        print(f"    delta_kappa : median={dk.median():.3f}  mean={dk.mean():.3f}  "
              f"std={dk.std():.3f}  [Q1={q1:.3f}, Q3={q3:.3f}]")
        print(f"    kappa_obs   : median={ko.median():.3f}  mean={ko.mean():.3f}  "
              f"min={ko.min():.3f}  max={ko.max():.3f}")
        print(f"    kappa_pred  : median={kp.median():.3f}  mean={kp.mean():.3f}  "
              f"min={kp.min():.3f}  max={kp.max():.3f}")
        print(f"    Tukey outliers: {n_outliers_hi} high, {n_outliers_lo} low")

        # Trimmed median (drop top/bottom 5%) to test outlier sensitivity
        dk_trim = dk.clip(dk.quantile(0.05), dk.quantile(0.95))
        print(f"    Trimmed median (5-95%): {dk_trim.median():.3f}")

    # Explicit gap: what fraction of Aug kappa_obs > kappa_predicted?
    aug = df2[df2["month"] == 8]
    frac_pos = (aug["delta_kappa"] > 0).mean()
    print(f"\n  Aug fraction with delta_kappa > 0 : {frac_pos:.3f}  "
          f"({int(frac_pos * len(aug)):,} / {len(aug):,} records)")
    print(f"  Aug mean organics : "
          f"{aug['total_organics_CDCE'].mean():.3f} ug/m3  "
          f"(Jul: {df2.loc[df2['month']==7, 'total_organics_CDCE'].mean():.3f})")
    print(f"  Aug mean kappa_predicted : "
          f"{aug['kappa_predicted'].mean():.3f}  "
          f"(Jul: {df2.loc[df2['month']==7, 'kappa_predicted'].mean():.3f})")
    print(sep)


# ---------------------------------------------------------------------------
# Diagnostic C -- Apr-Jul subset deep-dive
# ---------------------------------------------------------------------------
def diag_apr_jul(df: pd.DataFrame) -> None:
    """
    Apr-Jul subset analysis:
      1. r(delta_kappa, f_org) vs r(delta_kappa, organics_mass) side by side
      2. Partial correlation r(delta_kappa, organics_mass | f_org)
      3. Full correlation table restricted to Apr-Jul
    """
    df2 = df.copy()
    df2["month"]  = df2.index.month
    df2["f_org"]  = df2["V_organics"] / df2["V_total"]

    sub = df2[df2["month"].isin([4, 5, 6, 7])].dropna(
        subset=["delta_kappa", "total_organics_CDCE", "f_org"]
    )

    sep = "-" * 68
    print("\n" + sep)
    print("  DIAGNOSTIC C -- Apr-Jul subset")
    print(sep)
    print(f"\n  n records: {len(sub):,}")
    dk  = sub["delta_kappa"]
    print(f"  median delta_kappa : {dk.median():.3f}")
    print(f"  mean   delta_kappa : {dk.mean():.3f}")
    print(f"  std    delta_kappa : {dk.std():.3f}")
    print(f"  fraction < 0       : {(dk < 0).mean():.3f}")

    # 1. Simple correlations
    r_mass, p_mass   = stats.pearsonr(sub["total_organics_CDCE"], dk)
    rho_mass, _      = stats.spearmanr(sub["total_organics_CDCE"], dk)
    r_forg, p_forg   = stats.pearsonr(sub["f_org"], dk)
    rho_forg, _      = stats.spearmanr(sub["f_org"], dk)

    print(f"\n  {'Predictor':<30} {'r':>7}  {'p':>9}  {'rho':>7}")
    print(f"  {'-'*30}  {'-'*7}  {'-'*9}  {'-'*7}")
    print(f"  {'organics_mass (ug/m3)':<30} {r_mass:>7.3f}  {p_mass:>9.2e}  {rho_mass:>7.3f}")
    print(f"  {'f_org (volume fraction)':<30} {r_forg:>7.3f}  {p_forg:>9.2e}  {rho_forg:>7.3f}")

    # 2. Partial correlation: delta_kappa ~ organics_mass | f_org
    # Residualise both delta_kappa and organics_mass on f_org, then correlate residuals
    from numpy.linalg import lstsq
    def _residualise(y: np.ndarray, x: np.ndarray) -> np.ndarray:
        X = np.column_stack([np.ones(len(x)), x])
        coef, _, _, _ = lstsq(X, y, rcond=None)
        return y - X @ coef

    dk_resid  = _residualise(dk.values,                          sub["f_org"].values)
    org_resid = _residualise(sub["total_organics_CDCE"].values,  sub["f_org"].values)
    r_partial, p_partial = stats.pearsonr(dk_resid, org_resid)

    print(f"\n  Partial r(delta_kappa, organics_mass | f_org) = {r_partial:.3f}  "
          f"p = {p_partial:.2e}")
    if r_partial < 0 and r_mass > 0:
        print("  *** Sign flips negative after controlling for f_org --")
        print("      positive r_mass is a volume-fraction artefact.")
    elif r_partial > 0:
        print("  Partial r remains positive -- direction problem is not a")
        print("  volume-fraction artefact.")

    # 3. Full correlation table (matching main summary structure)
    def _corr_row(x: pd.Series, label: str) -> None:
        r, p     = stats.pearsonr(x, dk)
        rho, _   = stats.spearmanr(x, dk)
        print(f"  {label:<35} {r:>7.3f}  {p:>9.2e}  {rho:>7.3f}")

    print(f"\n  {'Variable':<35} {'r':>7}  {'p':>9}  {'rho':>7}")
    print(f"  {'-'*35}  {'-'*7}  {'-'*9}  {'-'*7}")
    _corr_row(sub["total_organics_CDCE"],           "organics_mass")
    _corr_row(sub["f_org"],                         "f_org")
    _corr_row(sub["sulfate_CDCE"].fillna(0),        "sulfate_mass")
    _corr_row(sub["kappa_predicted"],               "kappa_predicted")
    _corr_row(sub["V_total"],                       "V_total")

    print(sep)

    # --- Apr-Jul restricted κ_org sweep ---
    # f_org and V_* are already on df (carried from Steps 1-2)
    df2 = df.copy()
    df2["month"] = df2.index.month
    df2["f_org"] = df2["V_organics"] / df2["V_total"]
    apr_jul = df2[df2["month"].isin([4, 5, 6, 7])].dropna(
        subset=["delta_kappa", "total_organics_CDCE", "f_org"]
    )

    sep2 = "-" * 68
    print(f"\n{sep2}")
    print("  DIAGNOSTIC C (cont.) -- kappa_org sweep restricted to Apr-Jul")
    print(sep2)
    print(f"\n  {'kappa_org':>10}  {'median dk':>10}  {'mean dk':>8}  {'frac<0':>7}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*8}  {'-'*7}")

    best_k_apjul = None
    best_med_apjul = None
    for k_org in np.arange(0.05, 0.155, 0.01):
        kp = (
            (apr_jul["V_sulfate"]  * KAPPA_SO4 +
             apr_jul["V_organics"] * k_org      +
             apr_jul["V_nitrate"]  * KAPPA_NO3  +
             apr_jul["V_chloride"] * KAPPA_CL)
            / apr_jul["V_total"]
        )
        dk = apr_jul["kappa"] - kp
        med = dk.median()
        if best_med_apjul is None or abs(med) < abs(best_med_apjul):
            best_med_apjul = med
            best_k_apjul = k_org
        marker = " <-- best closure" if abs(k_org - best_k_apjul) < 1e-9 else ""
        print(f"  {k_org:>10.2f}  {med:>10.3f}  {dk.mean():>8.3f}  "
              f"{(dk < 0).mean():>7.3f}{marker}")

    print(f"\n  Baseline (kappa_org=0.10):  "
          f"median dk (Apr-Jul) = {apr_jul['delta_kappa'].median():.3f}")
    print(f"  Best closure at kappa_org = {best_k_apjul:.2f}:  "
          f"median dk (Apr-Jul) = {best_med_apjul:.3f}")
    print(f"  Unexplained residual at best-case kappa_org: {best_med_apjul:.3f}")
    print(sep2)


# ---------------------------------------------------------------------------
# Entrypoint -- Steps 1-5 + diagnostics
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.float_format", "{:.4f}".format)
    pd.set_option("display.max_columns", 14)
    pd.set_option("display.width", 220)

    df_raw = load_merged()
    df_vol = compute_volume_fractions(df_raw)
    df_kp  = compute_kappa_predicted(df_vol)
    df     = compute_closure_residual(df_kp)

    stats_4a = plot_closure_scatter(df, OUT_DIR)
    stats_4b = plot_kde_groups(df, OUT_DIR)
    plot_monthly_boxplots(df, OUT_DIR)
    plot_chemistry_split_scatter(df, OUT_DIR)

    print_summary(df, stats_4a, stats_4b)

    diag_kappa_org_sensitivity(df_kp, OUT_DIR)
    diag_august_reversal(df)
    diag_apr_jul(df)

    print(f"\nFigures saved to: {OUT_DIR}")
