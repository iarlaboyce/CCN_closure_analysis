"""
ena_biogenic_characterisation.py
=================================
Characterise biogenic aerosol influence at the ARM ENA site using the
co-located CCN-kappa + ACSM merged dataset (Apr–Sep 2023).

Approach
--------
Biogenic marine aerosol at ENA is inferred from three complementary proxies:

  1. Organic mass fraction (f_org = V_org / V_total): elevated in summer
     due to marine secondary organic aerosol (mSOA) and primary biological
     particles.

  2. OA:SO4 mass ratio: SO4 at ENA is largely sea-salt / non-sea-salt
     anthropogenic in winter; summer enhancement of this ratio is consistent
     with biogenic DMS oxidation products and marine SOA.

  3. κ_obs seasonality: lower summer κ_obs suggests an increased low-κ
     organic burden (κ_org ≈ 0.10 vs κ_SO4 ≈ 0.61).

Analysis sections
-----------------
  A. Data loading and QC
  B. Chemical composition time series
  C. Seasonal statistics (monthly medians, IQR, Mann–Whitney tests)
  D. Biogenic proxy time series (f_org, OA:SO4)
  E. κ–organic coupling (scatter, correlation, seasonal split)
  F. κ_org sensitivity to biogenic organic assumption
  G. Figures (all PDF, publication quality)
  H. Summary statistics table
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
MERGED_NC = BASE_DIR / "ccn_data" / "ccn_acsm_merged.nc"
OUT_DIR   = BASE_DIR / "ccn_data" / "biogenic_characterisation"

# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
RHO_SO4,  KAPPA_SO4  = 1.70, 0.61   # ammonium sulfate
RHO_ORG,  KAPPA_ORG  = 1.35, 0.10   # marine SOA literature mid-range
RHO_NO3,  KAPPA_NO3  = 1.73, 0.67   # ammonium nitrate
RHO_CL,   KAPPA_CL   = 1.52, 1.28   # NaCl proxy for chloride

# Summer (JJA) and non-summer months within the Apr–Sep window
SUMMER_MONTHS = [6, 7, 8]
SPRING_MONTHS = [4, 5]
AUTUMN_MONTHS = [9]

MONTH_COLORS = {
    4: "tab:blue", 5: "tab:cyan",
    6: "tab:green", 7: "tab:orange",
    8: "tab:red",   9: "tab:purple",
}
MONTH_NAMES = {4: "Apr", 5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep"}

# ---------------------------------------------------------------------------
# Plot style
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.labelsize": 9,
    "figure.dpi": 150,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

rng = np.random.default_rng(42)


# ===========================================================================
# A. Data loading and QC
# ===========================================================================

def load_and_qc(path: Path = MERGED_NC) -> pd.DataFrame:
    """
    Load ccn_acsm_merged.nc, apply QC, and return a tidy DataFrame.

    QC steps applied:
      - Fill values (-9999) replaced with NaN (ARM convention)
      - kappa <= 0 or > 2.0 set to NaN (physically unreasonable)
      - Negative mass concentrations set to NaN
      - Records missing both sulfate and organics dropped
      - Prints n dropped at each step
    """
    ds  = xr.open_dataset(path)
    df  = ds.to_dataframe()
    ds.close()

    if not isinstance(df.index, pd.DatetimeIndex):
        df.index = pd.to_datetime(df.index)
    df.sort_index(inplace=True)

    n0 = len(df)
    print(f"Section A | Loaded {n0:,} records from {path.name}")

    # Replace ARM fill values
    df.replace(-9999.0, np.nan, inplace=True)
    df.replace(-9999,   np.nan, inplace=True)

    # Physical range filter on kappa
    n_before = df["kappa"].notna().sum()
    df.loc[(df["kappa"] <= 0) | (df["kappa"] > 2.0), "kappa"] = np.nan
    n_kappa_dropped = n_before - df["kappa"].notna().sum()
    print(f"Section A | kappa out-of-range dropped: {n_kappa_dropped:,}")

    # Non-negative masses
    for col in ["total_organics_CDCE", "sulfate_CDCE",
                "nitrate_CDCE", "chloride_CDCE"]:
        if col in df.columns:
            neg = (df[col] < 0).sum()
            df.loc[df[col] < 0, col] = np.nan
            if neg:
                print(f"Section A | {col}: {neg:,} negative values -> NaN")

    # Require at minimum sulfate + organics
    n_before2 = len(df)
    df = df[df["sulfate_CDCE"].notna() & df["total_organics_CDCE"].notna()].copy()
    print(f"Section A | Dropped {n_before2 - len(df):,} rows missing sulfate or organics"
          f" -> {len(df):,} records retained")

    return df


# ===========================================================================
# B. Volume fractions and derived proxies
# ===========================================================================

def compute_proxies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add columns:
      V_sulfate, V_organics, V_nitrate, V_chloride, V_total
      f_org           : organic volume fraction
      oa_so4_ratio    : OA-to-SO4 mass ratio
      kappa_predicted : volume mixing rule
      delta_kappa     : kappa_obs - kappa_predicted
      season          : 'spring' | 'summer' | 'autumn'
      is_summer       : bool (JJA)
    """
    df = df.copy()

    df["V_sulfate"]  = df["sulfate_CDCE"]        / (RHO_SO4 * 1e6)
    df["V_organics"] = df["total_organics_CDCE"] / (RHO_ORG * 1e6)
    df["V_nitrate"]  = df["nitrate_CDCE"].fillna(0.0)  / (RHO_NO3 * 1e6)
    df["V_chloride"] = df["chloride_CDCE"].fillna(0.0) / (RHO_CL  * 1e6)

    df["V_total"] = (df["V_sulfate"] + df["V_organics"]
                     + df["V_nitrate"] + df["V_chloride"])

    # Guard: V_total must be positive
    df = df[df["V_total"] > 0].copy()

    df["f_org"]         = df["V_organics"] / df["V_total"]
    df["oa_so4_ratio"]  = df["total_organics_CDCE"] / df["sulfate_CDCE"].replace(0, np.nan)

    df["kappa_predicted"] = (
        (df["V_sulfate"]  * KAPPA_SO4 +
         df["V_organics"] * KAPPA_ORG +
         df["V_nitrate"]  * KAPPA_NO3 +
         df["V_chloride"] * KAPPA_CL)
        / df["V_total"]
    )

    df["delta_kappa"] = df["kappa"] - df["kappa_predicted"]

    df["month"]     = df.index.month
    df["is_summer"] = df["month"].isin(SUMMER_MONTHS)
    df["season"]    = "spring"
    df.loc[df["month"].isin(SUMMER_MONTHS), "season"] = "summer"
    df.loc[df["month"].isin(AUTUMN_MONTHS), "season"] = "autumn"

    print(f"\nSection B | {len(df):,} records after V_total > 0 filter")
    print(f"Section B | season counts: "
          + "  ".join(f"{s}={df['season'].eq(s).sum():,}"
                      for s in ["spring", "summer", "autumn"]))

    return df


# ===========================================================================
# C. Seasonal statistics
# ===========================================================================

def seasonal_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Monthly medians and IQR for kappa, f_org, OA, SO4, and OA:SO4.
    Mann–Whitney U test comparing each JJA month with Apr+May baseline.
    Returns a summary DataFrame; also prints a formatted table.
    """
    baseline = df[df["month"].isin(SPRING_MONTHS)]

    variables = {
        "kappa":             r"κ_obs",
        "f_org":             r"f_org",
        "total_organics_CDCE": "OA (µg m⁻³)",
        "sulfate_CDCE":      "SO4 (µg m⁻³)",
        "oa_so4_ratio":      "OA:SO4",
    }

    rows = []
    sep = "-" * 80
    print(f"\n{sep}")
    print("  SECTION C -- Monthly statistics and Mann-Whitney tests vs Apr+May baseline")
    print(sep)

    for var, label in variables.items():
        if var not in df.columns:
            continue
        print(f"\n  {label}")
        print(f"  {'Month':<8} {'n':>5} {'median':>9} {'Q1':>9} {'Q3':>9}"
              f" {'vs spring':>10} {'MWU p':>12}")
        print(f"  {'-'*8} {'-'*5} {'-'*9} {'-'*9} {'-'*9}"
              f" {'-'*10} {'-'*12}")

        base_vals = baseline[var].dropna().values
        for m in sorted(df["month"].unique()):
            grp = df.loc[df["month"] == m, var].dropna()
            q1, med, q3 = grp.quantile([0.25, 0.50, 0.75]).values
            mw_stat, mw_p = stats.mannwhitneyu(grp.values, base_vals,
                                               alternative="two-sided")
            sig = "***" if mw_p < 0.001 else ("**" if mw_p < 0.01
                                               else ("*" if mw_p < 0.05 else "ns"))
            rows.append(dict(variable=var, month=m, month_name=MONTH_NAMES[m],
                             n=len(grp), median=med, q1=q1, q3=q3,
                             mwu_p=mw_p, sig=sig))
            print(f"  {MONTH_NAMES[m]:<8} {len(grp):>5} {med:>9.3f}"
                  f" {q1:>9.3f} {q3:>9.3f}"
                  f" {sig:>10} {mw_p:>12.3e}")

    print(sep)
    return pd.DataFrame(rows)


# ===========================================================================
# D. Biogenic proxy time series figure
# ===========================================================================

def plot_biogenic_timeseries(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Three-panel time series (30-min data + 7-day rolling median):
      Panel 1: OA mass concentration
      Panel 2: f_org (organic volume fraction)
      Panel 3: OA:SO4 mass ratio
    Shading marks JJA (biogenic season).
    Saves biogenic_timeseries.pdf.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

    jja_start = df.index[df["month"].eq(6)].min()
    jja_end   = df.index[df["month"].eq(8)].max()

    panels = [
        ("total_organics_CDCE", "OA mass ($\\mu$g m$^{-3}$)"),
        ("f_org",               "Organic volume fraction $f_{\\rm org}$"),
        ("oa_so4_ratio",        "OA : SO$_4$ mass ratio"),
    ]

    for ax, (col, ylabel) in zip(axes, panels):
        raw = df[col].dropna()
        roll = raw.rolling("7D").median()

        ax.scatter(raw.index, raw.values, s=1.5, alpha=0.2,
                   color="tab:gray", rasterized=True, zorder=1)
        ax.plot(roll.index, roll.values, color="tab:blue", lw=1.2,
                label="7-day median", zorder=2)
        ax.axvspan(jja_start, jja_end, alpha=0.08, color="tab:orange",
                   label="JJA")
        ax.set_ylabel(ylabel, fontsize=8)
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.legend(fontsize=7, loc="upper right")

    axes[-1].set_xlabel("2023")
    fig.suptitle("ARM ENA — biogenic proxies Apr–Sep 2023", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_dir / "biogenic_timeseries.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Section D | Saved biogenic_timeseries.pdf")


# ===========================================================================
# E. κ–organic coupling
# ===========================================================================

def plot_kappa_organic_scatter(df: pd.DataFrame, out_dir: Path) -> dict:
    """
    Scatter κ_obs vs f_org, colour-coded by month.
    Reports Pearson r and Spearman ρ overall and per season.
    Saves kappa_forg_scatter.pdf.
    """
    x = df["f_org"].values
    y = df["kappa"].dropna()
    mask = df["kappa"].notna()
    x, y = x[mask], df.loc[mask, "kappa"].values

    r,   _   = stats.pearsonr(x, y)
    rho, _   = stats.spearmanr(x, y)

    r_lo,   r_hi   = _bootstrap_ci(x, y,
        lambda a, b: stats.pearsonr(a, b)[0], 1000)
    rho_lo, rho_hi = _bootstrap_ci(x, y,
        lambda a, b: stats.spearmanr(a, b)[0], 1000)

    slope, intercept = np.polyfit(x, y, 1)
    x_line = np.linspace(x.min(), x.max(), 200)

    fig, ax = plt.subplots(figsize=(7, 5))
    months = df.loc[mask, "month"].values
    for m, color in MONTH_COLORS.items():
        sel = months == m
        ax.scatter(x[sel], y[sel], s=6, alpha=0.4, c=color,
                   label=MONTH_NAMES[m], rasterized=True)

    ax.plot(x_line, slope * x_line + intercept, "k-", lw=1.2, label="OLS")
    ax.axhline(KAPPA_ORG, color="0.5", lw=0.8, ls="--",
               label=f"$\\kappa_{{org}}$ = {KAPPA_ORG}")

    stats_text = (
        f"r = {r:.3f} [{r_lo:.3f}, {r_hi:.3f}]\n"
        f"$\\rho$ = {rho:.3f} [{rho_lo:.3f}, {rho_hi:.3f}]\n"
        f"n = {len(x):,}"
    )
    ax.text(0.97, 0.97, stats_text, transform=ax.transAxes,
            ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax.set_xlabel("Organic volume fraction $f_{\\rm org}$")
    ax.set_ylabel("$\\kappa_{\\rm obs}$")
    ax.set_title("$\\kappa_{\\rm obs}$ vs organic volume fraction — ARM ENA")
    ax.legend(fontsize=7, ncol=3, loc="upper right")
    fig.tight_layout()
    fig.savefig(out_dir / "kappa_forg_scatter.pdf", bbox_inches="tight")
    plt.close(fig)

    print(f"\nSection E | r(kappa, f_org) = {r:.3f} [{r_lo:.3f}, {r_hi:.3f}]"
          f"  rho = {rho:.3f}  n = {len(x):,}")

    # Per-season correlations
    print(f"  {'Season':<10} {'n':>5} {'r':>7} {'rho':>7}")
    print(f"  {'-'*10} {'-'*5} {'-'*7} {'-'*7}")
    results = dict(r=r, r_lo=r_lo, r_hi=r_hi, rho=rho, rho_lo=rho_lo, rho_hi=rho_hi,
                   n=len(x))
    for s_label, s_months in [("spring", SPRING_MONTHS),
                               ("summer", SUMMER_MONTHS),
                               ("autumn", AUTUMN_MONTHS)]:
        sel_s = df.loc[mask, "month"].isin(s_months).values
        if sel_s.sum() < 10:
            continue
        rs, _   = stats.pearsonr(x[sel_s], y[sel_s])
        rhos, _ = stats.spearmanr(x[sel_s], y[sel_s])
        print(f"  {s_label:<10} {sel_s.sum():>5} {rs:>7.3f} {rhos:>7.3f}")

    return results


def plot_kappa_seasonal_box(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Monthly box plots of κ_obs with OA:SO4 ratio overlaid on secondary y-axis.
    Saves kappa_seasonal_box.pdf.
    """
    months_present = sorted(df["month"].unique())
    kappa_groups  = [df.loc[df["month"] == m, "kappa"].dropna().values
                     for m in months_present]
    oa_so4_median = [df.loc[df["month"] == m, "oa_so4_ratio"].dropna().median()
                     for m in months_present]
    labels = [f"{MONTH_NAMES[m]}\n(n={len(g):,})" for m, g in
              zip(months_present, kappa_groups)]
    colors = [MONTH_COLORS[m] for m in months_present]

    fig, ax1 = plt.subplots(figsize=(9, 4.5))
    bp = ax1.boxplot(kappa_groups, patch_artist=True, notch=False,
                     medianprops=dict(color="black", lw=1.5),
                     whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                     flierprops=dict(marker=".", ms=2, alpha=0.3))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.6)

    ax2 = ax1.twinx()
    ax2.plot(range(1, len(months_present) + 1), oa_so4_median,
             "s--", color="black", lw=1.2, ms=5, label="OA:SO4 median")
    ax2.set_ylabel("OA : SO$_4$ mass ratio", fontsize=9)
    ax2.legend(fontsize=7, loc="upper left")

    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("$\\kappa_{\\rm obs}$")
    ax1.set_title("Seasonal κ variability with OA:SO₄ overlay — ARM ENA 2023")
    fig.tight_layout()
    fig.savefig(out_dir / "kappa_seasonal_box.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Section E | Saved kappa_seasonal_box.pdf")


# ===========================================================================
# F. κ_org sensitivity
# ===========================================================================

def kappa_org_sensitivity(df: pd.DataFrame, out_dir: Path) -> None:
    """
    Sweep κ_org from 0.05 to 0.20 in steps of 0.01.
    For each value report: median δκ overall and for JJA.
    Identifies the κ_org that minimises |median δκ| for summer (biogenic) records.
    Saves kappa_org_sensitivity.pdf.
    """
    sweep     = np.arange(0.05, 0.205, 0.01)
    rows_all  = []
    rows_jja  = []

    df_jja = df[df["is_summer"]].copy()

    for k_org in sweep:
        for subset, rows in [(df, rows_all), (df_jja, rows_jja)]:
            kp = (
                (subset["V_sulfate"]  * KAPPA_SO4 +
                 subset["V_organics"] * k_org      +
                 subset["V_nitrate"]  * KAPPA_NO3  +
                 subset["V_chloride"] * KAPPA_CL)
                / subset["V_total"]
            )
            dk = subset["kappa"] - kp
            dk = dk[dk.notna()]
            rows.append(dict(
                kappa_org=k_org,
                median_dk=dk.median(),
                frac_neg=(dk < 0).mean(),
                n=len(dk),
            ))

    res_all = pd.DataFrame(rows_all)
    res_jja = pd.DataFrame(rows_jja)
    best_all = res_all.loc[res_all["median_dk"].abs().idxmin(), "kappa_org"]
    best_jja = res_jja.loc[res_jja["median_dk"].abs().idxmin(), "kappa_org"]

    sep = "-" * 68
    print(f"\n{sep}")
    print("  SECTION F -- κ_org sensitivity sweep")
    print(sep)
    print(f"\n  {'κ_org':>8}  {'median δκ (all)':>16}  {'median δκ (JJA)':>16}")
    print(f"  {'-'*8}  {'-'*16}  {'-'*16}")
    for r_all, r_jja in zip(rows_all, rows_jja):
        print(f"  {r_all['kappa_org']:>8.2f}  {r_all['median_dk']:>16.3f}"
              f"  {r_jja['median_dk']:>16.3f}")
    print(f"\n  Best closure — all records : κ_org = {best_all:.2f}")
    print(f"  Best closure — JJA only    : κ_org = {best_jja:.2f}")
    print(f"  If best_jja > best_all, biogenic summer organics are more hygroscopic")
    print(f"  than the bulk marine SOA assumption (κ_org = 0.10).")
    print(sep)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 5), sharex=True)
    ax1.plot(res_all["kappa_org"], res_all["median_dk"], "o-",
             color="tab:blue", lw=1.5, ms=4, label="All records")
    ax1.plot(res_jja["kappa_org"], res_jja["median_dk"], "s-",
             color="tab:orange", lw=1.5, ms=4, label="JJA only")
    ax1.axhline(0, color="0.5", lw=0.8, ls="--")
    ax1.axvline(best_jja, color="tab:orange", lw=0.8, ls=":",
                label=f"Best JJA κ_org = {best_jja:.2f}")
    ax1.axvline(best_all, color="tab:blue",   lw=0.8, ls=":",
                label=f"Best all κ_org = {best_all:.2f}")
    ax1.set_ylabel("Median $\\Delta\\kappa$")
    ax1.legend(fontsize=7)

    ax2.plot(res_all["kappa_org"], res_all["frac_neg"], "o-",
             color="tab:blue", lw=1.5, ms=4, label="All")
    ax2.plot(res_jja["kappa_org"], res_jja["frac_neg"], "s-",
             color="tab:orange", lw=1.5, ms=4, label="JJA")
    ax2.axhline(0.5, color="0.5", lw=0.8, ls="--")
    ax2.set_ylabel("Fraction $\\Delta\\kappa < 0$")
    ax2.set_xlabel("$\\kappa_{\\rm org}$ assumption")
    ax2.legend(fontsize=7)

    fig.suptitle("κ_org sensitivity: all records vs biogenic summer",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "kappa_org_sensitivity.pdf", bbox_inches="tight")
    plt.close(fig)
    print("Section F | Saved kappa_org_sensitivity.pdf")


# ===========================================================================
# G. Organic fraction PDF: spring vs summer
# ===========================================================================

def plot_forg_pdf(df: pd.DataFrame, out_dir: Path) -> dict:
    """
    PDF (KDE) of f_org for spring (Apr–May) vs summer (JJA).
    Reports median f_org per season, Mann–Whitney U p-value, and
    the implied shift in κ_predicted.
    Saves forg_pdf.pdf.
    """
    spring = df.loc[df["season"] == "spring", "f_org"].dropna()
    summer = df.loc[df["season"] == "summer", "f_org"].dropna()

    mw_stat, mw_p = stats.mannwhitneyu(summer, spring, alternative="two-sided")
    diff = summer.median() - spring.median()

    # Implied shift in kappa_predicted
    # Δκ_pred ≈ Δf_org × (κ_org - κ_SO4)
    delta_kappa_implied = diff * (KAPPA_ORG - KAPPA_SO4)

    x = np.linspace(0, 1, 500)
    kde_spring = stats.gaussian_kde(spring, bw_method="scott")(x)
    kde_summer = stats.gaussian_kde(summer, bw_method="scott")(x)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.fill_between(x, kde_spring, alpha=0.3, color="tab:blue", label="Spring (Apr–May)")
    ax.plot(x, kde_spring, color="tab:blue", lw=1.2)
    ax.fill_between(x, kde_summer, alpha=0.3, color="tab:orange", label="Summer (JJA)")
    ax.plot(x, kde_summer, color="tab:orange", lw=1.2)

    ax.axvline(spring.median(), color="tab:blue",   ls="--", lw=1.0,
               label=f"Spring median = {spring.median():.3f}")
    ax.axvline(summer.median(), color="tab:orange", ls="--", lw=1.0,
               label=f"Summer median = {summer.median():.3f}")

    ax.text(0.97, 0.97,
            f"$\\Delta$median = {diff:.3f}\n"
            f"$\\Delta\\kappa_{{pred}}$ ≈ {delta_kappa_implied:.3f}\n"
            f"MWU p = {mw_p:.2e}",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

    ax.set_xlabel("Organic volume fraction $f_{\\rm org}$")
    ax.set_ylabel("Density")
    ax.set_title("$f_{\\rm org}$ PDF: spring vs summer (biogenic proxy)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / "forg_pdf.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"\nSection G | Spring f_org median = {spring.median():.3f}  "
          f"Summer = {summer.median():.3f}  diff = {diff:.3f}  MWU p = {mw_p:.2e}")
    print(f"Section G | Implied Δκ_pred from Δf_org = {delta_kappa_implied:.3f}")

    return dict(median_spring=spring.median(), median_summer=summer.median(),
                diff=diff, mwu_p=mw_p,
                delta_kappa_implied=delta_kappa_implied,
                n_spring=len(spring), n_summer=len(summer))


# ===========================================================================
# H. Summary statistics table
# ===========================================================================

def print_summary(df: pd.DataFrame, forg_stats: dict,
                  corr_stats: dict) -> None:
    """Print a concise biogenic characterisation summary."""
    sep = "=" * 72

    print(f"\n{sep}")
    print("  BIOGENIC AEROSOL CHARACTERISATION -- ARM ENA Apr–Sep 2023")
    print(sep)

    # --- dataset overview ---
    print(f"\n  Dataset: {len(df):,} 30-min records  "
          f"{df.index.min().date()} to {df.index.max().date()}")
    for s in ["spring", "summer", "autumn"]:
        n = df["season"].eq(s).sum()
        print(f"    {s:>8}: {n:,} records")

    # --- biogenic proxy summary ---
    print(f"\n  {'Proxy':<35} {'Spring':>10}  {'Summer (JJA)':>14}  {'Δ':>8}  {'MWU p':>10}")
    print(f"  {'-'*35}  {'-'*10}  {'-'*14}  {'-'*8}  {'-'*10}")

    for var, label in [
        ("f_org",              "f_org (vol fraction)"),
        ("total_organics_CDCE","OA mass (µg m⁻³)"),
        ("oa_so4_ratio",       "OA:SO4 mass ratio"),
        ("kappa",              "κ_obs"),
    ]:
        spring = df.loc[df["season"] == "spring", var].dropna()
        summer = df.loc[df["season"] == "summer", var].dropna()
        if len(spring) < 5 or len(summer) < 5:
            continue
        mw_stat, mw_p = stats.mannwhitneyu(summer, spring, alternative="two-sided")
        diff = summer.median() - spring.median()
        sig = "***" if mw_p < 0.001 else ("**" if mw_p < 0.01
                                           else ("*" if mw_p < 0.05 else "ns"))
        print(f"  {label:<35} {spring.median():>10.3f}  {summer.median():>14.3f}"
              f"  {diff:>8.3f}  {mw_p:>10.2e}  {sig}")

    # --- κ–organic coupling ---
    print(f"\n  κ_obs – f_org Pearson r = {corr_stats['r']:.3f} "
          f"[{corr_stats['r_lo']:.3f}, {corr_stats['r_hi']:.3f}]")
    print(f"  κ_obs – f_org Spearman ρ = {corr_stats['rho']:.3f} "
          f"[{corr_stats['rho_lo']:.3f}, {corr_stats['rho_hi']:.3f}]")

    # --- implied δκ ---
    print(f"\n  Implied Δκ_pred from summer f_org increase: "
          f"{forg_stats['delta_kappa_implied']:.3f}")

    print(f"\n  Interpretation:")
    if forg_stats["mwu_p"] < 0.05 and forg_stats["diff"] > 0:
        print("  → f_org is significantly elevated in JJA, consistent with")
        print("    enhanced marine biogenic / secondary organic aerosol loading.")
    else:
        print("  → No statistically significant biogenic f_org enhancement detected.")

    if forg_stats["delta_kappa_implied"] < -0.02:
        print(f"  → The implied κ_pred suppression of "
              f"{forg_stats['delta_kappa_implied']:.3f} is modest but detectable.")
    else:
        print("  → Implied κ_pred suppression is small (< 0.02).")

    print(f"\n  Caveats:")
    print("  • ARM ACSM total_organics_CDCE does not distinguish biogenic vs")
    print("    anthropogenic OA; biogenic attribution is inferred from seasonality.")
    print("  • Dataset spans a single year (2023) — summer sampling period is Apr–Sep.")
    print("  • κ_org = 0.10 is a bulk literature assumption; actual marine SOA")
    print("    κ_org may span 0.05–0.20 (see Section F sensitivity analysis).")
    print("  • Ammonium not measured at ENA; neutralisation state of sulfate uncertain.")
    print(sep)


# ===========================================================================
# Bootstrap helper
# ===========================================================================

def _bootstrap_ci(x: np.ndarray, y: np.ndarray,
                  stat_fn, n: int = 1000) -> tuple[float, float]:
    """95% bootstrap CI for stat_fn(x, y)."""
    vals = np.empty(n)
    idx  = np.arange(len(x))
    for i in range(n):
        s       = rng.choice(idx, size=len(idx), replace=True)
        vals[i] = stat_fn(x[s], y[s])
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# ===========================================================================
# Main
# ===========================================================================

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pd.set_option("display.float_format", "{:.4f}".format)

    # A -- load
    df_raw = load_and_qc()

    # B -- proxies
    df = compute_proxies(df_raw)

    # C -- seasonal stats table
    seasonal_stats_df = seasonal_statistics(df)
    seasonal_stats_df.to_csv(OUT_DIR / "seasonal_statistics.csv", index=False)
    print(f"\nSection C | Saved seasonal_statistics.csv")

    # D -- biogenic time series
    plot_biogenic_timeseries(df, OUT_DIR)

    # E -- κ–organic coupling
    corr_stats = plot_kappa_organic_scatter(df, OUT_DIR)
    plot_kappa_seasonal_box(df, OUT_DIR)

    # F -- κ_org sensitivity
    kappa_org_sensitivity(df, OUT_DIR)

    # G -- f_org PDF
    forg_stats = plot_forg_pdf(df, OUT_DIR)

    # H -- summary
    print_summary(df, forg_stats, corr_stats)

    print(f"\nAll outputs written to: {OUT_DIR}")
