"""
ccn_field_validation.py
=======================
Field validation of the kappa structural bias hypothesis using ARM ENA data.

Merges:
  - CCN kappa retrievals (enaaosccnsmpskappa C1)
  - ACSM organic + inorganic mass (enaacsmcdce C1)

Tests: does retrieved kappa correlate with organic mass fraction f_org?
Synthetic prediction: rho(kappa, f_org) > 0 (positive, significant)

Outputs:
  ccn_field_validation.png
  ccn_field_validation.txt
"""

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import glob
import os

# ── Config ────────────────────────────────────────────────────────────────────
CCN_DIR  = r"C:\Users\ib541\enaaosccnsmpskappaC1.c1"          # directory containing CCN kappa NetCDF files
ACSM_DIR = r"C:\Users\ib541\enaacsmcdceC1.c1"  # ACSM download directory

PNG_OUT  = 'ccn_field_validation.png'
TXT_OUT  = 'ccn_field_validation.txt'

# Quality filters
KAPPA_MIN, KAPPA_MAX = 0.01, 1.5      # physical bounds
N_CCN_MIN            = 5.0            # minimum CCN concentration (cm^-3)
TOTAL_MASS_MIN       = 0.5            # minimum total ACSM mass (ug/m3)
F_ORG_MIN            = 0.0
F_ORG_MAX            = 1.0

RESAMPLE_FREQ = '30min'   # resample both to 30-minute means

# ── Load ACSM ────────────────────────────────────────────────────────────────

def load_acsm(acsm_dir):
    """Load all ACSM NetCDF files from directory, concatenate."""
    # Handle both directory and single file
    if os.path.isfile(acsm_dir):
        files = [acsm_dir]
    else:
        files = sorted(glob.glob(os.path.join(acsm_dir, '*.nc')) +
                       glob.glob(os.path.join(acsm_dir, '*.cdf')))

    if not files:
        raise FileNotFoundError(
            f"No NetCDF files found in {acsm_dir}. "
            "Check path and file extension."
        )

    print(f"Loading {len(files)} ACSM file(s)...")
    datasets = []
    for f in files:
        ds = xr.open_dataset(f, decode_times=True)
        print(f"  {os.path.basename(f)}: {ds.sizes}")
        print(f"  Variables: {list(ds.data_vars)}")
        datasets.append(ds)

    ds = xr.concat(datasets, dim='time') if len(datasets) > 1 else datasets[0]
    return ds


def extract_acsm_organics(ds):
    """
    Extract organic and inorganic species from ACSM dataset.
    Tries multiple possible variable name conventions.
    """
    org_candidates   = ['total_organics_CDCE', 'org', 'organic', 'Org', 'org_mass', 'total_organics', 'organics']
    so4_candidates   = ['sulfate_CDCE', 'so4', 'sulfate', 'SO4', 'so4_mass']
    no3_candidates   = ['nitrate_CDCE', 'no3', 'nitrate', 'NO3', 'no3_mass']
    nh4_candidates   = ['ammonium_CDCE', 'nh4', 'ammonium', 'NH4', 'nh4_mass']
    chl_candidates   = ['chloride_CDCE', 'chl', 'chloride', 'Chl', 'chl_mass']

    def find_var(ds, candidates):
        for c in candidates:
            if c in ds.data_vars:
                return ds[c].values.astype(np.float32)
        return None

    print(f"\nACSM variables available: {list(ds.data_vars)}")

    org = find_var(ds, org_candidates)
    so4 = find_var(ds, so4_candidates)
    no3 = find_var(ds, no3_candidates)
    nh4 = find_var(ds, nh4_candidates)
    chl = find_var(ds, chl_candidates)

    if org is None:
        raise KeyError(
            f"Cannot find organic variable. "
            f"Available: {list(ds.data_vars)}"
        )

    # Build total inorganic mass
    inorg = np.zeros(len(org))
    for species, name in [(so4,'SO4'),(no3,'NO3'),(nh4,'NH4'),(chl,'Chl')]:
        if species is not None:
            inorg += np.where(np.isfinite(species), species, 0.0)
            print(f"  Found {name}")
        else:
            print(f"  {name} not found — set to 0")

    total = org + inorg
    f_org = np.where(total > TOTAL_MASS_MIN, org / total, np.nan)

    return pd.Series(f_org, index=pd.DatetimeIndex(ds['time'].values),
                     name='f_org'), \
           pd.Series(total, index=pd.DatetimeIndex(ds['time'].values),
                     name='total_mass'), \
           pd.Series(org, index=pd.DatetimeIndex(ds['time'].values),
                     name='org_mass')


# ── Load CCN kappa ────────────────────────────────────────────────────────────

def load_ccn_kappa(ccn_dir):
    """Load CCN kappa dataset."""
    if os.path.isfile(ccn_dir):
        files = [ccn_dir]
    else:
        files = sorted(glob.glob(os.path.join(ccn_dir,
                                               '*ccnsmpskappa*.nc')) +
                       glob.glob(os.path.join(ccn_dir,
                                               '*ccnsmpskappa*.cdf')))
    if not files:
        # Try to find any file with 'kappa' in name
        files = sorted(glob.glob(os.path.join(ccn_dir, '*kappa*.nc')) +
                       glob.glob(os.path.join(ccn_dir, '*kappa*.cdf')))

    if not files:
        raise FileNotFoundError(
            f"No CCN kappa NetCDF files found in {ccn_dir}"
        )

    print(f"\nLoading {len(files)} CCN file(s)...")
    datasets = []
    for f in files:
        ds = xr.open_dataset(f, decode_times=True)
        print(f"  {os.path.basename(f)}: {ds.sizes}")
        datasets.append(ds)

    ds = xr.concat(datasets, dim='time') if len(datasets) > 1 else datasets[0]
    print(f"  Variables: {list(ds.data_vars)}")
    return ds


def extract_kappa(ds):
    """Extract kappa and N_CCN from CCN dataset."""
    kappa_candidates = ['kappa', 'kappa_mean', 'kappa_ccn']
    nccn_candidates  = ['N_CCN', 'nccn', 'ccn_concentration',
                        'concentration_of_cloud_condensation_nuclei']

    def find_var(ds, candidates):
        for c in candidates:
            if c in ds.data_vars:
                return ds[c].values.astype(np.float32)
        return None

    kappa = find_var(ds, kappa_candidates)
    nccn  = find_var(ds, nccn_candidates)

    if kappa is None:
        raise KeyError(f"Cannot find kappa. Available: {list(ds.data_vars)}")

    idx   = pd.DatetimeIndex(ds['time'].values)
    k_ser = pd.Series(kappa, index=idx, name='kappa')
    n_ser = pd.Series(nccn  if nccn is not None
                      else np.ones(len(kappa))*np.nan,
                      index=idx, name='N_CCN')
    return k_ser, n_ser


# ── Merge & Filter ────────────────────────────────────────────────────────────

def merge_and_filter(k_ser, n_ser, f_org, total_mass, org_mass):
    """Resample both to 30-min means and merge."""
    print(f"\nResampling to {RESAMPLE_FREQ}...")

    k_30    = k_ser.resample(RESAMPLE_FREQ).mean()
    n_30    = n_ser.resample(RESAMPLE_FREQ).mean()
    forg_30 = f_org.resample(RESAMPLE_FREQ).mean()
    tot_30  = total_mass.resample(RESAMPLE_FREQ).mean()
    org_30  = org_mass.resample(RESAMPLE_FREQ).mean()

    df = pd.DataFrame({
        'kappa':      k_30,
        'N_CCN':      n_30,
        'f_org':      forg_30,
        'total_mass': tot_30,
        'org_mass':   org_30,
    }).dropna()

    print(f"Before filtering: {len(df):,} 30-min periods")

    # Quality filters
    df = df[
        (df['kappa']      >= KAPPA_MIN)    &
        (df['kappa']      <= KAPPA_MAX)    &
        (df['f_org']      >= F_ORG_MIN)    &
        (df['f_org']      <= F_ORG_MAX)    &
        (df['total_mass'] >= TOTAL_MASS_MIN)
    ]
    if 'N_CCN' in df and df['N_CCN'].notna().any():
        df = df[df['N_CCN'] >= N_CCN_MIN]

    print(f"After filtering:  {len(df):,} 30-min periods")
    return df


# ── Analysis ──────────────────────────────────────────────────────────────────

def compute_correlations(df):
    r_p, p_p = pearsonr(df['f_org'],  df['kappa'])
    r_s, p_s = spearmanr(df['f_org'], df['kappa'])
    return dict(pearson_r=r_p, pearson_p=p_p,
                spearman_r=r_s, spearman_p=p_s,
                n=len(df))


# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(df, corr):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle(
        'ARM ENA Field Validation — κ Structural Bias\n'
        'Eastern North Atlantic, Graciosa Island, Azores',
        fontsize=11, fontweight='bold'
    )

    # Panel 1: kappa vs f_org scatter
    ax = axes[0]
    sc = ax.scatter(df['f_org'], df['kappa'],
                    c=df.index.month, cmap='hsv',
                    s=8, alpha=0.5, rasterized=True,
                    vmin=1, vmax=12)
    plt.colorbar(sc, ax=ax, label='Month')
    # Regression line
    m, b = np.polyfit(df['f_org'], df['kappa'], 1)
    x_line = np.linspace(df['f_org'].min(), df['f_org'].max(), 100)
    ax.plot(x_line, m*x_line + b, 'k-', lw=1.5,
            label=f'slope={m:.3f}')
    ax.set_xlabel('Organic mass fraction $f_\\mathrm{org}$')
    ax.set_ylabel('Retrieved $\\kappa_\\mathrm{eff}$')
    ax.set_title(f'Pearson $r$ = {corr["pearson_r"]:.3f} '
                 f'(p={corr["pearson_p"]:.2e})\n'
                 f'Spearman $\\rho$ = {corr["spearman_r"]:.3f} '
                 f'(p={corr["spearman_p"]:.2e})\n'
                 f'n = {corr["n"]:,}')
    ax.legend(fontsize=8)

    # Panel 2: kappa time series coloured by f_org
    ax = axes[1]
    sc2 = ax.scatter(df.index, df['kappa'],
                     c=df['f_org'], cmap='YlOrRd',
                     s=4, alpha=0.6, rasterized=True)
    plt.colorbar(sc2, ax=ax, label='$f_\\mathrm{org}$')
    ax.set_xlabel('Date')
    ax.set_ylabel('$\\kappa_\\mathrm{eff}$')
    ax.set_title('κ time series\ncoloured by organic fraction')
    ax.tick_params(axis='x', rotation=30)

    # Panel 3: f_org and kappa time series
    ax = axes[2]
    ax2 = ax.twinx()
    ax.plot(df.index,  df['f_org'], color='#E74C3C',
            alpha=0.6, lw=0.8, label='$f_\\mathrm{org}$')
    ax2.plot(df.index, df['kappa'], color='#3498DB',
             alpha=0.6, lw=0.8, label='$\\kappa_\\mathrm{eff}$')
    ax.set_ylabel('$f_\\mathrm{org}$', color='#E74C3C')
    ax2.set_ylabel('$\\kappa_\\mathrm{eff}$', color='#3498DB')
    ax.set_title('Co-variation over time')
    ax.tick_params(axis='x', rotation=30)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1+lines2, labels1+labels2, fontsize=8)

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=150, bbox_inches='tight')
    print(f'✓ Figure → {PNG_OUT}')
    plt.close(fig)


# ── Summary txt ───────────────────────────────────────────────────────────────

def save_summary(df, corr):
    lines = [
        '═══ ARM ENA Field Validation Summary ══════════════════════════',
        f'Site        : Eastern North Atlantic (ENA), Graciosa Island, Azores',
        f'Period      : {df.index.min().date()} to {df.index.max().date()}',
        f'N valid     : {corr["n"]:,} × 30-min periods',
        '',
        '── Correlation: κ_eff vs f_org ─────────────────────────────────',
        f'Pearson  r  = {corr["pearson_r"]:+.4f}  (p={corr["pearson_p"]:.2e})',
        f'Spearman ρ  = {corr["spearman_r"]:+.4f}  (p={corr["spearman_p"]:.2e})',
        '',
        '── Interpretation ───────────────────────────────────────────────',
    ]

    r = corr['spearman_r']
    p = corr['spearman_p']
    if r > 0.1 and p < 0.05:
        lines.append(
            f'  POSITIVE significant correlation (ρ={r:.3f}, p={p:.2e}).'
        )
        lines.append(
            '  Consistent with synthetic prediction: κ_eff is inflated '
            'by surface-phase effects in organic-rich periods.'
        )
    elif r < -0.1 and p < 0.05:
        lines.append(
            f'  NEGATIVE significant correlation (ρ={r:.3f}).'
        )
        lines.append(
            '  Inconsistent with simple surfactant inflation hypothesis. '
            'May reflect organic hygroscopicity being lower than inorganic.'
        )
    else:
        lines.append(
            f'  Weak or non-significant correlation (ρ={r:.3f}, p={p:.2e}).'
        )
        lines.append(
            '  Field signal may be masked by mixed organic composition '
            '(hygroscopic vs non-hygroscopic organics) or instrument noise.'
        )

    lines += [
        '',
        '── Synthetic comparison ─────────────────────────────────────────',
        '  Synthetic ρ(Δκ, α) = 0.541  [controlled surfactant-only dataset]',
        f'  Field      ρ(κ, f_org) = {r:.3f}  [ambient mixed composition]',
        '  Note: field signal expected weaker — f_org includes non-surface-',
        '  active organics; synthetic α is pure surfactant depression.',
        '═══════════════════════════════════════════════════════════════',
    ]

    with open(TXT_OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n' + '\n'.join(lines))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print('='*60)
    print('ARM ENA FIELD VALIDATION')
    print('='*60)

    # Load ACSM
    acsm_ds = load_acsm(ACSM_DIR)
    f_org, total_mass, org_mass = extract_acsm_organics(acsm_ds)

    # Load CCN kappa — update path to your CCN file
    # If you have a single file, point CCN_DIR to it directly
    ccn_ds = load_ccn_kappa(CCN_DIR)
    k_ser, n_ser = extract_kappa(ccn_ds)

    # Merge
    df = merge_and_filter(k_ser, n_ser, f_org, total_mass, org_mass)

    if len(df) < 50:
        print(f'WARNING: Only {len(df)} valid periods after filtering. '
              'Check time overlap between CCN and ACSM datasets.')
        return

    # Correlations
    corr = compute_correlations(df)

    # Output
    plot_results(df, corr)
    save_summary(df, corr)


if __name__ == '__main__':
    main()