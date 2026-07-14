"""
make_figures.py — GRL manuscript figures 1–4
Run from CCN_case directory: python -X utf8 figures/grl/make_figures.py
"""

import os, sys, re
import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import erf

# ── Output dir ──────────────────────────────────────────────────────────────
OUT_DIR = os.path.join(os.path.dirname(__file__))
os.makedirs(OUT_DIR, exist_ok=True)

# ── GRL rcParams ─────────────────────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 7, 'axes.labelsize': 7,
    'xtick.labelsize': 6, 'ytick.labelsize': 6,
    'axes.linewidth': 0.5,
    'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
    'xtick.major.size': 2, 'ytick.major.size': 2,
    'legend.fontsize': 6, 'legend.frameon': False,
    'figure.dpi': 300, 'savefig.dpi': 300,
    'pdf.fonttype': 42, 'ps.fonttype': 42,
})

# Colourblind-safe palette
BLUE    = '#0072B2'
ORANGE  = '#E69F00'
GREEN   = '#009E73'
RED     = '#CC79A7'
GREY    = '#999999'

# GRL column widths in inches (84 mm single, 174 mm double)
W1 = 84 / 25.4
W2 = 174 / 25.4

# ── Physics (verbatim from ccn_nd_error_propagation.py) ─────────────────────
MW        = 0.018015
R_GAS     = 8.314
RHO_W     = 1000.0
SIGMA_MIN = 1e-3
SG_FIXED  = 1.75
A_EFF_FLOOR = 0.50
S_MAX     = 0.002
N_TOT     = 250.0

def kohler_A(T):
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R_GAS * T * RHO_W)


def activation_spectrum_nonideal(S_levels, Dg, sigma_g, kappa, T, alpha, D_surf,
                                 n_quad=100):
    """Non-ideal activation fraction vs S (verbatim from ccn_phase2_analysis.py)."""
    A_clean = kohler_A(T)
    ln_sg = np.log(sigma_g); ln_Dg = np.log(Dg)
    ln_D = np.linspace(ln_Dg - 4 * ln_sg, ln_Dg + 4 * ln_sg, n_quad)
    D_grid = np.exp(ln_D); dln_D = ln_D[1] - ln_D[0]
    pdf = (1 / (np.sqrt(2 * np.pi) * ln_sg)) * np.exp(-0.5 * ((ln_D - ln_Dg) / ln_sg)**2)
    A_eff = np.maximum(A_clean * (1 - alpha * np.exp(-D_grid / D_surf)),
                       A_EFF_FLOOR * A_clean)
    Sc = np.sqrt((4 * A_eff**3) / (27 * kappa * D_grid**3))
    act = (Sc[None, :] < np.asarray(S_levels)[:, None])
    return np.clip((act * pdf[None, :]).sum(axis=1) * dln_D, 0, 1)


def fim_eigenspectrum_3p(kappa, alpha, D_surf, Dg=150e-9, sigma_g=1.52, T=288.15):
    """Log-normalized 3-parameter (κ, α, D_surf) FIM eigenvalue spectrum.

    Returns eigenvalues sorted descending. Gradients are multiplied by the
    parameter value (log-normalization) so eigenvalues are dimensionless and
    directly comparable across parameters — the same normalization used in the
    2-parameter Phase-2 analysis.
    """
    S = np.linspace(0.001, 0.01, 2000)
    hk, ha, hd = kappa * 0.01, alpha * 0.01, D_surf * 0.01

    def spec(k, a, d):
        return activation_spectrum_nonideal(S, Dg, sigma_g, k, T, a, d)

    g_k = (spec(kappa + hk, alpha, D_surf) - spec(kappa - hk, alpha, D_surf)) / (2 * hk) * kappa
    g_a = (spec(kappa, alpha + ha, D_surf) - spec(kappa, alpha - ha, D_surf)) / (2 * ha) * alpha
    g_d = (spec(kappa, alpha, D_surf + hd) - spec(kappa, alpha, D_surf - hd)) / (2 * hd) * D_surf

    G = np.array([g_k, g_a, g_d])
    FIM = G @ G.T
    eig = np.linalg.eigvalsh(FIM)
    return np.sort(eig)[::-1]

def _report(fname, fig):
    path = os.path.join(OUT_DIR, fname)
    fig.savefig(path, bbox_inches='tight')
    png_path = os.path.splitext(path)[0] + '.png'
    fig.savefig(png_path, bbox_inches='tight', dpi=300)
    plt.close(fig)
    size_kb = os.path.getsize(path) / 1024
    wi, hi = fig.get_size_inches()
    print(f"  -> {fname}  ({wi*25.4:.0f} x {hi*25.4:.0f} mm,  {size_kb:.1f} kB)")
    return path


# ============================================================
# FIGURE 1 — Forward Operator (84 mm single-column)
# ============================================================
def make_fig1():
    print("\n[Figure 1] Forward operator panels")

    D = np.linspace(40e-9, 300e-9, 500)
    T_ref  = 283.15
    D_surf = 70e-9
    alphas = [0.0, 0.10, 0.20, 0.30, 0.40]
    colors_alpha = [GREY, '#56B4E9', BLUE, ORANGE, RED]

    A_clean = kohler_A(T_ref)

    fig, axes = plt.subplots(1, 2, figsize=(W1, W1 * 0.75))
    fig.subplots_adjust(wspace=0.38)

    # Panel a: A_eff / A_clean vs D
    ax = axes[0]
    for alpha, col in zip(alphas, colors_alpha):
        A_eff = np.maximum(A_clean * (1.0 - alpha * np.exp(-D / D_surf)), A_EFF_FLOOR * A_clean)
        lbl = f'a={alpha:.2f}' if alpha > 0 else 'clean'
        ax.plot(D * 1e9, A_eff / A_clean, color=col, lw=0.9, label=lbl)
    ax.set_xlabel('$D$ (nm)')
    ax.set_ylabel('$A_\\mathrm{eff} / A_\\mathrm{clean}$')
    ax.set_xlim(40, 300)
    ax.set_ylim(0.45, 1.05)
    ax.axhline(A_EFF_FLOOR, color='k', lw=0.5, ls=':', alpha=0.6)
    ax.legend(loc='lower right', ncol=1)
    ax.set_title('(a)', loc='left', pad=3, fontsize=7)

    # Panel b: |dA_eff/dD_surf| / A_clean (sensitivity)
    ax = axes[1]
    dD = 1e-9
    for alpha, col in zip(alphas[1:], colors_alpha[1:]):  # skip clean (=0)
        A_plus  = np.maximum(A_clean * (1 - alpha * np.exp(-D / (D_surf + dD))), A_EFF_FLOOR * A_clean)
        A_minus = np.maximum(A_clean * (1 - alpha * np.exp(-D / (D_surf - dD))), A_EFF_FLOOR * A_clean)
        sens = np.abs((A_plus - A_minus) / (2 * dD)) / A_clean
        ax.plot(D * 1e9, sens * 1e9, color=col, lw=0.9, label=f'a={alpha:.2f}')
    ax.set_xlabel('$D$ (nm)')
    ax.set_ylabel(r'$|\partial A_\mathrm{eff}/\partial D_\mathrm{surf}| / A_\mathrm{clean}$  (nm$^{-1}$)')
    ax.set_xlim(40, 300)
    ax.legend(loc='upper right', ncol=1)
    ax.set_title('(b)', loc='left', pad=3, fontsize=7)

    return _report('fig1_forward_operator.pdf', fig)


# ============================================================
# FIGURE 2 — Synthetic bias (174 mm double-column)
# ============================================================
def make_fig2(nc_path):
    print(f"\n[Figure 2] Synthetic bias  <-- {nc_path}")

    ds = xr.open_dataset(nc_path)
    kappa       = ds['kappa'].values
    kappa_fit   = ds['kappa_fit_a'].values
    alpha       = ds['alpha'].values
    D_surf      = ds['D_surf'].values
    ds.close()

    dk = kappa_fit - kappa

    # Read R² vs S_max from ccn_phase2_summary.txt (do not hardcode)
    phase2_txt = os.path.join(os.path.dirname(os.path.dirname(OUT_DIR)),
                               'results', 'summaries', 'ccn_phase2_summary.txt')
    s_labels, r2_alpha_list, r2_dsurf_list = [], [], []
    if os.path.exists(phase2_txt):
        with open(phase2_txt, encoding='utf-8') as f:
            for line in f:
                m = re.match(r'\s*([\d.]+.[\d.]+%)\s*:\s*R\xb2\(a\)=([\d.]+)\s+R\xb2\(D_surf\)=([\d.]+)', line)
                if not m:
                    # Try ASCII fallback
                    m = re.match(r'\s*([0-9.]+.[0-9.]+%)\s*:\s*R2\(alpha\)=([\d.]+)\s+R2\(D_surf\)=([\d.]+)', line)
                if not m:
                    # General pattern
                    m = re.match(r'\s*([\S]+)\s*:\s*R.*?=([\d.]+)\s+R.*?=([\d.]+)', line)
                if m:
                    s_labels.append(m.group(1))
                    r2_alpha_list.append(float(m.group(2)))
                    r2_dsurf_list.append(float(m.group(3)))
    else:
        print(f"  WARNING: {phase2_txt} not found — R2 panel will be empty")

    # Remove entries that don't parse as S ranges
    valid_entries = [(l, a, d) for l, a, d in zip(s_labels, r2_alpha_list, r2_dsurf_list)
                     if '%' in l or re.search(r'\d\.\d', l)]
    if valid_entries:
        s_labels, r2_alpha_list, r2_dsurf_list = zip(*valid_entries)
    else:
        s_labels, r2_alpha_list, r2_dsurf_list = [], [], []

    fig, axes = plt.subplots(1, 3, figsize=(W2, W2 * 0.34))
    fig.subplots_adjust(wspace=0.42)

    # Panel a: dk vs alpha (scatter, 5k sample for render speed)
    ax = axes[0]
    rng = np.random.default_rng(42)
    idx = rng.choice(len(dk), size=min(5000, len(dk)), replace=False)
    sc = ax.scatter(alpha[idx], dk[idx], c=D_surf[idx]*1e9, cmap='plasma',
                    s=1.5, alpha=0.5, rasterized=True, vmin=40, vmax=100)
    cb = plt.colorbar(sc, ax=ax, shrink=0.85)
    cb.set_label('$D_\\mathrm{surf}$ (nm)', fontsize=6)
    cb.ax.tick_params(labelsize=5)
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(r'$\delta\kappa = \kappa_\mathrm{fit} - \kappa_\mathrm{true}$')
    ax.set_title('(a)', loc='left', pad=3, fontsize=7)

    # Panel b: distribution of FIM eigenvalue ratio λ1/λ3 across the dataset.
    # The ratio is strongly α-dependent: ~10x at high α, diverging as α→0 where
    # the D_surf gradient vanishes and the parameter is formally unidentifiable.
    ax = axes[1]
    rng_c = np.random.default_rng(3)
    n_samp = min(600, len(kappa))
    isamp = rng_c.choice(len(kappa), size=n_samp, replace=False)
    ratios = []
    for i in isamp:
        if alpha[i] <= 1e-3:
            continue
        ev = fim_eigenspectrum_3p(kappa=float(kappa[i]), alpha=float(alpha[i]),
                                  D_surf=float(D_surf[i]))
        if ev[2] > 0 and np.isfinite(ev[2]):
            ratios.append(ev[0] / ev[2])
    ratios = np.array(ratios)
    log_r = np.log10(ratios)
    med_r = np.median(ratios)
    p90_r = np.percentile(ratios, 90)
    ax.hist(log_r, bins=np.linspace(0.5, 4.5, 22), color=ORANGE, alpha=0.8,
            edgecolor='none')
    ax.axvline(np.log10(med_r), color='k', lw=0.8, ls='-')
    ax.text(np.log10(med_r), ax.get_ylim()[1] * 0.96, f' median {med_r:.0f}$\\times$',
            ha='left', va='top', fontsize=5.5)
    ax.axvspan(3, 4.5, color=RED, alpha=0.12, lw=0)
    ax.text(0.97, 0.55, 'weak-surfactant\nlimit ($\\alpha\\!\\to\\!0$):\n$10^3$–$10^4\\times$',
            transform=ax.transAxes, ha='right', va='top', fontsize=5, color=RED)
    ax.set_xlabel(r'$\log_{10}(\lambda_1/\lambda_3)$')
    ax.set_ylabel('count')
    ax.set_title('(b)', loc='left', pad=3, fontsize=7)

    # Panel c: R² vs S_max
    ax = axes[2]
    if s_labels:
        x = np.arange(len(s_labels))
        ax.bar(x - 0.18, r2_alpha_list, width=0.32, color=BLUE, label=r'$R^2(\alpha)$')
        ax.bar(x + 0.18, r2_dsurf_list, width=0.32, color=RED, label=r'$R^2(D_\mathrm{surf})$')
        ax.set_xticks(x)
        ax.set_xticklabels(s_labels, fontsize=5)
        ax.set_xlabel('$S_\\mathrm{max}$ range')
        ax.set_ylabel('$R^2$')
        ax.set_ylim(0, 0.7)
        ax.legend(loc='upper left')
        ax.axhline(0.5, color=GREY, lw=0.5, ls=':')
    else:
        ax.text(0.5, 0.5, 'No R2 data\n(ccn_phase2_summary.txt not parsed)',
                ha='center', va='center', transform=ax.transAxes, fontsize=6)
    ax.set_title('(c)', loc='left', pad=3, fontsize=7)

    return _report('fig2_synthetic_bias.pdf', fig)


# ============================================================
# FIGURE 3 — ENA observations  (174 mm double-column)
# ============================================================
# Closure constants — identical to src/ccn_closure.py (volume mixing rule)
RHO_SO4, KAPPA_SO4 = 1.70, 0.61
RHO_ORG, KAPPA_ORG = 1.35, 0.10
RHO_NO3, KAPPA_NO3 = 1.73, 0.67
RHO_CL,  KAPPA_CL  = 1.52, 1.28
MONTH_NAMES = {4: 'Apr', 5: 'May', 6: 'Jun', 7: 'Jul'}


def _partial_r(x, y, z):
    """Partial Pearson correlation r(x, y | z)."""
    from scipy.stats import pearsonr
    rxy = pearsonr(x, y)[0]
    rxz = pearsonr(x, z)[0]
    ryz = pearsonr(y, z)[0]
    return (rxy - rxz * ryz) / np.sqrt((1 - rxz**2) * (1 - ryz**2))


def _closure_df(merged_nc):
    """Reproduce the ccn_closure.py volume-mixing closure on the merged dataset."""
    import pandas as pd
    df = xr.open_dataset(merged_nc).to_dataframe()
    df.index = pd.to_datetime(df.index)
    df = df[df['sulfate_CDCE'].notna() & df['total_organics_CDCE'].notna()].copy()
    df['V_sulfate']  = df['sulfate_CDCE']        / (RHO_SO4 * 1e6)
    df['V_organics'] = df['total_organics_CDCE'] / (RHO_ORG * 1e6)
    df['V_nitrate']  = df['nitrate_CDCE'].fillna(0.0)  / (RHO_NO3 * 1e6)
    df['V_chloride'] = df['chloride_CDCE'].fillna(0.0) / (RHO_CL  * 1e6)
    df['V_total'] = df[['V_sulfate', 'V_organics', 'V_nitrate', 'V_chloride']].sum(axis=1)
    df = df[(df['V_total'] > 0) & df['kappa'].notna()].copy()
    df['kappa_predicted'] = (
        df['V_sulfate'] * KAPPA_SO4 + df['V_organics'] * KAPPA_ORG +
        df['V_nitrate'] * KAPPA_NO3 + df['V_chloride'] * KAPPA_CL
    ) / df['V_total']
    df['delta_kappa'] = df['kappa'] - df['kappa_predicted']
    df['f_org'] = df['V_organics'] / df['V_total']
    df['total_mass'] = (df['sulfate_CDCE'] + df['total_organics_CDCE'] +
                        df['nitrate_CDCE'].fillna(0.0) + df['chloride_CDCE'].fillna(0.0))
    return df[df.index.month.isin([4, 5, 6, 7])].copy()


def make_fig3(merged_nc=None):
    import pandas as pd
    from scipy.stats import pearsonr, spearmanr
    if merged_nc is None:
        merged_nc = os.path.join('ccn_data', 'ccn_acsm_merged.nc')
    if not os.path.exists(merged_nc):
        print(f"\n[Figure 3] SKIPPED — {merged_nc} not found")
        return None

    print(f"\n[Figure 3] ENA observations  <-- {merged_nc}")
    df = _closure_df(merged_nc)
    dk_med = df['delta_kappa'].median()
    print(f"  n={len(df):,}  median δκ={dk_med:+.4f}")

    month_cols = {4: BLUE, 5: GREEN, 6: ORANGE, 7: RED}

    fig, axes = plt.subplots(1, 3, figsize=(W2, W2 * 0.34))
    fig.subplots_adjust(wspace=0.40)

    # Panel a: δκ timeseries (daily median ± IQR band)
    ax = axes[0]
    daily = df['delta_kappa'].resample('1D').agg(['median', lambda s: s.quantile(.25),
                                                  lambda s: s.quantile(.75)])
    daily.columns = ['med', 'q25', 'q75']
    daily = daily.dropna()
    ax.fill_between(daily.index, daily['q25'], daily['q75'], color=GREY, alpha=0.3, lw=0)
    ax.plot(daily.index, daily['med'], color=BLUE, lw=0.7)
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.axhline(dk_med, color=RED, lw=0.7, ls='-')
    ax.text(0.97, 0.06, f'median {dk_med:+.3f}', transform=ax.transAxes,
            ha='right', va='bottom', fontsize=5.5, color=RED)
    ax.set_ylabel(r'$\delta\kappa = \kappa_\mathrm{obs} - \kappa_\mathrm{pred}$')
    ax.set_xlabel('2023')
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.set_title('(a)', loc='left', pad=3, fontsize=7)

    # Panel b: monthly boxplots
    ax = axes[1]
    months = [4, 5, 6, 7]
    box_data = [df[df.index.month == m]['delta_kappa'].values for m in months]
    bplot = ax.boxplot(box_data, patch_artist=True, widths=0.55,
                       flierprops=dict(marker='.', ms=1.2, alpha=0.25))
    for patch, m in zip(bplot['boxes'], months):
        patch.set_facecolor(month_cols[m])
        patch.set_alpha(0.7)
    for line in bplot['medians']:
        line.set_color('k'); line.set_linewidth(0.8)
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.set_xticklabels([f'{MONTH_NAMES[m]}\n(n={len(df[df.index.month==m]):,})'
                        for m in months], fontsize=5.5)
    ax.set_ylabel(r'$\delta\kappa$')
    ax.set_title('(b)', loc='left', pad=3, fontsize=7)

    # Panel c: δκ vs organic volume fraction + partial r
    ax = axes[2]
    x = df['f_org'].values
    y = df['delta_kappa'].values
    rng = np.random.default_rng(11)
    idx = rng.choice(len(x), size=min(4000, len(x)), replace=False)
    for m in months:
        mm = np.asarray(df.index.month == m)[idx]
        ax.scatter(x[idx][mm], y[idx][mm], c=month_cols[m], s=1.5, alpha=0.4,
                   rasterized=True, label=MONTH_NAMES[m])
    slope, intercept = np.polyfit(x, y, 1)
    xl = np.linspace(x.min(), x.max(), 100)
    ax.plot(xl, slope * xl + intercept, color='k', lw=0.8)
    ax.axhline(0, color='k', lw=0.5, ls='--')
    r_p = pearsonr(x, y)[0]
    pr = _partial_r(x, y, df['total_mass'].values)
    ax.text(0.04, 0.96, f'$r$ = {r_p:+.2f}\n$r_\\mathrm{{partial}}$ = {pr:+.2f}',
            transform=ax.transAxes, ha='left', va='top', fontsize=5.5)
    ax.set_xlabel(r'organic volume fraction $f_\mathrm{org}$')
    ax.set_ylabel(r'$\delta\kappa$')
    ax.legend(loc='lower right', ncol=2, handletextpad=0.2, columnspacing=0.6,
              markerscale=2)
    ax.set_title('(c)', loc='left', pad=3, fontsize=7)

    return _report('fig3_ena_observations.pdf', fig)


# ============================================================
# FIGURE 4 — Nd error propagation (174 mm double-column)
# ============================================================
def make_fig4(nc_path):
    print(f"\n[Figure 4] Nd error propagation  <-- {nc_path}")

    ds = xr.open_dataset(nc_path)
    Dg     = ds['Dg'].values
    kappa  = ds['kappa'].values
    alpha  = ds['alpha'].values
    D_surf = ds['D_surf'].values
    T_a    = ds['T_a'].values
    k_fit  = ds['kappa_fit_a'].values
    ds.close()

    N = len(Dg)
    print(f"  Computing Nd error for {N:,} pairs (vectorized)...")

    # ── Vectorized non-ideal activation ──────────────────────────────────────
    n_quad  = 100
    ln_sg   = np.log(SG_FIXED)
    t_grid  = np.linspace(-4.0, 4.0, n_quad)          # (n_quad,)
    dln_D   = (8.0 * ln_sg) / (n_quad - 1)
    pdf_t   = (1.0 / (np.sqrt(2.0 * np.pi) * ln_sg)) * np.exp(-0.5 * t_grid**2)  # (n_quad,)

    ln_Dg   = np.log(Dg)                               # (N,)
    ln_D_grid = ln_Dg[:, None] + t_grid[None, :] * ln_sg  # (N, n_quad)
    D_grid  = np.exp(ln_D_grid)                        # (N, n_quad)

    A_clean = kohler_A(T_a)                            # (N,)
    A_clean2 = A_clean[:, None]
    A_eff   = np.maximum(
        A_clean2 * (1.0 - alpha[:, None] * np.exp(-D_grid / D_surf[:, None])),
        A_EFF_FLOOR * A_clean2
    )                                                   # (N, n_quad)
    Sc_grid = np.sqrt((4.0 * A_eff**3) / (27.0 * kappa[:, None] * D_grid**3))
    activated_true = Sc_grid < S_MAX                   # (N, n_quad)
    f_true  = np.clip((activated_true * pdf_t[None, :]).sum(axis=1) * dln_D, 0.0, 1.0)

    # ── Vectorized ideal activation (biased kappa) ────────────────────────────
    A_b = kohler_A(T_a)
    Dc  = np.cbrt(4.0 * A_b**3 / (27.0 * k_fit * S_MAX**2))
    f_biased = np.clip(0.5 * (1.0 - erf((np.log(Dc) - ln_Dg) / (np.sqrt(2.0) * ln_sg))),
                       0.0, 1.0)

    # ── Nd error ──────────────────────────────────────────────────────────────
    Nd_true   = f_true   * N_TOT
    Nd_biased = f_biased * N_TOT

    valid         = Nd_true > 10.0
    Nd_true_v     = Nd_true[valid]
    Nd_biased_v   = Nd_biased[valid]
    alpha_v       = alpha[valid]
    Dg_v          = Dg[valid]
    rel_err       = (Nd_biased_v - Nd_true_v) / Nd_true_v * 100.0

    low_m  = alpha_v < 0.1
    med_m  = (alpha_v >= 0.1) & (alpha_v < 0.25)
    high_m = alpha_v >= 0.25

    print(f"  Valid pairs: {valid.sum():,}  ({valid.sum()/N*100:.1f}%)")
    print(f"  Median rel err: {np.median(rel_err):+.2f}%")
    print(f"  90th pct:       {np.percentile(rel_err, 90):+.2f}%")
    print(f"  Low/med/high mean: {np.mean(rel_err[low_m]):+.2f}% / "
          f"{np.mean(rel_err[med_m]):+.2f}% / {np.mean(rel_err[high_m]):+.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(W2, W2 * 0.34))
    fig.subplots_adjust(wspace=0.52)

    # Panel a: scatter dNd/Nd vs alpha, colour = Dg
    ax = axes[0]
    rng = np.random.default_rng(7)
    idx = rng.choice(len(rel_err), size=min(8000, len(rel_err)), replace=False)
    sc = ax.scatter(alpha_v[idx], rel_err[idx], c=Dg_v[idx]*1e9,
                    cmap='viridis', s=1.5, alpha=0.4, rasterized=True, vmin=40, vmax=220)
    cb = plt.colorbar(sc, ax=ax, shrink=0.85, fraction=0.046, pad=0.03)
    cb.set_label('$D_g$ (nm)', fontsize=6, labelpad=1)
    cb.ax.tick_params(labelsize=5)
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.set_xlabel(r'$\alpha$')
    ax.set_ylabel(r'$\Delta N_d / N_d^\mathrm{true}$ (%)')
    ax.set_ylim(-60, 110)
    ax.set_title('(a)', loc='left', pad=3, fontsize=7)
    # annotate medians
    for mask, lbl, xpos in [(low_m, r'$\alpha<0.1$', 0.04),
                             (med_m, r'$0.1\!-\!0.25$', 0.175),
                             (high_m, r'$\alpha\geq0.25$', 0.335)]:
        med_v = np.median(rel_err[mask])
        ax.annotate(f'{med_v:+.0f}%', xy=(xpos, med_v),
                    xytext=(xpos, med_v + 15),
                    fontsize=5, ha='center',
                    arrowprops=dict(arrowstyle='->', lw=0.5))

    # Panel b: boxplots by regime
    ax = axes[1]
    box_data = [rel_err[low_m], rel_err[med_m], rel_err[high_m]]
    blabels  = [f'$\\alpha<0.1$\n(n={low_m.sum():,})',
                f'$0.1\\!-\\!0.25$\n(n={med_m.sum():,})',
                f'$\\alpha\\geq0.25$\n(n={high_m.sum():,})']
    bplot = ax.boxplot(box_data, patch_artist=True, notch=False,
                       widths=0.5, flierprops=dict(marker='.', ms=1.5, alpha=0.3))
    for patch, col in zip(bplot['boxes'], [BLUE, ORANGE, RED]):
        patch.set_facecolor(col)
        patch.set_alpha(0.7)
    for el in ['medians']:
        for line in bplot[el]:
            line.set_color('k')
            line.set_linewidth(0.8)
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(blabels, fontsize=5.5)
    ax.set_ylabel(r'$\Delta N_d / N_d^\mathrm{true}$ (%)')
    ax.axhline(0, color='k', lw=0.5, ls='--')
    ax.set_title('(b)', loc='left', pad=3, fontsize=7)

    # Panel c: ENA Nd bias vs updraft w under an ARG S_max closure
    ax = axes[2]
    arg_csv = os.path.join('ccn_data', 'sensitivity', 'arg_wsweep.csv')
    if os.path.exists(arg_csv):
        import pandas as pd
        adf = pd.read_csv(arg_csv).sort_values('w')
        w = adf['w'].values
        # marine-Sc weak-to-moderate updraft band
        ax.axvspan(0.1, 0.3, color=GREY, alpha=0.12, lw=0)
        import matplotlib.transforms as _mtr
        _bt = _mtr.blended_transform_factory(ax.transData, ax.transAxes)
        ax.text(0.173, 0.04, 'marine Sc', ha='center', va='bottom',
                fontsize=5, color='0.4', transform=_bt)
        ax.plot(w, adf['relNd_full_pct'], color=RED, lw=1.0, marker='o', ms=3,
                label='full deficit\n$\\delta\\kappa=0.154$')
        ax.plot(w, adf['relNd_irreducible_pct'], color=BLUE, lw=1.0, marker='o',
                ms=3, label='irreducible\n$\\delta\\kappa=0.118$')
        ax.axhline(0, color='k', lw=0.5, ls='--')
        ax.set_xlabel(r'updraft $w$ (m s$^{-1}$)')
        ax.set_ylabel(r'median $\Delta N_d / N_d$ (\%)' if False
                      else r'median $\Delta N_d / N_d$ (%)')
        ax.set_xscale('log')
        ax.set_xticks([0.1, 0.2, 0.3, 0.5, 1.0])
        ax.set_xticklabels(['0.1', '0.2', '0.3', '0.5', '1.0'])
        ax.legend(loc='upper right', fontsize=5)
    else:
        ax.text(0.5, 0.5, 'arg_wsweep.csv\nnot found',
                ha='center', va='center', transform=ax.transAxes, fontsize=6)
    ax.set_title('(c)', loc='left', pad=3, fontsize=7)

    return _report('fig4_nd_propagation.pdf', fig)


# ============================================================
# MAIN
# ============================================================
if __name__ == '__main__':
    NC_V71 = os.path.join('data', 'synthetic', 'ccn_activation_dataset_v71.nc')

    print('='*60)
    print('GRL Figure Generation')
    print('='*60)

    make_fig1()

    if os.path.exists(NC_V71):
        make_fig2(NC_V71)
    else:
        print(f'\n[Figure 2] SKIPPED — {NC_V71} not found')

    make_fig3(os.path.join('ccn_data', 'ccn_acsm_merged.nc'))

    if os.path.exists(NC_V71):
        make_fig4(NC_V71)
    else:
        print(f'\n[Figure 4] SKIPPED — {NC_V71} not found')

    print('\nDone. Files in:', OUT_DIR)
