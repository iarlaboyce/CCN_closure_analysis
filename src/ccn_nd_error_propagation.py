"""
ccn_nd_error_propagation.py
===========================
Next Step 1: Translating kappa structural bias into Nd error.

Evaluates how the misspecified surface tension physics (absorbed into 
kappa_eff) propagates into errors in predicted cloud droplet number 
concentration (Nd) under typical marine stratocumulus conditions.

Outputs:
    ccn_nd_error_propagation.png
    ccn_nd_error_summary.txt
"""

import numpy as np
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.special import erf
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

NC_FILE = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_v72.nc')
PNG_OUT = 'ccn_nd_error_propagation.png'
TXT_OUT = 'ccn_nd_error_summary.txt'

# ── Physical Constants ───────────────────────────────────────────────────────
MW        = 0.018015
R         = 8.314
RHO_W     = 1000.0
SIGMA_MIN = 1e-3
SG_FIXED  = 1.75
A_EFF_FLOOR = 0.50

# Marine Stratocumulus Conditions
S_MAX = 0.002  # 0.2% supersaturation (typical for marine updrafts)
N_TOT = 250.0  # cm^-3 (typical marine accumulation mode concentration)

# ── Physics Core ─────────────────────────────────────────────────────────────

def kohler_A(T):
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def get_activation_fraction_ideal(S, Dg, sigma_g, kappa, T):
    """Ideal Köhler activation using effective kappa."""
    A = kohler_A(T)
    Dc = np.cbrt(4.0 * A**3 / (27.0 * kappa * S**2))
    ln_sg = np.log(sigma_g)
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg)))

def get_activation_fraction_nonideal(S, Dg, sigma_g, kappa, T, alpha, D_surf, n_quad=200):
    """True activation explicitly resolving the surface phase."""
    A_clean = kohler_A(T)
    ln_sg = np.log(sigma_g)
    ln_Dg = np.log(Dg)
    
    # Integrate over the lognormal size distribution
    ln_D_grid = np.linspace(ln_Dg - 4.0*ln_sg, ln_Dg + 4.0*ln_sg, n_quad)
    D_grid = np.exp(ln_D_grid)
    dln_D = ln_D_grid[1] - ln_D_grid[0]
    
    pdf = (1.0 / (np.sqrt(2.0*np.pi) * ln_sg)) * np.exp(-0.5*((ln_D_grid - ln_Dg)/ln_sg)**2)
    
    A_eff = np.maximum(A_clean * (1.0 - alpha * np.exp(-D_grid / D_surf)), A_EFF_FLOOR * A_clean)
    Sc_grid = np.sqrt((4.0 * A_eff**3) / (27.0 * kappa * D_grid**3))
    
    activated = (Sc_grid < S)
    f_act = (activated * pdf).sum() * dln_D
    return np.clip(f_act, 0.0, 1.0)

# ── Main Execution ───────────────────────────────────────────────────────────

def run_propagation():
    print(f"\n{'='*70}")
    print("ND ERROR PROPAGATION: Marine Stratocumulus (S_max = 0.2%)")
    print(f"{'='*70}")

    ds = xr.open_dataset(NC_FILE)
    
    # Extract data (use Environment A for the simulation)
    Dg     = ds['Dg'].values
    kappa  = ds['kappa'].values
    alpha  = ds['alpha'].values
    D_surf = ds['D_surf'].values
    T_a    = ds['T_a'].values
    k_fit  = ds['kappa_fit_a'].values  # The structurally biased effective kappa
    
    n_samples = len(Dg)
    print(f"Loaded {n_samples:,} synthetic parameter sets.")
    
    f_true   = np.zeros(n_samples)
    f_biased = np.zeros(n_samples)
    
    print("Simulating cloud droplet activation...")
    for i in range(n_samples):
        # 1. True Physics (Nature)
        f_true[i] = get_activation_fraction_nonideal(
            S_MAX, Dg[i], SG_FIXED, kappa[i], T_a[i], alpha[i], D_surf[i]
        )
        # 2. Misspecified Physics (Model prediction using effective kappa)
        f_biased[i] = get_activation_fraction_ideal(
            S_MAX, Dg[i], SG_FIXED, k_fit[i], T_a[i]
        )

    # Convert to Nd and compute relative error
    Nd_true = f_true * N_TOT
    Nd_biased = f_biased * N_TOT
    
    # Filter out cases where virtually nothing activates to avoid division-by-zero noise
    valid = Nd_true > 10.0  
    Nd_true = Nd_true[valid]
    Nd_biased = Nd_biased[valid]
    alpha_valid = alpha[valid]
    
    rel_error_pct = ((Nd_biased - Nd_true) / Nd_true) * 100.0
    
    # Stratify by surfactant loading
    low_org  = rel_error_pct[alpha_valid < 0.1]
    med_org  = rel_error_pct[(alpha_valid >= 0.1) & (alpha_valid < 0.25)]
    high_org = rel_error_pct[alpha_valid >= 0.25]

    # ── Plotting ─────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Propagation of $\kappa_\mathrm{eff}$ Structural Bias to Cloud Droplet Number ($N_d$)\nMarine Stratocumulus Regime ($S_\mathrm{max} = 0.2\%$, $N_\mathrm{tot} = 250$ cm$^{-3}$)', fontweight='bold')
    
    # Panel 1: Scatter of error vs alpha
    ax = axes[0]
    sc = ax.scatter(alpha_valid, rel_error_pct, c=Dg[valid]*1e9, cmap='viridis', s=5, alpha=0.5, rasterized=True)
    plt.colorbar(sc, ax=ax, label='Dry Diameter $D_g$ (nm)')
    ax.axhline(0, color='k', linestyle='--', alpha=0.5)
    ax.set_xlabel(r'Surfactant Depression Fraction ($\alpha$)')
    ax.set_ylabel(r'$\Delta N_d / N_d$ (%)')
    ax.set_title('Prediction Error vs. Organic Loading')
    ax.set_ylim([-50, 100])
    
    # Panel 2: Boxplots by regime
    ax = axes[1]
    box_data = [low_org, med_org, high_org]
    labels = [r'$\alpha < 0.1$' + f'\n(n={len(low_org)})', 
              r'$0.1 \leq \alpha < 0.25$' + f'\n(n={len(med_org)})', 
              r'$\alpha \geq 0.25$' + f'\n(n={len(high_org)})']
    
    bplot = ax.boxplot(box_data, patch_artist=True, notch=True)
    colors = ['#3498DB', '#F39C12', '#E74C3C']
    for patch, color in zip(bplot['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
        
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(labels)
    ax.set_ylabel(r'Relative $N_d$ Error (%)')
    ax.set_title('Error Stratified by Surfactant Regime')
    ax.axhline(0, color='k', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=150)
    print(f"✓ Plot saved to {PNG_OUT}")
    
    # ── Summary ──────────────────────────────────────────────────────────────
    lines = [
        "═══ Nd Error Propagation Summary ══════════════════════════",
        f" Simulation: Marine Sc (S_max = {S_MAX*100}%, N_tot = {N_TOT} cm^-3)",
        f" Total valid populations: {len(Nd_true):,}",
        "",
        " ── Global Error Metrics ──",
        f" Mean Relative Error:   {np.mean(rel_error_pct):+.2f}%",
        f" Median Relative Error: {np.median(rel_error_pct):+.2f}%",
        f" 90th Percentile Error: {np.percentile(rel_error_pct, 90):+.2f}%",
        "",
        " ── Stratified by Surfactant Loading (alpha) ──",
        f" Low Organics (<0.1)    Mean Error: {np.mean(low_org):+.2f}%",
        f" Med Organics (0.1-0.25)Mean Error: {np.mean(med_org):+.2f}%",
        f" High Organics (>0.25)  Mean Error: {np.mean(high_org):+.2f}%",
        "═══════════════════════════════════════════════════════════"
    ]
    
    with open(TXT_OUT, 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines))
    print('\n' + '\n'.join(lines))

if __name__ == '__main__':
    run_propagation()