"""
ccn_classical_ablation.py
=========================
Classical physics baseline for API-VAE ablation study.

Fits (α, D_surf) directly by minimising the joint residual:
  ||f_obs_a - f_nonideal(Dg, κ, T_a, α, D_surf)||²
  + ||f_obs_b - f_nonideal(Dg, κ, T_b, α, D_surf)||²

using scipy.optimize.least_squares (Levenberg-Marquardt via bounded TRF).

Both environments share the same (α, D_surf) — identical constraint to API-VAE.
Dg, κ, T are treated as known inputs — identical to v7 task definition.

Outputs:
    ccn_classical_evaluation.png
    ccn_classical_evaluation.txt   ← same format as eval_ccn.py for table comparison

Runtime: ~50k fits × ~200 Jacobian evals each — uses multiprocessing.
Expected: ~5–15 min on 20 cores depending on convergence.
"""

import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import least_squares
from scipy.special import erf
from multiprocessing import Pool
import time
from tqdm import tqdm
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

NC_FILE   = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_v72.nc')
PNG_OUT   = 'ccn_classical_evaluation.png'
TXT_OUT   = 'ccn_classical_evaluation.txt'

# ── Physical constants (mirrors ccn_data_v7.py exactly) ──────────────────────
MW        = 0.018015
R         = 8.314
RHO_W     = 1000.0
SIGMA_MIN = 1e-3
SG_FIXED  = 1.75
A_EFF_FLOOR = 0.50

ALPHA_MIN, ALPHA_MAX   = 0.0,   0.4
DSURF_MIN, DSURF_MAX = 40e-9, 100e-9

S_LEVELS = np.logspace(np.log10(0.1), np.log10(1.0), 12) / 100.0

# ── Physics (mirrors ccn_data_v7.py) ─────────────────────────────────────────

def kohler_A(T):
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def activation_spectrum_nonideal(S_levels, Dg, sigma_g, kappa, T,
                                  alpha, D_surf, n_quad=100):
    """Vectorised over S_levels. n_quad=100 for speed (vs 200 in data gen)."""
    A_clean  = kohler_A(T)
    ln_sg    = np.log(sigma_g)
    ln_Dg    = np.log(Dg)
    ln_D     = np.linspace(ln_Dg - 4*ln_sg, ln_Dg + 4*ln_sg, n_quad)
    D_grid   = np.exp(ln_D)
    dln_D    = ln_D[1] - ln_D[0]

    pdf = (1.0 / (np.sqrt(2*np.pi) * ln_sg)) * \
          np.exp(-0.5 * ((ln_D - ln_Dg) / ln_sg)**2)

    A_eff   = np.maximum(A_clean * (1.0 - alpha * np.exp(-D_grid / D_surf)),
                         A_EFF_FLOOR * A_clean)
    Sc_grid = np.sqrt((4.0 * A_eff**3) / (27.0 * kappa * D_grid**3))

    activated = (Sc_grid[None, :] < np.asarray(S_levels)[:, None])
    f_act     = (activated * pdf[None, :]).sum(axis=1) * dln_D

    return np.clip(f_act, 0.0, 1.0)

# ── Per-pair joint fit ────────────────────────────────────────────────────────

def fit_one_pair(args):
    """
    Joint least-squares fit of (α, D_surf) using both environments.
    Returns dict of results for one pair.
    """
    (f_obs_a, f_obs_b,
     Dg, kappa,
     T_a, T_b,
     alpha_true, D_surf_true,
     I_tilde) = args

    def residual(params):
        alpha, D_surf = params
        f_a = activation_spectrum_nonideal(
            S_LEVELS, Dg, SG_FIXED, kappa, T_a, alpha, D_surf
        )
        f_b = activation_spectrum_nonideal(
            S_LEVELS, Dg, SG_FIXED, kappa, T_b, alpha, D_surf
        )
        return np.concatenate([f_a - f_obs_a, f_b - f_obs_b])

    # Multi-start: 3 initial guesses covering parameter space
    starts = [
        [0.05, 40e-9],
        [0.20, 60e-9],
        [0.35, 80e-9],
    ]
    bounds = ([ALPHA_MIN, DSURF_MIN], [ALPHA_MAX, DSURF_MAX])

    best_cost   = np.inf
    best_result = None

    for x0 in starts:
        try:
            res = least_squares(residual, x0, bounds=bounds,
                                method='trf', max_nfev=300, ftol=1e-6)
            if res.cost < best_cost:
                best_cost   = res.cost
                best_result = res
        except Exception:
            continue

    if best_result is None:
        alpha_fit, D_surf_fit = 0.2, 80e-9   # fallback
        converged = False
    else:
        alpha_fit  = float(best_result.x[0])
        D_surf_fit = float(best_result.x[1])
        converged  = best_result.success

    # Per-pair reconstruction MSE at fitted params
    f_a_fit = activation_spectrum_nonideal(
        S_LEVELS, Dg, SG_FIXED, kappa, T_a, alpha_fit, D_surf_fit
    )
    f_b_fit = activation_spectrum_nonideal(
        S_LEVELS, Dg, SG_FIXED, kappa, T_b, alpha_fit, D_surf_fit
    )
    recon_mse = 0.5 * (
        np.mean((f_a_fit - f_obs_a)**2) +
        np.mean((f_b_fit - f_obs_b)**2)
    )

    return {
        'alpha_fit':   np.float32(alpha_fit),
        'D_surf_fit':  np.float32(D_surf_fit),
        'alpha_true':  np.float32(alpha_true),
        'D_surf_true': np.float32(D_surf_true),
        'I_tilde':     np.float32(I_tilde),
        'recon_mse':   np.float32(recon_mse),
        'converged':   converged,
        'cost':        np.float32(best_cost),
    }

# ── Load test split ───────────────────────────────────────────────────────────

def load_test_split(nc_file):
    ds  = xr.open_dataset(nc_file)
    n   = ds.sizes['pair']
    lo  = int(n * 0.9)   # test split: last 10% — matches CCNDatasetPaired
    idx = slice(lo, n)

    def g(key):
        return ds[key].values[idx]

    data = dict(
        f_obs_a    = g('f_obs_a'),
        f_obs_b    = g('f_obs_b'),
        Dg         = g('Dg'),
        kappa      = g('kappa'),
        T_a        = g('T_a'),
        T_b        = g('T_b'),
        alpha      = g('alpha'),
        D_surf     = g('D_surf'),
        # FIX: Point to the v7.1 causal FIM parameter
        I_tilde    = g('I_tilde_Dsurf_norm') if 'I_tilde_Dsurf_norm' in ds.data_vars else np.full(n - lo, np.nan),
    )
    ds.close()
    print(f'Test split: {len(data["Dg"]):,} pairs')
    return data

# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(results):
    from sklearn.metrics import r2_score

    alpha_fit  = np.array([r['alpha_fit']  for r in results])
    D_surf_fit = np.array([r['D_surf_fit'] for r in results])
    alpha_true = np.array([r['alpha_true'] for r in results])
    D_surf_true= np.array([r['D_surf_true']for r in results])
    I_tilde    = np.array([r['I_tilde']    for r in results])
    recon_mse  = np.array([r['recon_mse']  for r in results])
    converged  = np.array([r['converged']  for r in results])

    r2_a  = r2_score(alpha_true,  alpha_fit)
    active = alpha_true > 0.15
    r2_ds = r2_score(D_surf_true[active], D_surf_fit[active]) if active.sum() > 10 else np.nan

    # Regime-stratified R²(α) by I_tilde quartile
    valid_I = np.isfinite(I_tilde)
    regime_r2 = {}
    
    if valid_I.sum() > 40:
        # FIX: Implement pandas qcut to prevent identical bin edge crashes
        df_I = pd.DataFrame({
            'I_tilde': I_tilde[valid_I], 
            'alpha_true': alpha_true[valid_I], 
            'alpha_fit': alpha_fit[valid_I]
        })
        df_I['FIM_Bin'], bin_edges = pd.qcut(df_I['I_tilde'], q=4, retbins=True, labels=False, duplicates='drop')
        actual_n_bins = len(bin_edges) - 1
        
        for b in range(actual_n_bins):
            bin_data = df_I[df_I['FIM_Bin'] == b]
            label  = f'Q{b+1} [{bin_edges[b]:.2f},{bin_edges[b+1]:.2f}]'
            regime_r2[label] = r2_score(bin_data['alpha_true'], bin_data['alpha_fit']) \
                               if len(bin_data) > 10 else np.nan
    else:
        print('  ⚠ I_tilde_Dsurf_norm absent from dataset — regime analysis skipped')
        for i in range(1, 5):
            regime_r2[f'Q{i} [N/A]'] = np.nan

    return dict(
        alpha_fit   = alpha_fit,
        D_surf_fit  = D_surf_fit,
        alpha_true  = alpha_true,
        D_surf_true = D_surf_true,
        I_tilde     = I_tilde,
        recon_mse   = recon_mse,
        converged   = converged,
        r2_alpha    = r2_a,
        r2_D_surf   = r2_ds,
        regime_r2   = regime_r2,
        active      = active,
    )

# ── Print ─────────────────────────────────────────────────────────────────────

ds = xr.open_dataset(NC_FILE)
print(ds.attrs['DG_MIN'], ds.attrs['DG_MAX'])  # should be 8e-8, 2.2e-7

def print_results(m):
    sep = '='*70
    print(f'\n{sep}')
    print('MODEL : CLASSICAL PHYSICS (joint least-squares, both envs)')
    print(sep)
    print(f'\n── Closure Recovery ─────────────────────────────────────────────────')
    print(f'  α recovery (global)          R² = {m["r2_alpha"]:.3f}')
    print(f'  D_surf recovery (α>0.15)     R² = {m["r2_D_surf"]:.3f}')
    print(f'  Recon MSE                       = {m["recon_mse"].mean():.5f}')
    print(f'  Converged                       = {m["converged"].mean()*100:.1f}%')

    print(f'\n── Regime-stratified α recovery (I_tilde quartiles) ─────────────────')
    for label, r2 in m['regime_r2'].items():
        print(f'  {label:28s}  R² = {r2:.3f}')

    print(f'\n── Note: no invariance metric (single fit per pair, not latent model) ─')
    print(sep)

# ── Save txt ──────────────────────────────────────────────────────────────────

def save_txt(m, path):
    lines = [
        'model=classical',
        f'r2_alpha={m["r2_alpha"]:.4f}',
        f'r2_D_surf={m["r2_D_surf"]:.4f}',
        f'recon_mse={m["recon_mse"].mean():.6f}',
        f'converged_pct={m["converged"].mean()*100:.1f}',
        'inv_mean=N/A',
        'corr_I_inv=N/A',
    ]
    for label, r2 in m['regime_r2'].items():
        key = label.replace(' ','').replace('[','_').replace(']','').replace(',','_')
        lines.append(f'regime_{key}_r2={r2:.4f}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'✓ Summary → {path}')

# ── Plot ──────────────────────────────────────────────────────────────────────

def plot_results(m):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Classical Physics Baseline — Joint Least-Squares Fit',
                 fontsize=12, fontweight='bold')

    # α recovery
    ax = axes[0, 0]
    ax.scatter(m['alpha_true'], m['alpha_fit'],
               c=m['I_tilde'], cmap='plasma', s=6, alpha=0.4, rasterized=True)
    ax.plot([0, 0.4], [0, 0.4], 'k--', lw=1.5)
    ax.set_xlabel('True α'); ax.set_ylabel('Fitted α')
    ax.set_title(f'α Recovery  R²={m["r2_alpha"]:.3f}')

    # D_surf recovery
    ax = axes[0, 1]
    ax.scatter(m['D_surf_true'][~m['active']]*1e9, m['D_surf_fit'][~m['active']]*1e9,
               alpha=0.15, s=5, c='grey', label='α<0.15', rasterized=True)
    ax.scatter(m['D_surf_true'][m['active']]*1e9,  m['D_surf_fit'][m['active']]*1e9,
               alpha=0.5,  s=7, c='#DD8452', label='α>0.15', rasterized=True)
    ax.plot([40, 100], [40, 100], 'k--', lw=1.5)
    ax.set_xlabel('True D_surf (nm)'); ax.set_ylabel('Fitted D_surf (nm)')
    ax.set_title(f'D_surf Recovery (α>0.15)  R²={m["r2_D_surf"]:.3f}')
    ax.legend(fontsize=8)

    # Regime R²
    ax = axes[1, 0]
    labels = list(m['regime_r2'].keys())
    vals   = [m['regime_r2'][l] for l in labels]
    colors = ['#888888' if not np.isfinite(v) else
              '#E74C3C' if v < 0.3 else '#F39C12' if v < 0.6 else '#2ECC71'
              for v in vals]
    ax.bar(range(len(labels)), vals, color=colors, edgecolor='white')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.split(' ')[0] for l in labels], fontsize=9)
    ax.axhline(m['r2_alpha'], color='k', ls='--', lw=1,
               label=f'global R²={m["r2_alpha"]:.3f}')
    ax.set_xlabel('I_tilde quartile'); ax.set_ylabel('R²(α)')
    ax.set_title('Regime-stratified α recovery')
    finite_vals = [v for v in vals if np.isfinite(v)]
    ylim_lo = min(min(finite_vals) - 0.05, -0.1) if finite_vals else -0.1
    ax.set_ylim([ylim_lo, 1.0])
    ax.legend(fontsize=8)

    # Recon MSE distribution
    ax = axes[1, 1]
    ax.hist(m['recon_mse'], bins=40, color='#4C72B0', alpha=0.7, edgecolor='none')
    ax.set_xlabel('Recon MSE (joint fit)')
    ax.set_ylabel('Count')
    ax.set_title(f'Recon MSE  mean={m["recon_mse"].mean():.5f}\n'
                 f'Convergence: {m["converged"].mean()*100:.1f}%')

    plt.tight_layout()
    plt.savefig(PNG_OUT, dpi=150, bbox_inches='tight')
    print(f'✓ Figure  → {PNG_OUT}')
    plt.close(fig)

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print(f'\n{"="*70}')
    print('CLASSICAL PHYSICS ABLATION — joint least-squares (α, D_surf)')
    print(f'{"="*70}')

    data  = load_test_split(NC_FILE)
    n     = len(data['Dg'])

    args = [
        (data['f_obs_a'][i], data['f_obs_b'][i],
         data['Dg'][i],      data['kappa'][i],
         data['T_a'][i],     data['T_b'][i],
         data['alpha'][i],   data['D_surf'][i],
         data['I_tilde'][i])
        for i in range(n)
    ]

    import os
    safe_cores = max(1, os.cpu_count() - 2)
    print(f'Fitting {n:,} pairs using {safe_cores} cores...')
    print('(3 multi-starts × TRF least-squares per pair)')

    t0 = time.time()
    with Pool(processes=safe_cores) as pool:
        results = list(tqdm(pool.imap(fit_one_pair, args, chunksize=50),
                            total=n))
    elapsed = time.time() - t0
    print(f'Fitting complete: {elapsed:.1f}s ({elapsed/n*1000:.1f}ms/pair)')

    m = compute_metrics(results)
    print_results(m)
    plot_results(m)
    save_txt(m, TXT_OUT)

    print(f'\n{"="*70}')
    print('ABLATION TABLE (copy into paper)')
    print(f'{"="*70}')
    print(f'{"Metric":<35} {"Classical":>10} {"VAE":>10} {"API-VAE":>10}')
    print('-'*67)
    print(f'{"R²(α)":<35} {m["r2_alpha"]:>10.3f} {"0.018":>10} {"0.575":>10}')
    print(f'{"R²(D_surf, α>0.15)":<35} {m["r2_D_surf"]:>10.3f} {"0.006":>10} {"0.230":>10}')
    print(f'{"Recon MSE":<35} {m["recon_mse"].mean():>10.5f} {"0.00045":>10} {"~0.0005":>10}')
    print(f'{"Convergence":<35} {m["converged"].mean()*100:>9.1f}% {"N/A":>10} {"N/A":>10}')
    print(f'{"Invariance mean":<35} {"N/A":>10} {"1.141":>10} {"0.146":>10}')


if __name__ == '__main__':
    main()