"""
eval_ccn.py  (v2 - Integrated FIM Diagnostic)
=============================================
Model-agnostic evaluation for API-VAE ablation study.

Usage:
    python eval_ccn.py --model apivae  --weights ccn_apivae_best.pth --latent_dim 2
    python eval_ccn.py --model vae     --weights ccn_vae_ablation_best.pth --latent_dim 2

Outputs:
    <weights_stem>_evaluation.png
    <weights_stem>_evaluation.txt
    <weights_stem>_fim_diagnostic.png  ← Identifiability limit plot
"""

import argparse
import torch
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

from ccn_data import CCNDatasetPaired
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

# ── Physical bounds (mirrors ccn_model.py) ───────────────────────────────────
DG_MIN, DG_MAX       = 80e-9, 220e-9
KAPPA_MIN, KAPPA_MAX = 0.01, 1.2
T_MIN, T_MAX         = 258.0, 303.0
P_MIN, P_MAX         = 700.0, 1013.0
DS_SCALE             = 3e-4

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NC_FILE    = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_v72.nc')
BATCH_SIZE = 256

# ============================================================
# MODEL LOADING
# ============================================================

def load_model(model_type, weights_path, s_levels, latent_dim=2):
    if model_type == 'apivae':
        from ccn_model import SurfactantAPIVAE
        model = SurfactantAPIVAE(s_levels, device=DEVICE, latent_dim_y=latent_dim).to(DEVICE)
        model.load_state_dict(
            torch.load(weights_path, map_location=DEVICE, weights_only=True)
        )
        return model, 'apivae'

    elif model_type == 'vae':
        from ccn_ablation_B import VanillaVAE
        model = VanillaVAE(n_s=len(s_levels), latent_dim=latent_dim).to(DEVICE)
        model.load_state_dict(
            torch.load(weights_path, map_location=DEVICE, weights_only=True)
        )
        return model, 'vae'

    else:
        raise ValueError(f"Unknown model type '{model_type}'. Use 'apivae' or 'vae'.")


# ============================================================
# FORWARD PASS  (model-specific)
# ============================================================

def normalize_params(Dg, kappa, T, p, dS):
    nDg = (Dg    - DG_MIN)    / (DG_MAX    - DG_MIN)
    nK  = (kappa - KAPPA_MIN) / (KAPPA_MAX - KAPPA_MIN)
    nT  = (T     - T_MIN)     / (T_MAX     - T_MIN)
    nP  = (p     - P_MIN)     / (P_MAX     - P_MIN)
    nDS = dS / DS_SCALE
    return torch.stack([nDg, nK, nT, nP, nDS], dim=1)


def forward_apivae(model, batch, env):
    """Returns (z, f_recon) for API-VAE."""
    T   = batch[f'T_{env}']
    p   = batch[f'p_{env}']
    dS  = batch[f'dS_{env}']
    out = model(
        batch[f'f_obs_{env}'],
        torch.stack([T, p, dS], dim=1),
        batch['Dg'], batch['kappa'], T,
        gamma=0.0,   # GRL off at eval time
    )
    return out['mu_y'], out['f_recon']


def forward_vae(model, batch, env):
    """Returns (z, f_recon) for vanilla VAE."""
    norm = normalize_params(
        batch['Dg'], batch['kappa'],
        batch[f'T_{env}'], batch[f'p_{env}'], batch[f'dS_{env}']
    )
    out = model(batch[f'f_obs_{env}'], norm)
    return out['mu'], out['f_recon']


# ============================================================
# EXTRACTION
# ============================================================

def extract(model, model_type, test_loader):
    forward_fn = forward_apivae if model_type == 'apivae' else forward_vae

    z_all, alpha_all, D_surf_all = [], [], []
    I_tilde_all, inv_all, recon_all = [], [], []

    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(DEVICE)

            z_a, f_recon_a = forward_fn(model, batch, 'a')
            z_b, f_recon_b = forward_fn(model, batch, 'b')

            z_all.append(z_a.cpu().numpy())
            alpha_all.append(batch['alpha_true'].cpu().numpy())
            D_surf_all.append(batch['D_surf_true'].cpu().numpy())
            I_tilde_all.append(batch['I_tilde_Dsurf'].cpu().numpy())

            inv_err = torch.norm(z_a - z_b, dim=1).cpu().numpy()
            inv_all.append(inv_err)

            recon_a = torch.mean((f_recon_a - batch['f_obs_a'])**2, dim=1).cpu().numpy()
            recon_b = torch.mean((f_recon_b - batch['f_obs_b'])**2, dim=1).cpu().numpy()
            recon_all.append((recon_a + recon_b) / 2)

    return {
        'z':          np.vstack(z_all),
        'alpha':      np.hstack(alpha_all),
        'D_surf':     np.hstack(D_surf_all),
        'I_tilde':    np.hstack(I_tilde_all),
        'inv_error':  np.hstack(inv_all),
        'recon_error':np.hstack(recon_all),
    }


# ============================================================
# METRICS
# ============================================================

def compute_metrics(d):
    z, alpha, D_surf, I_tilde = d['z'], d['alpha'], d['D_surf'], d['I_tilde']

    # ── Global α recovery ────────────────────────────────────────────────────
    reg_a   = LinearRegression().fit(z, alpha)
    a_pred  = reg_a.predict(z)
    r2_a    = r2_score(alpha, a_pred)

    # ── D_surf recovery (α > 0.15 only) ─────────────────────────────────────
    active      = alpha > 0.15
    r2_ds       = np.nan
    ds_pred     = LinearRegression().fit(z, D_surf).predict(z)
    if active.sum() > 10:
        reg_ds  = LinearRegression().fit(z[active], D_surf[active])
        r2_ds   = r2_score(D_surf[active], reg_ds.predict(z[active]))

    # ── Regime-stratified R²(α) by I_tilde quartile ──────────────────────────
    quartiles  = np.nanpercentile(I_tilde, [0, 25, 50, 75, 100])
    regime_r2  = {}
    for i in range(4):
        lo, hi  = quartiles[i], quartiles[i+1]
        mask    = (I_tilde >= lo) & (I_tilde <= hi)
        label   = f'Q{i+1} [{lo:.2f},{hi:.2f}]'
        if mask.sum() > 10:
            regime_r2[label] = r2_score(alpha[mask], a_pred[mask])
        else:
            regime_r2[label] = np.nan

    # ── Invariance ───────────────────────────────────────────────────────────
    inv = d['inv_error']
    inv_stats = dict(mean=inv.mean(), median=np.median(inv),
                     std=inv.std(), max=inv.max())

    # ── I_tilde correlation ───────────────────────────────────────────────────
    valid = np.isfinite(I_tilde) & np.isfinite(inv)
    corr  = np.corrcoef(I_tilde[valid], inv[valid])[0, 1] if valid.sum() > 10 else np.nan

    return {
        'r2_alpha':    r2_a,
        'r2_D_surf':   r2_ds,
        'regime_r2':   regime_r2,
        'inv_stats':   inv_stats,
        'corr_I_inv':  corr,
        'recon_mse':   d['recon_error'].mean(),
        'alpha_pred':  a_pred,
        'ds_pred':     ds_pred,
        'active':      active,
    }


# ============================================================
# FIM DIAGNOSTIC
# ============================================================

def evaluate_fim_regimes(alpha_true, dsurf_true, dsurf_pred, i_tilde, 
                         alpha_threshold=0.15, n_bins=5, out_png="fim_regime_diagnostic.png"):
    """Evaluates D_surf recovery against the theoretical Fisher Information limit."""
    print(f"\n{'='*60}")
    print("FIM REGIME DIAGNOSTIC (Identifiability Limit)")
    print(f"{'='*60}")

    active_mask = alpha_true > alpha_threshold
    df = pd.DataFrame({
        'D_surf_true': dsurf_true[active_mask],
        'D_surf_pred': dsurf_pred[active_mask],
        'I_tilde': i_tilde[active_mask]
    }).dropna()

    print(f"Active surfactant samples (α > {alpha_threshold}): {len(df):,}")

    # FIX: Add duplicates='drop' to handle the massive pile-up at 1.0
    df['FIM_Bin'], bin_edges = pd.qcut(df['I_tilde'], q=n_bins, retbins=True, labels=False, duplicates='drop')
    
    # FIX: Dynamically count the number of bins pandas actually created
    actual_n_bins = len(bin_edges) - 1
    results = []
    
    print("\nRegime-Stratified R² (D_surf):")
    for b in range(actual_n_bins):
        bin_data = df[df['FIM_Bin'] == b]
        if len(bin_data) < 10: continue
            
        r2 = r2_score(bin_data['D_surf_true'], bin_data['D_surf_pred'])
        results.append({
            'Bin': b + 1, 'I_tilde_mean': bin_data['I_tilde'].mean(),
            'R2': r2, 'Count': len(bin_data)
        })
        print(f"  Q{b+1} [I_tilde: {bin_edges[b]:.3f} - {bin_edges[b+1]:.3f}] | R² = {r2:5.3f}")

    results_df = pd.DataFrame(results)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(results_df['I_tilde_mean'], results_df['R2'], 
            marker='o', linewidth=2, color='#2ECC71', label='API-VAE Linear Probe R²')
    
    global_r2 = r2_score(df['D_surf_true'], df['D_surf_pred'])
    ax.axhline(global_r2, color='k', linestyle='--', alpha=0.6, label=f'Global R² ({global_r2:.3f})')
    
    ax.set_xlabel(r'Theoretical Identifiability Limit ($\tilde{I}_{\mu\mu}$)', fontsize=11)
    ax.set_ylabel(r'$D_{surf}$ Recovery ($R^2$)', fontsize=11)
    ax.set_title('API-VAE Performance vs. Fundamental Observability Limit', fontsize=12, pad=15)
    ax.set_ylim([-0.1, max(1.0, results_df['R2'].max() + 0.1)])
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='lower right')
    
    plt.tight_layout()
    plt.savefig(out_png, dpi=200)
    print(f"✓ Plot saved to {out_png}")


# ============================================================
# PRINTING & SAVING
# ============================================================

def print_results(model_type, weights, d, m):
    sep = '='*70
    print(f'\n{sep}')
    print(f'MODEL : {model_type.upper()}   WEIGHTS : {weights}')
    print(sep)

    print(f'\n── Closure Recovery ─────────────────────────────────────────────────')
    print(f'  α recovery (global)          R² = {m["r2_alpha"]:.3f}')
    print(f'  D_surf recovery (α>0.15)     R² = {m["r2_D_surf"]:.3f}')
    print(f'  Recon MSE                       = {m["recon_mse"]:.5f}')

    print(f'\n── Regime-stratified α recovery (I_tilde quartiles) ─────────────────')
    for label, r2 in m['regime_r2'].items():
        print(f'  {label:28s}  R² = {r2:.3f}')

    print(f'\n── Invariance ||z_a - z_b|| ─────────────────────────────────────────')
    iv = m['inv_stats']
    print(f'  Mean={iv["mean"]:.4f}  Median={iv["median"]:.4f}  '
          f'Std={iv["std"]:.4f}  Max={iv["max"]:.4f}')
    if model_type == 'apivae':
        interp = ('✓ strong' if iv['mean'] < 0.10 else
                  '~ moderate' if iv['mean'] < 0.50 else '✗ weak')
        print(f'  → {interp} invariance')
    else:
        print(f'  → baseline (no invariance loss; expected ~same as API-VAE if pairing irrelevant)')

    print(f'\n── FIM Alignment ────────────────────────────────────────────────────')
    print(f'  Corr(I_tilde, inv_error) = {m["corr_I_inv"]:.3f}')
    print(sep)


def save_txt(path, model_type, weights, d, m):
    lines = [
        f'model={model_type}',
        f'weights={weights}',
        f'r2_alpha={m["r2_alpha"]:.4f}',
        f'r2_D_surf={m["r2_D_surf"]:.4f}',
        f'recon_mse={m["recon_mse"]:.6f}',
        f'inv_mean={m["inv_stats"]["mean"]:.4f}',
        f'inv_median={m["inv_stats"]["median"]:.4f}',
        f'corr_I_inv={m["corr_I_inv"]:.4f}',
    ]
    for label, r2 in m['regime_r2'].items():
        key = label.replace(' ', '').replace('[', '_').replace(']', '').replace(',', '_')
        lines.append(f'regime_{key}_r2={r2:.4f}')
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    print(f'✓ Summary → {path}')


def plot_results(stem, model_type, d, m):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'{model_type.upper()} — {stem}', fontsize=12, fontweight='bold')

    # ── α recovery ───────────────────────────────────────────────────────────
    ax = axes[0, 0]
    ax.scatter(d['alpha'], m['alpha_pred'], alpha=0.4, s=8,
               c=d['I_tilde'], cmap='plasma', rasterized=True)
    lim = [0, 0.4]
    ax.plot(lim, lim, 'k--', lw=1.5)
    ax.set_xlabel('True α')
    ax.set_ylabel('Predicted α (linear probe on z)')
    ax.set_title(f'α Recovery  R²={m["r2_alpha"]:.3f}')
    ax.set_xlim(lim); ax.set_ylim([-0.1, 0.5])

    # ── D_surf recovery ───────────────────────────────────────────────────────
    ax = axes[0, 1]
    inactive = ~m['active']
    ax.scatter(d['D_surf'][inactive]*1e9, m['ds_pred'][inactive]*1e9,
               alpha=0.15, s=6, c='grey', label='α<0.15', rasterized=True)
    ax.scatter(d['D_surf'][m['active']]*1e9, m['ds_pred'][m['active']]*1e9,
               alpha=0.5, s=8, c='#DD8452', label='α>0.15', rasterized=True)
    ax.plot([40, 100], [40, 100], 'k--', lw=1.5)
    ax.set_xlabel('True D_surf (nm)')
    ax.set_ylabel('Predicted D_surf (nm)')
    ax.set_title(f'D_surf Recovery (α>0.15)  R²={m["r2_D_surf"]:.3f}')
    ax.legend(fontsize=8)

    # ── Regime R²(α) bar chart ────────────────────────────────────────────────
    ax = axes[1, 0]
    labels = list(m['regime_r2'].keys())
    vals   = [m['regime_r2'][l] for l in labels]
    colors = ['#E74C3C' if v < 0.3 else '#F39C12' if v < 0.6 else '#2ECC71'
              for v in vals]
    bars = ax.bar(range(len(labels)), vals, color=colors, edgecolor='white')
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels([l.split(' ')[0] for l in labels], fontsize=9)
    ax.set_xlabel('I_tilde quartile')
    ax.set_ylabel('R²(α)')
    ax.set_title('Regime-stratified α recovery\n(red<0.3, amber<0.6, green≥0.6)')
    ax.set_ylim([0, 1])
    ax.axhline(m['r2_alpha'], color='k', ls='--', lw=1, label=f'global R²={m["r2_alpha"]:.3f}')
    ax.legend(fontsize=8)

    # ── Invariance vs I_tilde ─────────────────────────────────────────────────
    ax = axes[1, 1]
    sc = ax.scatter(d['I_tilde'], d['inv_error'],
                    c=d['alpha'], cmap='viridis', s=6, alpha=0.4, rasterized=True)
    plt.colorbar(sc, ax=ax, label='True α')
    ax.set_xlabel('I_tilde (sin²θ_FIM)')
    ax.set_ylabel('||z_a − z_b||')
    ax.set_title(f'FIM alignment  corr={m["corr_I_inv"]:.3f}')

    plt.tight_layout()
    out_path = f'{stem}_evaluation.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'✓ Figure  → {out_path}')
    plt.close(fig)


# ============================================================
# MAIN
# ============================================================

def main():
    parser = argparse.ArgumentParser(description='CCN model evaluation')
    parser.add_argument('--model',   required=True,
                        choices=['apivae', 'vae'],
                        help='Model type: apivae | vae')
    parser.add_argument('--weights', required=True,
                        help='Path to .pth weights file')
    parser.add_argument('--nc',      default=NC_FILE,
                        help=f'NetCDF dataset path (default: {NC_FILE})')
    parser.add_argument('--latent_dim', type=int, default=2,
                        help='Latent dimension for API-VAE')
    args = parser.parse_args()

    print(f'\n{"="*70}')
    print(f'CCN EVALUATION  —  {args.model.upper()}')
    print(f'{"="*70}')

    test_ds     = CCNDatasetPaired(args.nc, split='test')
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)
    s_levels    = test_ds.s_levels.numpy()
    print(f'Test set : {len(test_ds):,} pairs  |  Device: {DEVICE}')

    model, model_type = load_model(args.model, args.weights, s_levels, args.latent_dim)
    print(f'Params   : {sum(p.numel() for p in model.parameters()):,}')

    print('\nExtracting latents...')
    d = extract(model, model_type, test_loader)

    print('Computing metrics...')
    m = compute_metrics(d)

    print_results(model_type, args.weights, d, m)

    stem = args.weights.replace('.pth', '')
    plot_results(stem, model_type, d, m)
    save_txt(f'{stem}_evaluation.txt', model_type, args.weights, d, m)

    # Trigger the FIM limit diagnostic
    evaluate_fim_regimes(
        alpha_true=d['alpha'],
        dsurf_true=d['D_surf'],
        dsurf_pred=m['ds_pred'],
        i_tilde=d['I_tilde'],
        alpha_threshold=0.15,
        n_bins=5,
        out_png=f'{stem}_fim_diagnostic.png'
    )


if __name__ == '__main__':
    main()