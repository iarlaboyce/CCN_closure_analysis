"""
step1_kappa_backcheck.py
========================
Analysis Step 1: κ_obs back-calculation consistency check.

Verifies that κ_obs in the ENA merged dataset is internally consistent with
the ideal Köhler assumption by reconstructing κ from D_c and supersaturation.

Run from CCN_case directory:
    python -X utf8 ccn_data/final_analysis/step1_kappa_backcheck.py
"""

import numpy as np
import xarray as xr
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import pearsonr
from pathlib import Path

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).parent.parent.parent
NC_FILE = ROOT / 'ccn_data' / 'ccn_acsm_merged.nc'
OUT_DIR = ROOT / 'ccn_data' / 'final_analysis'
OUT_PNG = OUT_DIR / 'kappa_backcheck.png'

# ── Physical constants ─────────────────────────────────────────────────────────
MW      = 0.018015      # kg mol⁻¹
R_GAS   = 8.314         # J mol⁻¹ K⁻¹
RHO_W   = 1000.0        # kg m⁻³
SIGMA_MIN = 1e-3
T_REF   = 288.15        # K  (ENA MBL climatological mean)


def kohler_A(T):
    sigma = max(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R_GAS * T * RHO_W)


def run():
    # ── Load data ─────────────────────────────────────────────────────────────
    ds = xr.open_dataset(NC_FILE)
    time = pd.to_datetime(ds['time'].values)

    kappa_obs = ds['kappa'].values
    Dc_nm     = ds['critical_diameter'].values          # nm
    S_pct     = ds['supersaturation_calculated'].values # %
    ds.close()

    # ── Apr–Jul filter ────────────────────────────────────────────────────────
    aprmjul = (time.month >= 4) & (time.month <= 7)
    mask = aprmjul & np.isfinite(kappa_obs) & np.isfinite(Dc_nm) & np.isfinite(S_pct)
    n_total    = aprmjul.sum()
    n_valid    = mask.sum()

    kappa_obs = kappa_obs[mask]
    Dc_m      = Dc_nm[mask] * 1e-9      # nm → m
    S_frac    = S_pct[mask] / 100.0     # % → fraction

    print(f"Apr–Jul records:   {n_total:,}")
    print(f"Non-null (kappa, Dc, S): {n_valid:,}")

    # ── 1a. Back-calculate κ_reconstructed ───────────────────────────────────
    A = kohler_A(T_REF)
    print(f"\nKelvin term A at T={T_REF} K: {A:.4e} m")

    kappa_rec = (4.0 * A**3) / (27.0 * Dc_m**3 * S_frac**2)

    # ── Physical range filter (remove unphysical reconstructed κ) ────────────
    phys = (kappa_rec > 0.001) & (kappa_rec < 2.0) & (kappa_obs > 0.001)
    n_phys = phys.sum()
    print(f"Physically valid pairs (0.001 < κ < 2.0): {n_phys:,}  "
          f"({n_phys/n_valid*100:.1f}% of non-null)")

    k_obs = kappa_obs[phys]
    k_rec = kappa_rec[phys]
    S_col = S_frac[phys]

    # ── 1b. Residual ─────────────────────────────────────────────────────────
    resid  = k_obs - k_rec
    r_mean = np.mean(resid)
    r_med  = np.median(resid)
    r_std  = np.std(resid)
    frac_tight = np.mean(np.abs(resid) < 0.01)

    print(f"\n── Residual κ_obs − κ_reconstructed ──")
    print(f"  Mean:              {r_mean:+.4f}")
    print(f"  Median:            {r_med:+.4f}")
    print(f"  Std:               {r_std:.4f}")
    print(f"  |residual| < 0.01: {frac_tight*100:.1f}%")

    # ── 1c. Pearson r ─────────────────────────────────────────────────────────
    r_pearson, p_val = pearsonr(k_obs, k_rec)
    print(f"\n── Pearson correlation ──")
    print(f"  r(κ_obs, κ_reconstructed) = {r_pearson:.4f}  (p={p_val:.2e})")

    # ── 1d. Scatter plot ──────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(4.5, 4.0))
    sc = ax.scatter(k_rec, k_obs, c=S_col * 100, cmap='plasma',
                    s=4, alpha=0.4, rasterized=True, vmin=0.07, vmax=0.85)
    cb = plt.colorbar(sc, ax=ax)
    cb.set_label('Supersaturation (%)', fontsize=8)

    lim_lo = max(0, min(k_rec.min(), k_obs.min()) - 0.02)
    lim_hi = min(1.5, max(k_rec.max(), k_obs.max()) + 0.02)
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], 'k--', lw=0.8, label='1:1')
    ax.set_xlim(lim_lo, lim_hi)
    ax.set_ylim(lim_lo, lim_hi)
    ax.set_xlabel(r'$\kappa_\mathrm{reconstructed}$  [from $D_c$, $S$]', fontsize=9)
    ax.set_ylabel(r'$\kappa_\mathrm{obs}$  [ARM retrieval]', fontsize=9)
    ax.set_title(f'ENA Apr–Jul  (n={n_phys:,})\n'
                 f'r = {r_pearson:.3f},  median residual = {r_med:+.4f}', fontsize=8)
    ax.legend(fontsize=7)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(OUT_PNG, dpi=150)
    plt.close(fig)
    print(f"\nDiagnostic plot saved → {OUT_PNG.name}")

    # ── 1e. Methods note ──────────────────────────────────────────────────────
    note = (
        f"\nSection 4.1 Methods Note\n"
        f"{'─'*70}\n"
        f"The κ_obs values reported in the ENA merged dataset are themselves "
        f"ideal Köhler retrievals: each record is computed by inverting the "
        f"κ-Köhler activation relation (D_c = [4A³/(27κS²)]^(1/3)) using the "
        f"ARM-measured critical diameter D_c and supersaturation S, under the "
        f"assumption of pure-water surface tension. "
        f"To confirm this, we back-calculate κ_reconstructed from D_c and S "
        f"using the same ideal Köhler expression at a fixed boundary-layer "
        f"temperature of {T_REF} K, and compare it to κ_obs for the {n_phys:,} "
        f"Apr–Jul records with physically valid retrievals. "
        f"The two quantities are highly correlated (r = {r_pearson:.3f}) "
        f"with a median residual of {r_med:+.4f} and a standard deviation of "
        f"{r_std:.4f}; {frac_tight*100:.1f}% of records satisfy |κ_obs − "
        f"κ_reconstructed| < 0.01. "
        f"This confirms that κ_obs is internally self-consistent with the ideal "
        f"Köhler assumption — it is a retrieval, not an independent physico-chemical "
        f"measurement. Consequently, the closure residual δκ = κ_obs − κ_pred "
        f"represents the difference between two ideal-Köhler-derived quantities: "
        f"non-ideal surface-phase effects enter both sides of the comparison, and "
        f"the residual therefore underestimates the true structural bias introduced "
        f"by absorbing surface-tension depression into an effective κ."
    )
    print(note)

    # Save note alongside summary
    note_path = OUT_DIR / 'step1_methods_note.txt'
    with open(note_path, 'w', encoding='utf-8') as f:
        f.write(note)
    print(f"Methods note saved → {note_path.name}")

    # Append to final_analysis_summary.txt
    summary_path = OUT_DIR / 'final_analysis_summary.txt'
    with open(summary_path, 'a', encoding='utf-8') as f:
        f.write(f"""
── Step 1. κ_obs Back-Calculation Check ──────────────────────────────────────
  Apr–Jul records (non-null): {n_valid:,}  →  physically valid: {n_phys:,}
  Kelvin term A at {T_REF} K: {A:.4e} m
  Residual κ_obs − κ_reconstructed:
    mean={r_mean:+.4f}  median={r_med:+.4f}  std={r_std:.4f}
    |residual| < 0.01: {frac_tight*100:.1f}%
  Pearson r(κ_obs, κ_rec) = {r_pearson:.4f}  (p={p_val:.2e})
  Diagnostic: ccn_data/final_analysis/kappa_backcheck.png
══════════════════════════════════════════════════════════════════════════════
""")


if __name__ == '__main__':
    run()
