"""
ccn_data_v7.py  (v7.1)
=======================
Fix vs v7.0: FIM diagnostics now use α and D_surf as causal parameters.

Previous version computed I_tilde with Dg as causal — irrelevant in v7
where Dg is a known input, not an inference target. The correct diagnostic
for this paper measures how much information the activation spectrum carries
about α and D_surf, orthogonal to the thermodynamic confounder T.

New FIM fields (replacing I_tilde_Dg_norm):
  I_tilde_alpha_norm   — sin²(θ_FIM) for α as causal, T as confounder
  I_tilde_Dsurf_norm   — sin²(θ_FIM) for D_surf as causal, T as confounder

Interpretation (unchanged from v7.0):
  0 = perfectly collinear with T (zero recoverable information)
  1 = perfectly orthogonal to T (maximum recoverable information)

Step sizes:
  α:      1% relative (ALPHA_REL_STEP = 0.01), floored at 1e-4 absolute
  D_surf: 1% relative (DSURF_REL_STEP = 0.01)
  T:      1 K absolute (T_ABS_STEP = 1.0)

Note: for α near zero the Jacobian ∂f/∂α is near zero by construction
(no surfactant → no sensitivity). I_tilde_alpha is set to NaN for α < 0.02
to avoid numerical noise dominating the FIM ratio in this regime.
"""

import numpy as np
import torch
import xarray as xr
import os
from scipy.special import erf
from scipy.optimize import least_squares
from multiprocessing import Pool
import time
from tqdm import tqdm
from torch.utils.data import Dataset

# ==========================================
# 1. CONFIGURATION & PHYSICAL CONSTANTS
# ==========================================

NUM_PAIRS   = 50000
N_S_LEVELS  = 12

S_LEVELS = np.logspace(np.log10(0.1), np.log10(1.0), N_S_LEVELS) / 100.0

SEED_OFFSET_ZY_A    = 1_000_000
SEED_OFFSET_ZY_B    = 2_000_000
SEED_OFFSET_NOISE_A = 3_000_000
SEED_OFFSET_NOISE_B = 4_000_000

# Aerosol parameters
DG_MIN    = 40e-9
DG_MAX    = 120e-9
SG_FIXED  = 1.75

KAPPA_MIN = 0.01
KAPPA_MAX = 1.2

ALPHA_MIN = 0.0
ALPHA_MAX = 0.4
DSURF_MIN = 40e-9
DSURF_MAX = 100e-9

# Environment
T_MIN  = 258.0
T_MAX  = 303.0
P_MIN  = 700.0
P_MAX  = 1013.0
DS_STD = 0.0001

# Physics
A_EFF_FLOOR = 0.50
NOISE_FLOOR = 0.002
NOISE_BETA  = 0.008

MW    = 0.018015
R     = 8.314
RHO_W = 1000.0
SIGMA_MIN = 1e-3

# FIM Jacobian step sizes
ALPHA_REL_STEP = 0.01    # 1% relative step for α
DSURF_REL_STEP = 0.01    # 1% relative step for D_surf
T_ABS_STEP     = 1.0     # 1 K absolute step for T
ALPHA_FIM_MIN  = 0.02    # below this α, I_tilde_alpha set to NaN (near-zero gradient)

# ==========================================
# 2. PHYSICS CORE
# ==========================================

def kohler_A(T):
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)


def critical_diameter(S_target, kappa, A):
    S_target = np.asarray(S_target, dtype=np.float64)
    return np.cbrt(4.0 * A**3 / (27.0 * kappa * S_target**2))


def lognormal_activated_fraction(S, Dg, sigma_g, kappa, A):
    """Ideal Köhler (no surfactant)."""
    Dc    = critical_diameter(S, kappa, A)
    ln_sg = np.log(sigma_g)
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg)))


def surfactant_depressed_A(D, A_clean, alpha, D_surf):
    """Size-dependent A with surfactant depression."""
    depressed = A_clean * (1.0 - alpha * np.exp(-D / D_surf))
    return np.maximum(depressed, A_EFF_FLOOR * A_clean)


def activation_spectrum_nonideal(S_levels, Dg, sigma_g, kappa, T,
                                  alpha, D_surf, n_quad=200):
    """Full spectrum with surfactant non-ideality. Vectorised over S."""
    A_clean   = kohler_A(T)
    ln_sg     = np.log(sigma_g)
    ln_Dg     = np.log(Dg)
    ln_D_grid = np.linspace(ln_Dg - 4.0*ln_sg, ln_Dg + 4.0*ln_sg, n_quad)
    D_grid    = np.exp(ln_D_grid)
    dln_D     = ln_D_grid[1] - ln_D_grid[0]

    pdf = (1.0 / (np.sqrt(2.0*np.pi) * ln_sg)) * \
          np.exp(-0.5*((ln_D_grid - ln_Dg)/ln_sg)**2)

    A_eff   = surfactant_depressed_A(D_grid, A_clean, alpha, D_surf)
    Sc_grid = np.sqrt((4.0 * A_eff**3) / (27.0 * kappa * D_grid**3))

    activated = (Sc_grid[None, :] < np.asarray(S_levels)[:, None])
    f_act     = (activated * pdf[None, :]).sum(axis=1) * dln_D

    return np.clip(f_act, 0.0, 1.0).astype(np.float32)


def add_instrument_noise(f_act, delta_S, S_levels, rng):
    """Poisson + calibration shift."""
    sigma_count = NOISE_FLOOR + NOISE_BETA * \
                  np.sqrt(np.maximum(f_act * (1.0 - f_act), 0.0))
    noise     = rng.normal(0.0, sigma_count)
    S_shifted = np.clip(S_levels + delta_S,
                        S_levels[0]*0.5, S_levels[-1]*2.0)
    f_shifted = np.interp(S_shifted, S_levels, f_act)
    return np.clip(f_shifted + noise, 0.0, 1.0).astype(np.float32)


def classical_kappa_fit(S, f_obs, A, Dg, sigma_g):
    """Standard single-κ inversion assuming ideal Köhler."""
    def residual(k):
        f_pred = lognormal_activated_fraction(S, Dg, sigma_g, k[0], A)
        return f_pred - f_obs
    try:
        res = least_squares(residual, [0.3], bounds=([0.01], [1.5]),
                            max_nfev=200)
        k_fit = float(res.x[0])
        f_pred = lognormal_activated_fraction(S, Dg, sigma_g, k_fit, A)
        return k_fit, f_pred.astype(np.float32)
    except Exception:
        return 0.3, lognormal_activated_fraction(
            S, Dg, sigma_g, 0.3, A).astype(np.float32)


# ==========================================
# 3. FIM DIAGNOSTICS  (CORRECTED)
# ==========================================

def compute_fim_diagnostics(Dg, kappa, T, alpha, D_surf):
    """
    Compute sin²(θ_FIM) for α and D_surf as causal parameters,
    T as the thermodynamic confounder.

    Returns (I_tilde_alpha, I_tilde_Dsurf) as float32.

    I_tilde = 1 - cos²(θ) where θ is the angle between the causal
    Jacobian direction and the confounder Jacobian direction in the
    12-dimensional observation space.

    I_tilde = 0: causal and confounder directions are collinear
                 (zero recoverable information)
    I_tilde = 1: causal and confounder directions are orthogonal
                 (maximum recoverable information)

    Special case: α < ALPHA_FIM_MIN → I_tilde_alpha = NaN
    (gradient ∂f/∂α ≈ 0, FIM ratio is numerically meaningless)
    """
    h_alpha  = max(alpha  * ALPHA_REL_STEP,  1e-4)   # absolute floor
    h_Dsurf  = D_surf * DSURF_REL_STEP
    h_T      = T_ABS_STEP
    eps      = 1e-60

    def f(a, ds, t):
        return activation_spectrum_nonideal(
            S_LEVELS, Dg, SG_FIXED, kappa, t, a, ds
        ).astype(np.float64)

    # Confounder Jacobian (shared)
    dT = (f(alpha, D_surf, T+h_T) - f(alpha, D_surf, T-h_T)) / (2*h_T)
    norm_T = np.dot(dT, dT)

    # ── α causal ──────────────────────────────────────────────────────────
    if alpha < ALPHA_FIM_MIN:
        I_tilde_alpha = float('nan')
    else:
        d_alpha = (f(alpha+h_alpha, D_surf, T) -
                   f(alpha-h_alpha, D_surf, T)) / (2*h_alpha)
        norm_alpha    = np.dot(d_alpha, d_alpha)
        cos2_alpha_T  = np.dot(d_alpha, dT)**2 / (norm_alpha * norm_T + eps)
        I_tilde_alpha = float(np.clip(1.0 - cos2_alpha_T, 0.0, 1.0))

    # ── D_surf causal ──────────────────────────────────────────────────────
    d_Dsurf      = (f(alpha, D_surf+h_Dsurf, T) -
                    f(alpha, D_surf-h_Dsurf, T)) / (2*h_Dsurf)
    norm_Dsurf   = np.dot(d_Dsurf, d_Dsurf)
    cos2_Ds_T    = np.dot(d_Dsurf, dT)**2 / (norm_Dsurf * norm_T + eps)
    I_tilde_Dsurf = float(np.clip(1.0 - cos2_Ds_T, 0.0, 1.0))

    return I_tilde_alpha, I_tilde_Dsurf


# ==========================================
# 4. PROCEDURAL GENERATION
# ==========================================

def generate_pair(args):
    pair_idx, aerosol_seed = args

    rng_aero = np.random.default_rng(aerosol_seed)
    Dg      = rng_aero.uniform(DG_MIN, DG_MAX)
    kappa   = rng_aero.uniform(KAPPA_MIN, KAPPA_MAX)
    alpha   = rng_aero.uniform(ALPHA_MIN, ALPHA_MAX)
    D_surf  = rng_aero.uniform(DSURF_MIN, DSURF_MAX)
    sigma_g = SG_FIXED

    rng_a = np.random.default_rng(aerosol_seed + SEED_OFFSET_ZY_A)
    T_a   = rng_a.uniform(T_MIN, T_MAX)
    p_a   = rng_a.uniform(P_MIN, P_MAX)
    dS_a  = rng_a.normal(0.0, DS_STD)

    rng_b = np.random.default_rng(aerosol_seed + SEED_OFFSET_ZY_B)
    T_b   = rng_b.uniform(T_MIN, T_MAX)
    p_b   = rng_b.uniform(P_MIN, P_MAX)
    dS_b  = rng_b.normal(0.0, DS_STD)

    rng_noise_a = np.random.default_rng(aerosol_seed + SEED_OFFSET_NOISE_A)
    rng_noise_b = np.random.default_rng(aerosol_seed + SEED_OFFSET_NOISE_B)

    A_a = kohler_A(T_a)
    A_b = kohler_A(T_b)

    f_ideal_a = lognormal_activated_fraction(
        S_LEVELS, Dg, sigma_g, kappa, A_a).astype(np.float32)
    f_ideal_b = lognormal_activated_fraction(
        S_LEVELS, Dg, sigma_g, kappa, A_b).astype(np.float32)

    f_clean_a = activation_spectrum_nonideal(
        S_LEVELS, Dg, sigma_g, kappa, T_a, 0.0, D_surf)
    f_clean_b = activation_spectrum_nonideal(
        S_LEVELS, Dg, sigma_g, kappa, T_b, 0.0, D_surf)

    f_obs_a = activation_spectrum_nonideal(
        S_LEVELS, Dg, sigma_g, kappa, T_a, alpha, D_surf)
    f_obs_a = add_instrument_noise(f_obs_a, dS_a, S_LEVELS, rng_noise_a)

    f_obs_b = activation_spectrum_nonideal(
        S_LEVELS, Dg, sigma_g, kappa, T_b, alpha, D_surf)
    f_obs_b = add_instrument_noise(f_obs_b, dS_b, S_LEVELS, rng_noise_b)

    kappa_fit_a, f_classical_a = classical_kappa_fit(
        S_LEVELS, f_obs_a, A_a, Dg, sigma_g)
    kappa_fit_b, f_classical_b = classical_kappa_fit(
        S_LEVELS, f_obs_b, A_b, Dg, sigma_g)

    # Corrected FIM diagnostics
    I_tilde_alpha, I_tilde_Dsurf = compute_fim_diagnostics(
        Dg, kappa, T_a, alpha, D_surf)

    return {
        'f_obs_a':       f_obs_a,
        'f_obs_b':       f_obs_b,
        'f_ideal_a':     f_ideal_a,
        'f_ideal_b':     f_ideal_b,
        'f_clean_a':     f_clean_a,
        'f_clean_b':     f_clean_b,
        'f_classical_a': f_classical_a,
        'f_classical_b': f_classical_b,
        'Dg':            np.float32(Dg),
        'kappa':         np.float32(kappa),
        'alpha':         np.float32(alpha),
        'D_surf':        np.float32(D_surf),
        'T_a':           np.float32(T_a),
        'p_a':           np.float32(p_a),
        'dS_a':          np.float32(dS_a),
        'T_b':           np.float32(T_b),
        'p_b':           np.float32(p_b),
        'dS_b':          np.float32(dS_b),
        'kappa_fit_a':   np.float32(kappa_fit_a),
        'kappa_fit_b':   np.float32(kappa_fit_b),
        'I_tilde_alpha_norm': np.float32(I_tilde_alpha)
                               if not np.isnan(I_tilde_alpha)
                               else np.float32(np.nan),
        'I_tilde_Dsurf_norm': np.float32(I_tilde_Dsurf),
    }


# ==========================================
# 5. ORCHESTRATOR
# ==========================================

def generate_dataset(out_path='ccn_activation_dataset_v71.nc', base_seed=0):
    print(f"Generating {NUM_PAIRS:,} paired CCN samples (v7.1)...")
    print(f"  FIM: α and D_surf as causal parameters (corrected from v7.0)")
    print(f"  Size range  : {DG_MIN*1e9:.0f}–{DG_MAX*1e9:.0f} nm")
    print(f"  α range     : [{ALPHA_MIN}, {ALPHA_MAX}]")
    print(f"  D_surf range: [{DSURF_MIN*1e9:.0f}, {DSURF_MAX*1e9:.0f}] nm")
    print(f"  S levels    : {N_S_LEVELS}  "
          f"({S_LEVELS[0]*100:.2f}%–{S_LEVELS[-1]*100:.2f}%)")

    start      = time.time()
    args       = [(i, base_seed + i) for i in range(NUM_PAIRS)]
    safe_cores = max(1, os.cpu_count() - 2)
    print(f"  Using {safe_cores} cores...")

    with Pool(processes=safe_cores) as pool:
        results = list(tqdm(pool.imap(generate_pair, args), total=NUM_PAIRS))

    def stack(key):
        return np.stack([r[key] for r in results])

    # Handle NaN in I_tilde_alpha
    I_alpha_raw = np.array([r['I_tilde_alpha_norm'] for r in results],
                            dtype=np.float32)
    I_Dsurf_raw = np.array([r['I_tilde_Dsurf_norm'] for r in results],
                            dtype=np.float32)

    n_nan_alpha = np.isnan(I_alpha_raw).sum()
    print(f"  I_tilde_alpha NaN (α<{ALPHA_FIM_MIN}): "
          f"{n_nan_alpha:,} / {NUM_PAIRS:,} "
          f"({n_nan_alpha/NUM_PAIRS*100:.1f}%)")

    print("Writing NetCDF...")
    ds = xr.Dataset(
        data_vars={
            'f_obs_a':   (['pair','s_level'], stack('f_obs_a'),
                          {'long_name': 'Observed (noisy, non-ideal) — env A',
                           'units': '1'}),
            'f_obs_b':   (['pair','s_level'], stack('f_obs_b'),
                          {'long_name': 'Observed (noisy, non-ideal) — env B',
                           'units': '1'}),
            'f_ideal_a': (['pair','s_level'], stack('f_ideal_a'),
                          {'long_name': 'Ideal Köhler (no α, no noise) — env A',
                           'units': '1'}),
            'f_ideal_b': (['pair','s_level'], stack('f_ideal_b'),
                          {'long_name': 'Ideal Köhler (no α, no noise) — env B',
                           'units': '1'}),
            'f_clean_a': (['pair','s_level'], stack('f_clean_a'),
                          {'long_name': 'Clean (α=0, no noise) — env A',
                           'units': '1'}),
            'f_clean_b': (['pair','s_level'], stack('f_clean_b'),
                          {'long_name': 'Clean (α=0, no noise) — env B',
                           'units': '1'}),
            'f_classical_a': (['pair','s_level'], stack('f_classical_a'),
                              {'long_name': 'Classical Köhler fit — env A',
                               'units': '1'}),
            'f_classical_b': (['pair','s_level'], stack('f_classical_b'),
                              {'long_name': 'Classical Köhler fit — env B',
                               'units': '1'}),
            'Dg':    (['pair'], stack('Dg'),
                      {'long_name': 'Geometric mean diameter', 'units': 'm'}),
            'kappa': (['pair'], stack('kappa'),
                      {'long_name': 'Hygroscopicity', 'units': '1'}),
            'alpha': (['pair'], stack('alpha'),
                      {'long_name': 'Surfactant depression factor', 'units': '1'}),
            'D_surf':(['pair'], stack('D_surf'),
                      {'long_name': 'Surfactant characteristic depth',
                       'units': 'm'}),
            'T_a':   (['pair'], stack('T_a'),
                      {'long_name': 'Temperature — env A', 'units': 'K'}),
            'p_a':   (['pair'], stack('p_a'),
                      {'long_name': 'Pressure — env A', 'units': 'hPa'}),
            'dS_a':  (['pair'], stack('dS_a'),
                      {'long_name': 'Supersaturation shift — env A',
                       'units': '1'}),
            'T_b':   (['pair'], stack('T_b'),
                      {'long_name': 'Temperature — env B', 'units': 'K'}),
            'p_b':   (['pair'], stack('p_b'),
                      {'long_name': 'Pressure — env B', 'units': 'hPa'}),
            'dS_b':  (['pair'], stack('dS_b'),
                      {'long_name': 'Supersaturation shift — env B',
                       'units': '1'}),
            'kappa_fit_a': (['pair'], stack('kappa_fit_a'),
                            {'long_name': 'Classical Köhler fit κ — env A',
                             'units': '1'}),
            'kappa_fit_b': (['pair'], stack('kappa_fit_b'),
                            {'long_name': 'Classical Köhler fit κ — env B',
                             'units': '1'}),
            # Corrected FIM fields
            'I_tilde_alpha_norm': (['pair'], I_alpha_raw,
                                   {'long_name':
                                    'sin²(θ_FIM): α causal, T confounder '
                                    '(NaN where α < 0.02)',
                                    'units': '1'}),
            'I_tilde_Dsurf_norm': (['pair'], I_Dsurf_raw,
                                   {'long_name':
                                    'sin²(θ_FIM): D_surf causal, T confounder',
                                    'units': '1'}),
        },
        coords={'s_level': S_LEVELS},
        attrs={
            'description':  'Paired CCN activation data — closure task (v7.1)',
            'fim_fix':      'α and D_surf causal (corrected from v7.0 Dg-causal)',
            'num_pairs':    NUM_PAIRS,
            'DG_MIN':       DG_MIN,    'DG_MAX':    DG_MAX,
            'KAPPA_MIN':    KAPPA_MIN, 'KAPPA_MAX': KAPPA_MAX,
            'ALPHA_MIN':    ALPHA_MIN, 'ALPHA_MAX': ALPHA_MAX,
            'DSURF_MIN':    DSURF_MIN, 'DSURF_MAX': DSURF_MAX,
            'ALPHA_FIM_MIN':ALPHA_FIM_MIN,
        }
    )

    ds.to_netcdf(out_path, engine='netcdf4')
    elapsed = time.time() - start

    valid_alpha = ~np.isnan(I_alpha_raw)
    print(f"✓ Saved to {out_path}  ({elapsed:.1f}s)")
    print(f"  I_tilde_alpha : mean={np.nanmean(I_alpha_raw):.3f}  "
          f"std={np.nanstd(I_alpha_raw):.3f}  "
          f"(valid n={valid_alpha.sum():,})")
    print(f"  I_tilde_Dsurf : mean={I_Dsurf_raw.mean():.3f}  "
          f"std={I_Dsurf_raw.std():.3f}")


# ==========================================
# 6. PYTORCH WRAPPER
# ==========================================

class CCNDatasetPaired(Dataset):
    SPLITS = {'train': (0.0, 0.8), 'val': (0.8, 0.9), 'test': (0.9, 1.0)}

    def __init__(self, nc_file: str, split: str = 'train'):
        if split not in self.SPLITS:
            raise ValueError(f"split must be one of {list(self.SPLITS)}")

        ds     = xr.open_dataset(nc_file)
        n      = ds.sizes['pair']
        lo, hi = self.SPLITS[split]
        idx    = slice(int(n * lo), int(n * hi))

        def _t(key):
            return torch.tensor(ds[key].values[idx], dtype=torch.float32)

        self.f_obs_a          = _t('f_obs_a')
        self.f_obs_b          = _t('f_obs_b')
        self.f_ideal_a        = _t('f_ideal_a')
        self.f_ideal_b        = _t('f_ideal_b')
        self.Dg               = _t('Dg')
        self.kappa            = _t('kappa')
        self.alpha_true       = _t('alpha')
        self.D_surf_true      = _t('D_surf')
        self.T_a              = _t('T_a')
        self.p_a              = _t('p_a')
        self.dS_a             = _t('dS_a')
        self.T_b              = _t('T_b')
        self.p_b              = _t('p_b')
        self.dS_b             = _t('dS_b')
        self.I_tilde_alpha    = _t('I_tilde_alpha_norm')
        self.I_tilde_Dsurf    = _t('I_tilde_Dsurf_norm')
        self.s_levels         = torch.tensor(
            ds.coords['s_level'].values, dtype=torch.float32)
        ds.close()

    def __len__(self):
        return len(self.f_obs_a)

    def __getitem__(self, idx):
        return {
            'f_obs_a':        self.f_obs_a[idx],
            'f_obs_b':        self.f_obs_b[idx],
            'f_ideal_a':      self.f_ideal_a[idx],
            'f_ideal_b':      self.f_ideal_b[idx],
            'Dg':             self.Dg[idx],
            'kappa':          self.kappa[idx],
            'T_a':            self.T_a[idx],
            'p_a':            self.p_a[idx],
            'dS_a':           self.dS_a[idx],
            'T_b':            self.T_b[idx],
            'p_b':            self.p_b[idx],
            'dS_b':           self.dS_b[idx],
            'alpha_true':     self.alpha_true[idx],
            'D_surf_true':    self.D_surf_true[idx],
            'I_tilde_alpha':  self.I_tilde_alpha[idx],
            'I_tilde_Dsurf':  self.I_tilde_Dsurf[idx],
        }


if __name__ == '__main__':
    generate_dataset()