"""
ccn_fim.py
==========
Fisher Information Matrix (FIM) & Jacobian Evaluator for CCN Dataset v6.

Calculates parameter identifiability and thermodynamic covariance.
Appends metrics to the NetCDF file to enable regime-stratified analysis.

Outputs appended to dataset:
  - I_tilde_Dg_norm : Identifiability of Dg (0 to 1, sin^2 of gradient angle)
  - I_tilde_k_norm  : Identifiability of kappa
  - cos2_Dg_T       : Thermodynamic gradient stability for Dg
  - cos2_k_T        : Thermodynamic gradient stability for kappa
  - stratum         : 0 = Well-posed (Classical), 1 = Ill-posed (Boundary)
"""

import numpy as np
import xarray as xr
import os
from multiprocessing import Pool
import time
from tqdm import tqdm
from scipy.special import erf
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

# ==========================================
# 1. CONFIGURATION
# ==========================================

IN_FILE  = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_paired_v6.nc')
OUT_FILE = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_paired_v6_FIM.nc')

# Finite difference relative step size (1%)
EPS = 0.01 

# Stratum Thresholds
COLLINEARITY_THRESH = 0.15  # sin^2 theta < 0.15 is highly collinear (ill-posed)
DEAD_GRADIENT_THRESH = 0.05 # L2 norm of gradient < 0.05 (curve is effectively flat)

# Physical constants
MW = 0.018015
R = 8.314
RHO_W = 1000.0
SIGMA_MIN = 1e-3
A_EFF_FLOOR = 0.50
SG_FIXED = 1.75

# ==========================================
# 2. STANDALONE PHYSICS KERNEL
# ==========================================
# Duplicated here to allow clean multiprocessing without circular imports

def kohler_A(T):
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def surfactant_depressed_A(D, A_clean, alpha, D_surf):
    depressed = A_clean * (1.0 - alpha * np.exp(-D / D_surf))
    return np.maximum(depressed, A_EFF_FLOOR * A_clean)

def activation_spectrum_nonideal(S_levels, Dg, sigma_g, kappa, T, alpha, D_surf, n_quad=200):
    A_clean   = kohler_A(T)
    ln_sg     = np.log(sigma_g)
    ln_Dg     = np.log(Dg)
    ln_D_grid = np.linspace(ln_Dg - 4.0 * ln_sg, ln_Dg + 4.0 * ln_sg, n_quad)
    D_grid    = np.exp(ln_D_grid)
    dln_D     = ln_D_grid[1] - ln_D_grid[0]

    pdf = (1.0 / (np.sqrt(2.0 * np.pi) * ln_sg)) * np.exp(-0.5 * ((ln_D_grid - ln_Dg) / ln_sg)**2)

    A_eff   = surfactant_depressed_A(D_grid, A_clean, alpha, D_surf)
    Sc_grid = np.sqrt((4.0 * A_eff**3) / (27.0 * kappa * D_grid**3))

    activated = (Sc_grid[None, :] < np.asarray(S_levels)[:, None])
    f_act     = (activated * pdf[None, :]).sum(axis=1) * dln_D

    return np.clip(f_act, 0.0, 1.0).astype(np.float32)

# ==========================================
# 3. JACOBIAN EVALUATOR
# ==========================================

def calc_relative_gradient(S_levels, Dg, kappa, alpha, D_surf, T, param_idx):
    """
    Calculates the normalized derivative: df / d(ln_theta)
    This ensures gradients are dimensionless and geometrically comparable.
    """
    # Base parameters
    p = [Dg, kappa, alpha]
    
    # + EPS perturbation
    p_plus = p.copy()
    p_plus[param_idx] = p[param_idx] * (1.0 + EPS)
    if param_idx == 2 and p[param_idx] == 0:
        p_plus[param_idx] = 1e-4 # Handle alpha = 0 edge case
        
    f_plus = activation_spectrum_nonideal(S_levels, p_plus[0], SG_FIXED, p_plus[1], T, p_plus[2], D_surf)
    
    # - EPS perturbation
    p_minus = p.copy()
    p_minus[param_idx] = p[param_idx] * (1.0 - EPS)
    if param_idx == 2 and p[param_idx] == 0:
        p_minus[param_idx] = 0.0
        
    f_minus = activation_spectrum_nonideal(S_levels, p_minus[0], SG_FIXED, p_minus[1], T, p_minus[2], D_surf)
    
    # Centered difference (normalized)
    delta_rel = (p_plus[param_idx] - p_minus[param_idx]) / max(p[param_idx], 1e-6)
    gradient = (f_plus - f_minus) / delta_rel
    
    return gradient

def evaluate_fim_for_pair(args):
    idx, S_levels, aero, env_a, env_b = args
    
    Dg, kappa, alpha, D_surf = aero[0], aero[1], aero[2], aero[3]
    T_a = env_a[0]
    T_b = env_b[0]

    # --- Env A Jacobians ---
    J_Dg_a = calc_relative_gradient(S_levels, Dg, kappa, alpha, D_surf, T_a, param_idx=0)
    J_k_a  = calc_relative_gradient(S_levels, Dg, kappa, alpha, D_surf, T_a, param_idx=1)
    
    norm_Dg_a = np.linalg.norm(J_Dg_a)
    norm_k_a  = np.linalg.norm(J_k_a)

    # Identifiability (Orthogonal Independence: sin^2 theta)
    if norm_Dg_a > 1e-6 and norm_k_a > 1e-6:
        cos_theta_a = np.dot(J_Dg_a, J_k_a) / (norm_Dg_a * norm_k_a)
        sin2_theta = 1.0 - cos_theta_a**2
    else:
        sin2_theta = 0.0

    I_tilde_Dg = np.clip(sin2_theta, 0.0, 1.0)
    I_tilde_k  = np.clip(sin2_theta, 0.0, 1.0)

    # Define Stratum (0 = Classical Regime, 1 = Breakdown Regime)
    if sin2_theta < COLLINEARITY_THRESH or norm_Dg_a < DEAD_GRADIENT_THRESH or norm_k_a < DEAD_GRADIENT_THRESH:
        stratum = 1.0
    else:
        stratum = 0.0

    # --- Env B Jacobians (Thermodynamic Covariance) ---
    J_Dg_b = calc_relative_gradient(S_levels, Dg, kappa, alpha, D_surf, T_b, param_idx=0)
    J_k_b  = calc_relative_gradient(S_levels, Dg, kappa, alpha, D_surf, T_b, param_idx=1)
    
    norm_Dg_b = np.linalg.norm(J_Dg_b)
    norm_k_b  = np.linalg.norm(J_k_b)

    # How much does the thermodynamic shift rotate the gradient?
    if norm_Dg_a > 1e-6 and norm_Dg_b > 1e-6:
        cos2_Dg_T = (np.dot(J_Dg_a, J_Dg_b) / (norm_Dg_a * norm_Dg_b))**2
    else:
        cos2_Dg_T = 1.0 # If dead, assume no rotation
        
    if norm_k_a > 1e-6 and norm_k_b > 1e-6:
        cos2_k_T = (np.dot(J_k_a, J_k_b) / (norm_k_a * norm_k_b))**2
    else:
        cos2_k_T = 1.0

    return {
        'idx': idx,
        'I_tilde_Dg_norm': I_tilde_Dg,
        'I_tilde_k_norm': I_tilde_k,
        'cos2_Dg_T': cos2_Dg_T,
        'cos2_k_T': cos2_k_T,
        'stratum': stratum
    }

# ==========================================
# 4. ORCHESTRATOR
# ==========================================

def run_fim_pipeline():
    print(f"Loading {IN_FILE}...")
    ds = xr.open_dataset(IN_FILE)
    
    n_pairs = ds.sizes['pair']
    S_levels = ds.coords['s_level'].values
    aero = ds['aerosol_params'].values
    env_a = ds['env_params_a'].values
    env_b = ds['env_params_b'].values
    ds.close()

    print(f"Calculating Jacobians & FIM for {n_pairs:,} pairs...")
    start = time.time()
    
    # Pack arguments
    args = [(i, S_levels, aero[i], env_a[i], env_b[i]) for i in range(n_pairs)]
    
    # Utilize workstation cores
    safe_cores = max(1, os.cpu_count() - 2)
    print(f"Using {safe_cores} CPU cores...")
    
    with Pool(processes=safe_cores) as pool:
        results = list(tqdm(pool.imap(evaluate_fim_for_pair, args), total=n_pairs))

    # Sort results to ensure alignment
    results.sort(key=lambda x: x['idx'])

    # Extract arrays
    I_tilde_Dg = np.array([r['I_tilde_Dg_norm'] for r in results], dtype=np.float32)
    I_tilde_k  = np.array([r['I_tilde_k_norm'] for r in results], dtype=np.float32)
    cos2_Dg_T  = np.array([r['cos2_Dg_T'] for r in results], dtype=np.float32)
    cos2_k_T   = np.array([r['cos2_k_T'] for r in results], dtype=np.float32)
    stratum    = np.array([r['stratum'] for r in results], dtype=np.int32)

    print("Appending to NetCDF...")
    ds_new = xr.open_dataset(IN_FILE).load()
    ds_new.close() # Close disk connection so we can write out safely
    
    ds_new = ds_new.assign(
        I_tilde_Dg_norm=(['pair'], I_tilde_Dg, {'long_name': 'Identifiability of Dg (sin^2 theta)'}),
        I_tilde_k_norm=(['pair'], I_tilde_k, {'long_name': 'Identifiability of kappa (sin^2 theta)'}),
        cos2_Dg_T=(['pair'], cos2_Dg_T, {'long_name': 'Thermodynamic covariance of Dg gradient'}),
        cos2_k_T=(['pair'], cos2_k_T, {'long_name': 'Thermodynamic covariance of kappa gradient'}),
        stratum=(['pair'], stratum, {'long_name': '0=Well-posed, 1=Ill-posed (Boundary)'})
    )

    ds_new.to_netcdf(OUT_FILE, engine='netcdf4')
    elapsed = time.time() - start
    
    print(f"\nFIM Pipeline Complete ({elapsed:.1f}s)")
    print(f"Saved to: {OUT_FILE}")
    print("\nStrata Distribution:")
    print(f"  Stratum 0 (Well-posed): {np.sum(stratum == 0):,} pairs")
    print(f"  Stratum 1 (Ill-posed) : {np.sum(stratum == 1):,} pairs")

if __name__ == '__main__':
    run_fim_pipeline()