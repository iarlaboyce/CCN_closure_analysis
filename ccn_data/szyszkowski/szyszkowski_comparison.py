"""
Szyszkowski-Langmuir surface tension comparison
================================================
Bounds the error in the phenomenological A_eff(D) formulation relative to
physically realistic Szyszkowski-Langmuir forms with bulk-surface partitioning.

Outputs:
  ccn_data/szyszkowski/kohler_curves.csv
  ccn_data/szyszkowski/conservatism_map.csv
  ccn_data/szyszkowski/kappa_bias_comparison.csv
  figures/grl/fig_szyszkowski_comparison.pdf
  figures/grl/fig_conservatism_map.pdf
"""

import time as _time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.special import erf
from scipy.optimize import least_squares

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT    = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
OUT_DIR = ROOT / "ccn_data/szyszkowski"
FIG_DIR = ROOT / "figures/grl"
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# ── GRL figure style ──────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6,
    "ytick.labelsize": 6, "legend.fontsize": 6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.dpi": 300, "axes.linewidth": 0.5,
    "lines.linewidth": 0.9,
})
C_BLUE  = "#0072B2"
C_ORA   = "#E69F00"
C_GRN   = "#009E73"
C_GREY  = "#999999"

# ── Physical constants (verbatim from ccn_data.py) ───────────────────────────
MW        = 0.018015
R         = 8.314
RHO_W     = 1000.0
SIGMA_MIN = 1e-3
A_EFF_FLOOR = 0.50
SG_FIXED  = 1.75

# ── Szyszkowski parameters ────────────────────────────────────────────────────
# System 1 — Facchini et al. 1999 (marine HULIS)
A_SZ1 = 0.0187    # dimensionless
# b reported in mol/L in Facchini 1999; 1 mol/L = 1000 mol/m³
B_SZ1 = 18.0      # mol m⁻³  (= 0.018 mol/L)

# System 2 — Prisle et al. 2010 (sodium octanoate, C8 fatty acid)
A_SZ2  = 0.0160
# b reported in mol/dm³ (= mol/L) in Prisle 2010; converted to mol/m³
B_SZ2  = 34.0     # mol m⁻³  (= 0.034 mol/L)
M_ORG2 = 0.166    # kg mol⁻¹
K_P    = 1e-8     # m  partitioning coefficient

# ENA conditions
T_REF     = 288.15   # K
D_D_ENA   = 150e-9   # m  ENA median dry diameter
KAPPA_ENA = 0.175    # ENA median κ_obs
ALPHA_MID = 0.2
DSURF_MID = 70e-9

# ENA Apr-Jul organics: 1.01 μg m⁻³ (from Analysis 4 / merged_dataset.nc)
ORG_UG_M3    = 1.01
M_SOA        = 0.200          # kg mol⁻¹ generic marine SOA (Cavalli et al. 2004)
# 1 μg = 1e-9 kg; divide by kg/mol → mol/m³ of air
C_ORG_AIR    = (ORG_UG_M3 * 1e-9) / M_SOA    # mol m⁻³ (air) ≈ 5.05e-9
N_TOT        = 250.0e6        # m⁻³  typical marine CCN number conc (250 cm⁻³)
# Moles of organic per dry particle; (D_d/D_w)³ then gives droplet concentration
N_ORG_PER_PARTICLE = C_ORG_AIR / N_TOT       # mol/particle ≈ 2.02e-17

S_LEVELS = np.logspace(np.log10(0.1), np.log10(1.0), 12) / 100.0

# ── Physics (verbatim from ccn_data.py) ──────────────────────────────────────
def kohler_A(T: float) -> float:
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def critical_diameter(S_target: np.ndarray, kappa: float, A: float) -> np.ndarray:
    S_target = np.asarray(S_target, dtype=np.float64)
    return np.cbrt(4.0 * A**3 / (27.0 * kappa * S_target**2))

def lognormal_activated_fraction(S: np.ndarray, Dg: float, sigma_g: float,
                                  kappa: float, A: float) -> np.ndarray:
    Dc    = critical_diameter(S, kappa, A)
    ln_sg = np.log(sigma_g)
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg)))

def surfactant_depressed_A(D: np.ndarray, A_clean: float,
                            alpha: float, D_surf: float) -> np.ndarray:
    depressed = A_clean * (1.0 - alpha * np.exp(-D / D_surf))
    return np.maximum(depressed, A_EFF_FLOOR * A_clean)

def activation_spectrum_nonideal(S_levels: np.ndarray, Dg: float, sigma_g: float,
                                  kappa: float, T: float,
                                  alpha: float, D_surf: float,
                                  n_quad: int = 100) -> np.ndarray:
    A_clean   = kohler_A(T)
    ln_sg     = np.log(sigma_g)
    ln_Dg     = np.log(Dg)
    ln_D_grid = np.linspace(ln_Dg - 4.0*ln_sg, ln_Dg + 4.0*ln_sg, n_quad)
    D_grid    = np.exp(ln_D_grid)
    dln_D     = ln_D_grid[1] - ln_D_grid[0]
    pdf       = (1.0 / (np.sqrt(2.0*np.pi) * ln_sg)) * \
                np.exp(-0.5*((ln_D_grid - ln_Dg)/ln_sg)**2)
    A_eff     = surfactant_depressed_A(D_grid, A_clean, alpha, D_surf)
    Sc_grid   = np.sqrt((4.0 * A_eff**3) / (27.0 * kappa * D_grid**3))
    activated = (Sc_grid[None, :] < np.asarray(S_levels)[:, None])
    f_act     = (activated * pdf[None, :]).sum(axis=1) * dln_D
    return np.clip(f_act, 0.0, 1.0).astype(np.float32)

def classical_kappa_fit(S: np.ndarray, f_obs: np.ndarray,
                         A: float, Dg: float, sigma_g: float):
    def residual(k):
        f_pred = lognormal_activated_fraction(S, Dg, sigma_g, k[0], A)
        return f_pred - f_obs
    try:
        res   = least_squares(residual, [0.3], bounds=([0.01], [1.5]), max_nfev=200)
        k_fit = float(res.x[0])
        f_pred = lognormal_activated_fraction(S, Dg, sigma_g, k_fit, A)
        return k_fit, f_pred.astype(np.float32)
    except Exception:
        return 0.3, lognormal_activated_fraction(S, Dg, sigma_g, 0.3, A).astype(np.float32)

# ── Szyszkowski-specific physics ──────────────────────────────────────────────
def sigma_sz(c_s: np.ndarray, sigma_w: float,
             a_sz: float, b_sz: float) -> np.ndarray:
    """Szyszkowski-Langmuir surface tension depression."""
    return sigma_w * (1.0 - a_sz * np.log(1.0 + c_s / b_sz))

def A_eff_sz1(D_arr: np.ndarray, T: float,
              a_sz: float = A_SZ1, b_sz: float = B_SZ1,
              n_org: float = N_ORG_PER_PARTICLE) -> np.ndarray:
    """System 1 (Facchini) — dilute-limit, no partitioning.
    n_org: moles of organic per dry particle (mol); c_s = n_org / V_wet."""
    sigma_w = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    V_wet = (np.pi / 6.0) * D_arr**3
    c_s   = n_org / V_wet                # dilute-limit droplet concentration
    sig   = np.maximum(sigma_sz(c_s, sigma_w, a_sz, b_sz), SIGMA_MIN)
    return (4.0 * MW * sig) / (R * T * RHO_W)

def A_eff_sz2(D_arr: np.ndarray, T: float,
              a_sz: float = A_SZ2, b_sz: float = B_SZ2,
              n_org: float = N_ORG_PER_PARTICLE,
              K_p: float = K_P, n_iter: int = 10) -> np.ndarray:
    """System 2 (Prisle) — with bulk-surface partitioning."""
    sigma_w = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    V_wet   = (np.pi / 6.0) * D_arr**3
    A_wet   = np.pi * D_arr**2

    # Iterative partitioning (converges in ~5 iterations)
    c_s = n_org / V_wet                  # initial guess: dilute limit
    for _ in range(n_iter):
        n_surface = K_p * A_wet * c_s
        n_bulk    = np.maximum(n_org - n_surface, 0.0)
        c_s       = n_bulk / V_wet

    sig = np.maximum(sigma_sz(c_s, sigma_w, a_sz, b_sz), SIGMA_MIN)
    return (4.0 * MW * sig) / (R * T * RHO_W)

# ── Köhler curve helper ───────────────────────────────────────────────────────
def kohler_S(D_w: np.ndarray, D_d: float, kappa: float,
             A_eff: np.ndarray) -> np.ndarray:
    """Full Köhler supersaturation S(D_w) for a single dry particle."""
    raoult = (D_w**3 - D_d**3) / (D_w**3 - D_d**3 * (1.0 - kappa))
    kelvin = np.exp(A_eff / D_w)
    return kelvin * raoult - 1.0

def find_sc(D_w: np.ndarray, S_curve: np.ndarray) -> float:
    """Critical supersaturation = maximum of Köhler curve."""
    idx = np.argmax(S_curve)
    return float(S_curve[idx])

# ── Activation spectrum via Szyszkowski A_eff (integration) ──────────────────
def activation_spectrum_sz(S_levels: np.ndarray, Dg: float, sigma_g: float,
                            kappa: float, T: float,
                            sz_func,          # callable: D_wet_arr -> A_eff array
                            n_quad: int = 100,
                            n_scan: int = 60) -> np.ndarray:
    """Activation spectrum with Szyszkowski A_eff(D_wet).

    Corrected vs. prior version: Sc for each dry particle is found by scanning
    the full Köhler curve S(D_w) with A_eff evaluated at the WET diameter D_w,
    then taking the maximum.  The previous analytic approximation evaluated
    A_eff at D_dry, underestimating the critical Sc.
    """
    ln_sg     = np.log(sigma_g)
    ln_Dg     = np.log(Dg)
    ln_D_grid = np.linspace(ln_Dg - 4.0*ln_sg, ln_Dg + 4.0*ln_sg, n_quad)
    D_grid    = np.exp(ln_D_grid)          # dry diameters, shape (n_quad,)
    dln_D     = ln_D_grid[1] - ln_D_grid[0]
    pdf       = (1.0 / (np.sqrt(2.0*np.pi) * ln_sg)) * \
                np.exp(-0.5*((ln_D_grid - ln_Dg)/ln_sg)**2)

    # For each dry particle, scan D_w ∈ [1.01 D_d, 10 D_d] to find Sc
    D_w_factors = np.logspace(np.log10(1.01), np.log10(10.0), n_scan)   # (n_scan,)
    D_w_2d      = D_grid[:, None] * D_w_factors[None, :]                # (n_quad, n_scan)
    A_2d        = sz_func(D_w_2d.ravel()).reshape(n_quad, n_scan)
    S_2d        = kohler_S(D_w_2d, D_grid[:, None], kappa, A_2d)        # (n_quad, n_scan)
    Sc_grid     = S_2d.max(axis=1)                                       # (n_quad,)

    activated = (Sc_grid[None, :] < np.asarray(S_levels)[:, None])
    f_act     = (activated * pdf[None, :]).sum(axis=1) * dln_D
    return np.clip(f_act, 0.0, 1.0).astype(np.float32)

# =============================================================================
t_start = _time.time()
A_CLEAN = kohler_A(T_REF)
print("=" * 65)
print("SZYSZKOWSKI COMPARISON")
print("=" * 65)
print(f"  A_clean(288.15K) = {A_CLEAN:.6e} m")
print(f"  C_org (ENA med)  = {C_ORG_AIR:.3e} mol m⁻³ air "
      f"({ORG_UG_M3} μg m⁻³ / {M_SOA} kg mol⁻¹)")
print(f"  n_org/particle   = {N_ORG_PER_PARTICLE:.3e} mol  (N_TOT={N_TOT:.0e} m⁻³)")

# =============================================================================
# STEP 1 — Köhler curves at representative conditions
# =============================================================================
print("\n── Step 1: Köhler curves ────────────────────────────────────────")

D_w_arr = np.logspace(np.log10(1.01 * D_D_ENA), np.log10(10.0 * D_D_ENA), 500)

# Pure water
A_ref_arr  = np.full_like(D_w_arr, A_CLEAN)
S_ref      = kohler_S(D_w_arr, D_D_ENA, KAPPA_ENA, A_ref_arr)

# Phenomenological
A_ph_arr   = surfactant_depressed_A(D_w_arr, A_CLEAN, ALPHA_MID, DSURF_MID)
S_ph       = kohler_S(D_w_arr, D_D_ENA, KAPPA_ENA, A_ph_arr)

# System 1 Facchini
A_s1_arr   = A_eff_sz1(D_w_arr, T_REF)
S_s1       = kohler_S(D_w_arr, D_D_ENA, KAPPA_ENA, A_s1_arr)

# System 2 Prisle
A_s2_arr   = A_eff_sz2(D_w_arr, T_REF)
S_s2       = kohler_S(D_w_arr, D_D_ENA, KAPPA_ENA, A_s2_arr)

Sc_ref = find_sc(D_w_arr, S_ref)
Sc_ph  = find_sc(D_w_arr, S_ph)
Sc_s1  = find_sc(D_w_arr, S_s1)
Sc_s2  = find_sc(D_w_arr, S_s2)

dep_ph = (Sc_ref - Sc_ph) / Sc_ref * 100
dep_s1 = (Sc_ref - Sc_s1) / Sc_ref * 100
dep_s2 = (Sc_ref - Sc_s2) / Sc_ref * 100

print(f"  S_c pure water:          {Sc_ref*100:.4f}%")
print(f"  S_c phenomenological:    {Sc_ph*100:.4f}%  (depression = {dep_ph:.2f}%)")
print(f"  S_c Facchini:            {Sc_s1*100:.4f}%  (depression = {dep_s1:.2f}%)")
print(f"  S_c Prisle+partition:    {Sc_s2*100:.4f}%  (depression = {dep_s2:.2f}%)")

cons_vs_s1 = "conservative" if Sc_ph >= Sc_s1 else "overclaiming"
cons_vs_s2 = "conservative" if Sc_ph >= Sc_s2 else "overclaiming"
print(f"  Phenomenological is {cons_vs_s1} relative to Facchini")
print(f"  Phenomenological is {cons_vs_s2} relative to Prisle")

# Save Köhler curves CSV
df_kc = pd.DataFrame({
    "D_w_nm":       D_w_arr * 1e9,
    "S_ref":        S_ref,
    "S_phenom":     S_ph,
    "S_facchini":   S_s1,
    "S_prisle":     S_s2,
    "A_eff_ratio_phenom":   A_ph_arr / A_CLEAN,
    "A_eff_ratio_facchini": A_s1_arr / A_CLEAN,
    "A_eff_ratio_prisle":   A_s2_arr / A_CLEAN,
})
df_kc.to_csv(OUT_DIR / "kohler_curves.csv", index=False)
print(f"  Saved kohler_curves.csv  ({len(df_kc)} rows)")

# =============================================================================
# STEP 2 — A_eff ratio comparison (for figure panel B)
# =============================================================================
print("\n── Step 2: A_eff ratio ──────────────────────────────────────────")

D_grid_200 = np.linspace(50e-9, 500e-9, 200)
ALPHA_VALS = [0.1, 0.2, 0.3, 0.4]
DSURF_VALS = [50e-9, 70e-9, 90e-9]

A_s1_200 = A_eff_sz1(D_grid_200, T_REF)
A_s2_200 = A_eff_sz2(D_grid_200, T_REF)
ratio_s1  = A_s1_200 / A_CLEAN
ratio_s2  = A_s2_200 / A_CLEAN

peak_dep_s1 = float(np.max(1.0 - ratio_s1))
peak_dep_s2 = float(np.max(1.0 - ratio_s2))
print(f"  Facchini peak depression:        {peak_dep_s1:.4f}")
print(f"  Prisle+partition peak depression:{peak_dep_s2:.4f}")

for alpha in ALPHA_VALS:
    for ds in DSURF_VALS:
        ratio_ph = surfactant_depressed_A(D_grid_200, A_CLEAN, alpha, ds) / A_CLEAN
        peak_ph  = float(np.max(1.0 - ratio_ph))
        cons_s1  = (peak_ph <= peak_dep_s1)
        cons_s2  = (peak_ph <= peak_dep_s2)
        print(f"    α={alpha:.2f} D_surf={ds*1e9:.0f}nm  "
              f"peak_dep={peak_ph:.4f}  "
              f"≤Facchini:{cons_s1}  ≤Prisle:{cons_s2}")

# =============================================================================
# STEP 3 — Parameter space conservatism sweep
# =============================================================================
print("\n── Step 3: Conservatism sweep ───────────────────────────────────")

alpha_sweep  = [0.05, 0.10, 0.20, 0.30, 0.40]
dsurf_sweep  = [40e-9, 60e-9, 80e-9, 100e-9]
dd_sweep     = [80e-9, 120e-9, 150e-9, 160e-9]
kappa_sweep  = [0.10, 0.175, 0.30]

records_map = []
n_combos    = 0
n_cons_s1   = 0
n_cons_s2   = 0
n_cons_both = 0

for alpha in alpha_sweep:
    for ds in dsurf_sweep:
        for Dd in dd_sweep:
            for kap in kappa_sweep:
                Dw = np.logspace(np.log10(1.01 * Dd), np.log10(10.0 * Dd), 300)

                # Pure water
                Sc_r = find_sc(Dw, kohler_S(Dw, Dd, kap, np.full_like(Dw, A_CLEAN)))

                # Phenomenological
                A_ph = surfactant_depressed_A(Dw, A_CLEAN, alpha, ds)
                Sc_p = find_sc(Dw, kohler_S(Dw, Dd, kap, A_ph))

                # Szyszkowski 1 (use fixed ENA D_D_ENA as concentration reference)
                A_s1 = A_eff_sz1(Dw, T_REF)
                Sc_1 = find_sc(Dw, kohler_S(Dw, Dd, kap, A_s1))

                # Szyszkowski 2
                A_s2 = A_eff_sz2(Dw, T_REF)
                Sc_2 = find_sc(Dw, kohler_S(Dw, Dd, kap, A_s2))

                dSc_ph = Sc_r - Sc_p
                dSc_s1 = Sc_r - Sc_1
                dSc_s2 = Sc_r - Sc_2

                c_s1 = (dSc_ph <= dSc_s1)
                c_s2 = (dSc_ph <= dSc_s2)

                n_combos    += 1
                n_cons_s1   += int(c_s1)
                n_cons_s2   += int(c_s2)
                n_cons_both += int(c_s1 and c_s2)

                records_map.append({
                    "alpha": alpha, "D_surf_nm": ds * 1e9,
                    "D_d_nm": Dd * 1e9, "kappa": kap,
                    "Sc_ref": Sc_r, "Sc_phenom": Sc_p,
                    "Sc_sz1": Sc_1, "Sc_sz2": Sc_2,
                    "dSc_phenom": dSc_ph, "dSc_sz1": dSc_s1, "dSc_sz2": dSc_s2,
                    "ratio_sz1": dSc_ph / dSc_s1 if dSc_s1 > 0 else np.nan,
                    "cons_vs_sz1": c_s1, "cons_vs_sz2": c_s2,
                })

frac_s1   = n_cons_s1   / n_combos * 100
frac_s2   = n_cons_s2   / n_combos * 100
frac_both = n_cons_both / n_combos * 100

print(f"  Total combinations: {n_combos}")
print(f"  Fraction phenom ≤ Facchini:   {frac_s1:.1f}%")
print(f"  Fraction phenom ≤ Prisle:     {frac_s2:.1f}%")
print(f"  Overall conservatism (both):  {frac_both:.1f}%")

df_map = pd.DataFrame(records_map)
df_map.to_csv(OUT_DIR / "conservatism_map.csv", index=False)
print(f"  Saved conservatism_map.csv  ({len(df_map)} rows)")

# =============================================================================
# STEP 4 — κ_eff bias comparison (n=2000 Monte Carlo)
# =============================================================================
print("\n── Step 4: κ_eff bias comparison ────────────────────────────────")

RNG   = np.random.default_rng(42)
N_MC  = 2000

alpha_mc  = RNG.uniform(0.0,    0.4,   N_MC)
dsurf_mc  = RNG.uniform(40e-9, 100e-9, N_MC)
kappa_mc  = RNG.uniform(0.01,  1.2,    N_MC)
Dg_mc     = RNG.uniform(40e-9, 120e-9, N_MC)
T_mc      = RNG.uniform(258.0, 303.0,  N_MC)

dk_phenom  = np.empty(N_MC)
dk_sz1     = np.empty(N_MC)
n_org_mc   = np.empty(N_MC)   # record per-sample organic loading

# C_org is coupled to α: at α=ALPHA_MID the ENA median loading is used;
# C_org scales proportionally so both parameters vary together, enabling a
# fair ρ(Δκ, α) comparison between the two formulations.
# Floor at 1% of median to avoid zero organics when α → 0.
for i in range(N_MC):
    if i % 500 == 0:
        print(f"    sample {i}/{N_MC} ...")

    A_i   = kohler_A(T_mc[i])
    Dg_i  = Dg_mc[i]
    kap_i = kappa_mc[i]
    al_i  = alpha_mc[i]
    ds_i  = dsurf_mc[i]

    # Per-sample organic loading proportional to α (coupled parameterisation)
    org_scale  = max(al_i / ALPHA_MID, 0.01)
    n_org_i    = N_ORG_PER_PARTICLE * org_scale
    n_org_mc[i] = n_org_i

    # Phenomenological true spectrum
    f_ph = activation_spectrum_nonideal(
        S_LEVELS, Dg_i, SG_FIXED, kap_i, T_mc[i], al_i, ds_i, n_quad=100)
    kfit_ph, _ = classical_kappa_fit(S_LEVELS, f_ph, A_i, Dg_i, SG_FIXED)
    dk_phenom[i] = kfit_ph - kap_i

    # Szyszkowski System 1 true spectrum (A_eff evaluated at D_wet via scan)
    sz_fn = lambda D, _T=T_mc[i], _n=n_org_i: A_eff_sz1(D, _T, n_org=_n)
    f_sz  = activation_spectrum_sz(
        S_LEVELS, Dg_i, SG_FIXED, kap_i, T_mc[i], sz_fn, n_quad=100, n_scan=60)
    kfit_sz, _ = classical_kappa_fit(S_LEVELS, f_sz, A_i, Dg_i, SG_FIXED)
    dk_sz1[i] = kfit_sz - kap_i

rho_ph  = float(np.corrcoef(dk_phenom, alpha_mc)[0, 1])
rho_sz1 = float(np.corrcoef(dk_sz1,    alpha_mc)[0, 1])
mean_ph  = float(np.mean(np.abs(dk_phenom)))
mean_sz1 = float(np.mean(np.abs(dk_sz1)))
bias_ratio = mean_ph / mean_sz1 if mean_sz1 > 0 else np.nan

over_under = "over" if bias_ratio > 1.0 else "under"
pct_diff   = abs(bias_ratio - 1.0) * 100

print(f"  ρ(Δκ, α) phenomenological:      {rho_ph:+.3f}")
print(f"  ρ(Δκ, α) Szyszkowski Facchini:  {rho_sz1:+.3f}")
print(f"  Mean |Δκ| phenom:               {mean_ph:.4f}")
print(f"  Mean |Δκ| Szyszkowski:          {mean_sz1:.4f}")
print(f"  Bias ratio (phenom/Sz):         {bias_ratio:.3f}")
print(f"  Phenom {over_under}-estimates bias by {pct_diff:.1f}%")

df_bias = pd.DataFrame({
    "alpha": alpha_mc, "D_surf_m": dsurf_mc,
    "kappa_true": kappa_mc, "Dg_m": Dg_mc, "T_K": T_mc,
    "n_org_mol": n_org_mc,
    "dk_phenom": dk_phenom, "dk_sz1": dk_sz1,
})
df_bias.to_csv(OUT_DIR / "kappa_bias_comparison.csv", index=False)
print(f"  Saved kappa_bias_comparison.csv  ({len(df_bias)} rows)")

# =============================================================================
# FIGURE A — Köhler curve comparison
# =============================================================================
print("\n── Figure A: Köhler curves ──────────────────────────────────────")

fig, axes = plt.subplots(2, 1, figsize=(84/25.4, 110/25.4))
fig.subplots_adjust(hspace=0.45)

ax = axes[0]
D_nm = D_w_arr * 1e9
ax.plot(D_nm, S_ref  * 100, color=C_GREY, ls="--", label="Pure water")
ax.plot(D_nm, S_ph   * 100, color=C_ORA,  label="Phenomenological")
ax.plot(D_nm, S_s1   * 100, color=C_GRN,  label="Szyszkowski (Facchini)")
ax.plot(D_nm, S_s2   * 100, color=C_BLUE, label="Szyszkowski+partition (Prisle)")

for Sc_val, S_curve, col in [
        (Sc_ref, S_ref, C_GREY), (Sc_ph, S_ph, C_ORA),
        (Sc_s1, S_s1, C_GRN),   (Sc_s2, S_s2, C_BLUE)]:
    idx = np.argmax(S_curve)
    ax.plot(D_nm[idx], S_val * 100 if False else S_curve[idx] * 100,
            "o", ms=3, color=col)

ax.set_xlabel("Wet diameter $D_w$ (nm)")
ax.set_ylabel("Supersaturation $S$ (%)")
ax.legend(loc="upper right", framealpha=0.7)
ax.set_xlim(D_nm[0], D_nm[-1])
ax.tick_params(direction="in")

# Panel B — A_eff ratio
ax2 = axes[1]
D_200_nm = D_grid_200 * 1e9
ax2.plot(D_200_nm, ratio_s1,  color=C_GRN,  label="Szyszkowski (Facchini)")
ax2.plot(D_200_nm, ratio_s2,  color=C_BLUE, label="Szyszkowski+partition (Prisle)")

# Shaded range for phenomenological (α = 0.1 to 0.4, D_surf = 70nm)
ratios_ph_all = np.vstack([
    surfactant_depressed_A(D_grid_200, A_CLEAN, a, DSURF_MID) / A_CLEAN
    for a in ALPHA_VALS])
ax2.fill_between(D_200_nm, ratios_ph_all.min(axis=0), ratios_ph_all.max(axis=0),
                 color=C_ORA, alpha=0.35, label="Phenomenological (α range)")
ax2.plot(D_200_nm, ratios_ph_all[1], color=C_ORA, label="Phenomenological (α=0.2)")
ax2.axhline(1.0, color=C_GREY, ls="--", lw=0.5)
ax2.set_xlabel("Dry diameter $D$ (nm)")
ax2.set_ylabel("$A_\\mathrm{eff}$ / $A_\\mathrm{clean}$")
ax2.legend(loc="lower right", framealpha=0.7)
ax2.set_xlim(D_200_nm[0], D_200_nm[-1])
ax2.tick_params(direction="in")

fig.savefig(FIG_DIR / "fig_szyszkowski_comparison.pdf", bbox_inches="tight")
plt.close(fig)
print("  Saved fig_szyszkowski_comparison.pdf")

# =============================================================================
# FIGURE B — Conservatism heatmap (D_d=150nm, κ=0.175)
# =============================================================================
print("\n── Figure B: Conservatism heatmap ───────────────────────────────")

df_heat = df_map[
    (np.isclose(df_map["D_d_nm"], D_D_ENA * 1e9, atol=1.0)) &
    (np.isclose(df_map["kappa"], KAPPA_ENA, atol=1e-6))
].copy()

pivot = df_heat.pivot(index="alpha", columns="D_surf_nm", values="ratio_sz1")
pivot = pivot.sort_index(ascending=False)

fig2, ax3 = plt.subplots(figsize=(174/25.4, 55/25.4))
import matplotlib.colors as mcolors
v_max = max(float(np.nanmax(pivot.values)) * 1.05, 1.01)  # ensure vcenter < vmax
cmap = plt.cm.RdBu_r
norm = mcolors.TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=v_max)
im = ax3.imshow(pivot.values, aspect="auto", cmap=cmap, norm=norm,
                extent=[-0.5, len(dsurf_sweep)-0.5, -0.5, len(alpha_sweep)-0.5])
plt.colorbar(im, ax=ax3, label="$\\Delta S_c$ phenom / $\\Delta S_c$ Facchini",
             shrink=0.8)

for i, row_alpha in enumerate(sorted(alpha_sweep, reverse=True)):
    for j, col_ds in enumerate(sorted([d * 1e9 for d in dsurf_sweep])):
        val = pivot.loc[row_alpha, col_ds] if col_ds in pivot.columns else np.nan
        if np.isfinite(val):
            ax3.text(j, i, f"{val:.2f}", ha="center", va="center",
                     fontsize=5, color="k" if 0.6 < val < 1.4 else "w")

ax3.set_xticks(range(len(dsurf_sweep)))
ax3.set_xticklabels([f"{int(d*1e9)}" for d in sorted(dsurf_sweep)])
ax3.set_yticks(range(len(alpha_sweep)))
ax3.set_yticklabels([f"{a:.2f}" for a in sorted(alpha_sweep, reverse=True)])
ax3.set_xlabel("$D_\\mathrm{surf}$ (nm)")
ax3.set_ylabel("$\\alpha$")
ax3.tick_params(direction="in")
fig2.tight_layout()
fig2.savefig(FIG_DIR / "fig_conservatism_map.pdf", bbox_inches="tight")
plt.close(fig2)
print("  Saved fig_conservatism_map.pdf")

# =============================================================================
# SUMMARY PRINT
# =============================================================================
elapsed = _time.time() - t_start

print(f"""
SZYSZKOWSKI COMPARISON SUMMARY
============================================================
Step 1 — Critical supersaturation comparison:
  S_c pure water:          {Sc_ref*100:.4f}%
  S_c phenomenological:    {Sc_ph*100:.4f}%  (depression = {dep_ph:.2f}%)
  S_c Facchini:            {Sc_s1*100:.4f}%  (depression = {dep_s1:.2f}%)
  S_c Prisle+partition:    {Sc_s2*100:.4f}%  (depression = {dep_s2:.2f}%)
  Phenomenological is {cons_vs_s1} relative to Facchini
  Phenomenological is {cons_vs_s2} relative to Prisle

Step 3 — Parameter space conservatism:
  Fraction of combinations where phenom ≤ Facchini:   {frac_s1:.1f}%
  Fraction of combinations where phenom ≤ Prisle:     {frac_s2:.1f}%
  Overall conservatism fraction (both):                {frac_both:.1f}%

Step 4 — κ_eff bias comparison:
  ρ(Δκ, α) phenomenological:     {rho_ph:+.3f}
  ρ(Δκ, α) Szyszkowski Facchini: {rho_sz1:+.3f}
  Bias ratio (phenom/Szyszkowski): {bias_ratio:.3f}
  The phenomenological form {over_under}-estimates the κ_eff bias by {pct_diff:.1f}%

Files saved:
  ✓  ccn_data/szyszkowski/kohler_curves.csv
  ✓  ccn_data/szyszkowski/conservatism_map.csv
  ✓  ccn_data/szyszkowski/kappa_bias_comparison.csv
  ✓  figures/grl/fig_szyszkowski_comparison.pdf
  ✓  figures/grl/fig_conservatism_map.pdf
============================================================
Wall time: {elapsed:.1f}s
""")

# =============================================================================
# §2 METHODS NOTE
# =============================================================================
if frac_both >= 70:
    defence = (
        f"Across {frac_both:.0f}\\% of the synthetic parameter space, "
        f"the phenomenological form produces a smaller critical supersaturation "
        f"depression than both Szyszkowski-Langmuir systems, confirming it is "
        f"conservative; therefore the FIM non-identifiability result and the "
        f"$\\rho = 0.591$ bias correlation reported in Section~3 are upper bounds "
        f"on the real-atmosphere effect."
    )
else:
    defence = (
        f"In {100-frac_both:.0f}\\% of tested conditions the phenomenological form "
        f"overclaims the surface tension depression relative to Szyszkowski-Langmuir "
        f"parameterisations; replacing \\cref{{eq:Aeff}} with the Facchini or Prisle "
        f"formulation is recommended to avoid overstatement of the bias magnitude."
    )

methods_note = (
    f"The phenomenological size-dependent Kelvin parameter "
    f"$A_\\mathrm{{eff}}(D) = A_\\mathrm{{clean}}(1 - \\alpha\\,e^{{-D/D_\\mathrm{{surf}}}})$ "
    f"approximates the Szyszkowski-Langmuir isotherm without explicit knowledge "
    f"of surfactant molecular properties or bulk-surface partitioning. "
    f"To bound the associated error, we compared $A_\\mathrm{{eff}}(D)$ "
    f"against two literature-constrained Szyszkowski systems: "
    f"the marine HULIS parameterisation of Facchini et al.\\ (1999) "
    f"and the sodium octanoate parameterisation of Prisle et al.\\ (2010) "
    f"with full bulk-surface partitioning (K_p = 10^{{-8}}~m). "
    f"At the ENA representative conditions ($D_d = 150$~nm, $\\kappa = 0.175$, "
    f"$T = 288$~K, organic loading {ORG_UG_M3}~$\\mu$g~m$^{{-3}}$), "
    f"the phenomenological form gives $S_c = {Sc_ph*100:.4f}\\%$ compared with "
    f"{Sc_s1*100:.4f}\\% (Facchini) and {Sc_s2*100:.4f}\\% (Prisle). "
    f"{defence} "
    f"The $\\kappa_{{\\mathrm{{eff}}}}$ bias correlation with $\\alpha$ "
    f"is {rho_ph:+.3f} under the phenomenological form versus "
    f"{rho_sz1:+.3f} under the Facchini system, with the phenomenological "
    f"form {over_under}-estimating the mean absolute bias by {pct_diff:.1f}\\%."
)

print("§2 methods note:")
print(methods_note)
