"""
prisle_kappa_bias.py -- signed kappa bias from the Prisle bulk-surface
partitioning model (A_eff_sz2), run through the SAME classical kappa retrieval
used for the phenomenological and Facchini models.

Answers: does explicit bulk-surface partitioning produce a NEGATIVE retrieved-
kappa bias (deflation), matching the observed ENA closure deficit -- or, like the
surface-tension-only models, a positive (inflation) bias?

Functions/constants copied verbatim from szyszkowski_comparison.py.
"""
import numpy as np
from scipy.special import erf
from scipy.optimize import least_squares

MW, R, RHO_W, SIGMA_MIN, A_EFF_FLOOR, SG_FIXED = 0.018015, 8.314, 1000.0, 1e-3, 0.50, 1.75
A_SZ2, B_SZ2 = 0.0160, 34.0
A_SZ1, B_SZ1 = 0.0187, 18.0
K_P = 1e-8
T_REF = 288.15
ALPHA_MID = 0.2
ORG_UG_M3, M_SOA = 1.01, 0.200
C_ORG_AIR = (ORG_UG_M3 * 1e-9) / M_SOA
N_TOT = 250.0e6
N_ORG_PER_PARTICLE = C_ORG_AIR / N_TOT
S_LEVELS = np.logspace(np.log10(0.1), np.log10(1.0), 12) / 100.0


def kohler_A(T):
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def critical_diameter(S, kappa, A):
    return np.cbrt(4.0 * A**3 / (27.0 * kappa * np.asarray(S, float)**2))

def lognormal_activated_fraction(S, Dg, sigma_g, kappa, A):
    Dc = critical_diameter(S, kappa, A)
    ln_sg = np.log(sigma_g)
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg)))

def classical_kappa_fit(S, f_obs, A, Dg, sigma_g):
    def resid(k):
        return lognormal_activated_fraction(S, Dg, sigma_g, k[0], A) - f_obs
    res = least_squares(resid, [0.3], bounds=([0.01], [1.5]), max_nfev=200)
    return float(res.x[0])

def sigma_sz(c_s, sigma_w, a_sz, b_sz):
    return sigma_w * (1.0 - a_sz * np.log(1.0 + c_s / b_sz))

def A_eff_sz1(D_arr, T, n_org):
    sigma_w = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    V_wet = (np.pi / 6.0) * D_arr**3
    c_s = n_org / V_wet
    return (4.0 * MW * np.maximum(sigma_sz(c_s, sigma_w, A_SZ1, B_SZ1), SIGMA_MIN)) / (R * T * RHO_W)

def A_eff_sz2(D_arr, T, n_org, K_p=K_P, n_iter=10):
    sigma_w = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    V_wet = (np.pi / 6.0) * D_arr**3
    A_wet = np.pi * D_arr**2
    c_s = n_org / V_wet
    for _ in range(n_iter):
        n_surface = K_p * A_wet * c_s
        n_bulk = np.maximum(n_org - n_surface, 0.0)
        c_s = n_bulk / V_wet
    return (4.0 * MW * np.maximum(sigma_sz(c_s, sigma_w, A_SZ2, B_SZ2), SIGMA_MIN)) / (R * T * RHO_W)

def kohler_S(D_w, D_d, kappa, A_eff):
    raoult = (D_w**3 - D_d**3) / (D_w**3 - D_d**3 * (1.0 - kappa))
    return np.exp(A_eff / D_w) * raoult - 1.0

def activation_spectrum_sz(S_levels, Dg, sigma_g, kappa, T, sz_func, n_quad=100, n_scan=60):
    ln_sg, ln_Dg = np.log(sigma_g), np.log(Dg)
    ln_D_grid = np.linspace(ln_Dg - 4.0*ln_sg, ln_Dg + 4.0*ln_sg, n_quad)
    D_grid = np.exp(ln_D_grid)
    dln_D = ln_D_grid[1] - ln_D_grid[0]
    pdf = (1.0/(np.sqrt(2.0*np.pi)*ln_sg)) * np.exp(-0.5*((ln_D_grid-ln_Dg)/ln_sg)**2)
    D_w_factors = np.logspace(np.log10(1.01), np.log10(10.0), n_scan)
    D_w_2d = D_grid[:, None] * D_w_factors[None, :]
    A_2d = sz_func(D_w_2d.ravel()).reshape(n_quad, n_scan)
    Sc_grid = kohler_S(D_w_2d, D_grid[:, None], kappa, A_2d).max(axis=1)
    activated = (Sc_grid[None, :] < np.asarray(S_levels)[:, None])
    return np.clip((activated * pdf[None, :]).sum(axis=1) * dln_D, 0.0, 1.0)


# --- Monte Carlo over the same parameter space ------------------------------
N_MC = 3000
RNG = np.random.default_rng(20240619)
alpha_mc  = RNG.uniform(0.0,   0.4,    N_MC)
dsurf_mc  = RNG.uniform(40e-9, 100e-9, N_MC)   # unused by sz models; for parity
kappa_mc  = RNG.uniform(0.01,  1.2,    N_MC)
Dg_mc     = RNG.uniform(40e-9, 120e-9, N_MC)
T_mc      = RNG.uniform(258.0, 303.0,  N_MC)

dk_sz1 = np.empty(N_MC)   # Facchini, surface-tension only (reproduces rho=0.34)
dk_sz2 = np.empty(N_MC)   # Prisle, WITH partitioning  (the missing experiment)

for i in range(N_MC):
    A_i = kohler_A(T_mc[i]); Dg_i = Dg_mc[i]; kap_i = kappa_mc[i]
    org_scale = max(alpha_mc[i] / ALPHA_MID, 0.01)
    n_org_i = N_ORG_PER_PARTICLE * org_scale

    f1 = activation_spectrum_sz(S_LEVELS, Dg_i, SG_FIXED, kap_i, T_mc[i],
                                lambda D, _T=T_mc[i], _n=n_org_i: A_eff_sz1(D, _T, _n))
    dk_sz1[i] = classical_kappa_fit(S_LEVELS, f1, A_i, Dg_i, SG_FIXED) - kap_i

    f2 = activation_spectrum_sz(S_LEVELS, Dg_i, SG_FIXED, kap_i, T_mc[i],
                                lambda D, _T=T_mc[i], _n=n_org_i: A_eff_sz2(D, _T, _n))
    dk_sz2[i] = classical_kappa_fit(S_LEVELS, f2, A_i, Dg_i, SG_FIXED) - kap_i

print("=" * 68)
print("  Signed retrieved-kappa bias: Facchini (no partitioning) vs")
print("  Prisle (WITH bulk-surface partitioning)")
print("=" * 68)
for name, dk in [("Facchini  (sz1, surf-tension only)", dk_sz1),
                 ("Prisle    (sz2, + partitioning)  ", dk_sz2)]:
    rho = np.corrcoef(dk, alpha_mc)[0, 1]
    print(f"  {name}:")
    print(f"    median dk = {np.median(dk):+.4f}   mean = {np.mean(dk):+.4f}   "
          f"frac<0 = {np.mean(dk < 0):.3f}")
    print(f"    rho(dk, alpha) = {rho:+.3f}")
print("=" * 68)
print("  ENA observed closure deficit: delta_kappa median = -0.154 (NEGATIVE)")
print("=" * 68)
