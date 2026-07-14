"""
bulk_depletion_test.py -- Is a NEGATIVE retrieved-kappa bias thermodynamically
available?

Two competing surface-phase effects on the classical single-kappa retrieval:
  (i)  surface-tension depression  -> lowers Kelvin A -> easier activation
       -> retrieval INFLATES kappa  (positive dk)
  (ii) bulk solute sequestration   -> fraction phi of soluble material bound in
       the surface film, removed from the Raoult term -> harder activation
       -> retrieval DEFLATES kappa  (negative dk)

Model: A_eff(D)=A_clean[1-alpha*exp(-D/D_surf)]  and  kappa_bulk=kappa_true*(1-phi).
Sweep (alpha, phi) to locate the sign crossover and test whether the observed
ENA deficit (dk ~ -0.154) is reachable for physically plausible parameters.
"""
import numpy as np
from scipy.special import erf
from scipy.optimize import least_squares

MW, R, RHO_W, SIGMA_MIN, A_EFF_FLOOR = 0.018015, 8.314, 1000.0, 1e-3, 0.50
T_REF, SG = 288.15, 1.52
S_LEVELS = np.logspace(np.log10(0.1), np.log10(1.0), 12) / 100.0


def kohler_A(T):
    s = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * s) / (R * T * RHO_W)

def lognorm_frac(S, Dg, sg, kappa, A):
    Dc = np.cbrt(4.0 * A**3 / (27.0 * kappa * np.asarray(S, float)**2))
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * np.log(sg))))

def kohler_S(Dw, Dd, kappa, A_eff):
    raoult = (Dw**3 - Dd**3) / (Dw**3 - Dd**3 * (1.0 - kappa))
    return np.exp(A_eff / Dw) * raoult - 1.0

def spectrum_twoeffect(S_levels, Dg, sg, kappa_true, T, alpha, D_surf, phi,
                       n_quad=100, n_scan=80):
    """Activation spectrum with surface-tension depression AND bulk depletion."""
    A_clean = kohler_A(T)
    kappa_bulk = kappa_true * (1.0 - phi)            # (ii) Raoult reduction
    ln_sg, ln_Dg = np.log(sg), np.log(Dg)
    ln_grid = np.linspace(ln_Dg - 4*ln_sg, ln_Dg + 4*ln_sg, n_quad)
    Dd = np.exp(ln_grid)
    dln = ln_grid[1] - ln_grid[0]
    pdf = (1/(np.sqrt(2*np.pi)*ln_sg)) * np.exp(-0.5*((ln_grid-ln_Dg)/ln_sg)**2)
    fac = np.logspace(np.log10(1.01), np.log10(12.0), n_scan)
    Dw = Dd[:, None] * fac[None, :]
    A_eff = np.maximum(A_clean * (1 - alpha*np.exp(-Dw/D_surf)), A_EFF_FLOOR*A_clean)  # (i)
    Sc = kohler_S(Dw, Dd[:, None], kappa_bulk, A_eff).max(axis=1)
    activated = (Sc[None, :] < np.asarray(S_levels)[:, None])
    return np.clip((activated * pdf[None, :]).sum(axis=1) * dln, 0.0, 1.0)

def classical_fit(S, f_obs, A, Dg, sg):
    res = least_squares(lambda k: lognorm_frac(S, Dg, sg, k[0], A) - f_obs,
                        [0.3], bounds=([0.01], [1.5]), max_nfev=200)
    return float(res.x[0])


# representative ENA particle
Dg, kap_true, D_surf = 151e-9, 0.30, 70e-9
A = kohler_A(T_REF)

print("=" * 70)
print("  Retrieved-kappa bias dk = k_fit - k_true  (ENA-like: Dg=151nm, k=0.30)")
print("  surface-tension depression (alpha) vs bulk depletion (phi)")
print("=" * 70)
print(f"  {'phi\\alpha':>10}", end="")
alphas = [0.0, 0.1, 0.2, 0.3, 0.4]
for a in alphas:
    print(f"{('a='+str(a)):>9}", end="")
print()
for phi in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    print(f"  {('phi='+str(phi)):>10}", end="")
    for a in alphas:
        f = spectrum_twoeffect(S_LEVELS, Dg, SG, kap_true, T_REF, a, D_surf, phi)
        dk = classical_fit(S_LEVELS, f, A, Dg, SG) - kap_true
        print(f"{dk:>+9.3f}", end="")
    print()
print("=" * 70)
print("  ENA observed deficit ~ -0.154.  Negative dk requires phi (bulk")
print("  depletion) to dominate alpha (surface-tension). Find the crossover:")
# crossover phi at each alpha
for a in [0.1, 0.2, 0.3]:
    lo, hi = 0.0, 0.95
    for _ in range(40):
        mid = 0.5*(lo+hi)
        f = spectrum_twoeffect(S_LEVELS, Dg, SG, kap_true, T_REF, a, D_surf, mid)
        dk = classical_fit(S_LEVELS, f, A, Dg, SG) - kap_true
        if dk > 0: lo = mid
        else: hi = mid
    # phi needed to reach dk = -0.154
    lo2, hi2 = mid, 0.99
    for _ in range(40):
        m2 = 0.5*(lo2+hi2)
        f = spectrum_twoeffect(S_LEVELS, Dg, SG, kap_true, T_REF, a, D_surf, m2)
        dk = classical_fit(S_LEVELS, f, A, Dg, SG) - kap_true
        if dk > -0.154: lo2 = m2
        else: hi2 = m2
    print(f"  alpha={a}:  sign flips at phi={mid:.2f};  "
          f"dk=-0.154 needs phi={m2:.2f}  "
          f"(={100*m2:.0f}% of soluble mass surface-bound)")
print("=" * 70)
