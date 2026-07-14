"""
arg_smax_closure.py -- Does the N_d overestimate survive a real S_max closure?

Cloud-audit finding C1: analysis3 prescribes S as a constant and counts particles
with S_c<S. That deletes the condensational-sink feedback by which kappa controls
S_max in a real parcel. This script implements Abdul-Razzak & Ghan (2000) single-
mode activation -- where kappa enters BOTH the activated fraction AND the
supersaturation balance that sets S_max from updraft w -- and compares the
kappa-deficit-induced Nd error against the fixed-S diagnostic.

Activation fraction in ARG uses the SAME complementary-CDF form as analysis3;
the only difference is S_max is solved from w rather than pinned. So the contrast
isolates exactly the feedback the audit flagged.
"""
import numpy as np
from scipy.special import erfc

# --- thermodynamic constants ------------------------------------------------
g, Mw, Ma = 9.81, 0.018015, 0.02897
L, cp, Rg = 2.5e6, 1005.0, 8.314
rhow, sigma_s = 1000.0, 0.072
Dv, ka = 2.5e-5, 0.024
T, P = 288.15, 1.0e5

def esat(T):
    return 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))

# Kelvin: A_code (diameter form) matches analysis3 kohler_A; ARG uses radius A.
A_code = 4.0 * Mw * sigma_s / (Rg * T * rhow)      # diameter-based
A_rad  = A_code / 2.0                               # radius-based (ARG)

es = esat(T)
alpha = g * Mw * L / (cp * Rg * T**2) - g * Ma / (Rg * T)
gamma = Rg * T / (es * Mw) + Mw * L**2 / (cp * P * Ma * T)
G = 1.0 / (rhow * Rg * T / (es * Dv * Mw)
           + rhow * L / (ka * T) * (L * Mw / (Rg * T) - 1.0))

def modal_Sc(kappa, Dg):
    """Critical supersaturation of the modal dry diameter (Kohler, diameter form)."""
    return np.sqrt(4.0 * A_code**3 / (27.0 * kappa * Dg**3))

def arg_smax(kappa, Dg, sigma_g, N, w):
    """ARG2000 single-mode S_max (fraction, e.g. 0.002 = 0.2%)."""
    Sm = modal_Sc(kappa, Dg)
    f = 0.5 * np.exp(2.5 * np.log(sigma_g)**2)
    h = 1.0 + 0.25 * np.log(sigma_g)
    zeta = (2.0 * A_rad / 3.0) * np.sqrt(alpha * w / G)
    eta = (alpha * w / G)**1.5 / (2.0 * np.pi * rhow * gamma * N)
    inv_Smax2 = (1.0 / Sm**2) * (f * (zeta / eta)**1.5
                                 + h * (Sm**2 / (eta + 3.0 * zeta))**0.75)
    return 1.0 / np.sqrt(inv_Smax2)

def activated_fraction(kappa, Dg, sigma_g, Smax):
    """Same complementary-CDF form as analysis3, given an S_max."""
    Sm = modal_Sc(kappa, Dg)
    return 0.5 * erfc(2.0 * np.log(Sm / Smax) / (3.0 * np.sqrt(2.0) * np.log(sigma_g)))

# --- ENA conditions ---------------------------------------------------------
Dg, sg = 151e-9, 1.52
N = 250e6                       # m^-3
k_obs = 0.149
k_irr = k_obs + 0.118           # what kappa_pred would be (irreducible deficit)
k_full = k_obs + 0.154          # full deficit
N_cm3 = N / 1e6

print("=" * 78)
print("  Does the Nd overestimate survive an Abdul-Razzak-Ghan S_max closure?")
print(f"  ENA: N={N_cm3:.0f} cm-3, Dg={Dg*1e9:.0f} nm, sigma_g={sg}, "
      f"k_obs={k_obs}, k_pred_irr={k_irr:.3f}, k_pred_full={k_full:.3f}")
print("=" * 78)

print("\n  --- ARG closure: S_max solved from updraft w ---")
print(f"  {'w (m/s)':>8} {'Smax%(obs)':>11} {'Nd_obs':>8} "
      f"{'dNd/Nd irr':>11} {'dNd/Nd full':>12}")
for w in [0.1, 0.2, 0.3, 0.5, 1.0]:
    # S_max depends on kappa (feedback): solve separately for obs and pred
    Smax_obs  = arg_smax(k_obs,  Dg, sg, N, w)
    Smax_irr  = arg_smax(k_irr,  Dg, sg, N, w)
    Smax_full = arg_smax(k_full, Dg, sg, N, w)
    Nd_obs  = activated_fraction(k_obs,  Dg, sg, Smax_obs)  * N_cm3
    Nd_irr  = activated_fraction(k_irr,  Dg, sg, Smax_irr)  * N_cm3
    Nd_full = activated_fraction(k_full, Dg, sg, Smax_full) * N_cm3
    print(f"  {w:>8.1f} {Smax_obs*100:>11.3f} {Nd_obs:>8.1f} "
          f"{(Nd_irr-Nd_obs)/Nd_obs*100:>+10.1f}% {(Nd_full-Nd_obs)/Nd_obs*100:>+11.1f}%")

print("\n  --- Fixed-S diagnostic (analysis3 method: S pinned, no feedback) ---")
print(f"  {'S pinned%':>9} {'Nd_obs':>8} {'dNd/Nd irr':>11} {'dNd/Nd full':>12}")
for S in [0.001, 0.002, 0.004]:
    Nd_obs  = activated_fraction(k_obs,  Dg, sg, S) * N_cm3
    Nd_irr  = activated_fraction(k_irr,  Dg, sg, S) * N_cm3
    Nd_full = activated_fraction(k_full, Dg, sg, S) * N_cm3
    print(f"  {S*100:>9.1f} {Nd_obs:>8.1f} "
          f"{(Nd_irr-Nd_obs)/Nd_obs*100:>+10.1f}% {(Nd_full-Nd_obs)/Nd_obs*100:>+11.1f}%")

# Apples-to-apples: find the w whose ARG S_max(obs) ~ 0.2%, compare to pinned 0.2%
print("\n  --- Apples-to-apples at S_max ~ 0.2% ---")
from scipy.optimize import brentq
w_at_02 = brentq(lambda w: arg_smax(k_obs, Dg, sg, N, w) - 0.002, 0.01, 5.0)
Smax_obs  = arg_smax(k_obs,  Dg, sg, N, w_at_02)
Smax_full = arg_smax(k_full, Dg, sg, N, w_at_02)
Nd_obs_arg  = activated_fraction(k_obs,  Dg, sg, Smax_obs)  * N_cm3
Nd_full_arg = activated_fraction(k_full, Dg, sg, Smax_full) * N_cm3
Nd_obs_fix  = activated_fraction(k_obs,  Dg, sg, 0.002) * N_cm3
Nd_full_fix = activated_fraction(k_full, Dg, sg, 0.002) * N_cm3
print(f"  w={w_at_02:.3f} m/s gives ARG S_max(obs)={Smax_obs*100:.3f}% "
      f"-> S_max(pred) drops to {Smax_full*100:.3f}% (feedback)")
print(f"  full-deficit dNd/Nd:  ARG closure {(Nd_full_arg-Nd_obs_arg)/Nd_obs_arg*100:+.1f}%"
      f"   vs   fixed-S {(Nd_full_fix-Nd_obs_fix)/Nd_obs_fix*100:+.1f}%")
print("=" * 78)
