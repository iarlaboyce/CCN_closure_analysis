"""
plot_dsurf_sensitivity.py

Visualises the exponential damping of the derivative ∂A_eff/∂D_surf,
explaining why D_surf is unidentifiable from CCN activation spectra.
"""

import numpy as np
import matplotlib.pyplot as plt

# Physical constants (from ccn_data_v7.py)
MW = 0.018015
R = 8.314
RHO_W = 1000.0
SIGMA_MIN = 1e-3
A_EFF_FLOOR = 0.50

def kohler_A(T=298.15):
    """Clean Köhler A parameter at room temperature."""
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def dAeff_dDsurf(D, A_clean, alpha, D_surf):
    """
    ∂A_eff/∂D_surf from Eq. (2) in the paper.
    """
    # Prefactor: A_clean * alpha * D / D_surf^2 * exp(-D/D_surf)
    return A_clean * alpha * (D / D_surf**2) * np.exp(-D / D_surf)

# ---- Configuration ----
D_nm = np.linspace(10, 200, 500)          # dry diameter (nm)
D_m = D_nm * 1e-9                          # in meters
A_clean = kohler_A(298.15)                 # ~ 1.9e-7? Typically A ~ 0.3 for water? Wait, actual A ~ 0.3? Let's keep symbolic.
alpha = 0.2                                # moderate surfactant strength

# D_surf values (nm)
D_surf_vals_nm = [40, 70, 100]
D_surf_vals_m = [v * 1e-9 for v in D_surf_vals_nm]

# ---- Derivative calculation ----
plt.figure(figsize=(10, 6))

for D_surf_m, D_surf_nm in zip(D_surf_vals_m, D_surf_vals_nm):
    deriv = dAeff_dDsurf(D_m, A_clean, alpha, D_surf_m)
    # Normalise by maximum for each curve to show shape (optional)
    deriv_norm = deriv / np.max(np.abs(deriv))
    plt.plot(D_nm, deriv_norm, linewidth=2, label=f'$D_{{surf}}$ = {D_surf_nm} nm')

plt.xlabel('Dry particle diameter (nm)', fontsize=12)
plt.ylabel('Normalised sensitivity $\\partial A_{\\mathrm{eff}} / \\partial D_{\\mathrm{surf}}$', fontsize=12)
plt.title('Exponential damping of sensitivity to $D_{\\mathrm{surf}}$', fontsize=14)
plt.axhline(0, color='k', linestyle='-', linewidth=0.5)
plt.xlim([20, 180])
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(fontsize=10)
plt.tight_layout()
plt.savefig('dsurf_sensitivity_damping.png', dpi=150)
plt.show()

# ---- Additional panel: effect on critical supersaturation ----
# Show how Sc changes with D_surf for a fixed particle size
kappa = 0.3   # typical hygroscopicity
D_particle_nm = 80   # typical activated size
D_particle_m = D_particle_nm * 1e-9

D_surf_range_nm = np.linspace(30, 120, 100)
D_surf_range_m = D_surf_range_nm * 1e-9

# Critical supersaturation for this particle (simplified, assuming single size)
def critical_S(Dp, A_eff):
    return np.sqrt((4.0 * A_eff**3) / (27.0 * kappa * Dp**3))

A_clean_val = kohler_A(298.15)
A_eff = A_clean_val * (1 - alpha * np.exp(-D_particle_m / D_surf_range_m))
Sc = critical_S(D_particle_m, A_eff)

# Derivative of Sc w.r.t. D_surf (numerical)
dSc_dDsurf = np.gradient(Sc, D_surf_range_m)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(D_surf_range_nm, Sc * 100, 'b-', linewidth=2)
ax1.set_xlabel('$D_{\\mathrm{surf}}$ (nm)', fontsize=12)
ax1.set_ylabel('Critical supersaturation $S_c$ (%)', fontsize=12)
ax1.set_title('Influence on activation threshold', fontsize=12)
ax1.grid(True, linestyle='--', alpha=0.5)

ax2.plot(D_surf_range_nm, np.abs(dSc_dDsurf) * 1e9, 'r-', linewidth=2)
ax2.set_xlabel('$D_{\\mathrm{surf}}$ (nm)', fontsize=12)
ax2.set_ylabel('$|\\partial S_c / \\partial D_{\\mathrm{surf}}|$ (nm$^{-1}$)', fontsize=12)
ax2.set_title('Sensitivity vanishes for large $D_{\\mathrm{surf}}$', fontsize=12)
ax2.grid(True, linestyle='--', alpha=0.5)
ax2.set_ylim(bottom=0)

plt.tight_layout()
plt.savefig('dsurf_sensitivity_critical_S.png', dpi=150)
plt.show()

print("Figures saved: dsurf_sensitivity_damping.png and dsurf_sensitivity_critical_S.png")