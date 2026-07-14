"""
Analysis 2 -- ENA-matched synthetic N_d propagation
====================================================
Builds an ENA-matched synthetic population (kappa, Dg drawn from ENA
Apr-Jul distributions; sigma_g=1.52) and runs the N_d error propagation
to separate population-composition effects from the surfactant mechanism.

Physics functions copied verbatim from ccn_nd_error_propagation.py.
classical_kappa_fit copied verbatim from src/ccn_data.py (not present in
ccn_nd_error_propagation.py; referenced by analysis spec).
"""

import time as _time
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import erf
from scipy.optimize import least_squares

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
NC_PATH    = ROOT / "ccn_data/ccn_acsm_merged.nc"
DG_CSV     = ROOT / "ccn_data/final_analysis/ena_nd_propagation.csv"
OUT_DIR    = ROOT / "ccn_data/sensitivity"
OUT_CSV    = OUT_DIR / "ena_matched_nd_propagation.csv"
OUT_TXT    = OUT_DIR / "analysis2_summary.txt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Constants (verbatim from ccn_nd_error_propagation.py) ────────────────────
MW          = 0.018015
R           = 8.314
RHO_W       = 1000.0
SIGMA_MIN   = 1e-3
SG_FIXED    = 1.75      # original synthetic value (kept for reference)
A_EFF_FLOOR = 0.50

# Marine Stratocumulus Conditions (verbatim)
S_MAX = 0.002   # 0.2%
N_TOT = 250.0   # cm^-3

# S_LEVELS for classical kappa fit (verbatim from ccn_data.py)
S_LEVELS = np.logspace(np.log10(0.1), np.log10(1.0), 12) / 100.0

# ── ENA-matched parameters ────────────────────────────────────────────────────
N_SAMPLES   = 5000
SG_ENA      = 1.52          # ENA-observed sigma_g
T_LO, T_HI  = 283.0, 293.0  # marine boundary layer range K
ALPHA_LO, ALPHA_HI = 0.0, 0.4
DSURF_LO, DSURF_HI = 40e-9, 100e-9
SEED_BASE   = 42

# Original synthetic results for comparison
ORIG_MEAN   =  3.7
ORIG_MED    =  1.75   # from final_analysis_summary.txt
ORIG_P90    = 14.9
ENA_DIRECT  = 25.7    # median from Step 2

# ── Physics (verbatim from ccn_nd_error_propagation.py) ──────────────────────
def kohler_A(T: float) -> float:
    sigma = np.maximum(0.0761 - 1.55e-4 * (T - 273.15), SIGMA_MIN)
    return (4.0 * MW * sigma) / (R * T * RHO_W)

def get_activation_fraction_ideal(S: float, Dg: float, sigma_g: float,
                                   kappa: float, T: float) -> float:
    """Ideal Kohler activation using effective kappa."""
    A = kohler_A(T)
    Dc = np.cbrt(4.0 * A**3 / (27.0 * kappa * S**2))
    ln_sg = np.log(sigma_g)
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg)))

def get_activation_fraction_nonideal(S: float, Dg: float, sigma_g: float,
                                      kappa: float, T: float,
                                      alpha: float, D_surf: float,
                                      n_quad: int = 200) -> float:
    """True activation explicitly resolving the surface phase."""
    A_clean = kohler_A(T)
    ln_sg = np.log(sigma_g)
    ln_Dg = np.log(Dg)
    ln_D_grid = np.linspace(ln_Dg - 4.0*ln_sg, ln_Dg + 4.0*ln_sg, n_quad)
    D_grid = np.exp(ln_D_grid)
    dln_D = ln_D_grid[1] - ln_D_grid[0]
    pdf = (1.0 / (np.sqrt(2.0*np.pi) * ln_sg)) * \
          np.exp(-0.5*((ln_D_grid - ln_Dg)/ln_sg)**2)
    A_eff = np.maximum(A_clean * (1.0 - alpha * np.exp(-D_grid / D_surf)),
                       A_EFF_FLOOR * A_clean)
    Sc_grid = np.sqrt((4.0 * A_eff**3) / (27.0 * kappa * D_grid**3))
    activated = (Sc_grid < S)
    f_act = (activated * pdf).sum() * dln_D
    return float(np.clip(f_act, 0.0, 1.0))

# ── classical_kappa_fit (verbatim from src/ccn_data.py) ──────────────────────
def lognormal_activated_fraction(S, Dg, sigma_g, kappa, A):
    """Standard ideal Kohler lognormal CDF."""
    Dc    = np.cbrt(4.0 * A**3 / (27.0 * kappa * S**2))
    ln_sg = np.log(sigma_g)
    return 0.5 * (1.0 - erf((np.log(Dc) - np.log(Dg)) / (np.sqrt(2.0) * ln_sg)))

def classical_kappa_fit(S: np.ndarray, f_obs: np.ndarray,
                         A: float, Dg: float, sigma_g: float):
    """Standard single-kappa inversion assuming ideal Kohler."""
    def residual(k):
        f_pred = lognormal_activated_fraction(S, Dg, sigma_g, k[0], A)
        return f_pred - f_obs
    try:
        res = least_squares(residual, [0.3], bounds=([0.01], [1.5]), max_nfev=200)
        k_fit = float(res.x[0])
        f_pred = lognormal_activated_fraction(S, Dg, sigma_g, k_fit, A)
        return k_fit, f_pred.astype(np.float32)
    except Exception:
        return 0.3, lognormal_activated_fraction(S, Dg, sigma_g, 0.3, A).astype(np.float32)

# ── Worker function for multiprocessing ──────────────────────────────────────
def _worker(args):
    idx, kappa, Dg, alpha, D_surf, T = args
    A = kohler_A(T)

    # Build non-ideal activation spectrum at S_LEVELS for kappa_fit
    f_spectrum = np.array([
        get_activation_fraction_nonideal(s, Dg, SG_ENA, kappa, T, alpha, D_surf)
        for s in S_LEVELS
    ], dtype=np.float32)

    kappa_fit, _ = classical_kappa_fit(S_LEVELS, f_spectrum, A, Dg, SG_ENA)

    # N_d computation
    f_true   = get_activation_fraction_nonideal(S_MAX, Dg, SG_ENA, kappa,     T, alpha, D_surf)
    f_biased = get_activation_fraction_ideal(   S_MAX, Dg, SG_ENA, kappa_fit, T)

    return (idx, kappa_fit, f_true, f_biased)

# ── Load ENA distributions ─────────────────────────────────────────────────────
t0 = _time.time()
print("=" * 70)
print("ANALYSIS 2 -- ENA-matched synthetic N_d propagation")
print("=" * 70)

# --- kappa distribution from merged NC ---
if not NC_PATH.exists():
    print(f"  FATAL: {NC_PATH.name} missing. Aborting Analysis 2.")
    sys.exit(1)

ds = xr.open_dataset(NC_PATH)
t_all = pd.to_datetime(ds["time"].values, utc=True)
k_all = ds["kappa"].values
ds.close()

apr_jul_mask = pd.Series(t_all).dt.month.isin([4,5,6,7]).values
k_aprjul     = k_all[apr_jul_mask]
k_aprjul     = k_aprjul[np.isfinite(k_aprjul) & (k_aprjul > 0)]
print(f"  ENA Apr-Jul kappa: n={len(k_aprjul):,}  "
      f"median={np.median(k_aprjul):.4f}  mean={k_aprjul.mean():.4f}")

ln_k = np.log(k_aprjul)
mu_lnk  = float(ln_k.mean())
sig_lnk = float(ln_k.std())
print(f"  Fitted ln(kappa): mu={mu_lnk:.4f}  sigma={sig_lnk:.4f}  "
      f"=> lognormal median={np.exp(mu_lnk):.4f}")

# --- Dg distribution from ena_nd_propagation.csv ---
if not DG_CSV.exists():
    print(f"  WARNING: {DG_CSV.name} missing — using estimated mu_Dg=ln(150.5e-9), sig=0.20")
    mu_dg   = np.log(150.5e-9)
    sig_dg  = 0.20
    dg_source = "estimated"
else:
    df_dg  = pd.read_csv(DG_CSV)
    dg_arr = df_dg["D_g"].values
    dg_arr = dg_arr[np.isfinite(dg_arr) & (dg_arr > 0)]
    ln_dg  = np.log(dg_arr)
    mu_dg  = float(ln_dg.mean())
    sig_dg = float(ln_dg.std())
    dg_source = DG_CSV.name
    print(f"  ENA D_g from {dg_source}: n={len(dg_arr):,}  "
          f"median_nm={np.exp(mu_dg)*1e9:.1f}  "
          f"p10={np.percentile(dg_arr,10)*1e9:.1f}nm  "
          f"p90={np.percentile(dg_arr,90)*1e9:.1f}nm")
    print(f"  Fitted ln(D_g): mu={mu_dg:.4f}  sigma={sig_dg:.4f}  "
          f"=> lognormal median_nm={np.exp(mu_dg)*1e9:.1f}")

# ── Draw ENA-matched synthetic population ─────────────────────────────────────
rng = np.random.default_rng(SEED_BASE)

kappa_draw  = np.exp(rng.normal(mu_lnk,  sig_lnk, N_SAMPLES))
kappa_draw  = np.clip(kappa_draw, 0.01, 1.5)    # physical bounds

Dg_draw     = np.exp(rng.normal(mu_dg,   sig_dg,  N_SAMPLES))
Dg_draw     = np.clip(Dg_draw, 20e-9, 400e-9)   # physical bounds

alpha_draw  = rng.uniform(ALPHA_LO,  ALPHA_HI,  N_SAMPLES)
Dsurf_draw  = rng.uniform(DSURF_LO,  DSURF_HI,  N_SAMPLES)
T_draw      = rng.uniform(T_LO,      T_HI,       N_SAMPLES)

print(f"\n  ENA-matched population (n={N_SAMPLES:,}):")
print(f"    kappa:  median={np.median(kappa_draw):.4f}  "
      f"p5={np.percentile(kappa_draw,5):.4f}  p95={np.percentile(kappa_draw,95):.4f}")
print(f"    Dg(nm): median={np.median(Dg_draw)*1e9:.1f}  "
      f"p5={np.percentile(Dg_draw,5)*1e9:.1f}  p95={np.percentile(Dg_draw,95)*1e9:.1f}")
print(f"    sigma_g: fixed {SG_ENA}")
print(f"    alpha:  mean={alpha_draw.mean():.3f}")

# ── Run propagation (multiprocessing) ─────────────────────────────────────────
args_list = [
    (i, kappa_draw[i], Dg_draw[i], alpha_draw[i], Dsurf_draw[i], T_draw[i])
    for i in range(N_SAMPLES)
]

print(f"\n  Running N_d propagation for {N_SAMPLES:,} samples (single-threaded) ...")
t1 = _time.time()
kappa_fit    = np.empty(N_SAMPLES)
f_true_arr   = np.empty(N_SAMPLES)
f_biased_arr = np.empty(N_SAMPLES)

for i in range(N_SAMPLES):
    if i % 500 == 0:
        print(f"    {i}/{N_SAMPLES} ...", flush=True)
    _, kf, ft, fb = _worker(args_list[i])
    kappa_fit[i]    = kf
    f_true_arr[i]   = ft
    f_biased_arr[i] = fb

print(f"  Propagation done in {_time.time()-t1:.1f}s")

Nd_true   = f_true_arr   * N_TOT
Nd_biased = f_biased_arr * N_TOT

valid = Nd_true > 10.0
n_before = N_SAMPLES
n_valid  = valid.sum()
print(f"\n  After Nd_true > 10 filter: {n_valid:,}  (dropped {n_before - n_valid:,})")

Nd_t  = Nd_true[valid]
Nd_b  = Nd_biased[valid]
alpha_v   = alpha_draw[valid]
kappa_v   = kappa_draw[valid]
kfit_v    = kappa_fit[valid]

rel_err = (Nd_b - Nd_t) / Nd_t * 100.0

# ── Aggregate results ─────────────────────────────────────────────────────────
mean_err   = float(np.mean(rel_err))
median_err = float(np.median(rel_err))
p90_err    = float(np.percentile(rel_err, 90))

low_mask = alpha_v < 0.1
med_mask = (alpha_v >= 0.1) & (alpha_v < 0.25)
hi_mask  = alpha_v >= 0.25

mean_low = float(np.mean(rel_err[low_mask]))
mean_med = float(np.mean(rel_err[med_mask]))
mean_hi  = float(np.mean(rel_err[hi_mask]))

print(f"\n  ── ENA-matched N_d error (sigma_g={SG_ENA}, ENA kappa/Dg priors) ──")
print(f"    Mean:    {mean_err:+.2f}%")
print(f"    Median:  {median_err:+.2f}%")
print(f"    P90:     {p90_err:+.2f}%")
print(f"    alpha<0.10:         mean {mean_low:+.2f}%  (n={low_mask.sum():,})")
print(f"    0.10<=alpha<0.25:   mean {mean_med:+.2f}%  (n={med_mask.sum():,})")
print(f"    alpha>=0.25:        mean {mean_hi:+.2f}%   (n={hi_mask.sum():,})")

print(f"\n  ── Comparison ──")
print(f"    Original synthetic (kappa U[0.01,1.2], Dg U[40,120]nm, sg=1.75):")
print(f"      Mean {ORIG_MEAN:+.1f}%  Median {ORIG_MED:+.2f}%  P90 {ORIG_P90:+.1f}%")
print(f"    ENA-matched (ENA kappa/Dg priors, sg=1.52, same alpha/Dsurf):")
print(f"      Mean {mean_err:+.2f}%  Median {median_err:+.2f}%  P90 {p90_err:+.2f}%")
print(f"    ENA direct observation result: median {ENA_DIRECT:+.1f}%")

# Population effect = matched - original; surfactant effect = ENA direct - matched
pop_effect  = median_err - ORIG_MED
surf_effect = ENA_DIRECT - median_err
pct_pop  = abs(pop_effect)  / ENA_DIRECT * 100
pct_surf = abs(surf_effect) / ENA_DIRECT * 100
print(f"\n  Decomposition of +{ENA_DIRECT}% ENA direct median error:")
print(f"    Population effect (matched median - orig median): {pop_effect:+.2f}pp  "
      f"({pct_pop:.0f}% of ENA direct)")
print(f"    Residual (ENA direct - matched median):           {surf_effect:+.2f}pp  "
      f"({pct_surf:.0f}% of ENA direct)")

# ── Save CSV ──────────────────────────────────────────────────────────────────
df_out = pd.DataFrame({
    "kappa_true":    kappa_draw[valid],
    "kappa_fit":     kfit_v,
    "Dg_m":          Dg_draw[valid],
    "alpha":         alpha_v,
    "D_surf_m":      Dsurf_draw[valid],
    "T_K":           T_draw[valid],
    "f_true":        f_true_arr[valid],
    "f_biased":      f_biased_arr[valid],
    "Nd_true":       Nd_t,
    "Nd_biased":     Nd_b,
    "rel_error_pct": rel_err,
})
df_out.to_csv(OUT_CSV, index=False)
print(f"\n  Saved {len(df_out):,} rows to {OUT_CSV.relative_to(ROOT)}")

# ── Manuscript paragraph ──────────────────────────────────────────────────────
para = (
    f"To isolate population-composition effects from the surfactant mechanism, "
    f"the synthetic N_d propagation was repeated using an ENA-matched population "
    f"(n~=~{N_SAMPLES:,}). Kappa was drawn from a lognormal distribution fitted "
    f"to ENA Apr--Jul $\\kappa_{{\\mathrm{{obs}}}}$ (ln-mean~=~{mu_lnk:.3f}, "
    f"ln-std~=~{sig_lnk:.3f}; median $\\kappa~=~{np.exp(mu_lnk):.3f}$); "
    f"$D_g$ was drawn from a lognormal fitted to SMPS-derived accumulation-mode "
    f"diameters (ln-mean~=~{mu_dg:.3f}, ln-std~=~{sig_dg:.3f}; "
    f"p10~=~{np.percentile(dg_arr,10)*1e9:.0f}~nm, "
    f"p90~=~{np.percentile(dg_arr,90)*1e9:.0f}~nm); $\\sigma_g$ was fixed at "
    f"1.52 (ENA-observed). The surfactant parameters $\\alpha$ and $D_{{\\mathrm{{surf}}}}$ "
    f"were drawn from the same uniform priors as the original synthetic dataset. "
    f"The matched-population propagation yields a mean N_d over-estimate of "
    f"{mean_err:+.1f}\\% and median {median_err:+.1f}\\% --- substantially "
    f"{'larger' if mean_err > ORIG_MEAN else 'smaller'} than the original "
    f"synthetic result ({ORIG_MEAN:+.1f}\\% mean). "
    f"Of the {ENA_DIRECT:.1f}\\% median N_d bias observed directly at ENA, "
    f"{pct_pop:.0f}\\% is attributable to population-composition differences "
    f"relative to the uniform synthetic prior (the low-$\\kappa$, large-$D_g$ "
    f"regime is inherently more sensitive to $\\kappa$ perturbations), while "
    f"the remaining {pct_surf:.0f}\\% represents the residual that must be "
    f"explained by other factors including the applied $\\delta\\kappa = +0.154$ "
    f"bias and real surfactant effects."
)

print(f"\n  -- S5 manuscript paragraph --")
print(para)

# ── Save text summary ─────────────────────────────────────────────────────────
summary_text = f"""ANALYSIS 2 -- ENA-matched synthetic N_d propagation
=====================================================
Population: n={N_SAMPLES:,}, sigma_g={SG_ENA}, ENA Apr-Jul kappa/Dg priors
  kappa lognormal: mu_ln={mu_lnk:.4f}  sigma_ln={sig_lnk:.4f}
  Dg lognormal:    mu_ln={mu_dg:.4f}   sigma_ln={sig_dg:.4f}  source={dg_source}

N_d error results (Nd_true > 10 filter, n={n_valid:,}):
  Mean:    {mean_err:+.2f}%
  Median:  {median_err:+.2f}%
  P90:     {p90_err:+.2f}%
  alpha<0.10:       {mean_low:+.2f}%
  0.10<=alpha<0.25: {mean_med:+.2f}%
  alpha>=0.25:      {mean_hi:+.2f}%

Comparison:
  Original synthetic mean/median/P90: {ORIG_MEAN:+.1f}% / {ORIG_MED:+.2f}% / {ORIG_P90:+.1f}%
  ENA-matched    mean/median/P90:     {mean_err:+.2f}% / {median_err:+.2f}% / {p90_err:+.2f}%
  ENA direct median:                  {ENA_DIRECT:+.1f}%

Decomposition of ENA direct +{ENA_DIRECT}% median:
  Population effect: {pop_effect:+.2f}pp ({pct_pop:.0f}%)
  Residual:          {surf_effect:+.2f}pp ({pct_surf:.0f}%)

Paragraph:
{para}
"""
OUT_TXT.write_text(summary_text, encoding="utf-8")
print(f"\n  Saved summary to {OUT_TXT.relative_to(ROOT)}")

elapsed = _time.time() - t0
print(f"\n  ANALYSIS 2 COMPLETE  |  wall time {elapsed:.1f}s")
