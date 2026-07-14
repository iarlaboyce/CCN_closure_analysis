"""
Analysis 4 — Missing species upper bound (literature-based)
============================================================
Quantifies the maximum contribution of BC, dust, and WIOM to the
−0.118 irreducible κ closure residual using ENA literature values.

Output: ccn_data/sensitivity/missing_species_budget.csv
        ccn_data/sensitivity/analysis4_summary.txt
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr

ROOT    = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
NC_PATH = ROOT / "ccn_data/ccn_acsm_merged.nc"
OUT_DIR = ROOT / "ccn_data/sensitivity"
OUT_CSV = OUT_DIR / "missing_species_budget.csv"
OUT_TXT = OUT_DIR / "analysis4_summary.txt"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Fixed parameters ──────────────────────────────────────────────────────────
IRRED_RES  = 0.118   # |irreducible κ closure residual|
KAPPA_PRED = 0.272   # κ_pred without missing species (Apr-Jul volume-weighted mean)
PM1_TOTAL  = 3.0     # μg m⁻³  total PM1 (ACSM + BC + SS estimate)

# Densities (kg m⁻³)
RHO_BC   = 1800.0
RHO_DUST = 2600.0
RHO_ORG  = 1400.0   # assumed for total organics

print("=" * 65)
print("ANALYSIS 4 — Missing species upper bound")
print("=" * 65)

# ── Get Apr-Jul median organics from NC ───────────────────────────────────────
if not NC_PATH.exists():
    print(f"FATAL: {NC_PATH.name} not found. Aborting.")
    sys.exit(1)

ds  = xr.open_dataset(NC_PATH)
df  = pd.DataFrame({
    "timestamp":          pd.to_datetime(ds["time"].values, utc=True),
    "total_organics_CDCE": ds["total_organics_CDCE"].values,
})
ds.close()

apr_jul = df["timestamp"].dt.month.isin([4, 5, 6, 7])
org_apr_jul = df.loc[apr_jul, "total_organics_CDCE"].dropna()
n_org = len(org_apr_jul)
ORG_MEDIAN_UG = float(org_apr_jul.median())   # μg m⁻³

print(f"  Apr-Jul organics median: {ORG_MEDIAN_UG:.3f} μg m⁻³  (n={n_org:,})")

# ─────────────────────────────────────────────────────────────────────────────
# Helper: Δκ from adding an undetected species (κ_sp, m_sp μg m⁻³, ρ_sp kg m⁻³)
# to a mixture with total volume V_total (proportional to PM1 / ρ_mean).
# κ_mix_new = (V_total*κ_pred + V_sp*κ_sp) / (V_total + V_sp)
# Δκ = κ_mix_new − κ_pred  (negative when κ_sp < κ_pred)
# ─────────────────────────────────────────────────────────────────────────────
RHO_MIX = 1500.0    # effective density of PM1 mixture (kg m⁻³)

def delta_kappa(m_sp_ug: float, rho_sp: float, kappa_sp: float,
                pm1_ug: float = PM1_TOTAL,
                rho_mix: float = RHO_MIX,
                kappa_pred: float = KAPPA_PRED) -> float:
    """Δκ when undetected species of mass m_sp (μg m⁻³) is added."""
    v_total = pm1_ug / rho_mix
    v_sp    = m_sp_ug / rho_sp
    kappa_new = (v_total * kappa_pred + v_sp * kappa_sp) / (v_total + v_sp)
    return kappa_new - kappa_pred   # negative for hydrophobic species

# ── 4a. Black carbon ──────────────────────────────────────────────────────────
# Saliba et al. 2020 — ENA marine background BC: 20–50 ng m⁻³
BC_LO, BC_HI = 0.020, 0.050   # μg m⁻³
KAPPA_BC = 0.0

dk_bc_lo = delta_kappa(BC_LO, RHO_BC, KAPPA_BC)
dk_bc_hi = delta_kappa(BC_HI, RHO_BC, KAPPA_BC)

print(f"\n  BC  [{BC_LO:.3f}–{BC_HI:.3f} μg m⁻³, κ=0.0, ρ=1800]")
print(f"    Δκ = [{dk_bc_lo:+.5f}, {dk_bc_hi:+.5f}]")

# ── 4b. Saharan dust ──────────────────────────────────────────────────────────
# Remco et al. 2018, Salvador et al. 2014 — ~10–15 episodes/yr (annual rate).
# Episode mass loading: 1–5 μg m⁻³ above background.
# Seasonal weighting: ~60% of annual Saharan dust transport to the eastern North
# Atlantic occurs in Apr–Jul (Prospero et al.; Chiapello et al.), giving
# 12.5 × 0.60 = 7.5 episodes in the 120-day window → episode frequency 19%.
# (Previously 31%, which erroneously implied ~38 episodes/yr.)
DUST_LO, DUST_HI = 1.0, 5.0   # μg m⁻³
KAPPA_DUST = 0.01   # Koehler et al. 2009

dk_dust_lo = delta_kappa(DUST_LO, RHO_DUST, KAPPA_DUST)
dk_dust_hi = delta_kappa(DUST_HI, RHO_DUST, KAPPA_DUST)

# Episode frequency weight: annual rate 10–15 episodes/yr (midpoint 12.5/yr), but
# Saharan dust transport to the eastern North Atlantic peaks strongly in Apr–Jul
# (~60% of annual transport in this window; Prospero et al.; Chiapello et al.).
# Seasonal episodes: 12.5 × 0.60 = 7.5 episodes in 120 days.
# Time fraction: 7.5 × 3 days / 120 days ≈ 18.75% → 19%.
# (Conservative lower bound using flat proration: 12.5 × 120/365 × 3/120 ≈ 10.3%.)
EPISODE_FREQ = 0.19

dk_dust_lo_wt = dk_dust_lo * EPISODE_FREQ
dk_dust_hi_wt = dk_dust_hi * EPISODE_FREQ

print(f"\n  Dust [{DUST_LO:.1f}–{DUST_HI:.1f} μg m⁻³, κ={KAPPA_DUST}, ρ=2600]")
print(f"    Δκ (episode)   = [{dk_dust_lo:+.4f}, {dk_dust_hi:+.4f}]")
print(f"    Δκ (time-avg, {EPISODE_FREQ:.0%} freq) = [{dk_dust_lo_wt:+.4f}, {dk_dust_hi_wt:+.4f}]")

# ── 4c. WIOM / fatty acid films ───────────────────────────────────────────────
# Facchini et al. 1999, O'Dowd et al. 2004 — WIOM ≈ 10–20% of total organics
WIOM_FRAC_LO, WIOM_FRAC_HI = 0.10, 0.20
WIOM_FRAC_MID = 0.15
KAPPA_WIOM = 0.0

wiom_lo  = ORG_MEDIAN_UG * WIOM_FRAC_LO
wiom_hi  = ORG_MEDIAN_UG * WIOM_FRAC_HI
wiom_mid = ORG_MEDIAN_UG * WIOM_FRAC_MID

dk_wiom_lo  = delta_kappa(wiom_lo,  RHO_ORG, KAPPA_WIOM)
dk_wiom_hi  = delta_kappa(wiom_hi,  RHO_ORG, KAPPA_WIOM)
dk_wiom_mid = delta_kappa(wiom_mid, RHO_ORG, KAPPA_WIOM)

print(f"\n  WIOM [10–20% of {ORG_MEDIAN_UG:.3f} μg m⁻³ organics, κ=0.0, ρ=1400]")
print(f"    WIOM mass  = [{wiom_lo:.4f}–{wiom_hi:.4f}] μg m⁻³ (mid {wiom_mid:.4f})")
print(f"    Δκ         = [{dk_wiom_lo:+.5f}, {dk_wiom_hi:+.5f}]")

# ── 4d. Total upper bound ─────────────────────────────────────────────────────
# Conservative upper bound: use maximum for each species
dk_total_lo  = dk_bc_lo  + dk_dust_lo_wt  + dk_wiom_lo
dk_total_hi  = dk_bc_hi  + dk_dust_hi_wt  + dk_wiom_hi
dk_total_mid = (dk_bc_lo + dk_bc_hi)/2 + (dk_dust_lo_wt + dk_dust_hi_wt)/2 + dk_wiom_mid

# All Δκ are negative (hydrophobic) — they close the residual (make κ_pred smaller)
frac_lo  = abs(dk_total_lo)  / IRRED_RES * 100
frac_hi  = abs(dk_total_hi)  / IRRED_RES * 100
frac_mid = abs(dk_total_mid) / IRRED_RES * 100

print(f"\n  TOTAL Δκ_missing:")
print(f"    Low  estimate: {dk_total_lo:+.4f}  ({frac_lo:.1f}% of 0.118)")
print(f"    Mid  estimate: {dk_total_mid:+.4f}  ({frac_mid:.1f}% of 0.118)")
print(f"    High estimate: {dk_total_hi:+.4f}  ({frac_hi:.1f}% of 0.118)")

remaining_lo  = IRRED_RES - abs(dk_total_hi)   # most missing species → least remaining
remaining_hi  = IRRED_RES - abs(dk_total_lo)
remaining_mid = IRRED_RES - abs(dk_total_mid)

# ── 4e. §4.3 paragraph ───────────────────────────────────────────────────────
if frac_hi > 80:
    claim_sentence = (
        "Given that the upper bound on missing species contributions ({:.1f}\\%) "
        "approaches or exceeds the irreducible residual, the observational "
        "attribution to surfactant effects is not unambiguously supportable "
        "without additional constraints on BC, dust, and WIOM; reframing "
        "the closure gap as an upper bound on surfactant forcing is recommended."
    ).format(frac_hi)
elif frac_hi < 40:
    claim_sentence = (
        "Even under conservative assumptions that maximise the contribution of "
        "undetected species ({:.1f}\\% of the residual at the upper bound), "
        "a substantive irreducible κ closure gap of at least {:.3f} remains, "
        "supporting the attribution to surfactant-mediated surface tension "
        "depression not captured by κ-Köhler theory."
    ).format(frac_hi, remaining_lo)
else:
    claim_sentence = (
        "Missing species contribute up to {:.1f}\\% of the irreducible residual "
        "under the most conservative assumptions; the remainder ({:.3f}) "
        "cannot be explained by uncharacterised aerosol components alone."
    ).format(frac_hi, remaining_lo)

para = (
    f"Three classes of aerosol species undetected by the ACSM may contribute "
    f"to the −0.118 irreducible κ closure residual: black carbon (BC; "
    f"20–50 ng m$^{{-3}}$ at ENA, κ = 0, Saliba et al.\\ 2020), "
    f"Saharan dust during episodic transport events (1–5 μg m$^{{-3}}$, "
    f"κ = 0.01, Koehler et al.\\ 2009; ~{EPISODE_FREQ:.0%} of Apr–Jun days, "
    f"Remco et al.\\ 2018; Salvador et al.\\ 2014), and water-insoluble "
    f"organic matter (WIOM; estimated 10–20\\% of total organics, κ = 0, "
    f"Facchini et al.\\ 1999; O'Dowd et al.\\ 2004). "
    f"Using a volume-weighted mixing rule, the combined upper-bound contribution "
    f"of these species is Δκ = {dk_total_hi:+.4f} (low estimate {dk_total_lo:+.4f}), "
    f"corresponding to {frac_lo:.1f}–{frac_hi:.1f}\\% of the −0.118 residual "
    f"(central estimate {frac_mid:.1f}\\%). "
    f"{claim_sentence}"
)

print(f"\n  §4.3 paragraph:")
print(f"  {para}")

# ── 4f. Save CSV ──────────────────────────────────────────────────────────────
rows = [
    {
        "species": "black_carbon",
        "kappa": KAPPA_BC,
        "mass_concentration_low":  BC_LO,
        "mass_concentration_high": BC_HI,
        "delta_kappa_low":  dk_bc_lo,
        "delta_kappa_high": dk_bc_hi,
        "source": "Saliba et al. 2020",
    },
    {
        "species": "saharan_dust_episode",
        "kappa": KAPPA_DUST,
        "mass_concentration_low":  DUST_LO,
        "mass_concentration_high": DUST_HI,
        "delta_kappa_low":  dk_dust_lo,
        "delta_kappa_high": dk_dust_hi,
        "source": "Koehler et al. 2009; Remco et al. 2018; Salvador et al. 2014",
    },
    {
        "species": "saharan_dust_time_avg",
        "kappa": KAPPA_DUST,
        "mass_concentration_low":  DUST_LO * EPISODE_FREQ,
        "mass_concentration_high": DUST_HI * EPISODE_FREQ,
        "delta_kappa_low":  dk_dust_lo_wt,
        "delta_kappa_high": dk_dust_hi_wt,
        "source": f"time-avg at {EPISODE_FREQ:.0%} episode frequency",
    },
    {
        "species": "WIOM",
        "kappa": KAPPA_WIOM,
        "mass_concentration_low":  wiom_lo,
        "mass_concentration_high": wiom_hi,
        "delta_kappa_low":  dk_wiom_lo,
        "delta_kappa_high": dk_wiom_hi,
        "source": "Facchini et al. 1999; O'Dowd et al. 2004",
    },
    {
        "species": "TOTAL_upper_bound",
        "kappa": float("nan"),
        "mass_concentration_low":  float("nan"),
        "mass_concentration_high": float("nan"),
        "delta_kappa_low":  dk_total_lo,
        "delta_kappa_high": dk_total_hi,
        "source": "sum of above (time-avg dust)",
    },
]

df_out = pd.DataFrame(rows)
df_out.to_csv(OUT_CSV, index=False)
print(f"\n  Saved budget to {OUT_CSV.relative_to(ROOT)}")

# ── Save text summary ─────────────────────────────────────────────────────────
summary = f"""ANALYSIS 4 — MISSING SPECIES UPPER BOUND
==========================================
Irreducible residual:  −{IRRED_RES}
κ_pred baseline:        {KAPPA_PRED}
PM1 total:              {PM1_TOTAL} μg m⁻³
Apr-Jul organics median:{ORG_MEDIAN_UG:.3f} μg m⁻³  (n={n_org:,})

Species contributions (volume mixing rule):
  BC       [{BC_LO:.3f}–{BC_HI:.3f} μg m⁻³]: Δκ = [{dk_bc_lo:+.5f}, {dk_bc_hi:+.5f}]
  Dust ep. [{DUST_LO:.1f}–{DUST_HI:.1f} μg m⁻³]:   Δκ = [{dk_dust_lo:+.4f}, {dk_dust_hi:+.4f}]
  Dust avg ({EPISODE_FREQ:.0%} freq):         Δκ = [{dk_dust_lo_wt:+.4f}, {dk_dust_hi_wt:+.4f}]
  WIOM     [{wiom_lo:.4f}–{wiom_hi:.4f} μg m⁻³]: Δκ = [{dk_wiom_lo:+.5f}, {dk_wiom_hi:+.5f}]

TOTAL Δκ_missing:
  Low:  {dk_total_lo:+.4f}  →  {frac_lo:.1f}% of residual  (remaining: {remaining_hi:.4f})
  Mid:  {dk_total_mid:+.4f}  →  {frac_mid:.1f}% of residual  (remaining: {remaining_mid:.4f})
  High: {dk_total_hi:+.4f}  →  {frac_hi:.1f}% of residual  (remaining: {remaining_lo:.4f})

§4.3 paragraph:
{para}
"""

OUT_TXT.write_text(summary, encoding="utf-8")
print(f"  Saved summary to {OUT_TXT.relative_to(ROOT)}")
print("\n  ANALYSIS 4 COMPLETE")
