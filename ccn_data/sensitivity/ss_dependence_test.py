"""
ss_dependence_test.py -- Is the ENA closure deficit an SS-calibration artifact?

A CCN-counter supersaturation-calibration error biases kappa_obs (kappa ~ 1/S^2).
- An ABSOLUTE SS offset (constant dS) gives dS/S larger at LOW S -> deficit would
  RAMP (more negative) toward low SS. <-- testable signature.
- A real, composition-driven deficit should be ~SS-INDEPENDENT.

Confounds checked: does kappa_pred (composition) correlate with SS setpoint?
(If composition is uncorrelated with the scanning schedule, dk-vs-SS isolates SS.)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import scipy.stats as st

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
NC = ROOT / "ccn_data/ccn_acsm_merged.nc"
RHO = {"SO4": 1.70, "ORG": 1.35, "NO3": 1.73, "CL": 1.52}
K   = {"SO4": 0.61, "ORG": 0.10, "NO3": 0.67, "CL": 1.28}

ds = xr.open_dataset(NC); df = ds.to_dataframe(); ds.close()
if not isinstance(df.index, pd.DatetimeIndex):
    df.index = pd.to_datetime(df.index)
df = df[df.index.month.isin([4, 5, 6, 7])]
df = df.dropna(subset=["sulfate_CDCE", "total_organics_CDCE", "kappa",
                       "supersaturation_calculated"])
V = {s: df[{"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE",
            "NO3":"nitrate_CDCE","CL":"chloride_CDCE"}[s]].fillna(0)/(RHO[s]*1e6)
     for s in RHO}
Vt = sum(V.values())
df = df[Vt > 0].copy(); Vt = Vt[Vt > 0]
df["kpred"] = sum(V[s]*K[s] for s in RHO)[Vt.index] / Vt
df["dk"] = df["kappa"] - df["kpred"]
df["SS"] = df["supersaturation_calculated"]
df = df[(df["SS"] > 0) & (df["SS"] < 1.5)]

print("=" * 74)
print(f"  delta_kappa vs CCN-counter supersaturation  (Apr-Jul 2023, n={len(df):,})")
print("=" * 74)
print(f"  {'SS bin (%)':>14} {'n':>6} {'med kobs':>9} {'med kpred':>10} {'med dk':>9}")
bins = [(0.0,0.10),(0.10,0.15),(0.15,0.25),(0.25,0.45),(0.45,0.75),(0.75,1.5)]
mids, dks = [], []
for lo, hi in bins:
    m = (df["SS"] >= lo) & (df["SS"] < hi)
    if m.sum() < 10: continue
    s = df[m]
    print(f"  [{lo:.2f},{hi:.2f}) {m.sum():>6} {s['kappa'].median():>9.3f} "
          f"{s['kpred'].median():>10.3f} {s['dk'].median():>9.3f}")
    mids.append(s["SS"].median()); dks.append(s["dk"].median())

# correlation of dk with SS (record-level) and of kpred with SS (confound check)
r_dk,  p_dk  = st.spearmanr(df["SS"], df["dk"])
r_kp,  p_kp  = st.spearmanr(df["SS"], df["kpred"])
r_ko,  p_ko  = st.spearmanr(df["SS"], df["kappa"])
print("  " + "-"*72)
print(f"  Spearman r(dk,   SS) = {r_dk:+.3f}  (p={p_dk:.1e})   <- artifact signature if strong")
print(f"  Spearman r(kobs, SS) = {r_ko:+.3f}  (p={p_ko:.1e})")
print(f"  Spearman r(kpred,SS) = {r_kp:+.3f}  (p={p_kp:.1e})   <- composition/SS confound")

# magnitude check: absolute SS offset needed to explain median deficit at each SS
print("  " + "-"*72)
print("  Absolute-SS-offset test (kappa ~ 1/S^2 => dk/k ~ -2 dS/S):")
print("  If artifact were a constant absolute dS, implied dS should be ~constant.")
for lo, hi in [(0.10,0.15),(0.15,0.25),(0.45,0.75)]:
    m = (df["SS"] >= lo) & (df["SS"] < hi)
    if m.sum() < 10: continue
    s = df[m]
    k_obs = s["kappa"].median(); k_true = s["kpred"].median(); S = s["SS"].median()
    # k_obs/k_true = (S_true/S_rep)^2 -> S_true = S_rep*sqrt(k_obs/k_true)
    if k_obs > 0 and k_true > 0:
        S_true = S*np.sqrt(k_obs/k_true)
        print(f"    SS~{S:.2f}%: implied true S={S_true:.3f}% -> dS={S-S_true:+.3f}% "
              f"({100*(S-S_true)/S:+.0f}% rel)")
print("=" * 74)
print("  READ: deficit RAMPING toward low SS + ~constant implied dS => SS-cal artifact.")
print("        deficit FLAT in SS + implied dS varying wildly => real, not SS-cal.")
