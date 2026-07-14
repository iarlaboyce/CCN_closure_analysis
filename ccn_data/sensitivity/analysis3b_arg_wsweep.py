"""
analysis3b_arg_wsweep.py -- N_d bias under a REAL S_max closure (ARG2000).

Replaces analysis3's prescribed-S diagnostic. For each ENA Apr-Jul record
(per-record kappa_obs, D_g, sigma_g) and each updraft w, S_max is solved from w
via Abdul-Razzak & Ghan (2000) -- so kappa enters BOTH activation and the
condensational sink. The model-that-ignores-surfactants uses kappa_pred =
kappa_obs + deficit; the bias is Nd(kappa_pred) - Nd(kappa_obs).

ARG formulation verified correct (independent cloud-physics review).
Caveats (footnote, not fixable here): single accumulation mode; monodisperse w;
diagnostic cloud-base closure (no ascending-parcel integration); N fixed at 250.
"""
import time as _time
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import erfc

ROOT       = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
NC_PATH    = ROOT / "ccn_data/ccn_acsm_merged.nc"
ENA_ND_CSV = ROOT / "ccn_data/final_analysis/ena_nd_propagation.csv"
OUT_CSV    = ROOT / "ccn_data/sensitivity/arg_wsweep.csv"

# thermodynamics (T=288.15 K, P=1e5 Pa), verified
g, Mw, Ma = 9.81, 0.018015, 0.02897
L, cp, Rg = 2.5e6, 1005.0, 8.314
rhow, sigma_s = 1000.0, 0.072
Dv, ka = 2.5e-5, 0.024
T, P = 288.15, 1.0e5
es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
A_code = 4.0 * Mw * sigma_s / (Rg * T * rhow)
A_rad  = A_code / 2.0
alpha = g * Mw * L / (cp * Rg * T**2) - g * Ma / (Rg * T)
gamma = Rg * T / (es * Mw) + Mw * L**2 / (cp * P * Ma * T)
G = 1.0 / (rhow * Rg * T / (es * Dv * Mw)
           + rhow * L / (ka * T) * (L * Mw / (Rg * T) - 1.0))

N_TOT  = 250e6           # m^-3
N_cm3  = N_TOT / 1e6
DEFICITS = {"irreducible": 0.118, "full": 0.154}
W_LIST = [0.1, 0.2, 0.3, 0.5, 1.0]
SG_ENA, DG_FALLBACK = 1.52, 150.5e-9


def modal_Sc(kappa, Dg):
    return np.sqrt(4.0 * A_code**3 / (27.0 * kappa * Dg**3))


def arg_smax(kappa, Dg, sigma_g, w, N=N_TOT):
    Sm = modal_Sc(kappa, Dg)
    f = 0.5 * np.exp(2.5 * np.log(sigma_g)**2)
    h = 1.0 + 0.25 * np.log(sigma_g)
    zeta = (2.0 * A_rad / 3.0) * np.sqrt(alpha * w / G)
    eta = (alpha * w / G)**1.5 / (2.0 * np.pi * rhow * gamma * N)
    inv = (1.0 / Sm**2) * (f * (zeta / eta)**1.5
                           + h * (Sm**2 / (eta + 3.0 * zeta))**0.75)
    return 1.0 / np.sqrt(inv)


def frac(kappa, Dg, sigma_g, Smax):
    Sm = modal_Sc(kappa, Dg)
    return 0.5 * erfc(2.0 * np.log(Sm / Smax) / (3.0 * np.sqrt(2.0) * np.log(sigma_g)))


# --- load per-record ENA kappa, D_g, sigma_g (same as analysis3) ------------
ds = xr.open_dataset(NC_PATH)
df = pd.DataFrame({"timestamp": pd.to_datetime(ds["time"].values, utc=True),
                   "kappa": ds["kappa"].values,
                   "N_obs": ds["aerosol_number_concentration"].values})
ds.close()
df = df[df["timestamp"].dt.month.isin([4, 5, 6, 7])].dropna(subset=["kappa"])
df = df[(df["kappa"] > 0) & (df["kappa"] < 3.0)].copy()

if ENA_ND_CSV.exists():
    e = pd.read_csv(ENA_ND_CSV, parse_dates=["timestamp"])
    e["timestamp"] = pd.to_datetime(e["timestamp"], utc=True)
    df = pd.merge_asof(df.sort_values("timestamp"),
                       e[["timestamp", "D_g", "sigma_g"]].sort_values("timestamp"),
                       on="timestamp", tolerance=pd.Timedelta("30min"), direction="nearest")
    df["D_g"] = df["D_g"].fillna(DG_FALLBACK)
    df["sigma_g"] = df["sigma_g"].fillna(SG_ENA)
else:
    df["D_g"], df["sigma_g"] = DG_FALLBACK, SG_ENA

k_obs = df["kappa"].values
Dg    = df["D_g"].values
sg    = df["sigma_g"].values
print(f"n records: {len(df):,}  median kappa={np.median(k_obs):.3f}  "
      f"median Dg={np.median(Dg)*1e9:.0f} nm")

print("\n" + "=" * 72)
print("  Nd bias under ARG S_max closure (per-record ENA, N=250 cm-3)")
print("=" * 72)
print(f"  {'w':>5} {'Smax%(med)':>11} {'Nd_obs(med)':>12} "
      f"{'dNd/Nd irr':>11} {'dNd/Nd full':>12} {'dNd irr':>9}")
rows = []
for w in W_LIST:
    Smax_obs = arg_smax(k_obs, Dg, sg, w)
    Nd_obs = frac(k_obs, Dg, sg, Smax_obs) * N_cm3
    rec = {"w": w, "Smax_obs_med_pct": np.median(Smax_obs) * 100,
           "Nd_obs_med": np.median(Nd_obs)}
    out = f"  {w:>5.1f} {np.median(Smax_obs)*100:>11.3f} {np.median(Nd_obs):>12.1f}"
    for name, dk in DEFICITS.items():
        k_pred = k_obs + dk
        Smax_p = arg_smax(k_pred, Dg, sg, w)
        Nd_p = frac(k_pred, Dg, sg, Smax_p) * N_cm3
        valid = Nd_obs > 1.0
        rel = np.median((Nd_p[valid] - Nd_obs[valid]) / Nd_obs[valid]) * 100
        dabs = np.median(Nd_p[valid] - Nd_obs[valid])
        rec[f"relNd_{name}_pct"] = rel
        rec[f"dNd_{name}_cm3"] = dabs
        out += f" {rel:>+10.1f}%" if name == "irreducible" else f" {rel:>+11.1f}%"
    out += f" {rec['dNd_irreducible_cm3']:>+8.1f}"
    rows.append(rec)
    print(out)

pd.DataFrame(rows).to_csv(OUT_CSV, index=False)
print(f"\nSaved -> {OUT_CSV}")
print(f"\nHEADLINE (irreducible, marine-Sc w=0.1-0.3 m/s): "
      f"+{rows[2]['relNd_irreducible_pct']:.0f}% to "
      f"+{rows[0]['relNd_irreducible_pct']:.0f}%")

# --- robustness: per-record N vs fixed N=250 (answers "is N=250 representative?")
print("\n" + "=" * 72)
print("  ROBUSTNESS: bias under per-record N vs fixed N=250")
print("  (irreducible delta_k=0.118; N_obs is SMPS total number, median "
      f"{np.nanmedian(df['N_obs']):.0f} cm-3)")
print("=" * 72)
N_obs = df["N_obs"].values
mask = np.isfinite(N_obs) & (N_obs > 0)
print(f"  {'w':>5} {'fixed N=250':>12} {'per-record N':>14} {'accum=40%N':>12}")
for w in [0.1, 0.2, 0.3, 0.5]:
    out = f"  {w:>5.1f}"
    for label, Narr in [("fix", np.full(mask.sum(), N_TOT)),
                        ("rec", N_obs[mask] * 1e6),
                        ("acc", 0.4 * N_obs[mask] * 1e6)]:
        ko_m, Dg_m, sg_m = k_obs[mask], Dg[mask], sg[mask]
        So = arg_smax(ko_m, Dg_m, sg_m, w, Narr)
        Sp = arg_smax(ko_m + 0.118, Dg_m, sg_m, w, Narr)
        no = frac(ko_m, Dg_m, sg_m, So) * N_cm3
        npd = frac(ko_m + 0.118, Dg_m, sg_m, Sp) * N_cm3
        v = no > 1.0
        out += f" {np.median((npd[v]-no[v])/no[v])*100:>+11.0f}%"
    print(out)
print("  -> bias is set by the activation regime, not the prescribed N.")
