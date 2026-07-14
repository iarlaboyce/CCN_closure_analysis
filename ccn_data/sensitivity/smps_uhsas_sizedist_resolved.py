"""
smps_uhsas_sizedist_resolved.py -- Size-RESOLVED SMPS vs UHSAS comparison.

Both reviewers asked: do the distributions agree specifically at ~142nm (the
critical diameter where the kappa deficit lives at S=0.16%)?

The existing smps_uhsas_sizedist.py showed percentile-level agreement (ratio
1.03-1.04). This script goes further: bin-by-bin UHSAS/SMPS ratio across
100-300nm, with bootstrap CI. If ratio ≈ 1 at 142nm, the Dc discrepancy
(SMPS 142nm vs UHSAS 114nm at S=0.2%) is NOT explained by sizing differences
=> points to activation-curve fitting differences between VAP versions.
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.ticker as ticker
from scipy.io import netcdf_file
from scipy.interpolate import interp1d

mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Helvetica","Arial","DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 10, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "legend.fontsize": 8, "figure.dpi": 150, "axes.linewidth": 0.8,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})
CB = dict(blue="#0072B2", orange="#E69F00", green="#009E73", grey="#999999",
          vermillion="#D55E00", sky="#56B4E9")
ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
OUT  = ROOT / "manuscript" / "figures"

# ── load coincident hourly spectra ───────────────────────────────────────────
def load_spectra(dirpat, fname_idx):
    files = [f for f in sorted(glob.glob(str(ROOT/dirpat)))
             if os.path.basename(f)[fname_idx:fname_idx+2] in ("04","05","06","07")
             and os.path.basename(f)[fname_idx-4:fname_idx] == "2023"]
    Dp = None; recs = []
    for f in files:
        nc = netcdf_file(f, "r", mmap=False)
        dkey = "diameter_mobility" if "diameter_mobility" in nc.variables else "diameter_optical"
        if Dp is None: Dp = nc.variables[dkey][:].astype(float)
        bt = float(nc.variables["base_time"].getValue())
        to = nc.variables["time_offset"][:].astype(float)
        dN = nc.variables["dN_dlogDp"][:].astype(float)
        qd = nc.variables["qc_dN_dlogDp"][:].astype(float)
        dN = np.where(qd==0, dN, np.nan); dN[(dN<0)|(dN>1e5)] = np.nan
        t = pd.to_datetime(bt+to, unit="s")
        for i in range(len(t)):
            if np.isfinite(dN[i]).sum() > 10:
                recs.append((t[i].floor("h"), dN[i]))
        nc.close()
    return Dp, recs

def to_hourly(recs):
    hrs  = [r[0] for r in recs]
    arr  = np.vstack([r[1] for r in recs])
    df   = pd.DataFrame({"hour": hrs})
    out  = {}
    for h in pd.unique(df.hour):
        m = (df.hour == h).values
        out[h] = np.nanmean(arr[m], axis=0)
    return out

print("Loading spectra...")
Dp_s, rs = load_spectra("ccn_data/enaaosccnsmpskappaC1.c1/*.nc", 28)
Dp_u, ru = load_spectra("ccn_data/enaaosccnuhsaskappaC1.c1/*.nc", 29)
hs = to_hourly(rs); hu = to_hourly(ru)
common = sorted(set(hs) & set(hu))
print(f"Coincident hours: {len(common)}")

# Stack coincident pairs
S_mat = np.vstack([hs[h] for h in common])   # (n_hours, n_bins_smps)
U_mat = np.vstack([hu[h] for h in common])   # (n_hours, n_bins_uhsas)

# ── interpolate both onto a common 1-nm log-spaced grid 80-350nm ─────────────
D_common = np.logspace(np.log10(80), np.log10(350), 200)

def interp_row(row, Dp):
    m = np.isfinite(row) & (Dp >= 70) & (Dp <= 400)
    if m.sum() < 5: return np.full(len(D_common), np.nan)
    return interp1d(Dp[m], row[m], bounds_error=False, fill_value=np.nan)(D_common)

print("Interpolating onto common grid...")
S_interp = np.vstack([interp_row(S_mat[i], Dp_s) for i in range(len(common))])
U_interp = np.vstack([interp_row(U_mat[i], Dp_u) for i in range(len(common))])

# ── compute ratio UHSAS/SMPS at each diameter bin (day-block bootstrap CI) ───
# Hours within a day are autocorrelated; resample whole days so the CI is
# not artificially narrow.
rng = np.random.default_rng(42)
n_boot = 2000
day_of = np.array([pd.Timestamp(h).date() for h in common])

ratio_median = np.full(len(D_common), np.nan)
ratio_lo     = np.full(len(D_common), np.nan)
ratio_hi     = np.full(len(D_common), np.nan)

for j in range(len(D_common)):
    s_col = S_interp[:, j]; u_col = U_interp[:, j]
    valid = np.isfinite(s_col) & np.isfinite(u_col) & (s_col > 1) & (u_col > 1)
    if valid.sum() < 20:
        continue
    r    = (u_col / s_col)[valid]
    days = day_of[valid]
    ratio_median[j] = np.median(r)
    ud  = np.unique(days)
    idx = {d: np.where(days == d)[0] for d in ud}
    boot_meds = []
    for _ in range(n_boot):
        sel = rng.choice(ud, size=len(ud), replace=True)
        boot_meds.append(np.median(np.concatenate([r[idx[d]] for d in sel])))
    ratio_lo[j] = np.percentile(boot_meds, 2.5)
    ratio_hi[j] = np.percentile(boot_meds, 97.5)

# ── print key numbers at the critical diameters ──────────────────────────────
print("\n--- UHSAS/SMPS dN/dlogDp ratio at key diameters ---")
print(f"{'Diameter (nm)':>14} {'Ratio':>8} {'95% CI (block boot)':>22} {'n valid hrs':>12}")
for D_target in [100, 114, 120, 130, 142, 150, 160, 180, 200]:
    j = np.argmin(np.abs(D_common - D_target))
    if not np.isfinite(ratio_median[j]):
        print(f"{D_target:>14}   insufficient data")
        continue
    s_col = S_interp[:, j]; u_col = U_interp[:, j]
    valid = np.isfinite(s_col) & np.isfinite(u_col) & (s_col > 1) & (u_col > 1)
    print(f"{D_target:>14} {ratio_median[j]:>8.3f} "
          f"[{ratio_lo[j]:.3f}, {ratio_hi[j]:.3f}]"
          f" {valid.sum():>12}")

# key numbers for the paper
j142 = np.argmin(np.abs(D_common - 142))
j183 = np.argmin(np.abs(D_common - 183))
r142 = ratio_median[j142]; r183 = ratio_median[j183]
print(f"\nAt Dc=142nm (S=0.16% deficit site): UHSAS/SMPS ratio = {r142:.3f} "
      f"[{ratio_lo[j142]:.3f}, {ratio_hi[j142]:.3f}]")
print(f"At Dc=183nm (S=0.07% null site):    UHSAS/SMPS ratio = {r183:.3f} "
      f"[{ratio_lo[j183]:.3f}, {ratio_hi[j183]:.3f}]")

# ── Figure: (a) overlaid spectra, (b) UHSAS/SMPS ratio ──────────────────────
fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
fig.subplots_adjust(wspace=0.40)

# panel a: mean spectra in the critical range
ax = axes[0]
S_med = np.nanmedian(S_interp, axis=0)
U_med = np.nanmedian(U_interp, axis=0)
S_q25 = np.nanpercentile(S_interp, 25, axis=0)
S_q75 = np.nanpercentile(S_interp, 75, axis=0)
U_q25 = np.nanpercentile(U_interp, 25, axis=0)
U_q75 = np.nanpercentile(U_interp, 75, axis=0)

ax.fill_between(D_common, S_q25, S_q75, alpha=0.15, color=CB["blue"])
ax.fill_between(D_common, U_q25, U_q75, alpha=0.15, color=CB["orange"])
ax.plot(D_common, S_med, color=CB["blue"],   lw=1.8, label="SMPS (mobility, production)")
ax.plot(D_common, U_med, color=CB["orange"], lw=1.8, label="UHSAS (optical, eval.-grade)")

ax.set_xlabel("Diameter (nm)")
ax.set_ylabel(r"d$N$/d$\log D_p$ (cm$^{-3}$)")
ax.set_xscale("log"); ax.set_xlim(80, 350)
ax.set_xticks([100, 150, 200, 300])
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"{int(x)}"))
ax.legend(loc="upper right", framealpha=0.92, edgecolor="0.85")
ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

# now annotate the Dc lines properly after ylim is set
ymax_a = np.nanmax(S_med[D_common < 350]) * 1.05
ax.set_ylim(0, ymax_a * 1.15)
for dc, ypos, txt in [(142, ymax_a*0.72, "$D_c$=142 nm\n($S$=0.16%)"),
                       (183, ymax_a*0.52, "$D_c$=183 nm\n($S$=0.07%)")]:
    ax.axvline(dc, color=CB["vermillion"], lw=1.0, ls=("--" if dc==142 else ":"), alpha=0.8)
    ax.text(dc+3, ypos, txt, fontsize=6.5, color=CB["vermillion"], va="top")

# panel b: ratio
ax2 = axes[1]
valid_r = np.isfinite(ratio_median) & np.isfinite(ratio_lo)
ax2.axhline(1.0, color="0.5", lw=0.9, ls="--", label="1:1 (exact agreement)")
ax2.axhspan(0.95, 1.05, color="0.85", alpha=0.35, label="±5% band")
ax2.fill_between(D_common[valid_r], ratio_lo[valid_r], ratio_hi[valid_r],
                 alpha=0.18, color=CB["green"])
ax2.plot(D_common[valid_r], ratio_median[valid_r], color=CB["green"], lw=1.8,
         label="UHSAS/SMPS ratio (median, 95% CI)")

# mark the two Dc
for dc, ls_ in [(142,"--"),(183,":")]:
    ax2.axvline(dc, color=CB["vermillion"], lw=1.0, ls=ls_, alpha=0.8)

# annotate ratio at 142 and 183
for dc, xoff in [(142, 5), (183, 5)]:
    j = np.argmin(np.abs(D_common - dc))
    if np.isfinite(ratio_median[j]):
        ax2.annotate(f"{ratio_median[j]:.2f}",
                     xy=(D_common[j], ratio_median[j]),
                     xytext=(D_common[j]+xoff, ratio_median[j]+0.04),
                     fontsize=8, color=CB["green"], fontweight="bold",
                     arrowprops=dict(arrowstyle="-", lw=0.6, color=CB["green"]))

ax2.set_xlabel("Diameter (nm)")
ax2.set_ylabel("UHSAS / SMPS dN/dlogDp ratio")
ax2.set_xscale("log"); ax2.set_xlim(80, 350)
ax2.set_xticks([100, 150, 200, 300])
ax2.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"{int(x)}"))
ax2.set_ylim(0.5, 1.8)
ax2.legend(loc="upper left", framealpha=0.92, edgecolor="0.85")
ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")

fig.savefig(OUT/"fig_sizedist_resolved.pdf", bbox_inches="tight")
fig.savefig(OUT/"fig_sizedist_resolved.png", bbox_inches="tight", dpi=200)
print(f"\nFigure saved to {OUT/'fig_sizedist_resolved.pdf'}")
