"""
generate_figures.py -- ACP figures 1-4. No titles (ACP style). Okabe-Ito palette.
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd, xarray as xr
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.ticker as ticker
from scipy.io import netcdf_file
from scipy.special import erfc
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 150, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.minor.width": 0.5, "ytick.minor.width": 0.5,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
OUT  = ROOT / "manuscript" / "figures"
OUT.mkdir(exist_ok=True)

# Okabe-Ito colorblind-safe palette
CB = dict(blue="#0072B2", orange="#E69F00", green="#009E73",
          sky="#56B4E9", vermillion="#D55E00", purple="#CC79A7",
          yellow="#F0E442", black="#000000", grey="#999999")

# ── load SMPS-CCN (Apr-Jul 2023) ────────────────────────────────────────────
files = sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc")))
files = [f for f in files if os.path.basename(f)[28:30] in ("04","05","06","07")]

SS_all, K_all, Dc_all, AF_all, DAY_all, specs = [], [], [], [], [], []
Dp = None
for i, f in enumerate(files):
    nc = netcdf_file(f, "r", mmap=False)
    if Dp is None: Dp = nc.variables["diameter_mobility"][:].astype(float)
    ss = nc.variables["supersaturation_calculated"][:].astype(float)
    k  = nc.variables["kappa"][:].astype(float)
    dc = nc.variables["critical_diameter"][:].astype(float)
    nccn = nc.variables["N_CCN"][:].astype(float)
    ntot = nc.variables["aerosol_number_concentration"][:].astype(float)
    qk = nc.variables["qc_kappa"][:].astype(float)
    qc = nc.variables["qc_critical_diameter"][:].astype(float)
    qs = nc.variables["qc_supersaturation_calculated"][:].astype(float)
    dN = nc.variables["dN_dlogDp"][:].astype(float)
    qd = nc.variables["qc_dN_dlogDp"][:].astype(float)
    good = (qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(k>0)
    # N_CCN/ntot carry -9999 fill values (scipy netcdf_file does not auto-mask);
    # exclude them before the activated-fraction ratio
    with np.errstate(invalid="ignore", divide="ignore"):
        af = np.where((ntot > 0) & (nccn >= 0), nccn/ntot, np.nan)
    SS_all.append(ss[good]); K_all.append(k[good])
    Dc_all.append(dc[good]); AF_all.append(af[good])
    DAY_all.append(np.full(int(good.sum()), i))
    dN = np.where(qd==0, dN, np.nan); dN[(dN<0)|(dN>1e5)] = np.nan
    with np.errstate(all="ignore"):
        specs.append(np.nanmean(dN, axis=0))
    nc.close()

SS_all = np.concatenate(SS_all); K_all = np.concatenate(K_all)
Dc_all = np.concatenate(Dc_all); AF_all = np.concatenate(AF_all)
DAY_all = np.concatenate(DAY_all)
with np.errstate(all="ignore"):
    spec_median = np.nanmedian(np.vstack(specs), axis=0)

rng = np.random.default_rng(42)
def boot_se(x, n=2000):
    return np.std([np.median(rng.choice(x, size=len(x), replace=True)) for _ in range(n)])

def block_boot_se(x, blocks, n=2000):
    """Day-block bootstrap SE of the median: resample whole days, not records,
    so autocorrelation within a day does not shrink the SE."""
    x = np.asarray(x); blocks = np.asarray(blocks)
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    meds = []
    for _ in range(n):
        sel = rng.choice(ub, size=len(ub), replace=True)
        meds.append(np.median(np.concatenate([x[idx[b]] for b in sel])))
    return np.std(meds)

edges = [0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.55, 0.85, 1.5]
bin_ss, bin_k, bin_k_se, bin_dc, bin_af = [], [], [], [], []
for lo, hi in zip(edges[:-1], edges[1:]):
    m = (SS_all>=lo)&(SS_all<hi)
    if m.sum() < 20: continue
    bin_ss.append(np.median(SS_all[m])); bin_k.append(np.median(K_all[m]))
    bin_k_se.append(block_boot_se(K_all[m], DAY_all[m]))
    bin_dc.append(np.median(Dc_all[m]))
    bin_af.append(np.nanmedian(AF_all[m]))
bin_ss=np.array(bin_ss); bin_k=np.array(bin_k)
bin_k_se=np.array(bin_k_se); bin_dc=np.array(bin_dc); bin_af=np.array(bin_af)
reliable = bin_af > 0.70

# kappa_pred
mds = xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc")
mdf = mds.to_dataframe(); mds.close()
mdf.index = pd.to_datetime(mdf.index)
mdf = mdf[mdf.index.month.isin([4,5,6,7])]
RHO = {"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}
KK  = {"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
COLS= {"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}
mdf = mdf.dropna(subset=["sulfate_CDCE","total_organics_CDCE"])
Vv  = {s: mdf[COLS[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt  = sum(Vv.values()); ok = Vt > 0
kpred_series = sum(Vv[s]*KK[s] for s in RHO)[ok]/Vt[ok]
kpred_vals = kpred_series.values
kpred_days = pd.to_datetime(kpred_series.index).date
kpred = float(np.median(kpred_vals)); kpred_se = block_boot_se(kpred_vals, kpred_days)

# bimodal fit
mm = np.isfinite(spec_median)&(Dp>15)&(Dp<500)
Dpf, Sf = Dp[mm], spec_median[mm]
def ln1(d,N,Dg,lnsg): return N/(np.sqrt(2*np.pi)*lnsg)*np.exp(-(np.log(d)-np.log(Dg))**2/(2*lnsg**2))
def ln2(d,N1,D1,s1,N2,D2,s2): return ln1(d,N1,D1,s1)+ln1(d,N2,D2,s2)
p,_ = curve_fit(ln2, Dpf, Sf, p0=[300,45,np.log(1.5),200,160,np.log(1.5)],
                bounds=([0,20,np.log(1.2),0,90,np.log(1.2)],[2000,90,np.log(2.0),2000,300,np.log(2.0)]),maxfev=60000)
N1,D1,s1,N2,D2,s2 = p
print(f"Bimodal fit: Aitken Dg={D1:.0f}nm N={N1:.0f}; accum Dg={D2:.0f}nm N={N2:.0f} cm-3")

# ARG machinery
Mw,Ma=0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072
Dv,ka=2.5e-5,0.024; T_ref,P_ref=288.15,1.0e5
es=611.2*np.exp(17.67*(T_ref-273.15)/(T_ref-29.65))
A_code=4*Mw*sig/(Rg*T_ref*rhow); A_rad=A_code/2
alpha=9.81*Mw*L/(cp*Rg*T_ref**2)-9.81*Ma/(Rg*T_ref)
gamma=Rg*T_ref/(es*Mw)+Mw*L**2/(cp*P_ref*Ma*T_ref)
G=1.0/(rhow*Rg*T_ref/(es*Dv*Mw)+rhow*L/(ka*T_ref)*(L*Mw/(Rg*T_ref)-1.0))
def Sc_fn(k,Dg): return np.sqrt(4*A_code**3/(27*k*Dg**3))
def smax_fn(ks,w,MD):
    zeta=(2*A_rad/3)*np.sqrt(alpha*w/G); inv=0.0
    for (N,Dg,sg),k in zip(MD,ks):
        Sm=Sc_fn(k,Dg); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
        eta=(alpha*w/G)**1.5/(2*np.pi*rhow*gamma*N*1e6)
        inv+=(1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75)
    return 1/np.sqrt(inv)
def Nd_fn(ks,Sm,MD):
    return sum(N*0.5*erfc(2*np.log(Sc_fn(k,Dg)/Sm)/(3*np.sqrt(2)*np.log(sg)))
               for (N,Dg,sg),k in zip(MD,ks))

mids_all = bin_ss/100.0
kobs_f = interp1d(mids_all, bin_k, bounds_error=False, fill_value=(bin_k[0],bin_k[-1]))
def nd_bias_regime(w, Nacc):
    modes = [(N1,D1*1e-9,np.exp(s1)),(Nacc,N2*1e-9,np.exp(s2))]
    Sm = 0.0015
    for _ in range(80):
        kv = float(kobs_f(np.clip(Sm,mids_all[0],mids_all[-1])))
        Sn = smax_fn([kv,kv],w,modes)
        if abs(Sn-Sm)<1e-9: Sm=Sn; break
        Sm=Sn
    kv = float(kobs_f(np.clip(Sm,mids_all[0],mids_all[-1])))
    npd = Nd_fn([kpred,kpred],smax_fn([kpred,kpred],w,modes),modes)
    no  = Nd_fn([kv,kv],Sm,modes)
    return (npd-no)/no*100

ws    = [0.1, 0.2, 0.3, 0.4, 0.5]
Naccs = [120, 200, 300, 408, 550, 700]
regime = np.array([[nd_bias_regime(w,N) for N in Naccs] for w in ws])

g_asy = 0.85
def cloud_albedo(Nd, Nd_ref=100, tau_ref=13):
    x=(1-g_asy)*tau_ref*(Nd/Nd_ref)**(1/3); return x/(2+x)
Nd_range = np.linspace(30,400,400)
A_range  = cloud_albedo(Nd_range)
susc     = A_range*(1-A_range)/3
clean_Nd,clean_bias     = 70,0.20
typical_Nd,typical_bias = 150,0.10
clean_A   = cloud_albedo(clean_Nd);   typical_A = cloud_albedo(typical_Nd)
dA_clean   = clean_A*(1-clean_A)/3*clean_bias
dA_typical = typical_A*(1-typical_A)/3*typical_bias


# ════════════════════════════════════════════════════════════════════════════
# FIG 1: kappa_obs vs SS + Dc vs SS
# ════════════════════════════════════════════════════════════════════════════
fig1, axes = plt.subplots(1, 2, figsize=(7.0, 3.0))
fig1.subplots_adjust(wspace=0.40)

xticks_log = [0.05, 0.1, 0.2, 0.5, 1.0]
def setup_log_ss(ax):
    ax.set_xscale("log"); ax.set_xlim(0.04, 1.5)
    ax.set_xticks(xticks_log)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"{x:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("Supersaturation (%)")

# panel a
ax = axes[0]
ax.axvspan(0.04, 0.22, color=CB["sky"], alpha=0.12, zorder=0, lw=0)
ax.axhline(kpred, color=CB["orange"], lw=1.5, ls="--", zorder=2, label=r"$\kappa_\mathrm{pred}$ (bulk ACSM)")
ax.fill_between([0.04,1.5], kpred-kpred_se, kpred+kpred_se, color=CB["orange"], alpha=0.18, zorder=1)
ax.errorbar(bin_ss[reliable], bin_k[reliable], yerr=bin_k_se[reliable],
            fmt="o", color=CB["blue"], ms=5, lw=1.2, capsize=3, zorder=4,
            label=r"$\kappa_\mathrm{obs}$, reliable")
ax.errorbar(bin_ss[~reliable], bin_k[~reliable], yerr=bin_k_se[~reliable],
            fmt="o", color=CB["grey"], ms=5, lw=0.8, capsize=3, zorder=3,
            label=r"$\kappa_\mathrm{obs}$, degraded AF")
# annotate two key points cleanly below x-axis level using transform
idx0 = np.argmin(np.abs(bin_ss-0.07))
idx1 = np.argmin(np.abs(bin_ss-0.16))
for idx, txt, xoff, yoff in [
    (idx0, r"$D_c\!\approx\!183\,\mathrm{nm}$", 1.8, 0.06),
    (idx1, r"$D_c\!\approx\!142\,\mathrm{nm}$", 1.8, -0.08),
]:
    ax.annotate(txt, xy=(bin_ss[idx], bin_k[idx]),
                xytext=(bin_ss[idx]*xoff, bin_k[idx]+yoff),
                fontsize=7, color="0.35",
                arrowprops=dict(arrowstyle="-", lw=0.6, color="0.6"))
ax.text(0.13, 0.04, "Cloud-relevant\nSS range", transform=ax.transAxes,
        fontsize=7, color=CB["sky"], va="bottom",
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.8))
setup_log_ss(ax)
ax.set_ylim(0.0, 0.70)
ax.set_ylabel(r"Hygroscopicity $\kappa$")
ax.legend(loc="upper right", framealpha=0.92, edgecolor="0.85", handlelength=1.5)
ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

# panel b
ax2 = axes[1]
ax2.axvspan(0.04, 0.22, color=CB["sky"], alpha=0.12, zorder=0, lw=0)
ax2.errorbar(bin_ss[reliable], bin_dc[reliable], fmt="o", color=CB["blue"], ms=5, lw=1.2, capsize=3, zorder=4)
ax2.errorbar(bin_ss[~reliable], bin_dc[~reliable], fmt="o", color=CB["grey"], ms=5, lw=0.8, capsize=3, zorder=3)
for dc_val, ls_ in [(183,"--"),(142,":")]:
    ax2.axhline(dc_val, color=CB["orange"], lw=0.9, ls=ls_, alpha=0.7)
    ax2.text(1.42, dc_val+5, f"{dc_val} nm", fontsize=7, color=CB["orange"], ha="right")
setup_log_ss(ax2)
ax2.set_ylim(60, 260)
ax2.set_ylabel(r"Critical diameter $D_c$ (nm)")
ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")

fig1.savefig(OUT/"fig1_kappa_vs_ss.pdf", bbox_inches="tight")
fig1.savefig(OUT/"fig1_kappa_vs_ss.png", bbox_inches="tight", dpi=200)
print("Fig 1 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 2: Size distribution + activation thresholds
# ════════════════════════════════════════════════════════════════════════════
fig2, ax = plt.subplots(figsize=(4.5, 3.2))
mask = np.isfinite(spec_median)&(Dp>15)&(Dp<600)
ax.fill_between(Dp[mask], spec_median[mask], alpha=0.15, color=CB["blue"])
ax.plot(Dp[mask], spec_median[mask], color=CB["blue"], lw=1.5, label="Measured (SMPS median)")
Dp_fit = np.logspace(np.log10(15),np.log10(600),300)
ax.plot(Dp_fit, ln1(Dp_fit,N1,D1,s1), color=CB["green"],  lw=1.2, ls="--",
        label=f"Aitken ($D_g$={D1:.0f} nm, $N$={N1:.0f} cm$^{{-3}}$)")
ax.plot(Dp_fit, ln1(Dp_fit,N2,D2,s2), color=CB["orange"], lw=1.2, ls="--",
        label=f"Accum. ($D_g$={D2:.0f} nm, $N$={N2:.0f} cm$^{{-3}}$)")
ax.plot(Dp_fit, ln2(Dp_fit,N1,D1,s1,N2,D2,s2), color=CB["black"], lw=0.9, ls=":",
        label="Bimodal fit", alpha=0.6)
ymax = np.nanmax(spec_median[mask])
for dc_val, ss_str, ls_ in [(183,"$S\\!=\\!0.07\\%$","--"),(142,"$S\\!=\\!0.16\\%$",":")]:
    ax.axvline(dc_val, color=CB["vermillion"], lw=1.2, ls=ls_, zorder=4)
ax.text(183+6, ymax*0.75, "$S\\!=\\!0.07\\%$\n$D_c\\!=\\!183$ nm", fontsize=7,
        color=CB["vermillion"], va="top")
ax.text(142-6, ymax*0.55, "$S\\!=\\!0.16\\%$\n$D_c\\!=\\!142$ nm", fontsize=7,
        color=CB["vermillion"], va="top", ha="right")
ax.set_xlabel("Mobility diameter (nm)")
ax.set_ylabel(r"d$N$/d$\log D_p$ (cm$^{-3}$)")
ax.set_xscale("log"); ax.set_xlim(15,600); ax.set_ylim(bottom=0)
ax.set_xticks([20,50,100,200,500])
ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"{int(x)}"))
ax.legend(loc="upper right", framealpha=0.92, edgecolor="0.85")
fig2.savefig(OUT/"fig2_size_dist.pdf", bbox_inches="tight")
fig2.savefig(OUT/"fig2_size_dist.png", bbox_inches="tight", dpi=200)
print("Fig 2 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 3: Nd overestimate regime map
# ════════════════════════════════════════════════════════════════════════════
fig3, ax = plt.subplots(figsize=(5.0, 3.2))
# sequential yellow-orange-red is CB-safe (doesn't rely on red/green)
im = ax.pcolormesh(Naccs, ws, regime, cmap="YlOrBr", vmin=0, vmax=30, shading="auto")
cb = fig3.colorbar(im, ax=ax, label=r"$N_d$ overestimate (%)", pad=0.02, shrink=0.95)
cb.ax.tick_params(labelsize=8)
for i,w in enumerate(ws):
    for j,N in enumerate(Naccs):
        v = regime[i,j]
        fc = "white" if v > 18 else "black"
        ax.text(N, w, f"{v:.0f}%", ha="center", va="center", fontsize=7.5,
                color=fc, fontweight="bold")
ax.plot(408, 0.2, "D", ms=9, color=CB["blue"],      mec="white", mew=0.8, zorder=5,
        label=r"Typical marine Sc ($N$=408 cm$^{-3}$, $w$=0.2 m s$^{-1}$)")
ax.plot(120, 0.3, "^", ms=9, color=CB["vermillion"], mec="white", mew=0.8, zorder=5,
        label=r"Clean / MCB target ($N$=120 cm$^{-3}$, $w$=0.3 m s$^{-1}$)")
ax.legend(loc="lower right", framealpha=0.92, edgecolor="0.85", fontsize=7)
ax.set_xlabel(r"Accumulation-mode $N$ (cm$^{-3}$)")
ax.set_ylabel(r"Updraft $w$ (m s$^{-1}$)")
ax.set_xticks(Naccs); ax.set_xticklabels([str(int(n)) for n in Naccs])
ax.set_yticks(ws)
fig3.savefig(OUT/"fig3_nd_regime_map.pdf", bbox_inches="tight")
fig3.savefig(OUT/"fig3_nd_regime_map.png", bbox_inches="tight", dpi=200)
print("Fig 3 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 4: MCB susceptibility
# ════════════════════════════════════════════════════════════════════════════
fig4, axes4 = plt.subplots(1, 2, figsize=(7.0, 3.0))
fig4.subplots_adjust(wspace=0.42)

ax = axes4[0]
ax.plot(Nd_range, susc, color=CB["black"], lw=2.0)
ax.axvline(clean_Nd,   color=CB["vermillion"], lw=1.2, ls="--", alpha=0.85)
ax.axvline(typical_Nd, color=CB["blue"],       lw=1.2, ls="--", alpha=0.85)
clean_s   = cloud_albedo(clean_Nd)*(1-cloud_albedo(clean_Nd))/3
typical_s = cloud_albedo(typical_Nd)*(1-cloud_albedo(typical_Nd))/3
ax.plot(clean_Nd,   clean_s,   "^", ms=9, color=CB["vermillion"], zorder=5,
        label=f"Clean ($N_d$={clean_Nd} cm$^{{-3}}$, 20% bias)")
ax.plot(typical_Nd, typical_s, "D", ms=9, color=CB["blue"],       zorder=5,
        label=f"Typical ($N_d$={typical_Nd} cm$^{{-3}}$, 10% bias)")
ax.set_xlabel(r"Cloud droplet number $N_d$ (cm$^{-3}$)")
ax.set_ylabel(r"$\partial A / \partial \ln N_d$")
ax.set_xlim(30, 400); ax.set_ylim(0, 0.085)
ax.legend(loc="upper right", framealpha=0.92, edgecolor="0.85")
ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

ax2 = axes4[1]
labels_  = ["Typical\n(10% bias)", "Clean\n(20% bias)"]
dA_vals  = [dA_typical, dA_clean]
dF_vals  = [-340*dA for dA in dA_vals]
colors_  = [CB["blue"], CB["vermillion"]]
bars = ax2.bar(labels_, dA_vals, color=colors_, alpha=0.85, width=0.45, edgecolor="white", lw=0)
for bar, dA, dF in zip(bars, dA_vals, dF_vals):
    ax2.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.0003,
             f"$\\Delta A = {dA:.3f}$\n$\\Delta F \\approx {dF:.1f}$ W m$^{{-2}}$",
             ha="center", va="bottom", fontsize=7.5)
ax2.set_ylabel(r"Albedo error $\Delta A$")
ax2.set_ylim(0, max(dA_vals)*1.65)
ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")
ax2.annotate("Illustrative, instantaneous,\nlocal — not global",
             xy=(0.5, 0.06), xycoords="axes fraction", fontsize=7,
             color="0.5", ha="center", fontstyle="italic")

fig4.savefig(OUT/"fig4_mcb_susceptibility.pdf", bbox_inches="tight")
fig4.savefig(OUT/"fig4_mcb_susceptibility.png", bbox_inches="tight", dpi=200)
print("Fig 4 saved.")
print(f"\nAll figures -> {OUT}")
