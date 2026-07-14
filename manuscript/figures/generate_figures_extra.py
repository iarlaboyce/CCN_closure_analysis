"""
generate_figures_extra.py -- ACP figures 5-10. No titles. Okabe-Ito palette.
Requires generate_figures.py to have run first (shares data loading).
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd, xarray as xr
import matplotlib as mpl, matplotlib.pyplot as plt
import matplotlib.ticker as ticker, matplotlib.dates as mdates
from scipy.io import netcdf_file
from scipy.special import erfc
from scipy.interpolate import interp1d

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 9, "axes.labelsize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "figure.dpi": 150, "axes.linewidth": 0.8,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.direction": "out", "ytick.direction": "out",
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
})

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
OUT  = ROOT / "manuscript" / "figures"
CB   = dict(blue="#0072B2", orange="#E69F00", green="#009E73",
            sky="#56B4E9", vermillion="#D55E00", purple="#CC79A7",
            yellow="#F0E442", black="#000000", grey="#999999")

# ── load SMPS-CCN (Apr-Jul 2023) ────────────────────────────────────────────
files = sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc")))
files = [f for f in files if os.path.basename(f)[28:30] in ("04","05","06","07")]

rows_ts = []
SS_all, K_all, AF_all, DAY_all = [], [], [], []
for fi, f in enumerate(files):
    nc = netcdf_file(f, "r", mmap=False)
    bt   = float(nc.variables["base_time"][()])
    to   = nc.variables["time_offset"][:].astype(float)
    ss   = nc.variables["supersaturation_calculated"][:].astype(float)
    k    = nc.variables["kappa"][:].astype(float)
    nccn = nc.variables["N_CCN"][:].astype(float)
    ntot = nc.variables["aerosol_number_concentration"][:].astype(float)
    qk   = nc.variables["qc_kappa"][:].astype(float)
    qc   = nc.variables["qc_critical_diameter"][:].astype(float)
    qs   = nc.variables["qc_supersaturation_calculated"][:].astype(float)
    good = (qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(k>0)
    # N_CCN/ntot carry -9999 fill values (scipy netcdf_file does not auto-mask)
    with np.errstate(invalid="ignore", divide="ignore"):
        af = np.where((ntot>0)&(nccn>=0), nccn/ntot, np.nan)
    SS_all.append(ss[good]); K_all.append(k[good]); AF_all.append(af[good])
    DAY_all.append(np.full(int(good.sum()), fi))
    t = pd.to_datetime(bt+to, unit="s")
    for i in np.where(good)[0]:
        rows_ts.append({"time": t[i], "SS": ss[i], "kappa": k[i]})
    nc.close()

SS_all = np.concatenate(SS_all)
K_all  = np.concatenate(K_all)
AF_all = np.concatenate(AF_all)
DAY_all = np.concatenate(DAY_all)
df_ts  = pd.DataFrame(rows_ts)

rng = np.random.default_rng(42)
def boot_se(x, n=2000):
    return np.std([np.median(rng.choice(x, size=len(x), replace=True)) for _ in range(n)])

def block_boot_se(x, blocks, n=2000):
    """Day-block bootstrap SE of the median (autocorrelation-robust)."""
    x = np.asarray(x); blocks = np.asarray(blocks)
    ub = np.unique(blocks)
    idx = {b: np.where(blocks == b)[0] for b in ub}
    meds = []
    for _ in range(n):
        sel = rng.choice(ub, size=len(ub), replace=True)
        meds.append(np.median(np.concatenate([x[idx[b]] for b in sel])))
    return np.std(meds)

edges = [0.04, 0.08, 0.12, 0.18, 0.25, 0.35, 0.55, 0.85, 1.5]
bin_ss, bin_k, bin_k_se, bin_af, bin_lowtail = [], [], [], [], []
for lo,hi in zip(edges[:-1],edges[1:]):
    m = (SS_all>=lo)&(SS_all<hi)
    if m.sum()<20: continue
    bin_ss.append(np.median(SS_all[m])); bin_k.append(np.median(K_all[m]))
    bin_k_se.append(block_boot_se(K_all[m], DAY_all[m]))
    bin_af.append(np.nanmedian(AF_all[m]))
    bin_lowtail.append(np.mean(K_all[m]<0.10))
bin_ss=np.array(bin_ss); bin_k=np.array(bin_k)
bin_k_se=np.array(bin_k_se); bin_af=np.array(bin_af); bin_lowtail=np.array(bin_lowtail)
reliable = bin_af > 0.70

mds = xr.open_dataset(ROOT/"ccn_data/ccn_acsm_merged.nc")
mdf = mds.to_dataframe(); mds.close()
mdf.index = pd.to_datetime(mdf.index)
mdf = mdf[mdf.index.month.isin([4,5,6,7])]
RHO = {"SO4":1.70,"ORG":1.35,"NO3":1.73,"CL":1.52}
KK  = {"SO4":0.61,"ORG":0.10,"NO3":0.67,"CL":1.28}
COLS= {"SO4":"sulfate_CDCE","ORG":"total_organics_CDCE","NO3":"nitrate_CDCE","CL":"chloride_CDCE"}
mdf = mdf.dropna(subset=["sulfate_CDCE","total_organics_CDCE"])
Vv  = {s: mdf[COLS[s]].fillna(0)/(RHO[s]*1e6) for s in RHO}
Vt  = sum(Vv.values()); ok = Vt>0
kpred_series = sum(Vv[s]*KK[s] for s in RHO)[ok]/Vt[ok]
kpred_vals = kpred_series.values
kpred_days = pd.to_datetime(kpred_series.index).date
kpred = float(np.median(kpred_vals)); kpred_se = block_boot_se(kpred_vals, kpred_days)

bin_dk    = kpred - bin_k
bin_dk_se = np.sqrt(bin_k_se**2 + kpred_se**2)
bin_z     = bin_dk / bin_dk_se

xticks_log = [0.05, 0.1, 0.2, 0.5, 1.0]
def setup_log_ss(ax):
    ax.set_xscale("log"); ax.set_xlim(0.04, 1.5)
    ax.set_xticks(xticks_log)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(lambda x,_: f"{x:g}"))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlabel("Supersaturation (%)")


# ════════════════════════════════════════════════════════════════════════════
# FIG 5: Retrieval quality
# ════════════════════════════════════════════════════════════════════════════
fig5, axes5 = plt.subplots(1, 2, figsize=(7.0, 3.0))
fig5.subplots_adjust(wspace=0.40)

ax = axes5[0]
ax.axvspan(0.04, 0.22, color=CB["sky"], alpha=0.12, zorder=0, lw=0)
ax.axhline(0.5, color=CB["vermillion"], lw=0.9, ls=":", label="AF = 0.5 (ill-posed)", zorder=2)
ax.plot(bin_ss[reliable],  bin_af[reliable],  "o-", color=CB["blue"],  ms=5, lw=1.5)
ax.plot(bin_ss[~reliable], bin_af[~reliable], "o--",color=CB["grey"],  ms=5, lw=1.0)
ax.fill_between(bin_ss, 0, bin_af, where=reliable,  alpha=0.12, color=CB["blue"])
ax.fill_between(bin_ss, 0, bin_af, where=~reliable, alpha=0.10, color=CB["grey"])
# single clean label for the two series
ax.plot([], [], "o-",  color=CB["blue"], label="Reliable (AF > 0.70)")
ax.plot([], [], "o--", color=CB["grey"], label="Degraded retrieval")
ax.text(0.13, 0.06, "Cloud-relevant", transform=ax.transAxes,
        fontsize=7, color=CB["sky"],
        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
setup_log_ss(ax)
ax.set_ylim(0, 1.15)
ax.set_ylabel(r"Activated fraction $N_\mathrm{CCN}/N_\mathrm{tot}$")
ax.legend(loc="lower left", framealpha=0.92, edgecolor="0.85")
ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

ax2 = axes5[1]
ax2.axvspan(0.04, 0.22, color=CB["sky"], alpha=0.12, zorder=0, lw=0)
ax2.plot(bin_ss[reliable],  bin_lowtail[reliable]*100,  "o-",  color=CB["purple"], ms=5, lw=1.5,
         label=r"$\kappa_\mathrm{obs} < 0.10$")
ax2.plot(bin_ss[~reliable], bin_lowtail[~reliable]*100, "o--", color=CB["grey"],   ms=5, lw=1.0)
ax2.axhline(5, color="0.75", lw=0.8, ls="--")
ax2.text(1.42, 6, "5%", fontsize=7, color="0.6", ha="right")
setup_log_ss(ax2)
ax2.set_ylim(0, 75)
ax2.set_ylabel(r"Records with $\kappa_\mathrm{obs} < 0.10$ (%)")
ax2.legend(loc="upper left", framealpha=0.92, edgecolor="0.85")
ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")

fig5.savefig(OUT/"fig5_retrieval_quality.pdf", bbox_inches="tight")
fig5.savefig(OUT/"fig5_retrieval_quality.png", bbox_inches="tight", dpi=200)
print("Fig 5 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 6: delta-kappa deficit + z-scores
# ════════════════════════════════════════════════════════════════════════════
fig6, axes6 = plt.subplots(1, 2, figsize=(7.0, 3.0))
fig6.subplots_adjust(wspace=0.40)

ax = axes6[0]
ax.axvspan(0.04, 0.22, color=CB["sky"], alpha=0.12, zorder=0, lw=0)
ax.axhline(0, color="0.5", lw=0.9, ls="--")
ax.errorbar(bin_ss[reliable],  bin_dk[reliable],  yerr=bin_dk_se[reliable],
            fmt="o", color=CB["blue"], ms=5, lw=1.2, capsize=3, zorder=4, label="Reliable")
ax.errorbar(bin_ss[~reliable], bin_dk[~reliable], yerr=bin_dk_se[~reliable],
            fmt="o", color=CB["grey"], ms=5, lw=0.8, capsize=3, zorder=3, label="Degraded AF")
idx0 = np.argmin(np.abs(bin_ss-0.07))
idx1 = np.argmin(np.abs(bin_ss-0.16))
ax.text(bin_ss[idx0]*0.7, bin_dk[idx0]-0.025, f"$z={bin_z[idx0]:.1f}$",
        fontsize=7.5, color=CB["grey"], ha="center")
ax.text(bin_ss[idx1]*1.7, bin_dk[idx1]+0.01, f"$z={bin_z[idx1]:.0f}$",
        fontsize=7.5, color=CB["blue"], fontweight="bold")
setup_log_ss(ax)
ax.set_ylabel(r"$\delta\kappa = \kappa_\mathrm{pred} - \kappa_\mathrm{obs}$")
ax.legend(loc="upper left", framealpha=0.92, edgecolor="0.85")
ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

ax2 = axes6[1]
ax2.axvspan(0.04, 0.22, color=CB["sky"], alpha=0.12, zorder=0, lw=0)
ax2.axhline(0,  color="0.5",      lw=0.9, ls="--")
ax2.axhline(2,  color=CB["grey"], lw=0.8, ls=":", label=r"$|z| = 2$")
ax2.axhline(-2, color=CB["grey"], lw=0.8, ls=":")
ax2.plot(bin_ss[reliable],  bin_z[reliable],  "o-",  color=CB["blue"], ms=5, lw=1.5)
ax2.plot(bin_ss[~reliable], bin_z[~reliable], "o--", color=CB["grey"], ms=5, lw=0.9)
setup_log_ss(ax2)
ax2.set_ylabel(r"$z$-score of $\delta\kappa$")
ax2.legend(loc="upper left", framealpha=0.92, edgecolor="0.85")
ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")

fig6.savefig(OUT/"fig6_deficit_zscore.pdf", bbox_inches="tight")
fig6.savefig(OUT/"fig6_deficit_zscore.png", bbox_inches="tight", dpi=200)
print("Fig 6 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 7: T-robustness
# ════════════════════════════════════════════════════════════════════════════
mids_all = bin_ss/100.0
kobs_f   = interp1d(mids_all, bin_k, bounds_error=False, fill_value=(bin_k[0],bin_k[-1]))

def nd_bias_T(w, Nacc, T):
    Mw_,Ma_=0.018015,0.02897; L_,cp_,Rg_=2.5e6,1005.0,8.314
    rhow_,sig_=1000.0,0.072; Dv_,ka_=2.5e-5,0.024; P_=1.0e5
    es=611.2*np.exp(17.67*(T-273.15)/(T-29.65))
    Ac=4*Mw_*sig_/(Rg_*T*rhow_); Ar=Ac/2
    al=9.81*Mw_*L_/(cp_*Rg_*T**2)-9.81*Ma_/(Rg_*T)
    ga=Rg_*T/(es*Mw_)+Mw_*L_**2/(cp_*P_*Ma_*T)
    G=1.0/(rhow_*Rg_*T/(es*Dv_*Mw_)+rhow_*L_/(ka_*T)*(L_*Mw_/(Rg_*T)-1.0))
    # NOTE: mode parameters frozen from the generate_figures.py bimodal fit
    # (Aitken 769 cm-3 / 45 nm / sg 1.69; accum 171 nm / sg 1.41).
    # Keep in sync if the fit is regenerated.
    MD=[(769,45e-9,1.69),(Nacc,171e-9,1.41)]
    def Sc_(k,D): return np.sqrt(4*Ac**3/(27*k*D**3))
    def smax_(ks):
        zeta=(2*Ar/3)*np.sqrt(al*w/G); inv=0.0
        for (N,D,sg),k in zip(MD,ks):
            Sm=Sc_(k,D); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
            eta=(al*w/G)**1.5/(2*np.pi*rhow_*ga*N*1e6)
            inv+=(1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75)
        return 1/np.sqrt(inv)
    def Nd_(ks,Sm):
        return sum(N*0.5*erfc(2*np.log(Sc_(k,D)/Sm)/(3*np.sqrt(2)*np.log(sg)))
                   for (N,D,sg),k in zip(MD,ks))
    Sm=0.0015
    for _ in range(80):
        kv=float(kobs_f(np.clip(Sm,mids_all[0],mids_all[-1])))
        Sn=smax_([kv,kv])
        if abs(Sn-Sm)<1e-9: Sm=Sn; break
        Sm=Sn
    kv=float(kobs_f(np.clip(Sm,mids_all[0],mids_all[-1])))
    return (Nd_([kpred,kpred],smax_([kpred,kpred]))-Nd_([kv,kv],Sm))/Nd_([kv,kv],Sm)*100

Ts = np.array([278,281,284,287,290,293,296,298])
Tc = Ts - 273.15
b_clean_lo  = np.array([nd_bias_T(0.1,120,T) for T in Ts])
b_clean_mid = np.array([nd_bias_T(0.2,120,T) for T in Ts])
b_clean_hi  = np.array([nd_bias_T(0.3,120,T) for T in Ts])
b_typ_lo    = np.array([nd_bias_T(0.1,408,T) for T in Ts])
b_typ_mid   = np.array([nd_bias_T(0.2,408,T) for T in Ts])
b_typ_hi    = np.array([nd_bias_T(0.3,408,T) for T in Ts])

fig7, ax = plt.subplots(figsize=(4.5, 3.2))
ax.fill_between(Tc, b_clean_lo, b_clean_hi, alpha=0.18, color=CB["vermillion"])
ax.fill_between(Tc, b_typ_lo,   b_typ_hi,   alpha=0.18, color=CB["blue"])
ax.plot(Tc, b_clean_mid, "-o", color=CB["vermillion"], ms=5, lw=1.8,
        label=r"Clean ($N$=120 cm$^{-3}$)")
ax.plot(Tc, b_typ_mid,   "-D", color=CB["blue"],       ms=5, lw=1.8,
        label=r"Typical ($N$=408 cm$^{-3}$)")
ax.text(14.5, b_clean_mid[-1]+0.5, "$w$=0.1–0.3 m s$^{-1}$",
        fontsize=7, color="0.4", va="bottom")
ax.set_xlabel(r"Temperature ($^\circ$C)")
ax.set_ylabel(r"$N_d$ overestimate (%)")
ax.set_xlim(4, 26); ax.set_ylim(0, 35)
ax.legend(loc="upper right", framealpha=0.92, edgecolor="0.85")

fig7.savefig(OUT/"fig7_temperature_robustness.pdf", bbox_inches="tight")
fig7.savefig(OUT/"fig7_temperature_robustness.png", bbox_inches="tight", dpi=200)
print("Fig 7 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 8: UHSAS vs SMPS paired
# ════════════════════════════════════════════════════════════════════════════
def load_ccn(dirpat, fname_idx):
    files = [f for f in sorted(glob.glob(str(ROOT/dirpat)))
             if os.path.basename(f)[fname_idx:fname_idx+2] in ("04","05","06","07")
             and os.path.basename(f)[fname_idx-4:fname_idx]=="2023"]
    recs=[]
    for f in files:
        nc=netcdf_file(f,"r",mmap=False)
        bt=float(nc.variables["base_time"][()])
        to=nc.variables["time_offset"][:].astype(float)
        ss=nc.variables["supersaturation_calculated"][:].astype(float)
        k=nc.variables["kappa"][:].astype(float)
        dc=nc.variables["critical_diameter"][:].astype(float)
        qk=nc.variables["qc_kappa"][:].astype(float)
        qc=nc.variables["qc_critical_diameter"][:].astype(float)
        qs=nc.variables["qc_supersaturation_calculated"][:].astype(float)
        good=(qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(k>0)
        t=pd.to_datetime(bt+to, unit="s")
        for i in np.where(good)[0]:
            recs.append({"time":t[i],"SS":ss[i],"kappa":k[i],"Dc":dc[i]})
        nc.close()
    d=pd.DataFrame(recs)
    d["hour"]=d["time"].dt.floor("h")
    d["sp"]=np.round(d["SS"]/0.1)*0.1
    return d

print("Loading UHSAS data...")
sm_p = load_ccn("ccn_data/enaaosccnsmpskappaC1.c1/*.nc", 28)
uh_p = load_ccn("ccn_data/enaaosccnuhsaskappaC1.c1/*.nc", 29)
smg  = sm_p.groupby(["hour","sp"]).agg(k_smps=("kappa","median"),dc_smps=("Dc","median")).reset_index()
uhg  = uh_p.groupby(["hour","sp"]).agg(k_uhsas=("kappa","median"),dc_uhsas=("Dc","median")).reset_index()
paired = pd.merge(smg, uhg, on=["hour","sp"], how="inner")
print(f"Paired cells: {len(paired):,}")

fig8, axes8 = plt.subplots(1, 2, figsize=(7.0, 3.2))
fig8.subplots_adjust(wspace=0.42)

ax = axes8[0]
kmax = 0.75
ax.plot([0,kmax],[0,kmax], color="0.7", lw=0.9, ls="--", zorder=1, label="1:1")
sp_plot = [(0.1, CB["blue"], "D"), (0.2, CB["orange"], "^"), (0.3, CB["green"], "s")]
for sp, col, mk in sp_plot:
    sub = paired[np.abs(paired.sp-sp)<0.025]
    if len(sub)<5: continue
    ax.scatter(sub.k_smps, sub.k_uhsas, s=3, alpha=0.20, color=col, zorder=2, rasterized=True)
    med_smps = sub.k_smps.median(); med_uhsas = sub.k_uhsas.median()
    ax.plot(med_smps, med_uhsas, mk, ms=9, color=col, mec="white", mew=0.8, zorder=5,
            label=f"$S$={sp:.1f}%  med=({med_smps:.2f}, {med_uhsas:.2f})")
ax.set_xlabel(r"SMPS $\kappa_\mathrm{obs}$ (production)")
ax.set_ylabel(r"UHSAS $\kappa_\mathrm{obs}$ (evaluation-grade)")
ax.set_xlim(0, kmax); ax.set_ylim(0, kmax); ax.set_aspect("equal")
ax.legend(loc="upper left", framealpha=0.92, edgecolor="0.85", fontsize=7.5)
ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

ax2 = axes8[1]
sp_vals = sorted([sp for sp in paired.sp.unique() if 0.05<=sp<=0.85])
smps_meds, uhsas_meds, sp_labels = [], [], []
for sp in sp_vals:
    sub = paired[np.abs(paired.sp-sp)<0.025]
    if len(sub)<10: continue
    smps_meds.append(sub.k_smps.median())
    uhsas_meds.append(sub.k_uhsas.median())
    sp_labels.append(f"{sp:.1f}")
x = np.arange(len(sp_labels)); w = 0.33
ax2.bar(x-w/2, smps_meds,  w, color=CB["blue"],   alpha=0.85, label="SMPS (production)",        edgecolor="white")
ax2.bar(x+w/2, uhsas_meds, w, color=CB["purple"],  alpha=0.80, label="UHSAS (evaluation-grade)", edgecolor="white")
ax2.set_xticks(x); ax2.set_xticklabels([f"{s}%" for s in sp_labels])
ax2.set_xlabel("Supersaturation setpoint")
ax2.set_ylabel(r"Median $\kappa_\mathrm{obs}$")
ax2.legend(loc="upper right", framealpha=0.92, edgecolor="0.85")
ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")

fig8.savefig(OUT/"fig8_smps_uhsas_paired.pdf", bbox_inches="tight")
fig8.savefig(OUT/"fig8_smps_uhsas_paired.png", bbox_inches="tight", dpi=200)
print("Fig 8 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 9: Campaign time series
# ════════════════════════════════════════════════════════════════════════════
def daily_stats(ss_lo, ss_hi):
    sub = df_ts[(df_ts.SS>=ss_lo)&(df_ts.SS<ss_hi)].copy()
    sub["date"] = sub["time"].dt.normalize()
    g = sub.groupby("date")["kappa"]
    return g.median(), g.quantile(0.25), g.quantile(0.75), g.count()

med_lo, q25_lo, q75_lo, n_lo = daily_stats(0.04, 0.10)
med_hi, q25_hi, q75_hi, n_hi = daily_stats(0.12, 0.22)

fig9, axes9 = plt.subplots(2, 1, figsize=(7.0, 4.8), sharex=True)
fig9.subplots_adjust(hspace=0.08)

panel_data = [
    (axes9[0], med_lo, q25_lo, q75_lo, CB["blue"],
     r"$S\approx0.07\%$ ($D_c\sim183\,\mathrm{nm}$)", "(a)"),
    (axes9[1], med_hi, q25_hi, q75_hi, CB["orange"],
     r"$S\approx0.16\%$ ($D_c\sim142\,\mathrm{nm}$)", "(b)"),
]
for ax, med, q25, q75, col, lbl, panel in panel_data:
    ax.fill_between(med.index, q25, q75, alpha=0.18, color=col)
    ax.plot(med.index, med, "-", color=col, lw=1.4, label=lbl)
    ax.axhline(kpred, color=CB["black"], lw=1.0, ls="--", label=r"$\kappa_\mathrm{pred}$ (ACSM)")
    ax.fill_between(med.index, kpred-kpred_se, kpred+kpred_se,
                    color=CB["black"], alpha=0.10)
    ax.set_ylabel(r"$\kappa_\mathrm{obs}$")
    ax.set_ylim(-0.02, 0.65)
    ax.yaxis.set_minor_locator(ticker.MultipleLocator(0.05))
    ax.legend(loc="upper right", framealpha=0.92, edgecolor="0.85", fontsize=8,
              handlelength=1.5)
    ax.text(0.01, 0.95, panel, transform=ax.transAxes, fontsize=9,
            fontweight="bold", va="top")

axes9[1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
axes9[1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=2))
axes9[1].set_xlabel("Date (2023)")
fig9.autofmt_xdate(rotation=30, ha="right")

fig9.savefig(OUT/"fig9_time_series.pdf", bbox_inches="tight")
fig9.savefig(OUT/"fig9_time_series.png", bbox_inches="tight", dpi=200)
print("Fig 9 saved.")


# ════════════════════════════════════════════════════════════════════════════
# FIG 10: Composition breakdown
# ════════════════════════════════════════════════════════════════════════════
species = ["SO4", "ORG", "NO3", "CL"]
sp_names  = {"SO4": "Sulfate", "ORG": "Organics", "NO3": "Nitrate", "CL": "Chloride"}
sp_kappa  = {"SO4": 0.61, "ORG": 0.10, "NO3": 0.67, "CL": 1.28}
sp_colors = {"SO4": CB["blue"], "ORG": CB["orange"], "NO3": CB["sky"], "CL": CB["green"]}

V_med = {s: float(np.median(Vv[s][ok].values)) for s in species}
V_tot = sum(V_med.values())
vol_frac = {s: V_med[s]/V_tot for s in species}
kappa_contrib = {s: vol_frac[s]*KK[s] for s in species}

fig10, axes10 = plt.subplots(1, 2, figsize=(7.0, 3.2))
fig10.subplots_adjust(wspace=0.44)

ax = axes10[0]
fracs  = [vol_frac[s]*100 for s in species]
colors = [sp_colors[s] for s in species]
labels = [f"{sp_names[s]}\n($\\kappa$={sp_kappa[s]})" for s in species]
bars   = ax.bar(range(len(species)), fracs, color=colors, edgecolor="white", lw=0)
ax.set_xticks(range(len(species))); ax.set_xticklabels(labels, fontsize=7.5)
ax.set_ylabel("Volume fraction (%)")
ax.set_ylim(0, 80)
for bar, frac in zip(bars, fracs):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
            f"{frac:.0f}%", ha="center", va="bottom", fontsize=8)
ax.text(0.02, 0.97, "(a)", transform=ax.transAxes, fontsize=9, fontweight="bold", va="top")

ax2 = axes10[1]
bottoms = np.zeros(1)
for s in species:
    contrib = kappa_contrib[s]
    bar = ax2.bar([0], [contrib], bottom=bottoms, color=sp_colors[s],
                  edgecolor="white", lw=0, label=sp_names[s])
    if contrib > 0.004:
        ax2.text(0, float(bottoms)+contrib/2,
                 f"{sp_names[s]}: {contrib:.3f}",
                 ha="center", va="center", fontsize=8, color="white", fontweight="bold")
    bottoms += contrib
ax2.axhline(kpred, color=CB["black"], lw=1.3, ls="--",
            label=f"Total $\\kappa_{{\\mathrm{{pred}}}}$ = {kpred:.3f}")
ax2.fill_between([-0.45,0.45], kpred-kpred_se, kpred+kpred_se,
                 color=CB["black"], alpha=0.10)
ax2.set_xticks([0]); ax2.set_xticklabels(["Apr–Jul 2023"])
ax2.set_ylabel(r"Contribution to $\kappa_\mathrm{pred}$")
ax2.set_ylim(0, 0.42)
ax2.legend(loc="upper right", framealpha=0.92, edgecolor="0.85", fontsize=7.5)
ax2.text(0.02, 0.97, "(b)", transform=ax2.transAxes, fontsize=9, fontweight="bold", va="top")

fig10.savefig(OUT/"fig10_composition_kappa_pred.pdf", bbox_inches="tight")
fig10.savefig(OUT/"fig10_composition_kappa_pred.png", bbox_inches="tight", dpi=200)
print("Fig 10 saved.")

# ── supporting numbers quoted in the manuscript ─────────────────────────────
org_so4_mass = (mdf["total_organics_CDCE"]/mdf["sulfate_CDCE"]).replace(
    [np.inf,-np.inf], np.nan).dropna()
so4_hygvol = vol_frac["SO4"]*KK["SO4"]/kpred if kpred > 0 else np.nan
print("\n--- manuscript support numbers ---")
print(f"sulfate volume fraction:                  {vol_frac['SO4']*100:.0f}%")
print(f"sulfate share of kappa_pred (hygroscopic): {so4_hygvol*100:.0f}%")
print(f"organic:sulfate mass ratio (median):       {org_so4_mass.median():.2f}")
print(f"kappa_pred = {kpred:.3f} +/- {kpred_se:.3f} (day-block bootstrap SE)")
print(f"z at S~0.07%: {bin_z[np.argmin(np.abs(bin_ss-0.07))]:.1f}")
print(f"z at S~0.16%: {bin_z[np.argmin(np.abs(bin_ss-0.16))]:.1f}")
print(f"n records total: {len(K_all):,}")
print(f"\nAll extra figures -> {OUT}")
