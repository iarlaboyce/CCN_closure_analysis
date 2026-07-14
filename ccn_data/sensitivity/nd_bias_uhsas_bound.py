"""
nd_bias_uhsas_bound.py -- Nd bias using UHSAS kappa_obs as lower bound.

Reviewer option (b): treat SMPS and UHSAS as bracketing estimates.
SMPS (production) gives the primary result; UHSAS (evaluation-grade) gives
a conservative lower bound. If even UHSAS shows positive bias, the result
is bounded from below.

Same ARG machinery as nd_bias_FINAL.py. Only difference: kappa_obs
interpolator built from UHSAS paired medians rather than SMPS.
"""
from pathlib import Path
import numpy as np, glob, os, pandas as pd, xarray as xr
import matplotlib as mpl, matplotlib.pyplot as plt, matplotlib.ticker as ticker
from scipy.io import netcdf_file
from scipy.optimize import curve_fit
from scipy.special import erfc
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
          vermillion="#D55E00", purple="#CC79A7", sky="#56B4E9")

ROOT = Path("C:/Users/ib541/PI_VAE_Project/CCN_case")
OUT  = ROOT / "manuscript" / "figures"

# ── load SMPS kappa_obs SS sweep (primary) ───────────────────────────────────
def load_kappa_ss(dirpat, fname_idx):
    files = [f for f in sorted(glob.glob(str(ROOT/dirpat)))
             if os.path.basename(f)[fname_idx:fname_idx+2] in ("04","05","06","07")
             and os.path.basename(f)[fname_idx-4:fname_idx] == "2023"]
    SS, K = [], []
    for f in files:
        nc = netcdf_file(f, "r", mmap=False)
        ss = nc.variables["supersaturation_calculated"][:].astype(float)
        k  = nc.variables["kappa"][:].astype(float)
        qk = nc.variables["qc_kappa"][:].astype(float)
        qc = nc.variables["qc_critical_diameter"][:].astype(float)
        qs = nc.variables["qc_supersaturation_calculated"][:].astype(float)
        good = (qk==0)&(qc==0)&(qs==0)&np.isfinite(ss)&np.isfinite(k)&(ss>0)&(k>0)
        SS.append(ss[good]); K.append(k[good])
        nc.close()
    return np.concatenate(SS), np.concatenate(K)

print("Loading SMPS kappa...")
SS_s, K_s = load_kappa_ss("ccn_data/enaaosccnsmpskappaC1.c1/*.nc", 28)
print("Loading UHSAS kappa...")
SS_u, K_u = load_kappa_ss("ccn_data/enaaosccnuhsaskappaC1.c1/*.nc", 29)

edges = np.array([0.05, 0.10, 0.15, 0.25, 0.45, 0.75, 1.5])

def build_kobs_interp(SS, K):
    mids, km = [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (SS >= lo) & (SS < hi)
        if m.sum() < 10: continue
        mids.append(np.median(SS[m])); km.append(np.median(K[m]))
    mids = np.array(mids) / 100.0
    return mids, km, interp1d(mids, km, bounds_error=False, fill_value=(km[0], km[-1]))

mids_s, km_s, kobs_f_smps  = build_kobs_interp(SS_s, K_s)
mids_u, km_u, kobs_f_uhsas = build_kobs_interp(SS_u, K_u)

print("\nSMPS  kappa_obs by SS bin:", list(zip(np.round(mids_s*100,2), np.round(km_s,3))))
print("UHSAS kappa_obs by SS bin:", list(zip(np.round(mids_u*100,2), np.round(km_u,3))))

# ── bimodal size distribution from SMPS (shared) ─────────────────────────────
files_smps = [f for f in sorted(glob.glob(str(ROOT/"ccn_data/enaaosccnsmpskappaC1.c1/*.2023????.*.nc")))
              if os.path.basename(f)[28:30] in ("04","05","06","07")]
Dp, specs = None, []
for f in files_smps:
    nc = netcdf_file(f, "r", mmap=False)
    if Dp is None: Dp = nc.variables["diameter_mobility"][:].astype(float)
    dN = nc.variables["dN_dlogDp"][:].astype(float)
    qd = nc.variables["qc_dN_dlogDp"][:].astype(float)
    dN = np.where(qd==0, dN, np.nan); dN[(dN<0)|(dN>1e5)] = np.nan
    with np.errstate(all="ignore"): specs.append(np.nanmean(dN, axis=0))
    nc.close()
with np.errstate(all="ignore"):
    S_med = np.nanmedian(np.vstack(specs), axis=0)
mm = np.isfinite(S_med) & (Dp > 15) & (Dp < 500)
def ln1(d,N,Dg,lnsg): return N/(np.sqrt(2*np.pi)*lnsg)*np.exp(-(np.log(d)-np.log(Dg))**2/(2*lnsg**2))
def ln2(d,N1,D1,s1,N2,D2,s2): return ln1(d,N1,D1,s1)+ln1(d,N2,D2,s2)
p,_ = curve_fit(ln2, Dp[mm], S_med[mm],
                p0=[300,45,np.log(1.5),200,160,np.log(1.5)],
                bounds=([0,20,np.log(1.2),0,90,np.log(1.2)],[2000,90,np.log(2.0),2000,300,np.log(2.0)]),
                maxfev=60000)
N1,D1,s1,N2,D2,s2 = p
modes = [(N1, D1*1e-9, np.exp(s1)), (N2, D2*1e-9, np.exp(s2))]
print(f"\nBimodal fit: Aitken Dg={D1:.0f}nm N={N1:.0f}; accum Dg={D2:.0f}nm N={N2:.0f} cm-3")

# kappa_pred from ACSM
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
kpred = float((sum(Vv[s]*KK[s] for s in RHO)[ok]/Vt[ok]).median())
print(f"kappa_pred (ACSM bulk) = {kpred:.3f}")

# ── ARG machinery ─────────────────────────────────────────────────────────────
Mw,Ma=0.018015,0.02897; L,cp,Rg=2.5e6,1005.0,8.314; rhow,sig=1000.0,0.072
Dv,ka=2.5e-5,0.024; T_ref,P_ref=288.15,1.0e5
es=611.2*np.exp(17.67*(T_ref-273.15)/(T_ref-29.65))
A_code=4*Mw*sig/(Rg*T_ref*rhow); A_rad=A_code/2
alpha=9.81*Mw*L/(cp*Rg*T_ref**2)-9.81*Ma/(Rg*T_ref)
gamma=Rg*T_ref/(es*Mw)+Mw*L**2/(cp*P_ref*Ma*T_ref)
G=1.0/(rhow*Rg*T_ref/(es*Dv*Mw)+rhow*L/(ka*T_ref)*(L*Mw/(Rg*T_ref)-1.0))
def Sc_fn(k,Dg): return np.sqrt(4*A_code**3/(27*k*Dg**3))
def smax_fn(ks, w, MD):
    zeta=(2*A_rad/3)*np.sqrt(alpha*w/G); inv=0.0
    for (N,Dg,sg),k in zip(MD,ks):
        Sm=Sc_fn(k,Dg); f=0.5*np.exp(2.5*np.log(sg)**2); h=1+0.25*np.log(sg)
        eta=(alpha*w/G)**1.5/(2*np.pi*rhow*gamma*N*1e6)
        inv+=(1/Sm**2)*(f*(zeta/eta)**1.5+h*(Sm**2/(eta+3*zeta))**0.75)
    return 1/np.sqrt(inv)
def Nd_fn(ks, Sm, MD):
    return sum(N*0.5*erfc(2*np.log(Sc_fn(k,Dg)/Sm)/(3*np.sqrt(2)*np.log(sg)))
               for (N,Dg,sg),k in zip(MD,ks))

def run_bias(kobs_f, mids, w, MD=modes):
    Sm = 0.0015
    for _ in range(80):
        kv = float(kobs_f(np.clip(Sm, mids[0], mids[-1])))
        Sn = smax_fn([kv,kv], w, MD)
        if abs(Sn-Sm) < 1e-9: Sm=Sn; break
        Sm = Sn
    kv = float(kobs_f(np.clip(Sm, mids[0], mids[-1])))
    no  = Nd_fn([kv,kv], Sm, MD)
    Smp = smax_fn([kpred,kpred], w, MD)
    npd = Nd_fn([kpred,kpred], Smp, MD)
    return Sm*100, kv, no, npd, (npd-no)/no*100

# ── results table ─────────────────────────────────────────────────────────────
ws = [0.1, 0.2, 0.3, 0.5]
print("\n" + "="*78)
print(f"  Nd overestimate: SMPS (primary) vs UHSAS (lower bound) — typical loading")
print(f"  {'w (m/s)':>8} {'Smax%':>7} {'SMPS bias':>10} {'UHSAS bias':>11} {'range':>12}")
print("="*78)
smps_biases = []; uhsas_biases = []
for w in ws:
    sm, kv_s, no_s, np_s, b_s = run_bias(kobs_f_smps,  mids_s, w)
    _,  kv_u, no_u, np_u, b_u = run_bias(kobs_f_uhsas, mids_u, w)
    smps_biases.append(b_s); uhsas_biases.append(b_u)
    print(f"  {w:>8.1f} {sm:>7.3f} {b_s:>+9.1f}% {b_u:>+10.1f}%   [{min(b_s,b_u):+.1f}%, {max(b_s,b_u):+.1f}%]")

print("\n  Clean air (N_acc=120):")
print(f"  {'w (m/s)':>8} {'Smax%':>7} {'SMPS bias':>10} {'UHSAS bias':>11} {'range':>12}")
clean_modes = [(N1, D1*1e-9, np.exp(s1)), (120, D2*1e-9, np.exp(s2))]
for w in ws:
    sm, kv_s, no_s, np_s, b_s = run_bias(kobs_f_smps,  mids_s, w, clean_modes)
    _,  kv_u, no_u, np_u, b_u = run_bias(kobs_f_uhsas, mids_u, w, clean_modes)
    print(f"  {w:>8.1f} {sm:>7.3f} {b_s:>+9.1f}% {b_u:>+10.1f}%   [{min(b_s,b_u):+.1f}%, {max(b_s,b_u):+.1f}%]")

print("="*78)
print(f"\n  kappa_obs at cloud-relevant SS (w=0.2, typical Smax~0.13%):")
Sm_ref = 0.0013
print(f"  SMPS  kappa_obs at Smax=0.13%: {kobs_f_smps(Sm_ref):.3f}")
print(f"  UHSAS kappa_obs at Smax=0.13%: {kobs_f_uhsas(Sm_ref):.3f}")
print(f"  kappa_pred: {kpred:.3f}")
print(f"  SMPS  deficit: {kpred-kobs_f_smps(Sm_ref):.3f}")
print(f"  UHSAS deficit: {kpred-kobs_f_uhsas(Sm_ref):.3f}")

# ── figure: bracketed Nd bias ─────────────────────────────────────────────────
ws_plot   = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
b_smps_typ, b_uhsas_typ   = [], []
b_smps_cln, b_uhsas_cln   = [], []
for w in ws_plot:
    _, _, _, _, b = run_bias(kobs_f_smps,  mids_s, w, modes);       b_smps_typ.append(b)
    _, _, _, _, b = run_bias(kobs_f_uhsas, mids_u, w, modes);       b_uhsas_typ.append(b)
    _, _, _, _, b = run_bias(kobs_f_smps,  mids_s, w, clean_modes); b_smps_cln.append(b)
    _, _, _, _, b = run_bias(kobs_f_uhsas, mids_u, w, clean_modes); b_uhsas_cln.append(b)

b_smps_typ  = np.array(b_smps_typ);  b_uhsas_typ  = np.array(b_uhsas_typ)
b_smps_cln  = np.array(b_smps_cln);  b_uhsas_cln  = np.array(b_uhsas_cln)

fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2))
fig.subplots_adjust(wspace=0.40)

for ax, b_s, b_u, title_str, panel in [
    (axes[0], b_smps_typ, b_uhsas_typ, r"Typical loading ($N_\mathrm{acc}$=408 cm$^{-3}$)", "(a)"),
    (axes[1], b_smps_cln, b_uhsas_cln, r"Clean air ($N_\mathrm{acc}$=120 cm$^{-3}$)",       "(b)"),
]:
    # shaded bracket between UHSAS (lower) and SMPS (upper)
    ax.fill_between(ws_plot, b_u, b_s, alpha=0.18, color=CB["blue"],
                    label="Instrument uncertainty range")
    ax.plot(ws_plot, b_s, "o-", color=CB["blue"],   ms=5, lw=1.8,
            label="SMPS (production, primary)")
    ax.plot(ws_plot, b_u, "s--",color=CB["orange"], ms=5, lw=1.5,
            label="UHSAS (eval.-grade, lower bound)")
    ax.axhline(0, color="0.5", lw=0.8, ls=":")
    ax.set_xlabel(r"Updraft $w$ (m s$^{-1}$)")
    ax.set_ylabel(r"$N_d$ overestimate (%)")
    ax.set_xlim(0.05, 0.55); ax.set_ylim(-2, 35)
    ax.set_xticks(ws_plot)
    ax.legend(loc="upper left", framealpha=0.92, edgecolor="0.85", fontsize=7.5)
    ax.text(0.02, 0.97, panel, transform=ax.transAxes,
            fontsize=9, fontweight="bold", va="top")
    # annotate title as text inside panel
    ax.text(0.98, 0.05, title_str, transform=ax.transAxes,
            fontsize=7.5, ha="right", va="bottom", color="0.35")

fig.savefig(OUT/"fig_nd_bias_bracketed.pdf", bbox_inches="tight")
fig.savefig(OUT/"fig_nd_bias_bracketed.png", bbox_inches="tight", dpi=200)
print(f"\nFigure saved -> {OUT/'fig_nd_bias_bracketed.pdf'}")
