"""Generate EDA figures for the merged ACSM + CCN dataset."""

import xarray as xr
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ds = xr.open_dataset("ccn_data/ccn_acsm_merged.nc")
df = ds.to_dataframe()
ds.close()

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "figure.dpi": 150})

# ── FIG 1: Time series overview ──────────────────────────────────────────────
fig, axes = plt.subplots(6, 1, figsize=(13, 12), sharex=True)
series = [
    ("total_organics_CDCE",         "Organics (µg m⁻³)",  "tab:orange"),
    ("sulfate_CDCE",                "Sulfate (µg m⁻³)",   "tab:red"),
    ("kappa",                       "κ (—)",               "tab:blue"),
    ("N_CCN",                       "N_CCN (cm⁻³)",        "tab:cyan"),
    ("critical_diameter",           "D_c (nm)",            "tab:green"),
    ("aerosol_number_concentration","N_aer (cm⁻³)",        "tab:gray"),
]
for ax, (col, ylabel, color) in zip(axes, series):
    ax.plot(df.index, df[col], lw=0.4, color=color, alpha=0.8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.yaxis.set_label_coords(-0.07, 0.5)
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
axes[-1].xaxis.set_major_locator(mdates.MonthLocator())
plt.setp(axes[-1].get_xticklabels(), rotation=30, ha="right")
axes[0].set_title("Merged dataset time series — ARM ENA Apr–Sep 2023")
plt.tight_layout()
plt.savefig("ccn_data/eda_timeseries.pdf", bbox_inches="tight")
plt.close()
print("Saved eda_timeseries.pdf")

# ── FIG 2: Data completeness ─────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 3.5))
cols = [c for c in df.columns if c != "ammonium_CDCE"]
missing_pct = (df[cols].isna().mean() * 100).sort_values()
colors = ["tab:orange" if "CDCE" in c else "tab:blue" for c in missing_pct.index]
bars = ax.barh(range(len(cols)), missing_pct.values, color=colors)
ax.set_yticks(range(len(cols)))
ax.set_yticklabels(missing_pct.index, fontsize=8)
ax.set_xlabel("Missing / QC-masked (%)")
ax.set_title("Data completeness after QC masking\n(orange = ACSM, blue = CCN)")
ax.axvline(50, color="k", lw=0.8, ls="--", alpha=0.4)
for bar, pct in zip(bars, missing_pct.values):
    ax.text(pct + 0.5, bar.get_y() + bar.get_height() / 2,
            f"{pct:.0f}%", va="center", fontsize=7)
plt.tight_layout()
plt.savefig("ccn_data/eda_completeness.pdf", bbox_inches="tight")
plt.close()
print("Saved eda_completeness.pdf")

# ── FIG 3: Distributions ─────────────────────────────────────────────────────
plot_vars = [
    ("total_organics_CDCE",         "Organics (µg m⁻³)",  "tab:orange"),
    ("sulfate_CDCE",                "Sulfate (µg m⁻³)",   "tab:red"),
    ("nitrate_CDCE",                "Nitrate (µg m⁻³)",   "tab:purple"),
    ("chloride_CDCE",               "Chloride (µg m⁻³)",  "tab:brown"),
    ("kappa",                       "κ (—)",               "tab:blue"),
    ("N_CCN",                       "N_CCN (cm⁻³)",        "tab:cyan"),
    ("critical_diameter",           "D_c (nm)",            "tab:green"),
    ("aerosol_number_concentration","N_aer (cm⁻³)",        "tab:gray"),
]
fig, axes = plt.subplots(2, 4, figsize=(13, 6))
for ax, (col, xlabel, color) in zip(axes.flat, plot_vars):
    data = df[col].dropna()
    p99 = data.quantile(0.99)
    ax.hist(data[data <= p99], bins=60, color=color, edgecolor="none", alpha=0.85)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("Count", fontsize=8)
    ax.set_title(f"n={len(data):,}  med={data.median():.3f}", fontsize=7)
plt.suptitle("Distributions over overlap period (Apr–Sep 2023)", y=1.01)
plt.tight_layout()
plt.savefig("ccn_data/eda_distributions.pdf", bbox_inches="tight")
plt.close()
print("Saved eda_distributions.pdf")

# ── FIG 4: Correlation matrix ─────────────────────────────────────────────────
core_cols = ["total_organics_CDCE", "sulfate_CDCE", "nitrate_CDCE", "chloride_CDCE",
             "kappa", "N_CCN", "critical_diameter", "aerosol_number_concentration"]
labels = ["Organics", "Sulfate", "Nitrate", "Chloride", "κ", "N_CCN", "D_c", "N_aer"]
corr = df[core_cols].corr().values
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
ax.set_xticks(range(len(labels))); ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels)
for i in range(len(labels)):
    for j in range(len(labels)):
        color = "white" if abs(corr[i, j]) > 0.5 else "black"
        ax.text(j, i, f"{corr[i, j]:.2f}", ha="center", va="center",
                fontsize=7, color=color)
plt.colorbar(im, ax=ax, label="Pearson r")
ax.set_title("Correlation matrix — merged dataset")
plt.tight_layout()
plt.savefig("ccn_data/eda_correlation.pdf", bbox_inches="tight")
plt.close()
print("Saved eda_correlation.pdf")

# ── FIG 5: Scatter plots coloured by month ───────────────────────────────────
joint = df[["total_organics_CDCE", "kappa", "sulfate_CDCE", "N_CCN"]].dropna()
months = joint.index.month
cmap = plt.cm.plasma
norm = plt.Normalize(4, 9)
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
pairs = [
    ("total_organics_CDCE", "kappa", "Organics (µg m⁻³)", "κ (—)"),
    ("sulfate_CDCE",        "kappa", "Sulfate (µg m⁻³)",  "κ (—)"),
    ("N_CCN",               "kappa", "N_CCN (cm⁻³)",      "κ (—)"),
]
for ax, (xcol, ycol, xlabel, ylabel) in zip(axes, pairs):
    sc = ax.scatter(joint[xcol], joint[ycol], c=months,
                    cmap=cmap, norm=norm, s=5, alpha=0.4)
    r = joint[[xcol, ycol]].corr().iloc[0, 1]
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    ax.set_title(f"{xlabel} vs {ylabel}  r={r:.3f}")
cbar = plt.colorbar(sc, ax=axes.tolist(), label="Month")
cbar.set_ticks([4, 5, 6, 7, 8, 9])
cbar.set_ticklabels(["Apr", "May", "Jun", "Jul", "Aug", "Sep"])
plt.suptitle("Chemistry vs hygroscopicity — co-located pairs", y=1.02)
plt.tight_layout()
plt.savefig("ccn_data/eda_scatter_kappa.pdf", bbox_inches="tight")
plt.close()
print("Saved eda_scatter_kappa.pdf")

# ── FIG 6: Monthly box plots ─────────────────────────────────────────────────
months_list = [4, 5, 6, 7, 8, 9]
month_labels = ["Apr", "May", "Jun", "Jul", "Aug", "Sep"]
fig, axes = plt.subplots(1, 3, figsize=(13, 4))
box_vars = [
    ("total_organics_CDCE", "Organics (µg m⁻³)", "tab:orange"),
    ("kappa",               "κ (—)",              "tab:blue"),
    ("N_CCN",               "N_CCN (cm⁻³)",       "tab:cyan"),
]
for ax, (col, ylabel, color) in zip(axes, box_vars):
    data_by_month = [df[col][df.index.month == m].dropna().values
                     for m in months_list]
    ax.boxplot(data_by_month, labels=month_labels, patch_artist=True,
               medianprops=dict(color="k", lw=1.5),
               boxprops=dict(facecolor=color, alpha=0.6),
               flierprops=dict(marker=".", ms=2, alpha=0.3))
    ax.set_ylabel(ylabel)
    ax.set_title(f"Monthly: {ylabel}")
plt.tight_layout()
plt.savefig("ccn_data/eda_monthly_boxplots.pdf", bbox_inches="tight")
plt.close()
print("Saved eda_monthly_boxplots.pdf")

print("\nAll EDA figures saved to ccn_data/")
