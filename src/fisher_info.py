import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================================================
# INPUTS
# =========================================================
# fim
# alpha_true, dsurf_true
# alpha_vae (from zy probe OR regression head)
# dsurf_vae
# alpha_phys (from classical fit)
# dsurf_phys
# =========================================================

import xarray as xr
import numpy as np
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

NC_FILE = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_v72.nc')

ds = xr.open_dataset(NC_FILE)

fim = ds["I_tilde_Dg_norm"].values

zx_true = np.stack([
    (ds["Dg"].values - 80e-9) / (220e-9 - 80e-9),
    (ds["kappa"].values - 0.01) / (1.2 - 0.01)
], axis=1)

# placeholders if needed
zx_pred = np.load("api_vae_zx_pred.npy")
zx_phys = np.load("physics_zx_pred.npy")


def rmse(a, b):
    return np.sqrt(np.mean((a - b) ** 2))


# -----------------------------
# Fisher bins
# -----------------------------
n_bins = 10
edges = np.quantile(fim, np.linspace(0, 1, n_bins + 1))

rows = []

for i in range(n_bins):
    mask = (fim >= edges[i]) & (fim <= edges[i + 1])

    if np.sum(mask) < 20:
        continue

    rows.append({
        "fim_mean": np.mean(fim[mask]),

        # α
        "vae_alpha": rmse(alpha_true[mask], alpha_vae[mask]),
        "phys_alpha": rmse(alpha_true[mask], alpha_phys[mask]),

        # Dsurf
        "vae_dsurf": rmse(dsurf_true[mask], dsurf_vae[mask]),
        "phys_dsurf": rmse(dsurf_true[mask], dsurf_phys[mask]),
    })

df = pd.DataFrame(rows)
print(df)


# =========================================================
# PLOTS
# =========================================================

plt.figure()
plt.plot(df["fim_mean"], df["vae_alpha"], marker="o", label="API-VAE")
plt.plot(df["fim_mean"], df["phys_alpha"], marker="o", label="Physics")
plt.xscale("log")
plt.xlabel("Fisher Information")
plt.ylabel("RMSE(α)")
plt.legend()
plt.show()


plt.figure()
plt.plot(df["fim_mean"], df["vae_dsurf"], marker="o", label="API-VAE")
plt.plot(df["fim_mean"], df["phys_dsurf"], marker="o", label="Physics")
plt.xscale("log")
plt.xlabel("Fisher Information")
plt.ylabel("RMSE(D_surf)")
plt.legend()
plt.show()


# =========================================================
# ADVANTAGE CURVE
# =========================================================

adv_alpha = df["phys_alpha"] - df["vae_alpha"]
adv_dsurf = df["phys_dsurf"] - df["vae_dsurf"]

plt.figure()
plt.axhline(0, linestyle="--")

plt.plot(df["fim_mean"], adv_alpha, marker="o", label="α")
plt.plot(df["fim_mean"], adv_dsurf, marker="o", label="D_surf")

plt.xscale("log")
plt.xlabel("Fisher Information")
plt.ylabel("Physics − API-VAE RMSE")
plt.legend()
plt.show()


# =========================================================
# LOW INFORMATION TEST
# =========================================================

low = fim < np.quantile(fim, 0.33)

print("\nLOW FISHER REGIME")

print("Alpha RMSE")
print("  phys:", rmse(alpha_true[low], alpha_phys[low]))
print("  vae :", rmse(alpha_true[low], alpha_vae[low]))

print("\nDsurf RMSE")
print("  phys:", rmse(dsurf_true[low], dsurf_phys[low]))
print("  vae :", rmse(dsurf_true[low], dsurf_vae[low]))