import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

# --- Load Data ---
NC_FILE = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_paired_v6_FIM.nc')
ds = xr.open_dataset(NC_FILE)

alpha      = ds['aerosol_params'].values[:, 2]
kappa_true = ds['aerosol_params'].values[:, 1]
kappa_fit  = ds['kappa_fit_a'].values
stratum    = ds['stratum'].values

ds.close()

# Calculate the retrieval error (Bias)
delta_kappa = kappa_fit - kappa_true

# Filter outliers for visualization
valid_mask = (kappa_fit < 1.49)
alpha = alpha[valid_mask]
delta_kappa = delta_kappa[valid_mask]
stratum = stratum[valid_mask]

s0_mask = (stratum == 0)
s1_mask = (stratum == 1)

# --- Plotting ---
# Increase size and set a balanced aspect ratio
fig = plt.figure(figsize=(12, 6))
gs = gridspec.GridSpec(1, 2, width_ratios=[3, 1], wspace=0.3)

# Panel A: Scatter
ax1 = fig.add_subplot(gs[0])
ax1.scatter(alpha[s0_mask], delta_kappa[s0_mask], 
            color='#4C72B0', alpha=0.1, s=4, edgecolors='none', label='Well-posed (Stratum 0)')
ax1.scatter(alpha[s1_mask], delta_kappa[s1_mask], 
            color='#E74C3C', alpha=0.6, s=12, edgecolors='none', label='Ill-posed (Stratum 1)')
ax1.axhline(0, color='black', linestyle='--', linewidth=1)
ax1.set_xlabel(r'Surfactant Intensity ($\alpha$)')
ax1.set_ylabel(r'Classical Retrieval Error ($\kappa_{classical} - \kappa_{true}$)')
ax1.set_title('A. Systematic Hygroscopicity Bias', loc='left', fontweight='bold')
ax1.legend(loc='upper left')

# Panel B: Density
ax2 = fig.add_subplot(gs[1], sharey=ax1)
ax2.hist(delta_kappa[s0_mask], bins=60, orientation='horizontal', 
         density=True, color='#4C72B0', alpha=0.5, edgecolor='none')
ax2.hist(delta_kappa[s1_mask], bins=40, orientation='horizontal', 
         density=True, color='#E74C3C', alpha=0.7, edgecolor='none')
ax2.axhline(0, color='black', linestyle='--', linewidth=1)
ax2.set_xlabel('Probability Density')
ax2.set_title('B. Error Distribution', loc='left', fontweight='bold')

plt.setp(ax2.get_yticklabels(), visible=False)
plt.tight_layout()
plt.show()