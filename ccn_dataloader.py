"""
ccn_dataloader.py
=================
PyTorch Dataset and DataLoader for the CCN Activation FIM dataset.
Handles dynamic Min-Max scaling of the domain and outputs paired dictionaries
containing observation data, ground truth, and Fisher Information metrics.
"""

import torch
from torch.utils.data import Dataset
import xarray as xr
import numpy as np

class CCNDatasetPaired(Dataset):
    def __init__(self, nc_file_path, split='train'):
        print(f"Loading {split} split from {nc_file_path}...")
        ds = xr.open_dataset(nc_file_path)
        
        # 1. Handle Train/Val/Test Splits
        n_total = ds.sizes['pair']
        splits = {'train': (0.0, 0.8), 'val': (0.8, 0.9), 'test': (0.9, 1.0)}
        if split not in splits:
            raise ValueError(f"Split must be one of {list(splits.keys())}")
        
        idx_start = int(n_total * splits[split][0])
        idx_end   = int(n_total * splits[split][1])
        idx_slice = slice(idx_start, idx_end)

        # 2. Extract Data to Memory (NumPy)
        self.f_obs_a   = ds['f_obs_a'].values[idx_slice]
        self.f_obs_b   = ds['f_obs_b'].values[idx_slice]
        self.f_clean_a = ds['f_clean_a'].values[idx_slice]
        self.f_clean_b = ds['f_clean_b'].values[idx_slice]
        
        aero_params = ds['aerosol_params'].values[idx_slice]
        env_a       = ds['env_params_a'].values[idx_slice]
        env_b       = ds['env_params_b'].values[idx_slice]
        
        # FIM Identifiability Metrics
        self.stratum = ds['stratum'].values[idx_slice]
        self.fim_dg  = ds['I_tilde_Dg_norm'].values[idx_slice]
        
        self.s_levels = ds.coords['s_level'].values

        # 3. Calculate Scalers (Always fit on the full dataset for consistency)
        full_aero = ds['aerosol_params'].values
        full_env_a = ds['env_params_a'].values
        full_env_b = ds['env_params_b'].values
        full_env = np.vstack([full_env_a, full_env_b])

        self.scalers = {
            'Dg_min': full_aero[:, 0].min(), 'Dg_max': full_aero[:, 0].max(),
            'k_min':  full_aero[:, 1].min(), 'k_max':  full_aero[:, 1].max(),
            'T_min':  full_env[:, 0].min(),  'T_max':  full_env[:, 0].max(),
            'p_min':  full_env[:, 1].min(),  'p_max':  full_env[:, 1].max(),
            'dS_min': full_env[:, 2].min(),  'dS_max': full_env[:, 2].max(),
        }

        ds.close()

        # 4. Apply Scaling to Physical Parameters
        # Aerosol Target Variables [Dg, kappa]
        Dg_scaled = (aero_params[:, 0] - self.scalers['Dg_min']) / (self.scalers['Dg_max'] - self.scalers['Dg_min'])
        k_scaled  = (aero_params[:, 1] - self.scalers['k_min']) / (self.scalers['k_max'] - self.scalers['k_min'])
        self.zx_target = np.column_stack([Dg_scaled, k_scaled])

        # Environment Variables [T, p, dS]
        def scale_env(env):
            T_s  = (env[:, 0] - self.scalers['T_min']) / (self.scalers['T_max'] - self.scalers['T_min'])
            p_s  = (env[:, 1] - self.scalers['p_min']) / (self.scalers['p_max'] - self.scalers['p_min'])
            dS_s = (env[:, 2] - self.scalers['dS_min']) / (self.scalers['dS_max'] - self.scalers['dS_min'])
            return np.column_stack([T_s, p_s, dS_s])

        # Raw T (Kelvin) required for physics engine, Scaled env required for Neural Nets
        self.env_a_raw_T = env_a[:, 0:1] 
        self.env_b_raw_T = env_b[:, 0:1]
        
        self.env_a_scaled = scale_env(env_a)
        self.env_b_scaled = scale_env(env_b)

    def get_scalers(self):
        """Returns the dictionary needed to initialize the CCN_API_VAE."""
        return self.scalers

    def get_s_levels(self):
        """Returns the supersaturation levels array."""
        return self.s_levels

    def __len__(self):
        return len(self.f_obs_a)

    def __getitem__(self, idx):
        """
        Returns two dictionaries (Env A and Env B) containing everything 
        needed for the forward pass and FIM-weighted loss calculations.
        """
        env_A = {
            'f_obs':      torch.tensor(self.f_obs_a[idx], dtype=torch.float32),
            'f_clean':    torch.tensor(self.f_clean_a[idx], dtype=torch.float32),
            'env_scaled': torch.tensor(self.env_a_scaled[idx], dtype=torch.float32),
            'T_raw':      torch.tensor(self.env_a_raw_T[idx], dtype=torch.float32),
            'zx_target':  torch.tensor(self.zx_target[idx], dtype=torch.float32),
            'stratum':    torch.tensor(self.stratum[idx], dtype=torch.float32),
            'fim_dg':     torch.tensor(self.fim_dg[idx], dtype=torch.float32)
        }
        
        env_B = {
            'f_obs':      torch.tensor(self.f_obs_b[idx], dtype=torch.float32),
            'f_clean':    torch.tensor(self.f_clean_b[idx], dtype=torch.float32),
            'env_scaled': torch.tensor(self.env_b_scaled[idx], dtype=torch.float32),
            'T_raw':      torch.tensor(self.env_b_raw_T[idx], dtype=torch.float32),
            'zx_target':  torch.tensor(self.zx_target[idx], dtype=torch.float32), # Zx invariant
            'stratum':    torch.tensor(self.stratum[idx], dtype=torch.float32),
            'fim_dg':     torch.tensor(self.fim_dg[idx], dtype=torch.float32)
        }
        
        return env_A, env_B