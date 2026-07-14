"""
ccn_vae_ablation.py
===================
Vanilla VAE ablation for API-VAE comparison.

Identical to SurfactantAPIVAE except:
  - No DifferentiableKohler forward model
  - No invariance loss (pairs not used — each obs treated independently)
  - No GRL / discriminator
  - Standard VAE decoder: z_y + norm_params → f_recon directly

Everything else held fixed:
  - Same encoder architecture (SurfactantEncoder, hidden_dim=128)
  - Same latent_dim_y = 2
  - Same input features: (f_obs, Dg, κ, T, p, δS)
  - Same normalisation
  - Same β schedule (WARMUP_BETA=20, MAX_BETA=0.01)
  - Same optimizer, LR, grad clip, batch size, epochs
  - Same train/val/test split

Outputs:
  ccn_vae_ablation_best.pth
  ccn_vae_ablation_final.pth
  ccn_vae_ablation_history.csv
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import time

from ccn_data import CCNDatasetPaired
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

# ==========================================
# CONFIG  (mirrors ccn_train.py exactly)
# ==========================================
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NC_FILE       = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_v72.nc')

EPOCHS        = 100
BATCH_SIZE    = 128
LEARNING_RATE = 1e-3

LAMBDA_RECON  = 1.0
MAX_BETA      = 0.01
WARMUP_BETA   = 20
MAX_GRAD_NORM = 5.0

LATENT_DIM_Y  = 2
HIDDEN_DIM    = 128   # encoder matches API-VAE
HIDDEN_DIM_D  = 64    # decoder — matched to ResidualDecoder hidden_dim

# Physical bounds (mirrors ccn_model.py)
DG_MIN, DG_MAX       = 80e-9, 220e-9
KAPPA_MIN, KAPPA_MAX = 0.01, 1.2
T_MIN, T_MAX         = 258.0, 303.0
P_MIN, P_MAX         = 700.0, 1013.0
DS_SCALE             = 3e-4

# ==========================================
# NORMALISATION  (identical to ccn_model.py)
# ==========================================

def normalize_params(Dg, kappa, T, p, dS):
    nDg = (Dg    - DG_MIN)    / (DG_MAX    - DG_MIN)
    nK  = (kappa - KAPPA_MIN) / (KAPPA_MAX - KAPPA_MIN)
    nT  = (T     - T_MIN)     / (T_MAX     - T_MIN)
    nP  = (p     - P_MIN)     / (P_MAX     - P_MIN)
    nDS = dS / DS_SCALE
    return torch.stack([nDg, nK, nT, nP, nDS], dim=1)

# ==========================================
# ENCODER  (identical to SurfactantEncoder)
# ==========================================

class VanillaEncoder(nn.Module):
    """Input: f_obs (12) + normalised params (5) = 17. Identical to API-VAE encoder."""
    def __init__(self, n_s=12, n_params=5, latent_dim=LATENT_DIM_Y, hidden_dim=HIDDEN_DIM):
        super().__init__()
        self.fc1      = nn.Linear(n_s + n_params, hidden_dim)
        self.act      = nn.SiLU()
        self.fc2      = nn.Linear(hidden_dim, hidden_dim)
        self.fc3      = nn.Linear(hidden_dim, hidden_dim)
        self.mu_y     = nn.Linear(hidden_dim, latent_dim)
        self.logvar_y = nn.Linear(hidden_dim, latent_dim)

    def forward(self, f_obs, norm_params):
        x = torch.cat([f_obs, norm_params], dim=1)
        h = self.act(self.fc1(x))
        h = self.act(self.fc2(h))
        h = self.act(self.fc3(h))
        return self.mu_y(h), torch.clamp(self.logvar_y(h), -5, 5)

# ==========================================
# DECODER  (standard VAE — no physics)
# ==========================================

class VanillaDecoder(nn.Module):
    """
    z_y (2) + norm_params (5) → f_recon (12).
    Direct reconstruction — no physics prior, no residual structure.
    Output activation: sigmoid to keep f_recon in [0, 1].
    Parameter count matched to ResidualDecoder (hidden_dim=64).
    """
    def __init__(self, latent_dim=LATENT_DIM_Y, n_params=5,
                 output_dim=12, hidden_dim=HIDDEN_DIM_D):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim + n_params, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),             nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
            nn.Sigmoid(),   # output in [0,1] — equivalent to clamp in API-VAE
        )

    def forward(self, z, norm_params):
        return self.net(torch.cat([z, norm_params], dim=1))

# ==========================================
# VANILLA VAE
# ==========================================

class VanillaVAE(nn.Module):
    def __init__(self, n_s=12, latent_dim=LATENT_DIM_Y):
        super().__init__()
        self.encoder = VanillaEncoder(n_s=n_s, n_params=5, latent_dim=latent_dim)
        self.decoder = VanillaDecoder(latent_dim=latent_dim, n_params=5, output_dim=n_s)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, f_obs, norm_params):
        mu, logvar = self.encoder(f_obs, norm_params)
        z          = self.reparameterize(mu, logvar)
        f_recon    = self.decoder(z, norm_params)
        return {
            'f_recon': f_recon,
            'mu':      mu,
            'logvar':  logvar,
            'z':       z,
        }

# ==========================================
# LOSS
# ==========================================

def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

def recon_loss_fn(f_recon, f_obs):
    return F.mse_loss(f_recon, f_obs)

# ==========================================
# TRAINING LOOP
# ==========================================

def train():
    print(f"\n{'='*70}")
    print("VANILLA VAE ABLATION")
    print(f"{'='*70}")
    print(f"Device : {DEVICE}")
    print(f"Differences from API-VAE: no physics forward, no invariance loss, no GRL")
    print(f"Fixed:  encoder arch, latent_dim={LATENT_DIM_Y}, β schedule, LR, epochs")

    train_ds = CCNDatasetPaired(NC_FILE, split='train')
    val_ds   = CCNDatasetPaired(NC_FILE, split='val')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  drop_last=True)
    val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE, shuffle=False)
    print(f"Train: {len(train_ds):,}  |  Val: {len(val_ds):,}")

    n_s   = train_ds.s_levels.shape[0]
    model = VanillaVAE(n_s=n_s, latent_dim=LATENT_DIM_Y).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5
    )

    api_vae_params = 128*17 + 128*2 + 128*2 + 2*128 + 128 + 2*128 + 128   # rough API-VAE enc
    print(f"Model params : {sum(p.numel() for p in model.parameters()):,}")

    history    = []
    best_val   = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        t_recon = t_kl = 0.0

        # β annealing — identical schedule to API-VAE
        beta = MAX_BETA * min(1.0, (epoch + 1) / WARMUP_BETA)

        for batch in train_loader:
            # Move to device
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(DEVICE)

            optimizer.zero_grad()

            # --- Env A ---
            norm_a = normalize_params(
                batch['Dg'], batch['kappa'],
                batch['T_a'], batch['p_a'], batch['dS_a']
            )
            out_a = model(batch['f_obs_a'], norm_a)

            # --- Env B (independent forward — no pairing used) ---
            norm_b = normalize_params(
                batch['Dg'], batch['kappa'],
                batch['T_b'], batch['p_b'], batch['dS_b']
            )
            out_b = model(batch['f_obs_b'], norm_b)

            recon = recon_loss_fn(out_a['f_recon'], batch['f_obs_a']) + \
                    recon_loss_fn(out_b['f_recon'], batch['f_obs_b'])
            kl    = (kl_divergence(out_a['mu'], out_a['logvar']) +
                     kl_divergence(out_b['mu'], out_b['logvar'])) / 2.0

            loss = LAMBDA_RECON * recon + beta * kl
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            t_recon += recon.item()
            t_kl    += kl.item()

        nb = len(train_loader)
        avg_recon = t_recon / nb
        avg_kl    = t_kl    / nb

        # ── Validation ──
        model.eval()
        vr = 0.0
        with torch.no_grad():
            for batch in val_loader:
                for k in batch:
                    if isinstance(batch[k], torch.Tensor):
                        batch[k] = batch[k].to(DEVICE)
                norm_a = normalize_params(
                    batch['Dg'], batch['kappa'],
                    batch['T_a'], batch['p_a'], batch['dS_a']
                )
                norm_b = normalize_params(
                    batch['Dg'], batch['kappa'],
                    batch['T_b'], batch['p_b'], batch['dS_b']
                )
                oa = model(batch['f_obs_a'], norm_a)
                ob = model(batch['f_obs_b'], norm_b)
                vr += (recon_loss_fn(oa['f_recon'], batch['f_obs_a']) +
                       recon_loss_fn(ob['f_recon'], batch['f_obs_b'])).item()

        val_recon = vr / (2 * len(val_loader))
        scheduler.step(val_recon)

        print(f"Ep {epoch+1:03d} [{time.time()-t0:.1f}s] | "
              f"Recon: {avg_recon:.5f} (val {val_recon:.5f}) | "
              f"KL: {avg_kl:.3f} | β {beta:.4f} | "
              f"LR {optimizer.param_groups[0]['lr']:.2e}")

        history.append(dict(
            epoch=epoch+1,
            train_recon=avg_recon, train_kl=avg_kl,
            val_recon=val_recon,
            beta=beta, lr=optimizer.param_groups[0]['lr'],
        ))

        if val_recon < best_val:
            best_val = val_recon
            torch.save(model.state_dict(), str(_PROJECT_ROOT / 'models' / 'ccn_vae_ablation_v72_best.pth'))
            print(f"  → best saved (val_recon={best_val:.5f})")

    torch.save(model.state_dict(), str(_PROJECT_ROOT / 'models' / 'ccn_vae_ablation_v72_final.pth'))
    pd.DataFrame(history).to_csv(str(_PROJECT_ROOT / 'results/csv' / 'ccn_vae_ablation_v72_history.csv'), index=False)
    print(f"\nDone. Best val_recon={best_val:.5f}")
    print("Weights : ccn_vae_ablation_v72_best.pth / ccn_vae_ablation_v72_final.pth")
    print("History : ccn_vae_ablation_v72_history.csv")


if __name__ == '__main__':
    train()