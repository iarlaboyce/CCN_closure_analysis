"""
ccn_model.py  (v2)
==================
Key fix vs v1:
  ResidualDecoder now receives only (z_y, nDg, nKappa) — aerosol-intrinsic
  inputs only. T, p, δS are blocked from the residual pathway.

Rationale: the physics forward model already accounts for T via f_ideal.
Feeding T again to the residual decoder gave it a shortcut to fit
temperature-dependent residuals instead of surfactant residuals, causing
the decoder to ignore z_y and produce a near-constant offset (ρ(α,δf)≈0).

Changes from v1:
  - ResidualDecoder: input dim = latent_dim_y + 2  (was + 5)
  - ResidualDecoder.forward: takes norm_params[:, :2] only (nDg, nKappa)
  - SurfactantAPIVAE.forward: passes norm_aero (2-dim) to residual decoder
  - Everything else unchanged: encoder, physics forward, discriminator, GRL
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import time
import argparse

from ccn_data import CCNDatasetPaired
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

# Physical bounds (must match ccn_data_v7.py)
DG_MIN, DG_MAX       = 80e-9, 220e-9
KAPPA_MIN, KAPPA_MAX = 0.01, 1.2
T_MIN, T_MAX         = 258.0, 303.0
P_MIN, P_MAX         = 700.0, 1013.0
DS_SCALE             = 3e-4   # ≈ 3σ of δS

# ==========================================
# NORMALISATION
# ==========================================

def normalize_params(Dg, kappa, T, p, dS):
    """Full 5-dim normalisation. Used by encoder only."""
    nDg = (Dg    - DG_MIN)    / (DG_MAX    - DG_MIN)
    nK  = (kappa - KAPPA_MIN) / (KAPPA_MAX - KAPPA_MIN)
    nT  = (T     - T_MIN)     / (T_MAX     - T_MIN)
    nP  = (p     - P_MIN)     / (P_MAX     - P_MIN)
    nDS = dS / DS_SCALE
    return torch.stack([nDg, nK, nT, nP, nDS], dim=1)   # (B, 5)


def normalize_aerosol(Dg, kappa):
    """2-dim aerosol-only normalisation. Used by residual decoder only."""
    nDg = (Dg    - DG_MIN)    / (DG_MAX    - DG_MIN)
    nK  = (kappa - KAPPA_MIN) / (KAPPA_MAX - KAPPA_MIN)
    return torch.stack([nDg, nK], dim=1)                 # (B, 2)


# ==========================================
# ADVERSARIAL COMPONENTS
# ==========================================

class GradientReversalLayer(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambda_weight):
        ctx.lambda_weight = lambda_weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambda_weight, None


class Discriminator(nn.Module):
    """Tries to predict normalised (Dg, κ) from zy."""
    def __init__(self, latent_dim_y=2, output_dim_x=2, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim_y, hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),   nn.ReLU(),
            nn.Linear(hidden_dim, output_dim_x),
            nn.Sigmoid(),
        )

    def forward(self, zy):
        return self.net(zy)


# ==========================================
# DIFFERENTIABLE PHYSICS
# ==========================================

class DifferentiableKohler(nn.Module):
    """Exact ideal Köhler spectrum from RAW (Dg [m], κ, T [K])."""
    def __init__(self, s_levels, mw=0.018015, r=8.314,
                 rho_w=1000.0, sigma_g=1.75):
        super().__init__()
        self.register_buffer('S', torch.tensor(s_levels, dtype=torch.float32))
        self.mw, self.r, self.rho_w = mw, r, rho_w
        self.register_buffer(
            'ln_sg', torch.log(torch.tensor(sigma_g, dtype=torch.float32))
        )

    def forward(self, Dg, kappa, T):
        Dg    = Dg.reshape(-1, 1)
        kappa = kappa.reshape(-1, 1)
        T     = T.reshape(-1, 1)

        sigma = torch.clamp(0.0761 - 1.55e-4 * (T - 273.15), min=1e-3)
        A     = (4.0 * self.mw * sigma) / (self.r * T * self.rho_w)

        Dc      = torch.pow(
            (4.0 * A**3) / (27.0 * kappa * self.S**2), 1.0/3.0
        )
        erf_arg = (torch.log(Dc) - torch.log(Dg)) / (1.41421356 * self.ln_sg)
        return torch.clamp(0.5 * (1.0 - torch.erf(erf_arg)), 0.0, 1.0)


# ==========================================
# ENCODER
# ==========================================

class SurfactantEncoder(nn.Module):
    """
    Input: f_obs (12) + full norm_params (5) = 17.
    Encoder still sees T, p, δS so it can factor out environment
    and encode only the surfactant residual into z_y.
    Unchanged from v1.
    """
    def __init__(self, n_s=12, n_params=5, latent_dim_y=2, hidden_dim=128):
        super().__init__()
        self.fc1      = nn.Linear(n_s + n_params, hidden_dim)
        self.act      = nn.SiLU()
        self.fc2      = nn.Linear(hidden_dim, hidden_dim)
        self.fc3      = nn.Linear(hidden_dim, hidden_dim)
        self.mu_y     = nn.Linear(hidden_dim, latent_dim_y)
        self.logvar_y = nn.Linear(hidden_dim, latent_dim_y)
        self._last_preact = None

    def forward(self, f_obs, norm_params):
        x  = torch.cat([f_obs, norm_params], dim=1)
        h1 = self.fc1(x)
        self._last_preact = h1
        h  = self.act(h1)
        h  = self.act(self.fc2(h))
        h  = self.act(self.fc3(h))
        return self.mu_y(h), torch.clamp(self.logvar_y(h), -5, 5)


# ==========================================
# RESIDUAL DECODER  (KEY FIX)
# ==========================================

class ResidualDecoder(nn.Module):
    """
    Input: z_y (latent_dim_y) + norm_aerosol (2: nDg, nKappa) only.

    T, p, δS are BLOCKED — the physics forward model already accounts
    for T via f_ideal. Blocking environmental inputs forces the decoder
    to use z_y to explain the closure gap (surfactant residual) rather
    than fitting temperature-dependent artefacts.

    Input dim: latent_dim_y + 2  (was latent_dim_y + 5 in v1)
    """
    def __init__(self, latent_dim_y=2, n_aero_params=2,
                 output_dim=12, hidden_dim=64, max_delta=0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim_y + n_aero_params, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),                    nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        self.max_delta = max_delta

    def forward(self, zy, norm_aero):
        """norm_aero: (B, 2) = (nDg, nKappa) only."""
        raw = self.net(torch.cat([zy, norm_aero], dim=1))
        return self.max_delta * torch.tanh(raw)


# ==========================================
# MASTER MODEL
# ==========================================

class SurfactantAPIVAE(nn.Module):
    def __init__(self, s_levels, device='cpu', latent_dim_y=2, max_delta=0.25):
        super().__init__()
        self.device       = device
        self.latent_dim_y = latent_dim_y

        self.encoder = SurfactantEncoder(
            n_s=len(s_levels), n_params=5,
            latent_dim_y=latent_dim_y, hidden_dim=128
        )
        self.physics_forward = DifferentiableKohler(s_levels)
        self.residual_decoder = ResidualDecoder(
            latent_dim_y=latent_dim_y,
            n_aero_params=2,          # ← was 5 in v1
            output_dim=len(s_levels),
            max_delta=max_delta
        )
        self.discriminator = Discriminator(latent_dim_y=latent_dim_y,
                                           output_dim_x=2)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + torch.randn_like(std) * std

    def forward(self, f_obs, env_raw, Dg, kappa, T, gamma=1.0):
        p   = env_raw[:, 1]
        dS  = env_raw[:, 2]

        # Full norm for encoder (sees environment)
        norm_params = normalize_params(Dg, kappa, T, p, dS)   # (B, 5)

        # Aerosol-only norm for residual decoder (blocks environment)
        norm_aero   = normalize_aerosol(Dg, kappa)             # (B, 2)

        mu_y, logvar_y = self.encoder(f_obs, norm_params)
        zy             = self.reparameterize(mu_y, logvar_y)

        f_ideal = self.physics_forward(Dg, kappa, T)
        delta_f = self.residual_decoder(zy, norm_aero)         # ← norm_aero not norm_params
        f_recon = torch.clamp(f_ideal + delta_f, 0.0, 1.0)

        pred_zx_from_zy = self.discriminator(
            GradientReversalLayer.apply(zy, gamma)
        )

        return {
            'f_recon':          f_recon,
            'f_ideal':          f_ideal,
            'delta_f':          delta_f,
            'mu_y':             mu_y,
            'logvar_y':         logvar_y,
            'zy':               zy,
            'pred_zx_from_zy':  pred_zx_from_zy,
        }

    @torch.no_grad()
    def health_check(self, batch, device):
        f_obs   = batch['f_obs_a'].to(device)
        env_raw = torch.stack(
            [batch['T_a'], batch['p_a'], batch['dS_a']], dim=1
        ).to(device)
        Dg    = batch['Dg'].to(device)
        kappa = batch['kappa'].to(device)
        T     = batch['T_a'].to(device)

        norm = normalize_params(Dg, kappa, T, env_raw[:, 1], env_raw[:, 2])
        assert norm.abs().max() < 10, \
            f"Inputs not normalised: max|norm|={norm.abs().max():.1f}"

        _ = self.forward(f_obs, env_raw, Dg, kappa, T, gamma=0.0)
        preact = self.encoder._last_preact
        std    = preact.std().item()
        maxabs = preact.abs().max().item()
        print(f"  [health] encoder pre-activation: std={std:.2f}, max|h|={maxabs:.2f}")
        assert std < 20, \
            f"Encoder saturated (pre-activation std={std:.1f})"
        print(f"  [health] OK — inputs normalised, activations healthy")

# ==========================================
# CONFIG & LOSSES
# ==========================================
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NC_FILE       = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_v72.nc')

EPOCHS        = 100
BATCH_SIZE    = 128
LEARNING_RATE = 1e-3

LAMBDA_RECON  = 1.0
LAMBDA_INV    = 1.0      
MAX_BETA      = 0.01     
MAX_GAMMA     = 0.0      
MAX_DELTA     = 0.25     

WARMUP_BETA   = 20
ADV_DELAY     = 15
WARMUP_GAMMA  = 30
WARMUP_INV    = 10

MAX_GRAD_NORM = 5.0

def kl_divergence(mu, logvar):
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()

def recon_loss_fn(f_recon, f_obs):
    return F.mse_loss(f_recon, f_obs)

def invariance_loss_fn(zy_a, zy_b):
    return F.mse_loss(zy_a, zy_b)

def adversarial_loss_fn(pred_zx, target_zx):
    return F.mse_loss(pred_zx, target_zx)

def run_pair(model, batch, env_key, gamma):
    a = env_key
    env_raw = torch.stack([batch[f'T_{a}'], batch[f'p_{a}'], batch[f'dS_{a}']], dim=1)
    return model(batch[f'f_obs_{a}'], env_raw, batch['Dg'], batch['kappa'], batch[f'T_{a}'], gamma=gamma)

# ==========================================
# TRAINING LOOP
# ==========================================
def train(latent_dim=2):
    print(f"\n{'='*70}\nAPI-VAE Training v4 (Decoupled Adversarial Gradients)\n{'='*70}")
    print(f"Device: {DEVICE} | Latent Dim: {latent_dim}")

    train_ds = CCNDatasetPaired(NC_FILE, split='train')
    val_ds   = CCNDatasetPaired(NC_FILE, split='val')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")

    s_levels = train_ds.s_levels.numpy()
    model = SurfactantAPIVAE(s_levels, device=DEVICE, latent_dim_y=latent_dim, max_delta=MAX_DELTA).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")

    print("\nRunning health check...")
    first_batch = next(iter(train_loader))
    model.health_check(first_batch, DEVICE)

    history = []
    best_val = float('inf')

    for epoch in range(EPOCHS):
        model.train()
        t0 = time.time()
        t_recon = t_kl = t_inv = t_adv = 0.0

        beta = MAX_BETA * min(1.0, (epoch + 1) / WARMUP_BETA)
        lam_inv = LAMBDA_INV * min(1.0, (epoch + 1) / WARMUP_INV)
        adv_prog = max(0.0, (epoch - ADV_DELAY) / max(WARMUP_GAMMA - ADV_DELAY, 1))
        gamma = MAX_GAMMA * min(1.0, adv_prog)

        for batch in train_loader:
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(DEVICE)

            optimizer.zero_grad()
            out_a = run_pair(model, batch, 'a', gamma)
            out_b = run_pair(model, batch, 'b', gamma)

            recon = recon_loss_fn(out_a['f_recon'], batch['f_obs_a']) + \
                    recon_loss_fn(out_b['f_recon'], batch['f_obs_b'])
            kl = (kl_divergence(out_a['mu_y'], out_a['logvar_y']) +
                  kl_divergence(out_b['mu_y'], out_b['logvar_y'])) / 2.0
            inv = invariance_loss_fn(out_a['zy'], out_b['zy'])
            
            Dg_scaled = (batch['Dg'] - 80e-9) / (220e-9 - 80e-9)
            k_scaled = (batch['kappa'] - 0.01) / (1.2 - 0.01)
            zx_target = torch.stack([Dg_scaled, k_scaled], dim=1)
            
            adv = (adversarial_loss_fn(out_a['pred_zx_from_zy'], zx_target) +
                   adversarial_loss_fn(out_b['pred_zx_from_zy'], zx_target)) / 2.0

            loss = LAMBDA_RECON * recon + beta * kl + lam_inv * inv + adv
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            optimizer.step()

            t_recon += recon.item(); t_kl += kl.item(); t_inv += inv.item(); t_adv += adv.item()

        nb = len(train_loader)
        avg_recon, avg_kl, avg_inv, avg_adv = t_recon/nb, t_kl/nb, t_inv/nb, t_adv/nb

        # validation
        model.eval()
        vr = vi = 0.0
        with torch.no_grad():
            for batch in val_loader:
                for k in batch:
                    if isinstance(batch[k], torch.Tensor):
                        batch[k] = batch[k].to(DEVICE)
                oa = run_pair(model, batch, 'a', gamma)
                ob = run_pair(model, batch, 'b', gamma)
                vr += (recon_loss_fn(oa['f_recon'], batch['f_obs_a']) +
                       recon_loss_fn(ob['f_recon'], batch['f_obs_b'])).item()
                vi += invariance_loss_fn(oa['zy'], ob['zy']).item()
        val_recon = vr / (2 * len(val_loader))
        val_inv = vi / len(val_loader)
        scheduler.step(val_recon)

        print(f"Ep {epoch+1:03d} [{time.time()-t0:.1f}s] | "
              f"Recon: {avg_recon:.5f} (val {val_recon:.5f}) | KL: {avg_kl:.3f} | "
              f"Inv: {avg_inv:.5f} (val {val_inv:.5f}) | Adv: {avg_adv:.4f} | "
              f"β {beta:.4f} γ {gamma:.3f} λinv {lam_inv:.2f}")

        history.append(dict(epoch=epoch+1, train_recon=avg_recon, train_kl=avg_kl,
                            train_inv=avg_inv, train_adv=avg_adv, val_recon=val_recon,
                            val_inv=val_inv, beta=beta, gamma=gamma, lambda_inv=lam_inv,
                            lr=optimizer.param_groups[0]['lr']))

        if val_recon < best_val:
            best_val = val_recon
            torch.save(model.state_dict(), str(_PROJECT_ROOT / "models" / f"ccn_apivae_{latent_dim}D_best.pth"))
            print(f"  → best saved (val_recon={best_val:.5f})")

    torch.save(model.state_dict(), str(_PROJECT_ROOT / "models" / f"ccn_apivae_{latent_dim}D_final.pth"))
    pd.DataFrame(history).to_csv(str(_PROJECT_ROOT / "results" / "csv" / f"ccn_apivae_{latent_dim}D_history.csv"), index=False)
    print(f"\nTraining complete. Weights: ccn_apivae_{latent_dim}D_best.pth / ccn_apivae_{latent_dim}D_final.pth")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--latent_dim', type=int, default=2, help='Latent dimension of zy')
    args = parser.parse_args()
    train(latent_dim=args.latent_dim)