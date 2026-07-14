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