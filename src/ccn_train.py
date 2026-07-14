import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import pandas as pd
import time

from ccn_data import CCNDatasetPaired
from ccn_model import SurfactantAPIVAE
from pathlib import Path
_PROJECT_ROOT = Path(__file__).parent.parent

# ==========================================
# CONFIG
# ==========================================
DEVICE        = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NC_FILE       = str(_PROJECT_ROOT / 'data/synthetic' / 'ccn_activation_dataset_v72.nc')

EPOCHS        = 100
BATCH_SIZE    = 128
LEARNING_RATE = 1e-3

LAMBDA_RECON  = 1.0
LAMBDA_INV    = 1.0      
MAX_BETA      = 0.01     
MAX_GAMMA     = 1.0      # FIX: Increased to force Kappa decoupling
MAX_DELTA     = 0.25     

WARMUP_BETA   = 20
ADV_DELAY     = 15
WARMUP_GAMMA  = 30
WARMUP_INV    = 10

MAX_GRAD_NORM = 5.0

# ==========================================
# LOSSES
# ==========================================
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
    # FIX: Pass current gamma to forward logic
    return model(batch[f'f_obs_{a}'], env_raw, batch['Dg'], batch['kappa'], batch[f'T_{a}'], gamma=gamma)

def train():
    print(f"\n{'='*70}\nAPI-VAE Training v4 (Decoupled Adversarial Gradients)\n{'='*70}")
    print(f"Device: {DEVICE}")

    train_ds = CCNDatasetPaired(NC_FILE, split='train')
    val_ds   = CCNDatasetPaired(NC_FILE, split='val')
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    print(f"  Train: {len(train_ds)} | Val: {len(val_ds)}")

    s_levels = train_ds.s_levels.numpy()
    model = SurfactantAPIVAE(s_levels, device=DEVICE, latent_dim_y=2, max_delta=MAX_DELTA).to(DEVICE)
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

            # FIX: Do not multiply adv by gamma here. GRL scales the gradients natively.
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
            torch.save(model.state_dict(), str(_PROJECT_ROOT / 'models' / 'ccn_apivae_ablation_v72_best.pth'))
            print(f"  → best saved (val_recon={best_val:.5f})")

    torch.save(model.state_dict(), str(_PROJECT_ROOT / 'models' / 'ccn_apivae_ablation_v72_final.pth'))
    pd.DataFrame(history).to_csv(str(_PROJECT_ROOT / 'results/csv' / 'ccn_apivae_ablation_v72_history.csv'), index=False)
    print("\nTraining complete. Weights: ccn_apivae_ablation_v72_best.pth / ccn_apivae_ablation_v72_final.pth")

if __name__ == '__main__':
    train()