import torch
from models import VAE
from loss_function import vae_loss

model = VAE(latent_dim=128)

x = torch.rand(4, 3, 64, 64)

reconstruction, mu, logvar = model(x)

total, recon, kl = vae_loss(
    reconstruction,
    x,
    mu,
    logvar,
    beta=1.0
)

print("Total Loss:", total.item())
print("Reconstruction Loss:", recon.item())
print("KL Loss:", kl.item())

assert torch.isfinite(total)
assert torch.isfinite(recon)
assert torch.isfinite(kl)

print("Test Loss superato!")