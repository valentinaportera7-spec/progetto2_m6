import os
import torch
import matplotlib.pyplot as plt

from models import VAE
from data_pipeline import get_data_loaders

LATENT_DIM = 128
DEVICE = torch.device("cpu")

os.makedirs("results", exist_ok=True)

# Caricamento dataset
loader = get_data_loaders(batch_size=8)

# Caricamento modello
model = VAE(latent_dim=LATENT_DIM).to(DEVICE)
model.load_state_dict(
    torch.load(
        "checkpoints/vae_flowers102.pth",
        map_location=DEVICE,
        weights_only=True
    )
)
model.eval()

# Recupero immagini
images, _ = next(iter(loader))
images = images.to(DEVICE)

# Ricostruzioni
with torch.no_grad():
    reconstruction, mu, logvar = model(images)

# 1. Originali e ricostruzioni
fig, axes = plt.subplots(2, 8, figsize=(16, 5))

for i in range(8):
    axes[0, i].imshow(images[i].permute(1, 2, 0))
    axes[0, i].axis("off")

    axes[1, i].imshow(reconstruction[i].permute(1, 2, 0))
    axes[1, i].axis("off")

axes[0, 0].set_ylabel("Originali")
axes[1, 0].set_ylabel("Ricostruzioni")

plt.suptitle("VAE - Flowers102: Originali e Ricostruzioni")
plt.tight_layout()
plt.savefig("results/reconstructions.png")
plt.close()

# 2. Generazione di nuovi fiori
with torch.no_grad():
    z = torch.randn(8, LATENT_DIM).to(DEVICE)
    generated = model.decode(z)

fig, axes = plt.subplots(2, 4, figsize=(10, 5))

for i, ax in enumerate(axes.flat):
    ax.imshow(generated[i].permute(1, 2, 0))
    ax.axis("off")

plt.suptitle("Flowers102 - Nuove immagini generate")
plt.tight_layout()
plt.savefig("results/generated_flowers.png")
plt.close()

# 3. Interpolazione tra due fiori
with torch.no_grad():
    z1 = mu[0]
    z2 = mu[1]

    alphas = torch.linspace(0, 1, 8).to(DEVICE)
    interpolated = torch.stack([
        (1 - alpha) * z1 + alpha * z2
        for alpha in alphas
    ])

    interpolated_images = model.decode(interpolated)

fig, axes = plt.subplots(1, 8, figsize=(16, 3))

for i, ax in enumerate(axes):
    ax.imshow(interpolated_images[i].permute(1, 2, 0))
    ax.axis("off")

plt.suptitle("Interpolazione nello spazio latente")
plt.tight_layout()
plt.savefig("results/interpolation.png")
plt.close()

print("Visualizzazioni completate!")
print("File salvati nella cartella results/")