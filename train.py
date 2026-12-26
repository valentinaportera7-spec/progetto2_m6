import os
import time
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from models import VAE
from data_pipeline import get_data_loaders
from loss_function import vae_loss

# Configurazione
LATENT_DIM = 128
BATCH_SIZE = 32
EPOCHS = 5
LEARNING_RATE = 0.001

DEVICE = torch.device("cpu")

os.makedirs("results", exist_ok=True)
os.makedirs("checkpoints", exist_ok=True)

# Dataset
train_loader = get_data_loaders(batch_size=BATCH_SIZE)

# Modello
model = VAE(latent_dim=LATENT_DIM).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

history = {
    "total": [],
    "reconstruction": [],
    "kl": []
}

start_time = time.time()

print("Inizio training VAE su Flowers102...")
print("Dispositivo:", DEVICE)

# Training loop
for epoch in range(EPOCHS):

    model.train()

    total_epoch = 0
    recon_epoch = 0
    kl_epoch = 0

    # KL Annealing: aumenta gradualmente il peso KL
    beta = min(1.0, (epoch + 1) / 3)

    for images, _ in train_loader:

        images = images.to(DEVICE)

        optimizer.zero_grad()

        reconstruction, mu, logvar = model(images)

        total_loss, recon_loss, kl_loss = vae_loss(
            reconstruction,
            images,
            mu,
            logvar,
            beta=beta
        )

        total_loss.backward()
        optimizer.step()

        total_epoch += total_loss.item()
        recon_epoch += recon_loss.item()
        kl_epoch += kl_loss.item()

    # Media per immagine
    dataset_size = len(train_loader.dataset)

    total_avg = total_epoch / dataset_size
    recon_avg = recon_epoch / dataset_size
    kl_avg = kl_epoch / dataset_size

    history["total"].append(total_avg)
    history["reconstruction"].append(recon_avg)
    history["kl"].append(kl_avg)

    elapsed = (time.time() - start_time) / 60

    print(
        f"Epoca [{epoch+1}/{EPOCHS}] "
        f"Beta: {beta:.2f} | "
        f"Total: {total_avg:.2f} | "
        f"Recon: {recon_avg:.2f} | "
        f"KL: {kl_avg:.2f} | "
        f"Tempo: {elapsed:.2f} min"
    )

# Salvataggio modello
torch.save(model.state_dict(), "checkpoints/vae_flowers102.pth")

# Grafico delle loss
plt.figure(figsize=(9, 5))

plt.plot(history["total"], label="Total Loss")
plt.plot(history["reconstruction"], label="Reconstruction Loss")
plt.plot(history["kl"], label="KL Divergence")

plt.xlabel("Epoche")
plt.ylabel("Loss per immagine")
plt.title("Training VAE - Flowers102")
plt.legend()
plt.grid()

plt.savefig("results/training_loss.png")
plt.close()

print("\nTraining completato!")
print(f"Tempo totale: {(time.time()-start_time)/60:.2f} minuti")
print("Modello salvato in checkpoints/")
print("Grafico salvato in results/")