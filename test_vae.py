
import torch
from models import VAE

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = VAE(latent_dim=128).to(device)

# Immagini di prova
x = torch.rand(4, 3, 64, 64).to(device)

# Forward
reconstruction, mu, logvar = model(x)

print("Input:", x.shape)
print("Ricostruzione:", reconstruction.shape)
print("Mu:", mu.shape)
print("Logvar:", logvar.shape)

print("Min ricostruzione:", reconstruction.min().item())
print("Max ricostruzione:", reconstruction.max().item())

assert reconstruction.shape == x.shape
assert mu.shape == (4, 128)
assert logvar.shape == (4, 128)

print("Test VAE superato!")
