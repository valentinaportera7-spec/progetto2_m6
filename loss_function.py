import torch.nn.functional as F

def vae_loss(reconstruction, original, mu, logvar, beta=1.0):
    reconstruction_loss = F.mse_loss(
        reconstruction, original, reduction="sum"
    )

    kl_loss = -0.5 * (
        1 + logvar - mu.pow(2) - logvar.exp()
    ).sum()

    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss, reconstruction_loss, kl_loss