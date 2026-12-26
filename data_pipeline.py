
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


# CONFIGURAZIONE
DATA_DIR = "./data"
IMAGE_SIZE = 64
BATCH_SIZE = 16
NUM_WORKERS = 0  # Compatibilità con Windows


def get_data_loaders(batch_size=BATCH_SIZE):
    """
    Carica Flowers102 e prepara il DataLoader.
    """

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor()
    ])

    train_dataset = datasets.Flowers102(
        root=DATA_DIR,
        split="train",
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader


if __name__ == "__main__":
    loader = get_data_loaders()

    print("Dataset Flowers102 caricato correttamente!")
    print("Numero immagini:", len(loader.dataset))

    images, labels = next(iter(loader))

    print("Dimensione batch:", images.shape)
    print("Dimensione etichette:", labels.shape)
    print("Valore minimo:", images.min().item())
    print("Valore massimo:", images.max().item())
