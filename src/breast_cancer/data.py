"""Loading the BreastMNIST image dataset and choosing a device."""

import torch
from medmnist import BreastMNIST
from torch.utils.data import DataLoader
from torchvision import transforms


# TOTAL FUNCTIONS DEFINED: 2
# FUNCTION 1
def get_device():
    """Selects the fastest available device: CUDA (NVIDIA), MPS (Apple), or CPU."""

    return torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )


# FUNCTION 2
def load_medmnist():
    """
    Loads the BreastMNIST dataset from MedMNIST.
    Per image format:
        - 28 x 28 pixels
        - Grayscale (single-channel)
        - 784 pixels
    Data modifications:
        - Tensor conversion
        - Normalization: [-1, 1] range
    """

    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(mean=[0.5], std=[0.5])]
    )

    # training + validation + test splits
    train_dataset = BreastMNIST(split="train", transform=transform, download=True)
    val_dataset = BreastMNIST(split="val", transform=transform, download=True)
    test_dataset = BreastMNIST(split="test", transform=transform, download=True)

    # batch loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=True,  # for training
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=64,
        shuffle=False,  # for feature extraction
    )
    val_loader = DataLoader(val_dataset, batch_size=64, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    return train_loader, train_eval_loader, val_loader, test_loader
