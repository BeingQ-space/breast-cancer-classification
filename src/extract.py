# %% [markdown]
# ---
# title: "Breast Cancer Feature-Extraction"
#
# dataset: "BreastMNIST Data Set"
# format: html
# ---

# %% [markdown]
# # Implementation of Feature Extraction Using Custom CNN & Fine-tuned ResNet18 Models

# %% tags=["parameters"]
# Parameters (CI overrides these with papermill)
EPOCHS = 15
SEED = 42

# %% [markdown]
# ## 1. Import Relevant Libraries, Modules, Models, & Dataset

# %%
# Import
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
from medmnist import BreastMNIST
from torch.utils.data import DataLoader
from torchvision import transforms

# reproducibility
torch.manual_seed(SEED)

# project folders (found by searching upward for pyproject.toml)
ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists()
)
DATABASE_DIR = ROOT / "database"
MODELS_DIR = ROOT / "models"
DATABASE_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

# %% [markdown]
# ## 2. Select the Appropriate Device (for Apple laptops)

# %%
device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)
print(device)


# %% [markdown]
# ## 3. The Custom CNN Model & Additional Functions

# %%
# CLASS 1
class CustomCNN(nn.Module):
    """
    Simple Convolutional Neural Network for binary medical image classification.
    Used for both classification and feature extraction (need to remove classification head).
    """

    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),  # preserve spatial size
            nn.ReLU(),  # activation function
            nn.MaxPool2d(2),  # downsample by factor of 2
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),  # fixed-size embedding output
        )

        self.classifier = nn.Linear(64, 2)  # classification head (only for training)

    def forward(self, x):
        x = self.features(x)  # extract deep spatial features
        x = x.view(x.size(0), -1)  # flatten feature map into vector
        x = self.classifier(x)  # classification layer

        return x


# Useful Function/s
# FUNCTION 1
def train_cnn(model, train_loader, epochs=9):
    """Trains the CustomCNN model using supervised learning (BreastMNIST dataset)."""

    model.to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()  # loss function

    print("\nTraining CNN...")
    start = time.time()
    for e in range(epochs):
        correct = 0
        total = 0
        total_loss = 0

        model.train()
        for images, labels in train_loader:
            # data to GPU
            images = images.to(device)
            labels = labels.squeeze(1).long().to(device)

            optimizer.zero_grad()

            # forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # backward propagation
            loss.backward()
            optimizer.step()

            # predict + accumulate metrics
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()

        # current epoch metrics
        acc = correct / total
        avg_loss = total_loss / len(train_loader)
        print(
            f"Epoch [{e + 1}/{epochs}] -> Loss = {avg_loss:.4f}, Accuracy = {acc:.4f}"
        )

    end = time.time()
    print("CNN Training Time = ", end - start)

    return model


# FUNCTION 2
def train_resnet(model, train_loader, epochs=9):
    """
    Fine-tunes a ResNet18 model for binary classification via Transfer Learning.
    Only certain layers are trainable (if requires_grad=True).
    """

    model.to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=0.0005,
        weight_decay=1e-4,
    )
    criterion = nn.CrossEntropyLoss()

    print("\nTraining ResNet18...")
    start = time.time()
    for e in range(epochs):
        correct = 0
        total = 0
        total_loss = 0

        model.train()
        for images, labels in train_loader:
            # data to GPU
            images = images.to(device)
            labels = labels.squeeze(1).long().to(device)

            optimizer.zero_grad()

            # forward pass
            outputs = model(images)
            loss = criterion(outputs, labels)

            # backward propagation
            loss.backward()
            optimizer.step()

            # predict + accumulate metrics
            preds = torch.argmax(outputs, dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            total_loss += loss.item()

        # current epoch metrics
        acc = correct / total
        avg_loss = total_loss / len(train_loader)
        print(
            f"Epoch [{e + 1}/{epochs}] -> Loss = {avg_loss:.4f}, Accuracy = {acc:.4f}"
        )

    end = time.time()
    print("ResNet18 Training Time = ", end - start)

    return model


# FUNCTION 3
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

    # training + test splits
    train_dataset = BreastMNIST(split="train", transform=transform, download=True)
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
    test_loader = DataLoader(test_dataset, batch_size=64, shuffle=False)

    return train_loader, train_eval_loader, test_loader


# FUNCTION 4
def extract_features(model, loader):
    """
    Extracts features using a specified "feature-extractor" model (not classifier) and train/test loader.
    """

    features = []
    labels = []

    model.eval()  # use stored statistics (BatchNorm)``
    with torch.no_grad():
        for images, targets in loader:
            # move to GPU
            images = images.to(device)

            # forward pass
            output = model(images)
            output = torch.flatten(output, 1)  # flatten feature map into vector

            # accumulate features + labels
            features.append(output.cpu().numpy())
            labels.append(targets.numpy())

    # combine batches + flatten
    X = np.concatenate(features)
    y = np.concatenate(labels)
    y = y.ravel()  # 2D to 1D: shape format -> (value, 1) to (value,)

    return X, y


# %% [markdown]
# ## 4. Load and Process Data Through Pipelines

# %%
# load data
train_loader, train_eval_loader, test_loader = load_medmnist()
print("BreastMNIST size = ", len(train_loader.dataset))
print("Train batches = ", len(train_loader))

# CustomCNN pipeline
## train CustomCNN & extract features
cnn = CustomCNN().to(device)
cnn = train_cnn(cnn, train_loader, EPOCHS)
cnn_features_model = nn.Sequential(
    cnn.features
)  # remove classifiers, preserve features
X_train_cnn, y_train = extract_features(cnn_features_model, train_eval_loader)
X_test_cnn, y_test = extract_features(cnn_features_model, test_loader)
print("Custom CNN feature shape = ", X_train_cnn.shape)

# ResNet18 pipeline
## load pretrained network + prepare
resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
resnet.conv1 = nn.Conv2d(
    1, 64, kernel_size=3, stride=1, padding=1, bias=False
)  # modify layer for grayscale
resnet.maxpool = nn.Identity()  # remove maxpool
num_features = resnet.fc.in_features  # to replace classifier for binary output
resnet.fc = nn.Linear(num_features, 2)

## fine-tune
for param in resnet.parameters():  # freeze entire network first
    param.requires_grad = False
for param in (
    resnet.conv1.parameters()
):  # unfreeze new input layer (to avoid mismatch error cause of grayscale)
    param.requires_grad = True
for param in resnet.layer4.parameters():  # unfreeze last block (for domain adaptation)
    param.requires_grad = True
for param in resnet.fc.parameters():  # unfreeze classifier head
    param.requires_grad = True

## train ResNet18 & extract features
resnet.to(device)
resnet = train_resnet(resnet, train_loader, EPOCHS)
resnet_features_model = nn.Sequential(
    *list(resnet.children())[:-1]
)  # remove classifiers, preserve features to extract them
X_train_resnet, y_train_resnet = extract_features(
    resnet_features_model, train_eval_loader
)
assert (y_train == y_train_resnet).all(), (
    "Label order mismatch between CNN and ResNet features"
)
X_test_resnet, _ = extract_features(resnet_features_model, test_loader)
print("ResNet18 feature shape = ", X_train_resnet.shape)

# save models
torch.save(cnn.state_dict(), MODELS_DIR / "trained_cnn.pth")
torch.save(resnet.state_dict(), MODELS_DIR / "trained_resnet.pth")

# save data
np.save(DATABASE_DIR / "cnn_features_train.npy", X_train_cnn)
np.save(DATABASE_DIR / "cnn_features_test.npy", X_test_cnn)
np.save(DATABASE_DIR / "resnet_features_train.npy", X_train_resnet)
np.save(DATABASE_DIR / "resnet_features_test.npy", X_test_resnet)
np.save(DATABASE_DIR / "y_train.npy", y_train)
np.save(DATABASE_DIR / "y_test.npy", y_test)
