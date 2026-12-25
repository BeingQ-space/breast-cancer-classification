# %% [markdown]
# # Breast Cancer Feature Extraction
# **Dataset:** BreastMNIST Data Set

# %% [markdown]
# ## Implementation of Feature Extraction Using Custom CNN & Fine-tuned ResNet18 Models

# %% tags=["parameters"]
# Parameters (CI overrides these with papermill)
EPOCHS = 15
SEED = 42

# %% [markdown]
# ### 1. Import Relevant Libraries, Modules, Models, & Dataset

# %%
# Import
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models

from breast_cancer.data import get_device, load_medmnist
from breast_cancer.models import CustomCNN, extract_features, train_model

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


# show warnings without their file path (keeps local folder names out of the outputs)
def _short_warning(message, category, *args, **kwargs):
    return f"{category.__name__}: {message}\n"


warnings.formatwarning = _short_warning

# %% [markdown]
# ### 2. Select the Appropriate Device

# %%
device = get_device()
print(device)

# %% [markdown]
# ### 3. The Custom CNN Model & Additional Functions
# The model and helper functions live in the `breast_cancer` package (`src/breast_cancer/`) for reusability and testability:
# - `models.py`: `CustomCNN`, `train_model` (training loop for both networks), `extract_features`
# - `data.py`: `load_medmnist` (data loaders), `get_device`

# %% [markdown]
# ### 4. Load and Process Data Through Pipelines

# %%
# load data
train_loader, train_eval_loader, val_loader, test_loader = load_medmnist()
print("BreastMNIST size = ", len(train_loader.dataset))
print("Train batches = ", len(train_loader))

# CustomCNN pipeline
## train CustomCNN & extract features
cnn = CustomCNN().to(device)
cnn = train_model(cnn, train_loader, device, EPOCHS, lr=0.001, name="CNN")
cnn_features_model = nn.Sequential(
    cnn.features
)  # remove classifiers, preserve features
X_train_cnn, y_train = extract_features(cnn_features_model, train_eval_loader, device)
X_test_cnn, y_test = extract_features(cnn_features_model, test_loader, device)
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
resnet = train_model(
    resnet, train_loader, device, EPOCHS, lr=0.0005, weight_decay=1e-4, name="ResNet18"
)
resnet_features_model = nn.Sequential(
    *list(resnet.children())[:-1]
)  # remove classifiers, preserve features to extract them
X_train_resnet, y_train_resnet = extract_features(
    resnet_features_model, train_eval_loader, device
)
assert (y_train == y_train_resnet).all(), (
    "Label order mismatch between CNN and ResNet features"
)
X_test_resnet, _ = extract_features(resnet_features_model, test_loader, device)

# validation features (extracted last for earlier steps to use the same random numbers)
X_val_cnn, y_val = extract_features(cnn_features_model, val_loader, device)
X_val_resnet, y_val_resnet = extract_features(resnet_features_model, val_loader, device)
assert (y_val == y_val_resnet).all(), "Validation label order mismatch"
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
np.save(DATABASE_DIR / "cnn_features_val.npy", X_val_cnn)
np.save(DATABASE_DIR / "resnet_features_val.npy", X_val_resnet)
np.save(DATABASE_DIR / "y_val.npy", y_val)
