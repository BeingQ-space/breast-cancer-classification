"""Image models: the Custom CNN, training, and feature extraction."""

import time

import numpy as np
import torch
import torch.nn as nn


# TOTAL CLASSES CREATED: 1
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


# TOTAL FUNCTIONS DEFINED: 2
# FUNCTION 1
def train_model(
    model, train_loader, device, epochs, lr, weight_decay=0.0, name="model"
):
    """
    Trains a model for binary classification using supervised learning.
    Only parameters with requires_grad=True are updated, so the same function
    trains the Custom CNN from scratch and fine-tunes ResNet18 via transfer learning.
    """

    model.to(device)

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=lr,
        weight_decay=weight_decay,
    )
    criterion = nn.CrossEntropyLoss()  # loss function

    print(f"\nTraining {name}...")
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
    print(f"{name} Training Time = ", end - start)

    return model


# FUNCTION 2
def extract_features(model, loader, device):
    """
    Extracts features using a specified "feature-extractor" model (not classifier)
    and train/test loader.
    """

    features = []
    labels = []

    model.eval()  # use stored statistics (BatchNorm)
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
