"""Tests for breast_cancer/models.py: the Custom CNN, training, and feature extraction."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from breast_cancer.models import CustomCNN, extract_features, train_model

CPU = torch.device("cpu")


def make_loader(n=10, shuffle=False):
    images = torch.randn(n, 1, 28, 28)
    labels = (torch.arange(n) % 2).reshape(-1, 1)  # same (n, 1) shape as medmnist
    return DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=shuffle)


def test_custom_cnn_outputs_64_features_and_2_classes():
    model = CustomCNN()
    x = torch.zeros(4, 1, 28, 28)
    assert nn.Sequential(model.features)(x).flatten(1).shape == (4, 64)
    assert model(x).shape == (4, 2)


def test_extract_features_keeps_label_order_and_uses_eval_mode():
    images = torch.randn(10, 1, 28, 28)
    labels = torch.arange(10).reshape(-1, 1)
    loader = DataLoader(TensorDataset(images, labels), batch_size=4, shuffle=False)
    model = nn.Sequential(CustomCNN().features)
    model.train()

    X, y = extract_features(model, loader, CPU)

    assert X.shape == (10, 64)
    assert y.tolist() == list(range(10))
    assert model.training is False


def test_train_model_updates_only_trainable_parameters():
    torch.manual_seed(0)
    model = CustomCNN()
    for param in model.features.parameters():  # freeze like the ResNet18 setup
        param.requires_grad = False
    frozen_before = [p.clone() for p in model.features.parameters()]
    head_before = model.classifier.weight.clone()

    train_model(model, make_loader(shuffle=True), CPU, epochs=1, lr=0.01, name="test")

    for before, after in zip(frozen_before, model.features.parameters(), strict=True):
        assert torch.equal(before, after)
    assert not torch.equal(head_before, model.classifier.weight)
