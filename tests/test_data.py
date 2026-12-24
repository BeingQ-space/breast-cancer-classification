"""Tests for breast_cancer/data.py that need no dataset download."""

import torch

from breast_cancer.data import get_device


def test_get_device_returns_a_supported_device():
    assert get_device().type in {"cuda", "mps", "cpu"}
    assert isinstance(get_device(), torch.device)
