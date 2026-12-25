"""Quality gate: checks results/metrics.json written by notebooks/classify.ipynb.

Skipped when the file does not exist (for example, before the notebooks have run).
"""

import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

METRICS = ROOT / "results" / "metrics.json"
WISCONSIN_LR = "Logistic Regression USING WISCONSIN FEATURES"

# the Wisconsin results are deterministic, so they must not fall below these
# (malignant is the positive class, scores at the cross-validated threshold)
BASELINE = {"Accuracy": 0.9386, "Recall": 0.9762, "Specificity": 0.9167}
SCORES = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "ROC-AUC", "PR-AUC"]


@pytest.fixture(scope="module")
def metrics():
    if not METRICS.exists():
        pytest.skip("results/metrics.json not found; run the notebooks first")
    return json.loads(METRICS.read_text())


def test_all_five_pipelines_reported(metrics):
    assert len(metrics) == 5


@pytest.mark.parametrize("name", list(BASELINE))
def test_wisconsin_logistic_regression_meets_baseline(metrics, name):
    assert metrics[WISCONSIN_LR][name] >= BASELINE[name]


def test_one_selected_model_per_dataset(metrics):
    selected_w = [n for n, m in metrics.items() if "WISCONSIN" in n and m["Selected"]]
    selected_dnn = [
        n for n, m in metrics.items() if "WISCONSIN" not in n and m["Selected"]
    ]
    assert len(selected_w) == 1
    assert len(selected_dnn) == 1


def test_all_scores_are_valid_probabilities(metrics):
    for scores in metrics.values():
        for name in SCORES:
            assert 0.0 <= scores[name] <= 1.0
