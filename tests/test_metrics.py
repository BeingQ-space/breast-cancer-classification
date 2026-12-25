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
# (malignant is the positive class: recall = malignant cases caught)
BASELINE = {"Accuracy": 0.9825, "Recall": 0.9762, "Specificity": 0.9861}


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


def test_all_scores_are_valid_probabilities(metrics):
    for scores in metrics.values():
        for value in scores.values():
            assert 0.0 <= value <= 1.0
