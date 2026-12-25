"""Tests for breast_cancer/evaluation.py: scaling, results tables, and plots."""

import matplotlib.pyplot as plt
import numpy as np
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

import breast_cancer.evaluation as ev


@pytest.fixture(scope="module")
def data():
    X, y = make_classification(n_samples=200, n_features=6, random_state=0)
    X = X * 50 + 100  # far from mean 0 / std 1, so scaling is visible
    return train_test_split(X, y, test_size=0.25, random_state=0)


@pytest.fixture(scope="module")
def results(data):
    X_tr, X_te, y_tr, y_te = data
    models = {
        "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=20, random_state=42),
    }
    return ev.create_df_result("WISCONSIN", models, X_tr, X_te, y_tr, y_te)


def test_scaling_uses_training_data_only(results):
    lr = results[results["ModelKey"] == "Logistic Regression"].iloc[0]
    assert abs(lr["X_train"].mean()) < 1e-6
    assert abs(lr["X_train"].std() - 1) < 1e-6
    assert abs(lr["X_test"].mean()) > 1e-6  # test data reuses the training statistics


def test_random_forest_gets_raw_values(results, data):
    X_tr = data[0]
    rf = results[results["ModelKey"] == "Random Forest"].iloc[0]
    assert (rf["X_train"] == X_tr).all()


def test_results_table_marks_only_the_selected_model(results, monkeypatch):
    shown = []
    monkeypatch.setattr(ev, "display", shown.append)

    ev.display_results(results, selected=results["Model"].iloc[0])

    table = shown[0]
    assert table["Model"].str.startswith("->").sum() == 1
    assert table["Recall"].tolist() == sorted(table["Recall"], reverse=True)


def test_roc_reference_line_is_the_diagonal(data, monkeypatch):
    X_tr, X_te, y_tr, y_te = data
    model = LogisticRegression(max_iter=5000).fit(X_tr, y_tr)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)  # keep the figure open

    ev.plot_roc(model, X_te, y_te, "test")

    diagonal = [line for line in plt.gca().get_lines() if line.get_linestyle() == "--"]
    assert len(diagonal) == 1
    assert list(diagonal[0].get_xdata()) == [0, 1]
    assert list(diagonal[0].get_ydata()) == [0, 1]


@pytest.mark.parametrize(
    "key", ["Logistic Regression", "Random Forest", "Support Vector Machine"]
)
def test_feature_contribution_plot_for_each_model_type(data, key, monkeypatch):
    X_tr, X_te, y_tr, y_te = data
    model = {
        "Logistic Regression": LogisticRegression(max_iter=5000),
        "Random Forest": RandomForestClassifier(n_estimators=20, random_state=0),
        "Support Vector Machine": SVC(),
    }[key].fit(X_tr, y_tr)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    names = [f"feature {i}" for i in range(X_tr.shape[1])]

    ev.plot_feature_contribution(model, key, names, X_te, y_te)

    bars = plt.gca().patches
    assert len(bars) == X_tr.shape[1]  # fewer than 15 features, so all are shown


def test_malignant_scores_point_toward_malignant(data):
    """Label 0 is malignant: higher scores must mean more likely malignant."""
    X_tr, X_te, y_tr, y_te = data
    for model in [LogisticRegression(max_iter=5000), SVC()]:  # proba / decision
        model.fit(X_tr, y_tr)
        scores = ev.malignant_scores(model, X_te)
        assert roc_auc_score(y_te == ev.MALIGNANT, scores) > 0.5


def test_evaluate_model_reports_malignant_metrics(data, monkeypatch):
    X_tr, X_te, y_tr, y_te = data
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)

    result = ev.evaluate_model(
        "Logistic Regression USING TEST FEATURES",
        LogisticRegression(max_iter=5000),
        X_tr,
        X_te,
        y_tr,
        y_te,
    )

    y_pred = result["ModelObj"].predict(X_te)
    assert result["Recall"] == recall_score(y_te, y_pred, pos_label=ev.MALIGNANT)
    assert result["Specificity"] == recall_score(y_te, y_pred, pos_label=ev.BENIGN)
    for key in ["Precision", "F1", "ROC-AUC", "PR-AUC"]:
        assert 0.0 <= result[key] <= 1.0


def test_precision_recall_baseline_is_malignant_share(data, monkeypatch):
    X_tr, X_te, y_tr, y_te = data
    model = LogisticRegression(max_iter=5000).fit(X_tr, y_tr)
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)

    ev.plot_precision_recall(model, X_te, y_te, "test")

    baseline = [line for line in plt.gca().get_lines() if line.get_linestyle() == "--"]
    assert len(baseline) == 1
    expected = float((y_te == ev.MALIGNANT).mean())
    assert list(baseline[0].get_ydata()) == [expected, expected]


def test_threshold_meets_specificity_floor_with_highest_recall():
    rng = np.random.default_rng(0)
    y = np.array([ev.MALIGNANT] * 40 + [ev.BENIGN] * 60)
    scores = np.where(y == ev.MALIGNANT, rng.normal(1, 1, 100), rng.normal(0, 1, 100))

    threshold = ev.threshold_for_specificity(y, scores, 0.8, recall_tolerance=0)

    def recall_spec(t):
        pred = ev.predict_at_threshold(scores, t)
        return (
            recall_score(y, pred, pos_label=ev.MALIGNANT),
            recall_score(y, pred, pos_label=ev.BENIGN),
        )

    recall, specificity = recall_spec(threshold)
    assert specificity >= 0.8
    # no other cutoff meets the floor with higher recall
    for t in np.unique(scores):
        r, s = recall_spec(t)
        if s >= 0.8:
            assert r <= recall


def test_predict_at_threshold_calls_high_scores_malignant():
    pred = ev.predict_at_threshold(np.array([0.2, 0.5, 0.9]), 0.5)
    assert pred.tolist() == [ev.BENIGN, ev.MALIGNANT, ev.MALIGNANT]


def test_cross_validate_reports_every_fold(data):
    X_tr, _, y_tr, _ = data
    result = ev.cross_validate(
        LogisticRegression(max_iter=5000), X_tr, y_tr, 0.8, n_folds=5, seed=0
    )
    assert len(result["Fold Recall"]) == 5
    assert 0.0 <= result["Recall"] <= 1.0
    assert 0.0 <= result["Specificity"] <= 1.0


def test_tied_models_go_to_the_simplest():
    # Random Forest leads by less than the fold-to-fold variation: tied
    samples = {
        "Logistic Regression": [0.90, 1.00, 0.95, 0.90, 1.00],
        "Random Forest": [1.00, 0.95, 1.00, 0.95, 1.00],
    }
    choice = ev.choose_simplest_within_noise(samples)
    assert choice["leader"] == "Random Forest"
    assert choice["chosen"] == "Logistic Regression"


def test_clear_winner_is_chosen_even_if_not_simplest():
    samples = {
        "Logistic Regression": [0.50, 0.55, 0.52, 0.50, 0.53],
        "Random Forest": [0.95, 0.97, 0.96, 0.95, 0.98],
    }
    assert ev.choose_simplest_within_noise(samples)["chosen"] == "Random Forest"


def test_bootstrap_keeps_class_counts():
    y = np.array([ev.MALIGNANT] * 21 + [ev.BENIGN] * 57)
    for idx in ev.stratified_bootstrap_indices(y, n_boot=20, seed=0):
        assert (y[idx] == ev.MALIGNANT).sum() == 21
        assert len(idx) == len(y)


def test_evaluate_model_uses_the_given_threshold(data, monkeypatch):
    X_tr, X_te, y_tr, y_te = data
    monkeypatch.setattr(plt, "show", lambda *a, **k: None)
    model = LogisticRegression(max_iter=5000)

    result = ev.evaluate_model(
        "LR USING TEST FEATURES", model, X_tr, X_te, y_tr, y_te, 0.0
    )

    # every case scores at least 0, so all are called malignant
    assert result["Recall"] == 1.0
    assert result["Specificity"] == 0.0
    assert result["Threshold"] == 0.0


def test_recall_tolerance_trades_one_case_for_specificity():
    # 4 malignant and 6 benign cases: catching the last malignant case (score 0.3)
    # would also flag a benign case (score 0.35)
    y = np.array([ev.MALIGNANT] * 4 + [ev.BENIGN] * 6)
    scores = np.array([0.9, 0.8, 0.7, 0.3, 0.35, 0.2, 0.1, 0.1, 0.05, 0.0])

    strict = ev.threshold_for_specificity(y, scores, 0.8, recall_tolerance=0)
    tolerant = ev.threshold_for_specificity(y, scores, 0.8, recall_tolerance=1)

    assert strict == 0.3  # all 4 caught, 1 false alarm
    assert tolerant == 0.7  # 3 of 4 caught, no false alarms
