"""Tests for breast_cancer/evaluation.py: scaling, results tables, and plots."""

import matplotlib.pyplot as plt
import pandas as pd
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


def test_results_table_marks_exactly_one_best_row(results, monkeypatch):
    shown = []
    monkeypatch.setattr(ev, "display", shown.append)

    ev.display_results(pd.concat([results, results], ignore_index=True))

    table = shown[0]
    assert table["Model"].str.startswith("->").sum() == 1
    assert table["F1"].tolist() == sorted(table["F1"], reverse=True)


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
