"""Training, evaluating, and explaining the classical models."""

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from IPython.display import display
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# label values in both datasets (Wisconsin and BreastMNIST)
MALIGNANT = 0
BENIGN = 1
LABEL_NAMES = ["malignant", "benign"]

# simplest first: used to break ties between models that are not clearly different
SIMPLICITY_ORDER = [
    "Logistic Regression",
    "Support Vector Machine",
    "Random Forest",
    "CustomCNN",
    "ResNet18",
]


# TOTAL FUNCTIONS DEFINED: 18
# FUNCTION 1
def plot_pca(X, y, title):
    """Performs Principal Component Analysis (PCA) and plots it in 2D."""

    # perform pca
    pca = PCA(n_components=2)  # reduce dimensionality
    X_pca = pca.fit_transform(X)

    # plot
    plt.figure(figsize=(6, 5))
    plt.scatter(
        X_pca[:, 0], X_pca[:, 1], c=y, cmap="coolwarm", alpha=0.6
    )  # scatter plot
    plt.title(title)
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.show()


# FUNCTION 2
def malignant_scores(model, X):
    """
    Returns one score per sample where a higher score means more likely malignant.
    Uses probabilities when the model has them, otherwise its decision function.
    """

    classes = list(model.classes_)
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, classes.index(MALIGNANT)]
    if hasattr(model, "decision_function"):
        # decision_function is positive for classes_[1]
        scores = model.decision_function(X)
        return scores if classes[1] == MALIGNANT else -scores
    raise TypeError(f"{type(model).__name__} has no predict_proba or decision_function")


# FUNCTION 3
def predict_at_threshold(scores, threshold):
    """Calls a case malignant when its malignant score is at or above the threshold."""

    return np.where(np.asarray(scores) >= threshold, MALIGNANT, BENIGN)


# FUNCTION 4
def threshold_for_specificity(y, scores, min_specificity, recall_tolerance=1):
    """
    Returns a decision threshold whose specificity is at least min_specificity.
    It aims for the highest recall, but gives up to recall_tolerance malignant cases
    of recall for a more specific threshold: among the thresholds within that many
    cases of the best recall, the most specific one wins (0 = always highest recall).
    """

    fpr, tpr, thresholds = roc_curve(y == MALIGNANT, scores, drop_intermediate=False)
    feasible = (1 - fpr) >= min_specificity - 1e-12
    fpr, tpr, thresholds = fpr[feasible], tpr[feasible], thresholds[feasible]
    n_malignant = int(np.sum(y == MALIGNANT))
    good_enough = tpr >= tpr.max() - recall_tolerance / n_malignant - 1e-12
    # among good-enough points: most specific first, then highest recall
    best = np.lexsort((-tpr[good_enough], fpr[good_enough]))[0]
    return float(thresholds[good_enough][best])


# FUNCTION 5
def plot_roc(model, X, y, title):
    """
    Generates Receiver Operating Characteristic (ROC) curve, with malignant as the
    positive class. Supports models using either probability outputs or decision
    functions.
    """

    # compute the curve
    y_score = malignant_scores(model, X)
    fpr, tpr, _ = roc_curve(y, y_score, pos_label=MALIGNANT)
    roc_auc = roc_auc_score(y == MALIGNANT, y_score)

    # plot
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.title(title)
    plt.xlabel("False Positive Rate (1 - specificity)")
    plt.ylabel("True Positive Rate (recall)")
    plt.legend()
    plt.show()


# FUNCTION 6
def plot_precision_recall(model, X, y, title):
    """
    Generates the precision-recall curve for the malignant class.
    The dashed line is the share of malignant cases (what random guessing achieves).
    """

    # compute the curve
    y_score = malignant_scores(model, X)
    precision, recall, _ = precision_recall_curve(y, y_score, pos_label=MALIGNANT)
    pr_auc = average_precision_score(y == MALIGNANT, y_score)
    prevalence = float(np.mean(y == MALIGNANT))

    # plot
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, label=f"PR-AUC = {pr_auc:.3f}")
    plt.plot([0, 1], [prevalence, prevalence], "--", color="gray")
    plt.title(title)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.ylim(0, 1.05)
    plt.legend()
    plt.show()


# FUNCTION 7
def evaluate_model(model_name, model, X_train, X_test, y_train, y_test, threshold=None):
    """
    Trains and evaluates the loaded model on a provided dataset.
    With a threshold, cases scoring at or above it are called malignant;
    without one, the model's default prediction (0.5 probability) is used.
    """

    # train model and time it
    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()
    train_time = end - start

    # generate predictions
    y_score = malignant_scores(model, X_test)
    if threshold is None:
        y_pred = model.predict(X_test)
    else:
        y_pred = predict_at_threshold(y_score, threshold)

    # compute scores (malignant is the positive class)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=MALIGNANT, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=MALIGNANT)  # sensitivity
    spec = recall_score(y_test, y_pred, pos_label=BENIGN)  # specificity
    f1 = f1_score(y_test, y_pred, pos_label=MALIGNANT, zero_division=0)
    roc_auc = roc_auc_score(y_test == MALIGNANT, y_score)
    pr_auc = average_precision_score(y_test == MALIGNANT, y_score)

    # print results
    ## model name
    print(f"\n ######### {model_name} #########")
    print("Model Type:", type(model))

    ## training time
    print(f"(Training Time = {train_time:.3f}s)")
    if threshold is not None:
        print(f"(Decision threshold = {threshold:.4f})")

    ## general results
    print("\n### Scores (malignant = positive class) ###")
    print(f"Accuracy    = {acc:.4f}")
    print(f"Precision   = {prec:.4f}")
    print(f"Recall      = {rec:.4f}")
    print(f"Specificity = {spec:.4f}")
    print(f"F1          = {f1:.4f}")
    print(f"ROC-AUC     = {roc_auc:.4f}")
    print(f"PR-AUC      = {pr_auc:.4f}")

    ## classification report
    print("\n### Classification Report ###")
    print(
        classification_report(y_test, y_pred, target_names=LABEL_NAMES, zero_division=0)
    )

    ## confusion matrix + its plot
    print("\n### Confusion Matrix ###")
    ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, labels=[MALIGNANT, BENIGN], display_labels=LABEL_NAMES
    )
    plt.title(f"CM - {model_name}")
    plt.show()

    ## pca plot
    print("\n### Principal Component Analysis (PCA) Plot ###")
    plot_pca(X_test, y_test, f"PCA - {model_name}")

    ## roc curve
    print("\n### Receiver Operating Characteristic (ROC) Curve ###")
    plot_roc(model, X_test, y_test, model_name)

    ## precision-recall curve
    print("\n### Precision-Recall Curve ###")
    plot_precision_recall(model, X_test, y_test, model_name)

    return {
        "Model": model_name,
        "ModelKey": model_name.split(" USING ")[0],
        "ModelObj": model,
        "Threshold": np.nan if threshold is None else threshold,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "Specificity": spec,
        "F1": f1,
        "ROC-AUC": roc_auc,
        "PR-AUC": pr_auc,
        "Train Time": train_time,
        "X_train": X_train,
        "X_test": X_test,
    }


# FUNCTION 8
def create_df_result(
    dataset_name, models, X_train, X_test, y_train, y_test, thresholds=None
):
    """
    Evaluates multiple models on a provided dataset and displays the results in a table.
    Applies feature scaling when required. thresholds maps model names to their
    decision thresholds (models without one use the default prediction).
    """

    thresholds = thresholds or {}

    # (preprocess) feature scaling (to transform numerical features into common, comparable range)
    # used for Logistic Regression & SVM
    # (a new scaler per call, fitted on the training data only)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # get model evaluation results (using specified dataset name)
    results = []
    for model_name, model in models.items():
        model = clone(model)  # avoids overwriting trained state

        # decide scaling based on model
        if model_name == "Random Forest":
            X_tr, X_te = X_train, X_test
        else:
            X_tr, X_te = X_train_scaled, X_test_scaled

        # evaluate and get results
        results.append(
            evaluate_model(
                f"{model_name} USING {dataset_name} FEATURES",
                model,
                X_tr,
                X_te,
                y_train,
                y_test,
                threshold=thresholds.get(model_name),
            )
        )

    return pd.DataFrame(results)


# FUNCTION 9
def display_results(df, selected=None):
    """
    Formats and displays evaluation results as a table.
    Removes unrequired columns, sorts by recall, rounds values, and marks the
    selected model (chosen without the test set) with arrows.
    """

    # remove unrequired columns + sort
    df_clean = (
        df.drop(columns=["ModelObj", "X_train", "X_test"], errors="ignore")
        .sort_values(by="Recall", ascending=False)
        .copy()
    )

    # round values
    numeric_cols = [
        "Threshold",
        "Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1",
        "ROC-AUC",
        "PR-AUC",
        "Train Time",
    ]
    numeric_cols = [c for c in numeric_cols if c in df_clean.columns]
    df_clean[numeric_cols] = df_clean[numeric_cols].astype(float).round(4)

    # indicate the selected model using arrows
    if selected is not None:
        mask = df_clean["Model"] == selected
        df_clean.loc[mask, "Model"] = "-> " + df_clean.loc[mask, "Model"] + " <-"

    display(df_clean)


# FUNCTION 10
def display_selection(table):
    """Displays a model selection table (cross-validation or validation results)."""

    df_clean = table.copy()
    numeric_cols = df_clean.select_dtypes(include="number").columns
    df_clean[numeric_cols] = df_clean[numeric_cols].round(4)
    display(df_clean)


# FUNCTION 11
def plot_feature_contribution(
    best_model, best_model_key, feature_names, X_test, y_test
):
    """
    Plots the most important features for the best (classical) model using the Wisconsin dataset.
    Plotting method is automatically selected based on the model type.
    Reference below for plotting method for:
        - Logistic Regression : Coefficients
        - Random Forest       : Feature Importance
        - SVM                 : Permutation Importance
    """

    # automate method selection
    if best_model_key == "Logistic Regression":
        importance = best_model.coef_[0]
        title = "Feature Contribution for Logistic Regression"

    elif best_model_key == "Random Forest":
        importance = best_model.feature_importances_
        title = "Feature Contribution for Random Forest"

    elif best_model_key == "Support Vector Machine":
        result = permutation_importance(
            best_model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1
        )
        importance = result.importances_mean
        title = "Feature Contribution for Support Vector Machine"

    else:
        print(
            "Feature contribution method not supported for this model type", best_model
        )
        return

    # sort features
    indices = np.argsort(np.abs(importance))[::-1]
    sorted_features = np.array(feature_names)[indices]
    sorted_contribution = importance[indices]

    # plot
    plt.figure(figsize=(10, 6))
    plt.barh(sorted_features[:15], sorted_contribution[:15])
    plt.gca().invert_yaxis()
    plt.title(title)
    plt.xlabel("Contribution Score")
    plt.ylabel("Feature")
    plt.show()


# FUNCTION 12
def plot_shap_feature_contribution(best_dnn, X_train, X_test):
    """
    Computes and plots SHAP analysis on the best (deep neural network) model.
    For efficiency, lightweight sampling strategy is used.
    """
    background = X_train[:50]
    sample = X_test[:50]
    explainer = shap.Explainer(best_dnn, background)
    shap_values = explainer(sample)
    shap.summary_plot(shap_values, sample, show=True)


# FUNCTION 13
def cross_validate(
    model, X, y, min_specificity, n_folds=5, seed=42, scale=True, recall_tolerance=1
):
    """
    Cross-validates one model on training data only.
    Every case gets an out-of-fold malignant score (the scaler is fitted inside each
    fold), the threshold is chosen from those scores, and recall and specificity at
    that threshold are reported per fold.
    """

    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = np.zeros(len(y))
    fold_of = np.zeros(len(y), dtype=int)
    for k, (tr, va) in enumerate(folds.split(X, y)):
        estimator = (
            make_pipeline(StandardScaler(), clone(model)) if scale else clone(model)
        )
        estimator.fit(X[tr], y[tr])
        scores[va] = malignant_scores(estimator, X[va])
        fold_of[va] = k

    threshold = threshold_for_specificity(y, scores, min_specificity, recall_tolerance)
    y_pred = predict_at_threshold(scores, threshold)
    fold_recall = [
        recall_score(y[fold_of == k], y_pred[fold_of == k], pos_label=MALIGNANT)
        for k in range(n_folds)
    ]
    fold_specificity = [
        recall_score(y[fold_of == k], y_pred[fold_of == k], pos_label=BENIGN)
        for k in range(n_folds)
    ]

    return {
        "Threshold": threshold,
        "Recall": float(np.mean(fold_recall)),
        "Recall SD": float(np.std(fold_recall, ddof=1)),
        "Specificity": float(np.mean(fold_specificity)),
        "Specificity SD": float(np.std(fold_specificity, ddof=1)),
        "ROC-AUC": roc_auc_score(y == MALIGNANT, scores),
        "PR-AUC": average_precision_score(y == MALIGNANT, scores),
        "Fold Recall": [round(r, 4) for r in fold_recall],
    }


# FUNCTION 14
def stratified_bootstrap_indices(y, n_boot=1000, seed=42):
    """
    Resamples cases with replacement, separately within each class, so every
    resample keeps the original number of malignant and benign cases.
    """

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == label) for label in (MALIGNANT, BENIGN)]
    return [
        np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        for _ in range(n_boot)
    ]


# FUNCTION 15
def choose_simplest_within_noise(samples, order=SIMPLICITY_ORDER):
    """
    Picks a model from paired recall samples (per fold, or per bootstrap resample).
    The model with the highest mean recall is the leader; any model whose paired
    difference from the leader is no larger than that difference's standard
    deviation counts as tied, and the simplest tied model is chosen.
    """

    means = {name: float(np.mean(values)) for name, values in samples.items()}
    leader = max(means, key=means.get)
    tied = []
    for name, values in samples.items():
        diff = np.asarray(samples[leader]) - np.asarray(values)
        spread = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
        if float(np.mean(diff)) <= spread:
            tied.append(name)
    chosen = min(tied, key=order.index)

    return {"chosen": chosen, "leader": leader, "tied": sorted(tied, key=order.index)}


# FUNCTION 16
def select_wisconsin_model(
    models, X, y, min_specificity, n_folds=5, seed=42, recall_tolerance=1
):
    """
    Chooses the classical model with cross-validation on the training split:
    best recall at its threshold (specificity >= min_specificity), with ties going
    to the simplest model.
    """

    rows = []
    for name, model in models.items():
        result = cross_validate(
            model,
            X,
            y,
            min_specificity,
            n_folds=n_folds,
            seed=seed,
            scale=name != "Random Forest",
            recall_tolerance=recall_tolerance,
        )
        rows.append({"Model": name, **result})
    table = pd.DataFrame(rows)
    choice = choose_simplest_within_noise(
        dict(zip(table["Model"], table["Fold Recall"], strict=True))
    )
    table["Selected"] = table["Model"] == choice["chosen"]

    return table, choice


# FUNCTION 17
def select_image_features(
    model,
    features,
    y_train,
    y_val,
    min_specificity,
    n_boot=1000,
    seed=42,
    scale=True,
    recall_tolerance=1,
):
    """
    Chooses between image feature sets on the validation split (images the networks
    never trained on). features maps a name to (X_train, X_val). The model is trained
    on the training features, its threshold is set on the validation features, and
    stratified bootstrap resamples of the validation set measure the uncertainty.
    """

    indices = stratified_bootstrap_indices(y_val, n_boot=n_boot, seed=seed)
    rows, samples = [], {}
    for name, (X_train, X_val) in features.items():
        estimator = (
            make_pipeline(StandardScaler(), clone(model)) if scale else clone(model)
        )
        estimator.fit(X_train, y_train)
        scores = malignant_scores(estimator, X_val)
        threshold = threshold_for_specificity(
            y_val, scores, min_specificity, recall_tolerance
        )
        y_pred = predict_at_threshold(scores, threshold)
        boot = [recall_score(y_val[i], y_pred[i], pos_label=MALIGNANT) for i in indices]
        samples[name] = boot
        rows.append(
            {
                "Model": name,
                "Threshold": threshold,
                "Recall": recall_score(y_val, y_pred, pos_label=MALIGNANT),
                "Recall 95% low": float(np.percentile(boot, 2.5)),
                "Recall 95% high": float(np.percentile(boot, 97.5)),
                "Specificity": recall_score(y_val, y_pred, pos_label=BENIGN),
                "ROC-AUC": roc_auc_score(y_val == MALIGNANT, scores),
                "PR-AUC": average_precision_score(y_val == MALIGNANT, scores),
            }
        )
    table = pd.DataFrame(rows)
    choice = choose_simplest_within_noise(samples)
    table["Selected"] = table["Model"] == choice["chosen"]

    return table, choice


# FUNCTION 18
def best_evaluate_select(
    models,
    X_train_w,
    X_test_w,
    y_train_w,
    y_test_w,
    X_train_cnn,
    X_val_cnn,
    X_test_cnn,
    X_train_resnet,
    X_val_resnet,
    X_test_resnet,
    y_train_dnn,
    y_val_dnn,
    y_test_dnn,
    feature_names,
    min_specificity=0.80,
    n_folds=5,
    seed=42,
    recall_tolerance=1,
):
    """
    Chooses the classical model on the Wisconsin training split (cross-validation)
    and the image features on the BreastMNIST validation split. Each model gets the
    most specific threshold with specificity >= min_specificity and recall within
    recall_tolerance malignant cases of the best possible. The test sets are used
    only once, for the final scores of every model at its chosen threshold.
    """

    line = "-" * 100

    # 1. Choose the classical model (Wisconsin, cross-validation, no test data)
    print(f"\n{line}")
    print(
        f"STEP 1: Choosing the classical model with {n_folds}-fold cross-validation "
        f"on the Wisconsin training split (minimum specificity {min_specificity}, "
        f"recall tolerance {recall_tolerance} case)..."
    )
    print(line)
    cv_w, choice_w = select_wisconsin_model(
        models,
        X_train_w,
        y_train_w,
        min_specificity,
        n_folds=n_folds,
        seed=seed,
        recall_tolerance=recall_tolerance,
    )
    best_key = choice_w["chosen"]
    display_selection(cv_w)
    print(f"\nHighest mean recall: {choice_w['leader']}")
    print(f"Not clearly different from it (within fold variation): {choice_w['tied']}")
    print(f"NOTE: Selected the simplest of these -> {best_key}")

    # 2. Final Wisconsin evaluation (test set, used once)
    print(f"\n{line}")
    print("STEP 2: Evaluating every classical model on the Wisconsin test set...")
    print(line)
    thresholds_w = dict(zip(cv_w["Model"], cv_w["Threshold"], strict=True))
    df_results_w = create_df_result(
        "WISCONSIN", models, X_train_w, X_test_w, y_train_w, y_test_w, thresholds_w
    )
    df_results_w["Selected"] = df_results_w["ModelKey"] == best_key
    best_row = df_results_w[df_results_w["Selected"]].iloc[0]
    print(f"\n### FEATURE CONTRIBUTION PLOT: {best_row['Model']} ###")
    plot_feature_contribution(
        best_row["ModelObj"], best_key, feature_names, best_row["X_test"], y_test_w
    )

    # 3. Choose the image features (BreastMNIST validation split, no test data)
    print(f"\n{line}")
    print(
        f"STEP 3: Choosing between CustomCNN and ResNet18 features with {best_key} "
        "on the BreastMNIST validation split..."
    )
    print(line)
    val_dnn, choice_dnn = select_image_features(
        models[best_key],
        {
            "CustomCNN": (X_train_cnn, X_val_cnn),
            "ResNet18": (X_train_resnet, X_val_resnet),
        },
        y_train_dnn,
        y_val_dnn,
        min_specificity,
        seed=seed,
        scale=best_key != "Random Forest",
        recall_tolerance=recall_tolerance,
    )
    best_dnn_key = choice_dnn["chosen"]
    display_selection(val_dnn)
    print(f"\nHighest validation recall: {choice_dnn['leader']}")
    print(
        f"Not clearly different from it (within bootstrap variation): {choice_dnn['tied']}"
    )
    print(f"NOTE: Selected the simplest of these -> {best_dnn_key}")

    # 4. Final image evaluation (test set, used once)
    print(f"\n{line}")
    print("STEP 4: Evaluating both image pipelines on the BreastMNIST test set...")
    print(line)
    thresholds_dnn = dict(zip(val_dnn["Model"], val_dnn["Threshold"], strict=True))
    df_results_dnn = pd.concat(
        [
            create_df_result(
                name,
                {best_key: models[best_key]},
                X_train,
                X_test,
                y_train_dnn,
                y_test_dnn,
                {best_key: thresholds_dnn[name]},
            )
            for name, X_train, X_test in [
                ("CustomCNN", X_train_cnn, X_test_cnn),
                ("ResNet18", X_train_resnet, X_test_resnet),
            ]
        ],
        ignore_index=True,
    )
    df_results_dnn["Selected"] = df_results_dnn["Model"].str.contains(
        f" USING {best_dnn_key} FEATURES", regex=False
    )
    best_row_dnn = df_results_dnn[df_results_dnn["Selected"]].iloc[0]
    print(f"\n### FEATURE CONTRIBUTION PLOT: {best_row_dnn['Model']} ###")
    plot_shap_feature_contribution(
        best_row_dnn["ModelObj"], best_row_dnn["X_train"], best_row_dnn["X_test"]
    )

    # 5. Summary
    print(f"\n{line}")
    print("FINAL TASK: Displaying summarized test results (selected models marked)...")
    print(line)
    print("RESULTS USING WISCONSIN FEATURES")
    display_results(df_results_w, selected=best_row["Model"])
    print("\nRESULTS USING CustomCNN + ResNet18 FEATURES")
    display_results(df_results_dnn, selected=best_row_dnn["Model"])

    return df_results_w, df_results_dnn, cv_w, val_dnn
