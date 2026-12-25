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
from sklearn.preprocessing import StandardScaler

# label values in both datasets (Wisconsin and BreastMNIST)
MALIGNANT = 0
BENIGN = 1
LABEL_NAMES = ["malignant", "benign"]


# TOTAL FUNCTIONS DEFINED: 10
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


# FUNCTION 4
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


# FUNCTION 5
def evaluate_model(model_name, model, X_train, X_test, y_train, y_test):
    """Trains and evaluates the loaded model on a provided dataset."""

    # train model and time it
    start = time.time()
    model.fit(X_train, y_train)
    end = time.time()
    train_time = end - start

    # generate predictions
    y_pred = model.predict(X_test)

    # compute scores (malignant is the positive class)
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=MALIGNANT, zero_division=0)
    rec = recall_score(y_test, y_pred, pos_label=MALIGNANT)  # sensitivity
    spec = recall_score(y_test, y_pred, pos_label=BENIGN)  # specificity
    f1 = f1_score(y_test, y_pred, pos_label=MALIGNANT, zero_division=0)
    y_score = malignant_scores(model, X_test)
    roc_auc = roc_auc_score(y_test == MALIGNANT, y_score)
    pr_auc = average_precision_score(y_test == MALIGNANT, y_score)

    # print results
    ## model name
    print(f"\n ######### {model_name} #########")
    print("Model Type:", type(model))

    ## training time
    print(f"(Training Time = {train_time:.3f}s)")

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
    print(classification_report(y_test, y_pred, target_names=LABEL_NAMES))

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


# FUNCTION 6
def create_df_result(dataset_name, models, X_train, X_test, y_train, y_test):
    """
    Evaluates multiple models on a provided dataset and displays the results in a table.
    Applies feature scaling when required.
    """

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
            )
        )

    return pd.DataFrame(results)


# FUNCTION 7
def display_results(df):
    """
    Formats and displays evaluation results as a table.
    Removes unrequired columns, sorts by F1 score, and rounds values.
    """

    # remove unrequired columns + sort
    df_clean = (
        df.drop(columns=["ModelObj", "X_train", "X_test"])
        .sort_values(by="F1", ascending=False)
        .copy()
    )

    # round values
    numeric_cols = [
        "Accuracy",
        "Precision",
        "Recall",
        "Specificity",
        "F1",
        "ROC-AUC",
        "PR-AUC",
        "Train Time",
    ]
    df_clean[numeric_cols] = df_clean[numeric_cols].round(4)

    # indicate the best model using arrows
    best_idx = df_clean["F1"].idxmax()
    df_clean.loc[best_idx, "Model"] = "-> " + df_clean.loc[best_idx, "Model"] + " <-"

    display(df_clean)


# FUNCTION 8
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


# FUNCTION 9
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


# FUNCTION 10
def best_evaluate_select(
    models,
    X_train_w,
    X_train_cnn,
    X_train_resnet,
    X_test_w,
    X_test_cnn,
    X_test_resnet,
    y_train_w,
    y_train_dnn,
    y_test_w,
    y_test_dnn,
    feature_names,
):
    """
    Finds the best classical model using Wisconsin dataset, and
    re-evaluates that model using precomputed CustomCNN and ResNet18 features.
    """

    print(
        "\n---------------------------------------------------------------------------------"
    )
    print(
        "CURRENT TASK: Finding the best performing classical model for Wisconsin dataset..."
    )
    print(
        "---------------------------------------------------------------------------------"
    )

    # Get model evaluation results (using Wisconsin features)
    print("\nNow using Wisconsin features...")
    df_results_1 = create_df_result(
        "WISCONSIN", models, X_train_w, X_test_w, y_train_w, y_test_w
    )

    ## select best model + print
    best_row = df_results_1.sort_values(by="F1", ascending=False).iloc[0]
    best_model_name = best_row["Model"]

    ## get model key
    best_key = best_row["ModelKey"]
    best_model = best_row["ModelObj"]

    ## report best (classical) model + plot relevant feature contribution
    print("\n------------------------------------------------------------------------")
    print(
        f"NOTE: Found the best classical model -> {best_model_name.split(' USING ')[0]}"
    )
    print("------------------------------------------------------------------------")
    print(f"\n### FEATURE CONTRIBUTION PLOT: {best_model_name}  ###")
    plot_feature_contribution(
        best_model, best_key, feature_names, best_row["X_test"], y_test_w
    )

    print(
        "\n------------------------------------------------------------------------------------------------------------"
    )
    print(
        "NEW TASKS: \n1. Evaluating model performance on BreastMNIST image dataset using CustomCNN & ResNet18 features..."
    )
    print("2. Finding the best deep neural network...")
    print(
        "------------------------------------------------------------------------------------------------------------"
    )

    # 1. Get model evaluation results (using {CustomCNN, ResNet18} features) + concat
    print("\nNow using CustomCNN features...")
    df_results_2 = create_df_result(
        "CustomCNN",
        {best_key: best_model},
        X_train_cnn,
        X_test_cnn,
        y_train_dnn,
        y_test_dnn,
    )

    print("\nNow using ResNet18 features...")
    df_results_3 = create_df_result(
        "ResNet18",
        {best_key: best_model},
        X_train_resnet,
        X_test_resnet,
        y_train_dnn,
        y_test_dnn,
    )

    df_results_2_3 = pd.concat([df_results_2, df_results_3], ignore_index=True)

    # 2. Find best deep neural network
    best_row_dnn = df_results_2_3.sort_values(by="F1", ascending=False).iloc[0]
    best_dnn_name = best_row_dnn["Model"]
    best_dnn = best_row_dnn["ModelObj"]

    ## report best (DNN) model + plot relevant feature contribution
    print_dnn = "CustomCNN" if "CustomCNN" in best_dnn_name else "ResNet18"
    print("\n------------------------------------------------------------------------")
    print(f"NOTE: Found the best DNN model -> {print_dnn}")
    print("------------------------------------------------------------------------")
    print(f"\n### FEATURE CONTRIBUTION PLOT: {best_dnn_name} ###")
    plot_shap_feature_contribution(
        best_dnn, best_row_dnn["X_train"], best_row_dnn["X_test"]
    )

    # Display summarized results
    print(
        "\n------------------------------------------------------------------------------------------------------------"
    )
    print("FINAL TASK: Displaying summarized results in two tables...")
    print(
        "------------------------------------------------------------------------------------------------------------"
    )

    print("RESULTS USING WISCONSIN FEATURES")
    display_results(df_results_1)

    print("\nRESULTS USING CustomCNN + ResNet18 FEATURES")
    display_results(df_results_2_3)

    return df_results_1, df_results_2_3
