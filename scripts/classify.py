# %% [markdown]
# # Breast Cancer Classification
# **Dataset:** Breast Cancer Wisconsin (Diagnostic) Dataset

# %% [markdown]
# ## Implementation Using Various Models

# %%
# Parameters (CI overrides these with papermill)
MIN_SPECIFICITY = 0.80  # lowest acceptable specificity when choosing thresholds
RECALL_TOLERANCE = 1  # malignant cases of recall to give up for higher specificity
N_FOLDS = 5  # cross-validation folds for choosing the Wisconsin model
SEED = 42

# %% [markdown]
# ### 1. Import Relevant Libraries, Modules, & Models

# %% tags=["imports"]
# Import
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC

from breast_cancer.evaluation import best_evaluate_select

# project folders (found by searching upward for pyproject.toml)
ROOT = next(
    p for p in [Path.cwd(), *Path.cwd().parents] if (p / "pyproject.toml").exists()
)
DATABASE_DIR = ROOT / "database"
RESULTS_DIR = ROOT / "results"
RESULTS_DIR.mkdir(exist_ok=True)


# show warnings without their file path (keeps local folder names out of the outputs)
def _short_warning(message, category, *args, **kwargs):
    return f"{category.__name__}: {message}\n"


warnings.formatwarning = _short_warning

# %% [markdown]
# ### 2. Load & Describe Dataset

# %%
# Load Dataset
dataset = load_breast_cancer()
X = dataset.data  # numerical features
y = dataset.target  # numerical targets

feature_names = dataset.feature_names
target_names = dataset.target_names

# dataset description
print(dataset.DESCR)

# %% [markdown]
# ### 3. Loading Data

# %% [markdown]
# #### 3.1 Load Deep Neural Network Features (Load Features + Print Shape)

# %%
# CustomCNN features
X_train_cnn = np.load(DATABASE_DIR / "cnn_features_train.npy")
X_test_cnn = np.load(DATABASE_DIR / "cnn_features_test.npy")
X_val_cnn = np.load(DATABASE_DIR / "cnn_features_val.npy")

# ResNet18 features
X_train_resnet = np.load(DATABASE_DIR / "resnet_features_train.npy")
X_test_resnet = np.load(DATABASE_DIR / "resnet_features_test.npy")
X_val_resnet = np.load(DATABASE_DIR / "resnet_features_val.npy")

y_train_dnn = np.load(DATABASE_DIR / "y_train.npy")
y_test_dnn = np.load(DATABASE_DIR / "y_test.npy")
y_val_dnn = np.load(DATABASE_DIR / "y_val.npy")

# print for observation/validation
print("X Train (CNN) =", X_train_cnn.shape, "| X Test (CNN) = ", X_test_cnn.shape)
print(
    "X Train (ResNet) =",
    X_train_resnet.shape,
    "| X Test (ResNet)= ",
    X_test_resnet.shape,
)
print("y Train =", y_train_dnn.shape, "| y Test = ", y_test_dnn.shape)
print(
    "X Val (CNN) =",
    X_val_cnn.shape,
    "| X Val (ResNet) =",
    X_val_resnet.shape,
    "| y Val =",
    y_val_dnn.shape,
)

# %% [markdown]
# #### 3.2 Load Wisconsin Features (Split Data + Print Shape)

# %%
# Train & Test Split
X_train_w, X_test_w, y_train_w, y_test_w = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# print for observation/validation
print(
    "X Train (Wisconsin) = ", X_train_w.shape, "| X Test (Wisconsin) = ", X_test_w.shape
)
print(
    "y Train (Wisconsin) = ", y_train_w.shape, "| y Test (Wisconsin) = ", y_test_w.shape
)

# %% [markdown]
# ### 4. Initialize Classical Models' Architecture

# %%
# Models
models = {
    "Logistic Regression": LogisticRegression(max_iter=5000, random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
    "Support Vector Machine": SVC(kernel="rbf", C=1, gamma="scale", random_state=42),
}

# %% [markdown]
# ### 5. Define Necessary Functions (Total = 8)
# The evaluation functions live in `src/breast_cancer/evaluation.py` for reusability and testability:
# - `plot_pca`, `plot_roc`: 2-D PCA and ROC plots
# - `evaluate_model`: trains one model and prints its scores and plots
# - `create_df_result`: scales features (Logistic Regression and SVM only) and evaluates several models
# - `display_results`: shows a results table with the best model marked
# - `plot_feature_contribution`, `plot_shap_feature_contribution`: model explanations
# - `best_evaluate_select`: the full comparison used below

# %% [markdown]
# ### 6. Per Model Evaluation, Best Model Selection, & Re-evaluation on Different Dataset

# %%
## choose models without the test sets, then evaluate on each test set once
df_results_w, df_results_dnn, df_cv_w, df_val_dnn = best_evaluate_select(
    models,
    X_train_w=X_train_w,
    X_test_w=X_test_w,
    y_train_w=y_train_w,
    y_test_w=y_test_w,
    X_train_cnn=X_train_cnn,
    X_val_cnn=X_val_cnn,
    X_test_cnn=X_test_cnn,
    X_train_resnet=X_train_resnet,
    X_val_resnet=X_val_resnet,
    X_test_resnet=X_test_resnet,
    y_train_dnn=y_train_dnn,
    y_val_dnn=y_val_dnn,
    y_test_dnn=y_test_dnn,
    feature_names=feature_names,
    min_specificity=MIN_SPECIFICITY,
    recall_tolerance=RECALL_TOLERANCE,
    n_folds=N_FOLDS,
    seed=SEED,
)

# %%
# Save scores (read by CI)
metrics = {
    row["Model"]: {
        "Selected": bool(row["Selected"]),
        **{
            k: round(float(row[k]), 4)
            for k in [
                "Threshold",
                "Accuracy",
                "Precision",
                "Recall",
                "Specificity",
                "F1",
                "ROC-AUC",
                "PR-AUC",
            ]
        },
    }
    for _, row in pd.concat([df_results_w, df_results_dnn]).iterrows()
}
with open(RESULTS_DIR / "metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
