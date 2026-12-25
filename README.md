# Breast Cancer Feature Extraction and Classification
This project aims to classify breast tumors into benign or malignant. To perform this binary classification, we rely on two separate datasets:
- **Structured Data (tabular from sklearn):** Breast Cancer Wisconsin (Diagnostic) Data Set
- **Unstructured Data (images from medmnist):** BreastMNIST

The two datasets come from different patients and different kinds of tests, so they are treated as two separate experiments. They are connected by taking the best classical model from the Wisconsin data and training the same type of model on features extracted from the BreastMNIST images.

![Project overview](assets/project-overview.png)

# Datasets
## Breast Cancer Wisconsin (Diagnostic)
569 tumors described by 30 numerical features. The features are the mean, standard error, and worst value of 10 measurements of cell nuclei (radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry, and fractal dimension), taken from digitized images of fine-needle aspirates.

- Labels: 0 = malignant (212), 1 = benign (357)
- Loaded directly with sklearn.datasets.load_breast_cancer
- Split 80/20 with stratified sampling (455 train, 114 test)

## BreastMNIST
780 grayscale breast ultrasound images at 28 x 28 pixels, part of the MedMNIST v2 collection.

- Labels: 0 = malignant, 1 = normal or benign
- Splits: 546 train, 78 validation, 156 test (planned future work)
- Downloaded automatically by the medmnist package on the first run


# The Process
The project runs in two stages.

**Stage 1:** Feature Extraction (`extract`)

- trains a Custom CNN (3 convolutional layers) from scratch on the BreastMNIST training images,
- fine-tunes a ResNet18 pretrained on ImageNet, adapted for 28 x 28 grayscale input, with only the first convolutional layer, the last residual block, and the classifier head left trainable,
- removes the classifier heads and uses both networks to extract feature vectors (64 values per image for the Custom CNN, 512 for ResNet18),
- saves the features to the database folder and the trained models to the models folder.

**Stage 2:** Classification (`classify`)

- trains Logistic Regression, Random Forest, and a Support Vector Machine on the Wisconsin data (features are scaled for Logistic Regression and SVM),
- selects the best model by F1 score on the malignant class,
- trains the same type of model on the Custom CNN and ResNet18 features and compares the results,
- produces scores, confusion matrices, PCA plots, ROC and precision-recall curves, feature contribution plots, and a SHAP plot for the best image pipeline.


# Results
Results from the latest run on each test set (seed 42):

| Model | Features | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC | Malignant cases caught |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | Wisconsin | 0.9825 | 0.9762 | 0.9762 | 0.9861 | 0.9762 | 0.9954 | 0.9940 | 41 of 42 |
| Support Vector Machine | Wisconsin | 0.9825 | 0.9762 | 0.9762 | 0.9861 | 0.9762 | 0.9950 | 0.9932 | 41 of 42 |
| Random Forest | Wisconsin | 0.9561 | 0.9512 | 0.9286 | 0.9722 | 0.9398 | 0.9931 | 0.9893 | 39 of 42 |
| Logistic Regression | ResNet18 | 0.8782 | 0.7556 | 0.8095 | 0.9035 | 0.7816 | 0.8949 | 0.7798 | 34 of 42 |
| Logistic Regression | Custom CNN | 0.7821 | 0.6818 | 0.3571 | 0.9386 | 0.4688 | 0.7886 | 0.6120 | 15 of 42 |

Some notes on the above table:
- Malignant is the positive class, so precision, recall, and F1 describe malignant cases, and specificity is the share of benign cases correctly cleared. ROC-AUC and PR-AUC summarize performance across all decision thresholds, while the other columns use the default threshold of 0.5.
- Logistic Regression and SVM tie on every metric at the default threshold, and their ROC-AUC and PR-AUC differ by less than 0.001. Logistic Regression is selected only because it comes first in the sorted results.
- ResNet18 features catch far more malignant cases than the Custom CNN features. The Custom CNN stayed at the majority-class accuracy during training, which suggests it underfits.


# Environment and Setup
- OS: MacOS or Windows
- IDE: VSCode
- Python: 3.13.7
- Package manager: [uv](https://docs.astral.sh/uv/) (recommended) or pip


# Instructions
## Project Structure
After cloning, the directory should look as shown below:
```
breast-cancer-classification/
├── .github/
│   ├── workflows/ci.yml   # checks that run on every pull request
│   └── dependabot.yml     # weekly dependency updates
├── assets/                # images used in this README
├── database/              # extracted image features will be saved here (.npy)
├── models/                # trained dnn models will be saved here (.pth)
├── notebooks/
│   ├── extract.ipynb      # train dnn + extract image features
│   └── classify.ipynb     # train classical models + classify tabular and extracted features
├── scripts/
│   ├── extract.py         # same as extract.ipynb, generated automatically
│   └── classify.py        # same as classify.ipynb, generated automatically
├── src/
│   └── breast_cancer/     # reusable code used by the notebooks and scripts
│       ├── data.py
│       ├── models.py
│       └── evaluation.py
├── tests/                 # unit tests
├── .gitignore
├── .pre-commit-config.yaml
├── LICENSE
├── README.md
├── pyproject.toml         # project settings and dependencies
├── requirements.txt       # dependencies for pip users
└── uv.lock                # exact versions of every package
```

The database and models folders are empty in the repository. Their contents are created when running the extract step. A results folder with the latest scores (metrics.json) is created when running the classify step.

## Prepare Environment and Data
Install uv if you don't have it:
- MacOS: `curl -LsSf https://astral.sh/uv/install.sh | sh`
- Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`

Then, from the project folder, create the virtual environment and install the packages:
```
uv sync
```
This creates the .venv folder with Python 3.13, installs the exact package versions from uv.lock, and installs the project's own code from src/breast_cancer.

Activate the environment before running anything:
- MacOS: `source .venv/bin/activate`
- Windows: `.venv\Scripts\activate`

If you prefer pip, create the environment with `python -m venv .venv`, activate it as shown above, and run `pip install -r requirements.txt` followed by `pip install -e .` (the second command installs the project's own code).

Ensure access to the internet, since the datasets are downloaded upon running the files for the first time.


## Run the Program
### Scripts
Run the two files from the project folder, in the following order:
```
python scripts/extract.py
python scripts/classify.py
```
The extract.py file trains the DNN models, extracts features from the BreastMNIST image dataset, and outputs them to the database folder and the models to the models folder.
The classify.py file trains the classical models, classifies the Wisconsin data, selects the best model, classifies the BreastMNIST image features, compares performance, and saves the scores to results/metrics.json.

The plots open in separate windows. Close each one to let the script continue.

### Notebooks
Given that this project was initially built using notebooks, they are the primary choice for running the program/s and also serve as a backup if the scripts fail for any reason.
Below are the steps:
- select the .venv environment as the notebook kernel,
- run extract.ipynb before classify.ipynb,
- run the code cells sequentially,
- look for any corresponding outputs to understand the results or data structure,
- if a rerun is required, it is recommended to clear all outputs and restart the kernel to prevent any data corruption.

The notebooks in this repository already include the outputs from the latest run.


## Tests and Development
Run the unit tests with:
```
uv run pytest
```

Because the notebooks are the source of the pipeline, edit them rather than the scripts. The scripts are regenerated from the notebooks on every commit by the pre-commit hooks, which also format the code with ruff and block local file paths or email addresses from being committed. Set them up once with:
```
uv run pre-commit install
```

Changes go through pull requests, and each pull request runs the following checks on GitHub Actions:
- linting, formatting, and repository checks,
- unit tests with a coverage report,
- both notebooks end to end (with 1 training epoch) on MacOS, Windows, and Linux, plus a check that the Wisconsin results do not drop,
- the generated scripts on Linux,
- a vulnerability scan of every locked package.


# Limitations and Future Work
- The best model is selected using the test set. Model selection should move to the validation split or cross-validation.
- The Custom CNN underfits. Class weights, batch normalization, or more epochs could help.
- BreastMNIST is also available at 64, 128, and 224 pixels, which should give the image models more to work with.
- The CNN classification heads could be evaluated directly, and Grad-CAM could show which image regions the models focus on.


# Disclaimer
This is an educational project and not a diagnostic tool. The models are trained on small, low-resolution public datasets.


# References
- W. Wolberg, O. Mangasarian, N. Street, and W. Street, Breast Cancer Wisconsin (Diagnostic), UCI Machine Learning Repository, 1993. https://doi.org/10.24432/C5DW2B
- W. Al-Dhabyani, M. Gomaa, H. Khaled, and A. Fahmy, "Dataset of breast ultrasound images," Data in Brief, vol. 28, 104863, 2020.
- J. Yang et al., "MedMNIST v2: A large-scale lightweight benchmark for 2D and 3D biomedical image classification," Scientific Data, vol. 10, 41, 2023.
- K. He, X. Zhang, S. Ren, and J. Sun, "Deep residual learning for image recognition," CVPR, 2016.


# License
This project is licensed under the Apache License 2.0. See the LICENSE file for details.
