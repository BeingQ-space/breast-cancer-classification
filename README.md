# Breast Cancer Feature Extraction and Classification
This project aims to classify breast cancer cells into benign or malignant. To perform this binary classification, we rely on two datasets:
- Structured Data (tabular from sklearn): Breast Cancer Wisconsin (Diagnostic) Data Set
- Unstructured Data (images from medmnist): BreastMNIST

# Environment and Setup
- OS: MacOS or Windows
- IDE: VSCode
- Python: 3.13.7

# Instructions
## Project Structure
Ensure that the directory is as shown below:
```
my_ml-project/
├── database/              # extracted image features will be saved here (.NPY)
├── models/                # trained dnn models will be saved here (.PTH)
├── notebooks/
│   ├── extract.ipynb
│   └── classify.ipynb
├── src/
│   ├── extract.py         # train dnn + extract image features
│   └── classify.py        # train classical models + classify custom and extracted features
└── my_custom_env          # custom virtual environment
```

## Prepare Environment and Data
- Build your own virtual environment and install any necesarry packages using pip with a format like:
`pip install numpy matplotlib medmnist pandas shap sklearn torch torchvision`
- Ensure access to the internet for the modules to download the required datasets upon running them.


## Run the Program
### Scripts
After installing the above packages (or more, if demanded by the terminal), run the two files in the following order:
- extract.py
- classify.py

The extract.py file trains the DNN models, extracts features from the BreastMNIST image dataset and outputs them to the database folder and the models to the models folder.
The classify.py file trains the classical models, classifies the Wisconsin data, selects the best model, classifies the BreastMNIST image features, and compare performance.

### Notebooks
Given that this project was initially built using notebooks, they are the primary choice for running the program/s and also serve as a backup if the scripts fail for any reason.
Below are the steps:
- run the code cells sequentially,
- look for any corresponding outputs to understand the results or data structure,
- if a rerun is required, it is recommended to clear all outputs and restart the kernel to prevent any data corruption.

For reference on how the notebooks should look like after running them completely, two pdf files are available to view in the examples folder.
