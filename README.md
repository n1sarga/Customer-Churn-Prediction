# Bank Customer Churn Prediction - preprocessing

This project reproduces dataset inspection and preprocessing stages for the 2025 paper, "Ensemble-based customer churn prediction in banking: a voting classifier approach for improved client retention using demographic and behavioral data." It stops before model training.

## Project layout

```text
data/
  raw/Churn_Modelling.csv
  processed/
notebooks/
  01_dataset_inspection.ipynb
  05_outlier_detection_IQR.ipynb
  06_data_preprocessing_SMOTE.ipynb
outputs/
  figures/
  tables/
papers/
  paper_sources.md
requirements.txt
README.md
```

The original CSV is read-only input for these notebooks. Generated cleaned and transformed datasets are written separately under `data/processed/`. The previous `notebooks/01_data_inspection.ipynb` was replaced by the canonical dataset inspection notebook.

## Environment and run order

From the project root, install the declared dependencies:

```powershell
python -m pip install -r requirements.txt
```

Open the project folder in VS Code, select the environment with those dependencies, and run all three notebooks in order:

1. `notebooks/01_dataset_inspection.ipynb`
2. `notebooks/05_outlier_detection_IQR.ipynb`
3. `notebooks/06_data_preprocessing_SMOTE.ipynb`

Each notebook locates the project root by finding `data/raw/Churn_Modelling.csv`, so notebook execution does not depend on a particular current working directory.

## Method notes

- The inspection notebook verifies 10,000 rows, 14 columns, no missing values or duplicate rows, and the original `Exited` balance of 7,963 non-churners and 2,037 churners.
- The IQR notebook uses the conventional 1.5 x IQR boundaries for `CreditScore`, `Age`, and `NumOfProducts`, saves before/after boxplots, and writes a separate cleaned CSV. Its full-dataset boundaries are descriptive only.
- The preprocessing baseline starts from the original CSV and splits before fitting transformations. This avoids applying full-dataset IQR estimates to the held-out test split.
- `RowNumber`, `CustomerId`, and high-cardinality `Surname` are excluded from baseline predictors. `Geography` and `Gender` are one-hot encoded.
- The paper's exact train/test split and random seed are not specified. An 80:20 stratified split with `random_state=42` is an explicit experiment choice here, not a claim about the paper.
- Numerical correlations are descriptive and are not used as a feature-selection algorithm. The paper does not specify a feature-selection algorithm.
- `StandardScaler` and `OneHotEncoder` are fit on training data only. SMOTE is applied only to the transformed training set; test labels and rows remain untouched.
- The paper reports a full-dataset balance of 2,037 churners and 7,963 non-churners before SMOTE, and a resampled result of 8,000 churners plus 7,963 non-churners (15,963 rows). This notebook does not reproduce that full-dataset resampling because it reserves an untouched test set and applies SMOTE only to training data.
- With the fixed split, training counts are 6,370 non-churners and 1,630 churners; SMOTE balances only these training classes. The test split remains 2,000 rows (1,593 non-churners and 407 churners).
- Standard SMOTE can interpolate one-hot indicator columns. This implementation follows the requested SMOTE baseline and documents that limitation rather than silently substituting another sampler.
- Additional feature engineering or evaluation of the IQR-cleaned dataset should be kept as separate experiments. No model is trained in these notebooks.

## Generated outputs

- Tables: `outputs/tables/`
- Figures: `outputs/figures/`
- IQR-cleaned descriptive dataset: `data/processed/Churn_Modelling_IQR_cleaned.csv`
- SMOTE training split and untouched preprocessed test split: `data/processed/train_smote.csv` and `data/processed/test_preprocessed.csv`