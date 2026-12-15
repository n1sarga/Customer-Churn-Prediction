# Bank Customer Churn Prediction

This repository contains a reproducible experiment based on Bhuria et al. (2025), “Ensemble-based customer churn prediction in banking: a voting classifier approach for improved client retention using demographic and behavioral data,” *Discover Sustainability*, 6:28. [DOI](https://doi.org/10.1007/s43621-025-00807-8).

The workflow compares five classifiers and voting ensembles with and without training-only SMOTE. It does not tune models or claim to recover undocumented paper settings.

## Project layout

```text
data/
  raw/Churn_Modelling.csv
  processed/
notebooks/
  01_dataset_inspection.ipynb
  02_exploratory_data_analysis.ipynb
  03_outlier_detection_IQR.ipynb
  04_data_preprocessing.ipynb
  05_individual_classifiers.ipynb
  06_voting_classifier_baseline.ipynb
  07_smote_voting_classifier.ipynb
  08_model_evaluation_and_comparison.ipynb
outputs/
  figures/
  tables/
src/
  churn_reproduction.py
requirements.txt
```

The source CSV is read-only input. Cleaned data and transformed splits are saved separately under `data/processed/`. The experiment helpers in `src/churn_reproduction.py` are shared by the notebooks.

## Run in VS Code

From the project root, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Select that Python environment as the VS Code notebook kernel and run the notebooks in numerical order, from `01_dataset_inspection.ipynb` through `08_model_evaluation_and_comparison.ipynb`. Notebooks 05–07 train estimators; no model is trained in notebooks 01–04.

## Methodology and reproducibility notes

- The supplied source has 10,000 rows, 14 columns, no missing cells or duplicate rows, and `Exited` counts of 7,963 non-churners and 2,037 churners.
- The paper's exact train/test ratio, random state, estimator parameters, exact encoding/scaling implementation, and voting mode are not fully specified in the reproduction brief. This implementation uses a stratified 80:20 split with `random_state=42`, documented library defaults, and evaluates both hard and soft voting.
- `RowNumber`, `CustomerId`, and high-cardinality `Surname` are excluded from baseline predictors. `Geography` and `Gender` are one-hot encoded. Numerical features are standardized.
- The split is created before fitting the encoder and scaler. The fitted transformations use training rows only. The same test rows are used across all model configurations.
- IQR outlier counts and before/after plots are descriptive. The full-dataset IQR-cleaned CSV is not used as the model-training baseline, because estimating IQR thresholds on all observations would expose the held-out test distribution to preprocessing.
- SMOTE uses `random_state=42` and is applied only to the training split. The test data is neither resampled nor used to fit transformations. Standard SMOTE on one-hot encoded features can create fractional indicator values; this is documented as a limitation.
- The paper reports full-dataset SMOTE counts of 8,000 churners and 7,963 non-churners (15,963 rows). The leakage-controlled training split has different class counts, so the resulting training sample size is expected to differ.
- Paper-reported Table 1 values are saved separately from actual experiment scores. Comparisons use weighted averages for the grouped chart; the paper's metric averaging conventions may differ. Do not interpret the chart as a strict apples-to-apples result.
- No formal feature-selection algorithm or additional feature engineering is invented. No hyperparameter search or test-set training is performed.

## Outputs

- `outputs/figures/`: EDA plots, IQR boxplots, correlation heatmap, and model confusion matrices/comparison chart.
- `outputs/tables/`: dataset summaries, preprocessing/class distributions, model parameters, classification reports, confusion matrices, actual and paper metric tables, and final discussion.
- `data/processed/`: IQR-cleaned descriptive dataset, preprocessed train/test splits, and SMOTE-resampled training split.

Actual scores are produced when notebooks 05–07 run. They are never substituted with the paper's reported values.
