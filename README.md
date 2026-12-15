# Bank Customer Churn Prediction

This repository contains a reproducible experiment based on Bhuria et al. (2025), “Ensemble-based customer churn prediction in banking: a voting classifier approach for improved client retention using demographic and behavioral data,” *Discover Sustainability*, 6:28. [DOI](https://doi.org/10.1007/s43621-025-00807-8).

The workflow compares five classifiers and voting ensembles with and without training-only SMOTE. It does not tune models or claim to recover undocumented paper settings.

## Extensions

- `09_model_extensions.ipynb` compares MLP classifiers trained without SMOTE and with training-only SMOTE.
- SHAP explains a Random Forest model; LIME explains individual MLP predictions.
- Extension outputs are separate from the original reproduction results and use the existing held-out test split.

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
  09_model_extensions.ipynb
outputs/
  figures/
  tables/
src/
  churn_reproduction.py
  model_extensions.py
requirements.txt
```

The source CSV is read-only input. Cleaned data and transformed splits are saved separately under `data/processed/`. The experiment helpers in `src/churn_reproduction.py` are shared by the notebooks.

## Run in VS Code

From the project root, install the dependencies:

```powershell
python -m pip install -r requirements.txt
```

Select that Python environment as the VS Code notebook kernel and run the notebooks in numerical order, from `01_dataset_inspection.ipynb` through `08_model_evaluation_and_comparison.ipynb`. Notebooks 05–07 train estimators; no model is trained in notebooks 01–04.

## Notebook steps and results

1. **Dataset inspection (`01_dataset_inspection.ipynb`):** The dataset has 10,000 rows, 14 columns, 2,037 churners (20.37%), 7,963 non-churners (79.63%), no missing values, and no duplicate rows.
2. **Exploratory data analysis (`02_exploratory_data_analysis.ipynb`):** Churn was most correlated with Age (0.285) and IsActiveMember (-0.156), while churn rates were highest in Germany (32.44%), among ages 46–55 (50.57%), and among female customers (25.07%).
3. **IQR outlier analysis (`03_outlier_detection_IQR.ipynb`):** The descriptive IQR filter identified 15 CreditScore, 359 Age, and 60 NumOfProducts outliers and removed 432 records (4.32%) from a separate cleaned dataset.
4. **Data preprocessing (`04_data_preprocessing.ipynb`):** The stratified 80:20 split produced 8,000 training rows and 2,000 untouched test rows, while training-only SMOTE increased the training set from 8,000 to 12,740 balanced rows.
5. **Individual classifiers (`05_individual_classifiers.ipynb`):** Random Forest was the best individual classifier by weighted F1 at 0.842 and achieved 0.858 accuracy, while SVC achieved the highest individual accuracy at 0.863.
6. **Baseline voting classifier (`06_voting_classifier_baseline.ipynb`):** Soft voting was the best baseline ensemble, achieving 0.862 accuracy and 0.848 weighted F1.
7. **SMOTE voting classifier (`07_smote_voting_classifier.ipynb`):** Hard voting was the best SMOTE ensemble, achieving 0.837 accuracy and 0.837 weighted F1, with churn recall of 0.609 and churn precision of 0.596.
8. **Model evaluation (`08_model_evaluation_and_comparison.ipynb`):** SMOTE improved churn recall across both voting modes but reduced aggregate weighted F1, and the observed 83.7% best SMOTE-voting accuracy did not reproduce the paper-reported 90%.
9. **Extensions (`09_model_extensions.ipynb`):** The MLP achieved 86.3% accuracy without SMOTE and 81.6% with SMOTE, while SHAP identified Age and NumOfProducts as the strongest Random Forest features and LIME explained an individual MLP prediction with 97.47% estimated churn probability.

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
