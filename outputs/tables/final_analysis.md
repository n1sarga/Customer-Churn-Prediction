# Results and discussion

The figures below are calculated from this run's held-out test predictions. Weighted averages are used when comparing a single scalar metric; churn-class precision, recall, and F1 are also saved in `actual_model_comparison.csv`. These are not substituted for the paper's reported values.

- Best individual classifier by weighted F1: **Random Forest** (F1=0.842, accuracy=0.858).
- Highest observed churn recall: **SMOTE - SVC** (recall=0.708, precision=0.493, churn F1=0.581).
- Best baseline voting configuration: **Voting Classifier without SMOTE (Soft Voting)** (weighted F1=0.848, accuracy=0.862).
- Best SMOTE voting configuration: **Voting Classifier with SMOTE (Hard Voting)** (weighted F1=0.837, accuracy=0.837).
- Hard-voting SMOTE change: churn precision -0.198, churn recall +0.174, churn F1 +0.041, weighted F1 -0.008.
- Soft-voting SMOTE change: churn precision -0.192, churn recall +0.135, churn F1 +0.006, weighted F1 -0.020.
- The best SMOTE voting accuracy observed here is 0.837, below the paper-reported 0.900; differences should be interpreted with the documented methodology caveats.

## Interpretation and limitations

- Churn recall measures the fraction of actual churners detected; churn precision measures how many predicted churners actually churned. Use the per-class reports and confusion matrices rather than accuracy alone when assessing minority-class performance.
- The split ratio, random seed, estimator defaults, exact categorical handling, scaling method, and SMOTE implementation are not fully specified in the paper. This experiment documents its own choices and cannot guarantee an exact numerical reproduction.
- The paper reports full-dataset class counts after balancing, whereas this implementation follows the no-leakage rule and applies SMOTE only to the 80% training split. Synthetic training counts therefore differ.
- IQR boundaries and removal counts are computed descriptively over the original dataset, but the filtered full-dataset file is not used for model training. This avoids using test-set distribution to define the baseline training procedure.
- Standard SMOTE is applied to the one-hot encoded training features, so synthetic rows may contain fractional indicator values. A categorical-aware sampler would be a separate implementation choice.
- The paper's Table 1 metrics and our experiment's weighted metrics may use different averaging definitions. The paper does not provide enough detail here to equate them; interpret the side-by-side chart as a reference, not a strict apples-to-apples benchmark.
- The experiment does not tune hyperparameters, apply formal feature selection, or train models on the test set. Any extension should use a validation protocol and preserve the untouched test set.

## Paper-reported model values

The values from Table 1 are stored separately in `outputs/tables/paper_reported_metrics.csv`; actual results are in `actual_model_comparison.csv`.
- Decision Tree: actual accuracy=0.794, weighted F1=0.797; paper Table 1 accuracy=0.77, F1=0.78.
- Random Forest: actual accuracy=0.858, weighted F1=0.842; paper Table 1 accuracy=0.84, F1=0.84.
- SVC: actual accuracy=0.863, weighted F1=0.841; paper Table 1 accuracy=0.72, F1=0.73.
- KNN: actual accuracy=0.835, weighted F1=0.817; paper Table 1 accuracy=0.71, F1=0.74.
- XGBoost: actual accuracy=0.845, weighted F1=0.835; paper Table 1 accuracy=0.85, F1=0.85.