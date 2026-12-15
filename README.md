# Customer Churn Prediction

1. **Dataset inspection (`01_dataset_inspection.ipynb`):** The dataset has 10,000 rows, 14 columns, 2,037 churners (20.37%), 7,963 non-churners (79.63%), no missing values, and no duplicate rows.

   ![Dataset class distribution](outputs/figures/eda_univariate_exited.png)

2. **Exploratory data analysis (`02_exploratory_data_analysis.ipynb`):** Churn was most correlated with Age (0.285) and IsActiveMember (-0.156), while churn rates were highest in Germany (32.44%), among ages 46–55 (50.57%), and among female customers (25.07%).

   ![Numerical feature correlation heatmap](outputs/figures/eda_correlation_heatmap.png)

   ![Churn rate by age group](outputs/figures/eda_churn_rate_by_age_group.png)

   ![Churn rate by geography](outputs/figures/eda_churn_rate_by_geography.png)

   ![Churn rate by gender](outputs/figures/eda_churn_rate_by_gender.png)

3. **IQR outlier analysis (`03_outlier_detection_IQR.ipynb`):** The descriptive IQR filter identified 15 CreditScore, 359 Age, and 60 NumOfProducts outliers and removed 432 records (4.32%) from a separate cleaned dataset.

   ![Feature boxplots before IQR outlier removal](outputs/figures/outliers_before.png)

   ![Feature boxplots after IQR outlier removal](outputs/figures/outliers_after.png)

4. **Data preprocessing (`04_data_preprocessing.ipynb`):** The stratified 80:20 split produced 8,000 training rows and 2,000 untouched test rows, while training-only SMOTE increased the training set from 8,000 to 12,740 balanced rows.

   ![Class distribution before and after training-only SMOTE](outputs/figures/smote_class_distribution.png)

5. **Individual classifiers (`05_individual_classifiers.ipynb`):** Random Forest was the best individual classifier by weighted F1 at 0.842 and achieved 0.858 accuracy, while SVC achieved the highest individual accuracy at 0.863.

   ![Random Forest confusion matrix](outputs/figures/random_forest_confusion_matrix.png)

   ![SVC confusion matrix](outputs/figures/svc_confusion_matrix.png)

6. **Baseline voting classifier (`06_voting_classifier_baseline.ipynb`):** Soft voting was the best baseline ensemble, achieving 0.862 accuracy and 0.848 weighted F1.

   ![Baseline soft-voting confusion matrix](outputs/figures/voting_classifier_without_smote_soft_voting_confusion_matrix.png)

7. **SMOTE voting classifier (`07_smote_voting_classifier.ipynb`):** Hard voting was the best SMOTE ensemble, achieving 0.837 accuracy and 0.837 weighted F1, with churn recall of 0.609 and churn precision of 0.596.

   ![SMOTE hard-voting confusion matrix](outputs/figures/voting_classifier_with_smote_hard_voting_confusion_matrix.png)

8. **Model evaluation (`08_model_evaluation_and_comparison.ipynb`):** SMOTE improved churn recall across both voting modes but reduced aggregate weighted F1, and the observed 83.7% best SMOTE-voting accuracy did not reproduce the paper-reported 90%.

   ![Measured model scores compared with paper-reported scores](outputs/figures/actual_vs_paper_model_comparison.png)

9. **Extensions (`09_model_extensions.ipynb`):** The MLP achieved 86.3% accuracy without SMOTE and 81.6% with SMOTE, while SHAP identified Age and NumOfProducts as the strongest Random Forest features and LIME explained an individual MLP prediction with 97.47% estimated churn probability.

   ![MLP results with and without SMOTE](outputs/figures/mlp_extension_comparison.png)

   ![SHAP feature importance for Random Forest](outputs/figures/shap_random_forest_feature_importance.png)

   [Open the interactive LIME explanation](outputs/figures/lime_mlp_churn_explanation.html).