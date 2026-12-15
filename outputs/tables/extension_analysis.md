# Model extensions

These experiments are separate extensions and do not replace the original reproduction.

## MLP
model,accuracy,precision_weighted,recall_weighted,f1_weighted,churn_precision,churn_recall,churn_f1
MLP without SMOTE,0.863,0.8538287966940352,0.863,0.8514480740613554,0.7509433962264151,0.48894348894348894,0.5922619047619048
MLP with SMOTE,0.816,0.8252296234089569,0.816,0.8199977656957662,0.5424836601307189,0.6117936117936118,0.5750577367205543

## SHAP
SHAP feature importance is saved for the Random Forest extension. SHAP explanations use the untouched test set.

## LIME
Selected test row: 10
Predicted churn probability: 0.9747
The interactive explanation is saved as `lime_mlp_churn_explanation.html`.