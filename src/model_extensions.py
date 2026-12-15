"""SHAP, LIME, and MLP extensions for the bank churn experiment."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.neural_network import MLPClassifier

from .churn_reproduction import (
    FIGURES_DIR,
    PROCESSED_DIR,
    TABLES_DIR,
    TARGET,
    ensure_output_dirs,
    load_processed_splits,
)

SEED = 42


def save_classification_outputs(name: str, y_true, y_pred) -> dict[str, float]:
    report = classification_report(
        y_true,
        y_pred,
        target_names=["Non-churner", "Churner"],
        output_dict=True,
        zero_division=0,
    )
    pd.DataFrame(report).T.to_csv(
        TABLES_DIR / f"{name.lower().replace(' ', '_')}_classification_report.csv"
    )

    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "churn_precision": precision_score(y_true, y_pred, pos_label=1, zero_division=0),
        "churn_recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "churn_f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
    }

    matrix = confusion_matrix(y_true, y_pred)
    pd.DataFrame(matrix, index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]).to_csv(
        TABLES_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.csv"
    )
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", ax=ax)
    ax.set_title(name)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{name.lower().replace(' ', '_')}_confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics


def run_mlp_experiment() -> pd.DataFrame:
    ensure_output_dirs()
    X_train, y_train, X_test, y_test = load_processed_splits(smote=False)
    X_train_smote, y_train_smote, _, _ = load_processed_splits(smote=True)

    configurations = [
        ("MLP without SMOTE", X_train, y_train),
        ("MLP with SMOTE", X_train_smote, y_train_smote),
    ]
    results = []
    for name, train_features, train_target in configurations:
        model = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.001,
            batch_size=64,
            learning_rate="adaptive",
            max_iter=500,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=20,
            random_state=SEED,
        )
        model.fit(train_features, train_target)
        predictions = model.predict(X_test)
        results.append(save_classification_outputs(name, y_test, predictions))

        pd.DataFrame(
            {
                "epoch": range(1, len(model.loss_curve_) + 1),
                "training_loss": model.loss_curve_,
                "validation_score": getattr(model, "validation_scores_", None),
            }
        ).dropna(axis=1, how="all").to_csv(
            TABLES_DIR / f"{name.lower().replace(' ', '_')}_training_history.csv",
            index=False,
        )

    comparison = pd.DataFrame(results)
    comparison.to_csv(TABLES_DIR / "mlp_extension_comparison.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    comparison.set_index("model")[
        ["accuracy", "churn_precision", "churn_recall", "churn_f1"]
    ].plot(kind="bar", ax=ax)
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("MLP extension: aggregate and churn-class metrics")
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "mlp_extension_comparison.png", dpi=150)
    plt.close(fig)
    return comparison


def run_shap_extension() -> dict[str, float]:
    import shap

    ensure_output_dirs()
    X_train, y_train, X_test, y_test = load_processed_splits(smote=False)
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        random_state=SEED,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)
    if isinstance(shap_values, list):
        churn_shap = shap_values[1]
    elif getattr(shap_values, "ndim", 0) == 3:
        churn_shap = shap_values[:, :, 1]
    else:
        churn_shap = shap_values

    plt.figure()
    shap.summary_plot(churn_shap, X_test, show=False, max_display=15)
    plt.title("SHAP summary: Random Forest churn predictions")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_random_forest_summary.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure()
    shap.summary_plot(churn_shap, X_test, plot_type="bar", show=False, max_display=15)
    plt.title("SHAP mean absolute feature importance")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "shap_random_forest_feature_importance.png", dpi=150, bbox_inches="tight")
    plt.close()

    shap_importance = pd.DataFrame(
        {
            "feature": X_test.columns,
            "mean_absolute_shap": abs(churn_shap).mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False)
    shap_importance.to_csv(TABLES_DIR / "shap_feature_importance.csv", index=False)
    predictions = model.predict(X_test)
    return save_classification_outputs("SHAP Random Forest", y_test, predictions)


def run_lime_extension() -> dict[str, object]:
    from lime.lime_tabular import LimeTabularExplainer

    ensure_output_dirs()
    X_train_smote, y_train_smote, X_test, y_test = load_processed_splits(smote=True)
    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=0.001,
        batch_size=64,
        learning_rate="adaptive",
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=20,
        random_state=SEED,
    )
    model.fit(X_train_smote.to_numpy(), y_train_smote.to_numpy())

    explainer = LimeTabularExplainer(
        training_data=X_train_smote.to_numpy(),
        feature_names=X_train_smote.columns.tolist(),
        class_names=["Non-churner", "Churner"],
        mode="classification",
        random_state=SEED,
    )
    positive_indices = [
        index for index, value in y_test.items() if value == 1
    ]
    selected_index = positive_indices[0] if positive_indices else 0
    position = X_test.index.get_loc(selected_index)

    explanation = explainer.explain_instance(
        X_test.iloc[position].to_numpy(),
        model.predict_proba,
        labels=(1,),
        num_features=10,
    )
    explanation.save_to_file(str(FIGURES_DIR / "lime_mlp_churn_explanation.html"))

    lime_weights = pd.DataFrame(
        explanation.as_list(label=1),
        columns=["feature_rule", "weight"],
    )
    lime_weights.to_csv(TABLES_DIR / "lime_mlp_churn_explanation.csv", index=False)
    return {
        "test_row": int(selected_index),
        "predicted_probability_churn": float(model.predict_proba(X_test.iloc[[position]].to_numpy())[0, 1]),
        "lime_weights": lime_weights,
    }


def run_all_extensions() -> dict[str, object]:
    mlp_comparison = run_mlp_experiment()
    shap_metrics = run_shap_extension()
    lime_result = run_lime_extension()

    extension_settings = {
        "mlp": {
            "hidden_layer_sizes": [64, 32],
            "activation": "relu",
            "solver": "adam",
            "alpha": 0.001,
            "batch_size": 64,
            "learning_rate": "adaptive",
            "max_iter": 500,
            "early_stopping": True,
            "validation_fraction": 0.1,
            "random_state": SEED,
        },
        "shap": {
            "model": "RandomForestClassifier",
            "n_estimators": 300,
            "random_state": SEED,
            "test_set_only": True,
        },
        "lime": {
            "model": "MLP with SMOTE",
            "num_features": 10,
            "random_state": SEED,
        },
    }
    (TABLES_DIR / "extension_settings.json").write_text(
        json.dumps(extension_settings, indent=2),
        encoding="utf-8",
    )
    analysis = [
        "# Model extensions",
        "",
        "These experiments are separate extensions and do not replace the original reproduction.",
        "",
        "## MLP",
        mlp_comparison.to_csv(index=False).strip(),
        "",
        "## SHAP",
        "SHAP feature importance is saved for the Random Forest extension. SHAP explanations use the untouched test set.",
        "",
        "## LIME",
        f"Selected test row: {lime_result['test_row']}",
        f"Predicted churn probability: {lime_result['predicted_probability_churn']:.4f}",
        "The interactive explanation is saved as `lime_mlp_churn_explanation.html`.",
    ]
    (TABLES_DIR / "extension_analysis.md").write_text(
        "\n".join(analysis),
        encoding="utf-8",
    )
    return {
        "mlp_comparison": mlp_comparison,
        "shap_metrics": shap_metrics,
        "lime": lime_result,
    }


if __name__ == "__main__":
    run_all_extensions()
