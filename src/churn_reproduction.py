"""Reusable data and evaluation functions for the churn reproduction notebooks."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
RAW_CSV = ROOT / "data" / "raw" / "Churn_Modelling.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
FIGURES_DIR = ROOT / "outputs" / "figures"
TABLES_DIR = ROOT / "outputs" / "tables"
TARGET = "Exited"
SEED = 42
TEST_SIZE = 0.20
IDENTIFIER_COLUMNS = ["RowNumber", "CustomerId"]
HIGH_CARDINALITY_COLUMNS = ["Surname"]
CATEGORICAL_COLUMNS = ["Geography", "Gender"]
NUMERIC_FOR_SCALE = [
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
]

PAPER_METRICS = pd.DataFrame(
    [
        ("Decision Tree", 0.79, 0.77, 0.78, 0.77),
        ("Random Forest", 0.84, 0.84, 0.84, 0.84),
        ("SVC", 0.83, 0.72, 0.73, 0.72),
        ("KNN", 0.80, 0.71, 0.74, 0.71),
        ("XGBoost", 0.85, 0.85, 0.85, 0.85),
        ("Voting Classifier without SMOTE", 0.87, 0.87, 0.80, 0.87),
        ("Voting Classifier with SMOTE", 0.90, 0.90, 0.90, 0.90),
    ],
    columns=["model", "precision", "recall", "f1", "accuracy"],
)


def ensure_output_dirs() -> None:
    for path in (PROCESSED_DIR, FIGURES_DIR, TABLES_DIR):
        path.mkdir(parents=True, exist_ok=True)


def load_source() -> pd.DataFrame:
    if not RAW_CSV.is_file():
        raise FileNotFoundError(f"Original dataset was not found: {RAW_CSV}")
    return pd.read_csv(RAW_CSV)


def save_inspection_tables(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    ensure_output_dirs()
    schema = pd.DataFrame(
        {
            "column": data.columns,
            "dtype": data.dtypes.astype(str).values,
            "non_null_count": data.notna().sum().values,
            "unique_values": data.nunique(dropna=False).values,
        }
    )
    missing = pd.DataFrame(
        {
            "column": data.columns,
            "missing_count": data.isna().sum().values,
            "missing_percentage": (data.isna().mean().values * 100).round(2),
        }
    )
    class_counts = data[TARGET].value_counts().reindex([0, 1], fill_value=0)
    class_balance = pd.DataFrame(
        {
            "Exited": [0, 1],
            "class": ["Non-churner", "Churner"],
            "count": [int(class_counts.loc[0]), int(class_counts.loc[1])],
            "percentage": [
                round(class_counts.loc[0] / len(data) * 100, 2),
                round(class_counts.loc[1] / len(data) * 100, 2),
            ],
        }
    )
    duplicate_summary = pd.DataFrame(
        {"duplicate_rows": [int(data.duplicated().sum())]}
    )
    numeric_description = data.describe(include="all").transpose().reset_index(
        names="column"
    )
    dataset_summary = pd.DataFrame(
        [
            {"measure": "rows", "value": len(data)},
            {"measure": "columns", "value": data.shape[1]},
            {"measure": "missing_cells", "value": int(data.isna().sum().sum())},
            {"measure": "duplicate_rows", "value": int(data.duplicated().sum())},
            {"measure": "churners", "value": int(class_counts.loc[1])},
            {"measure": "non_churners", "value": int(class_counts.loc[0])},
        ]
    )
    tables = {
        "dataset_schema": schema,
        "missing_values": missing,
        "class_distribution": class_balance,
        "duplicate_summary": duplicate_summary,
        "descriptive_statistics": numeric_description,
        "dataset_summary": dataset_summary,
    }
    for name, table in tables.items():
        table.to_csv(TABLES_DIR / f"{name}.csv", index=False)
    return tables


def run_eda(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Create reproducible univariate, bivariate, and multivariate EDA outputs."""
    ensure_output_dirs()
    numeric_features = [
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    for feature in numeric_features:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(data=data, x=feature, kde=True, ax=ax, color="#4477AA")
        ax.set_title(f"Distribution of {feature}")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"eda_univariate_{feature}.png", dpi=150)
        plt.close(fig)

    for feature in [*CATEGORICAL_COLUMNS, TARGET]:
        plot_data = data
        title = feature
        output_name = feature.lower()
        if feature == "Surname":
            continue
        fig, ax = plt.subplots(figsize=(8, 4))
        if feature in CATEGORICAL_COLUMNS:
            order = data[feature].value_counts().index
            sns.countplot(data=plot_data, x=feature, order=order, hue=TARGET, ax=ax)
            ax.tick_params(axis="x", rotation=25)
        else:
            sns.countplot(data=plot_data, x=feature, ax=ax)
        ax.set_title(f"Counts for {title}")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"eda_univariate_{output_name}.png", dpi=150)
        plt.close(fig)

    surname_counts = data["Surname"].value_counts().head(20).sort_values()
    fig, ax = plt.subplots(figsize=(9, 7))
    surname_counts.plot.barh(ax=ax, color="#4477AA")
    ax.set_title("20 most frequent surnames")
    ax.set_xlabel("Customer count")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_univariate_surname_top20.png", dpi=150)
    plt.close(fig)

    churn_rates = {}
    for feature in [*CATEGORICAL_COLUMNS, "NumOfProducts"]:
        rates = (
            data.groupby(feature, observed=True)[TARGET]
            .agg(churners="sum", customers="count", churn_rate="mean")
            .reset_index()
        )
        rates["churn_rate_percent"] = rates["churn_rate"] * 100
        rates.to_csv(TABLES_DIR / f"eda_churn_rate_by_{feature.lower()}.csv", index=False)
        churn_rates[feature] = rates
        chart_data = rates
        if feature == "Surname":
            chart_data = rates.nlargest(15, "customers").sort_values("customers")
        fig, ax = plt.subplots(figsize=(9, max(4, min(12, len(chart_data) * 0.25))))
        if feature in CATEGORICAL_COLUMNS and feature != "Surname":
            sns.barplot(data=chart_data, x=feature, y="churn_rate_percent", ax=ax)
        else:
            sns.barplot(data=chart_data, x="churn_rate_percent", y=feature, ax=ax)
        ax.set_title(f"Churn rate by {feature}")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"eda_churn_rate_by_{feature.lower()}.png", dpi=150)
        plt.close(fig)

    for feature in numeric_features:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.boxplot(data=data, x=TARGET, y=feature, ax=ax)
        ax.set_title(f"{feature} by churn outcome")
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"eda_bivariate_{feature}_by_exited.png", dpi=150)
        plt.close(fig)

    for feature in [*CATEGORICAL_COLUMNS, "Surname"]:
        plot_data = data
        if feature == "Surname":
            top = data["Surname"].value_counts().head(15).index
            plot_data = data[data["Surname"].isin(top)]
        fig, ax = plt.subplots(figsize=(10, 5))
        order = plot_data[feature].value_counts().index
        sns.countplot(data=plot_data, x=feature, hue=TARGET, order=order, ax=ax)
        ax.tick_params(axis="x", rotation=45)
        ax.set_title(
            "Top 15 surnames by churn outcome"
            if feature == "Surname"
            else f"{feature} by churn outcome"
        )
        fig.tight_layout()
        fig.savefig(FIGURES_DIR / f"eda_bivariate_{feature.lower()}_by_exited.png", dpi=150)
        plt.close(fig)

    scatter_specs = [
        ("CreditScore", "Balance"),
        ("Age", "EstimatedSalary"),
        ("Tenure", "NumOfProducts"),
    ]
    scatter_data = data.sample(n=min(4_000, len(data)), random_state=SEED)
    for x_feature, y_feature in scatter_specs:
        fig, ax = plt.subplots(figsize=(7, 5))
        sns.scatterplot(
            data=scatter_data,
            x=x_feature,
            y=y_feature,
            hue=TARGET,
            alpha=0.55,
            s=20,
            ax=ax,
        )
        ax.set_title(f"{x_feature} vs {y_feature} by churn")
        fig.tight_layout()
        fig.savefig(
            FIGURES_DIR / f"eda_multivariate_{x_feature.lower()}_{y_feature.lower()}.png",
            dpi=150,
        )
        plt.close(fig)

    numeric = data.select_dtypes(include="number").drop(
        columns=IDENTIFIER_COLUMNS, errors="ignore"
    )
    correlation = numeric.corr()
    correlation.to_csv(TABLES_DIR / "numeric_correlation_matrix.csv")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(correlation, cmap="coolwarm", center=0, annot=True, fmt=".2f", ax=ax)
    ax.set_title("Numerical correlation matrix")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_correlation_heatmap.png", dpi=150)
    plt.close(fig)

    age_bins = [0, 25, 35, 45, 55, 65, np.inf]
    age_labels = ["<=25", "26-35", "36-45", "46-55", "56-65", "65+"]
    age_data = data.assign(
        age_group=pd.cut(data["Age"], bins=age_bins, labels=age_labels, include_lowest=True)
    )
    age_rates = (
        age_data.groupby("age_group", observed=True)[TARGET]
        .agg(churners="sum", customers="count", churn_rate="mean")
        .reset_index()
    )
    age_rates["churn_rate_percent"] = age_rates["churn_rate"] * 100
    age_rates.to_csv(TABLES_DIR / "eda_churn_rate_by_age_group.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4))
    sns.barplot(data=age_rates, x="age_group", y="churn_rate_percent", ax=ax)
    ax.set_title("Churn rate by age group")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eda_churn_rate_by_age_group.png", dpi=150)
    plt.close(fig)
    return {"correlation_matrix": correlation, "age_group_churn_rates": age_rates, **churn_rates}


def prepare_splits(data: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split raw rows first, then fit encoders/scalers using training rows only."""
    ensure_output_dirs()
    data = load_source() if data is None else data.copy()
    X = data.drop(
        columns=[TARGET, *IDENTIFIER_COLUMNS, *HIGH_CARDINALITY_COLUMNS]
    )
    y = data[TARGET].astype(int)
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )
    numeric_features = [name for name in X.columns if name not in CATEGORICAL_COLUMNS]
    transformer = ColumnTransformer(
        [
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    train_matrix = transformer.fit_transform(X_train)
    test_matrix = transformer.transform(X_test)
    feature_names = transformer.get_feature_names_out()
    train = pd.DataFrame(train_matrix, columns=feature_names, index=X_train.index)
    test = pd.DataFrame(test_matrix, columns=feature_names, index=X_test.index)
    train[TARGET] = y_train
    test[TARGET] = y_test

    scaler = transformer.named_transformers_["numeric"]
    pd.DataFrame(
        {
            "feature": numeric_features,
            "training_mean": scaler.mean_,
            "training_scale": scaler.scale_,
        }
    ).to_csv(TABLES_DIR / "training_scaler_statistics.csv", index=False)
    train.to_csv(PROCESSED_DIR / "train_preprocessed.csv", index=False)
    test.to_csv(PROCESSED_DIR / "test_preprocessed.csv", index=False)

    smote = SMOTE(random_state=SEED)
    X_resampled, y_resampled = smote.fit_resample(
        train.drop(columns=TARGET), train[TARGET]
    )
    train_smote = pd.DataFrame(X_resampled, columns=feature_names)
    train_smote[TARGET] = y_resampled
    train_smote.to_csv(PROCESSED_DIR / "train_smote.csv", index=False)
    summary = pd.DataFrame(
        [
            {"split": "train_before_SMOTE", "rows": len(train), "features": len(feature_names)},
            {"split": "train_after_SMOTE", "rows": len(train_smote), "features": len(feature_names)},
            {"split": "test_untouched", "rows": len(test), "features": len(feature_names)},
        ]
    )
    summary.to_csv(TABLES_DIR / "preprocessing_split_dimensions.csv", index=False)
    class_rows = []
    for split_name, frame in [
        ("train_before_SMOTE", train),
        ("train_after_SMOTE", train_smote),
        ("test_untouched", test),
    ]:
        counts = frame[TARGET].value_counts().reindex([0, 1], fill_value=0)
        for label, class_name in [(0, "Non-churner"), (1, "Churner")]:
            class_rows.append(
                {
                    "split": split_name,
                    "Exited": label,
                    "class": class_name,
                    "count": int(counts.loc[label]),
                }
            )
    pd.DataFrame(class_rows).to_csv(
        TABLES_DIR / "smote_class_distribution.csv", index=False
    )
    return train, test


def save_experiment_settings() -> Path:
    import imblearn
    import sklearn
    import xgboost

    ensure_output_dirs()
    settings = {
        "dataset": "data/raw/Churn_Modelling.csv",
        "test_size": TEST_SIZE,
        "train_size": 1 - TEST_SIZE,
        "random_state": SEED,
        "stratify": TARGET,
        "target": TARGET,
        "excluded_identifiers": IDENTIFIER_COLUMNS,
        "excluded_high_cardinality": HIGH_CARDINALITY_COLUMNS,
        "one_hot_encoded": CATEGORICAL_COLUMNS,
        "scaled_numeric_features": NUMERIC_FOR_SCALE,
        "outlier_filtering": "descriptive full-data IQR only; not used in baseline model training",
        "smote": {"random_state": SEED, "applied_to": "training split only"},
        "estimator_parameters": {
            "DecisionTreeClassifier": {"random_state": SEED},
            "RandomForestClassifier": {"random_state": SEED, "n_jobs": 1, "other": "library defaults"},
            "SVC": {"random_state": SEED, "probability": "False for individuals/hard; True for soft voting"},
            "KNeighborsClassifier": "library defaults",
            "XGBClassifier": {
                "random_state": SEED,
                "n_jobs": 1,
                "eval_metric": "logloss",
                "other": "library defaults",
            },
            "VotingClassifier": {"voting": ["hard", "soft"], "weights": "equal"},
        },
        "package_versions": {
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "scikit-learn": sklearn.__version__,
            "imbalanced-learn": imblearn.__version__,
            "xgboost": xgboost.__version__,
        },
    }
    path = TABLES_DIR / "experiment_settings.json"
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return path


def load_processed_splits(
    smote: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train_path = PROCESSED_DIR / ("train_smote.csv" if smote else "train_preprocessed.csv")
    test_path = PROCESSED_DIR / "test_preprocessed.csv"
    if not train_path.is_file() or not test_path.is_file():
        raise FileNotFoundError(
            "Run notebook 04_data_preprocessing.ipynb first to create the shared splits."
        )
    train_frame = pd.read_csv(train_path)
    test_frame = pd.read_csv(test_path)
    return (
        train_frame.drop(columns=TARGET),
        train_frame[TARGET].astype(int),
        test_frame.drop(columns=TARGET),
        test_frame[TARGET].astype(int),
    )


def make_classifiers(svc_probability: bool = False) -> dict[str, Any]:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier
    from xgboost import XGBClassifier

    return {
        "Decision Tree": DecisionTreeClassifier(random_state=SEED),
        "Random Forest": RandomForestClassifier(random_state=SEED, n_jobs=1),
        "SVC": SVC(probability=svc_probability, random_state=SEED),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(random_state=SEED, n_jobs=1, eval_metric="logloss"),
    }


def safe_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


def evaluate_and_save(
    name: str,
    estimator: Any,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> dict[str, Any]:
    """Fit one configuration and persist its metrics, predictions, and confusion matrix."""
    ensure_output_dirs()
    estimator.fit(X_train, y_train)
    predictions = estimator.predict(X_test)
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["Non-churner", "Churner"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    metrics = {
        "model": name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision_score(y_test, predictions, average="macro", zero_division=0),
        "recall_macro": recall_score(y_test, predictions, average="macro", zero_division=0),
        "f1_macro": f1_score(y_test, predictions, average="macro", zero_division=0),
        "precision_weighted": precision_score(y_test, predictions, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_test, predictions, average="weighted", zero_division=0),
        "f1_weighted": f1_score(y_test, predictions, average="weighted", zero_division=0),
        "churn_precision": report["Churner"]["precision"],
        "churn_recall": report["Churner"]["recall"],
        "churn_f1": report["Churner"]["f1-score"],
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "parameters": json.dumps(estimator.get_params(deep=True), default=str, sort_keys=True),
    }
    stem = safe_name(name)
    pd.DataFrame([metrics]).to_csv(TABLES_DIR / f"{stem}_metrics.csv", index=False)
    pd.DataFrame(report).transpose().rename_axis("class_or_average").to_csv(
        TABLES_DIR / f"{stem}_classification_report.csv"
    )
    pd.DataFrame(
        matrix,
        index=["actual_non_churner", "actual_churner"],
        columns=["predicted_non_churner", "predicted_churner"],
    ).to_csv(TABLES_DIR / f"{stem}_confusion_matrix.csv")
    pd.DataFrame(
        {"actual": y_test.to_numpy(), "predicted": predictions}
    ).to_csv(TABLES_DIR / f"{stem}_predictions.csv", index=False)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Non-churner", "Churner"],
        yticklabels=["Non-churner", "Churner"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion matrix: {name}")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"{stem}_confusion_matrix.png", dpi=160)
    plt.close(fig)
    return metrics


def evaluate_individual_models(smote: bool = False) -> pd.DataFrame:
    X_train, y_train, X_test, y_test = load_processed_splits(smote=smote)
    prefix = "SMOTE - " if smote else ""
    rows = [
        evaluate_and_save(
            f"{prefix}{name}", estimator, X_train, y_train, X_test, y_test
        )
        for name, estimator in make_classifiers().items()
    ]
    return pd.DataFrame(rows)


def evaluate_voting(smote: bool = False) -> pd.DataFrame:
    from sklearn.ensemble import VotingClassifier

    X_train, y_train, X_test, y_test = load_processed_splits(smote=smote)
    prefix = "Voting Classifier"
    if smote:
        prefix += " with SMOTE"
    else:
        prefix += " without SMOTE"
    rows = []
    for voting in ("hard", "soft"):
        estimators = list(make_classifiers(svc_probability=(voting == "soft")).items())
        ensemble = VotingClassifier(
            estimators=estimators,
            voting=voting,
            n_jobs=1,
        )
        rows.append(
            evaluate_and_save(
                f"{prefix} ({voting.title()} Voting)",
                ensemble,
                X_train,
                y_train,
                X_test,
                y_test,
            )
        )
    return pd.DataFrame(rows)


def collect_experiment_metrics() -> pd.DataFrame:
    paths = sorted(
        path
        for path in TABLES_DIR.glob("*_metrics.csv")
        if path.name
        not in {"actual_vs_paper_metrics.csv", "paper_reported_metrics.csv"}
    )
    if not paths:
        raise FileNotFoundError("No experiment metrics found. Run notebooks 05-07 first.")
    metrics = pd.concat([pd.read_csv(path) for path in paths], ignore_index=True)
    metrics = metrics.drop_duplicates(subset=["model"], keep="last")
    metrics.to_csv(TABLES_DIR / "actual_model_comparison.csv", index=False)
    return metrics


def save_paper_reference() -> pd.DataFrame:
    ensure_output_dirs()
    PAPER_METRICS.to_csv(TABLES_DIR / "paper_reported_metrics.csv", index=False)
    return PAPER_METRICS.copy()


def save_model_comparison_chart(actual: pd.DataFrame) -> None:
    metric_names = ["precision", "recall", "f1", "accuracy"]
    actual_rows = actual.copy()
    actual_rows["precision"] = actual_rows["precision_weighted"]
    actual_rows["recall"] = actual_rows["recall_weighted"]
    actual_rows["f1"] = actual_rows["f1_weighted"]
    selected_actual = actual_rows[["model", *metric_names]].copy()
    paper = PAPER_METRICS.copy()
    combined = pd.concat(
        [
            selected_actual.assign(source="Our experiment"),
            paper.assign(source="Paper-reported"),
        ],
        ignore_index=True,
    )
    combined.to_csv(TABLES_DIR / "actual_vs_paper_metrics.csv", index=False)
    short_names = {
        "Decision Tree": "Decision Tree",
        "Random Forest": "Random Forest",
        "Voting Classifier without SMOTE": "Voting (no SMOTE)",
        "Voting Classifier with SMOTE": "Voting (SMOTE)",
        "Voting Classifier without SMOTE (Hard Voting)": "Voting no SMOTE - hard",
        "Voting Classifier without SMOTE (Soft Voting)": "Voting no SMOTE - soft",
        "Voting Classifier with SMOTE (Hard Voting)": "Voting SMOTE - hard",
        "Voting Classifier with SMOTE (Soft Voting)": "Voting SMOTE - soft",
        "SMOTE - Decision Tree": "SMOTE - Decision Tree",
        "SMOTE - Random Forest": "SMOTE - Random Forest",
        "SMOTE - SVC": "SMOTE - SVC",
        "SMOTE - KNN": "SMOTE - KNN",
        "SMOTE - XGBoost": "SMOTE - XGBoost",
    }
    combined["plot_model"] = combined["model"].map(short_names).fillna(combined["model"])
    melted = combined.melt(
        id_vars=["model", "plot_model", "source"],
        value_vars=metric_names,
        var_name="metric",
        value_name="score",
    )
    fig, axes = plt.subplots(1, 2, figsize=(22, 8), sharey=True)
    for ax, source in zip(axes, ["Our experiment", "Paper-reported"]):
        sns.barplot(
            data=melted[melted["source"] == source],
            x="plot_model",
            y="score",
            hue="metric",
            ax=ax,
        )
        ax.set_ylim(0, 1)
        ax.set_ylabel("Score")
        ax.set_xlabel("Model")
        ax.set_title(source)
        ax.tick_params(axis="x", rotation=35, labelsize=8)
        ax.legend(title="Metric")
    fig.suptitle("Actual weighted metrics and paper-reported values (shown separately)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / "actual_vs_paper_model_comparison.png", dpi=160)
    plt.close(fig)


def build_final_analysis(actual: pd.DataFrame) -> str:
    """Summarize measured results, explicitly identifying the evaluation definitions."""
    individual = actual[~actual["model"].str.startswith(("Voting", "SMOTE -"))]
    best = individual.sort_values("f1_weighted", ascending=False).iloc[0]
    best_churn_recall = actual.sort_values("churn_recall", ascending=False).iloc[0]
    voting = actual[actual["model"].str.contains("Voting Classifier", case=False)]
    smote_vote_mask = voting["model"].str.contains("with SMOTE", case=False)
    baseline_vote = voting[~smote_vote_mask]
    smote_vote = voting[smote_vote_mask]
    best_vote = baseline_vote.sort_values("f1_weighted", ascending=False).iloc[0]
    best_smote_vote = smote_vote.sort_values("f1_weighted", ascending=False).iloc[0]
    hard_baseline = baseline_vote[baseline_vote["model"].str.contains("Hard Voting")]
    hard_smote = smote_vote[smote_vote["model"].str.contains("Hard Voting")]
    soft_baseline = baseline_vote[baseline_vote["model"].str.contains("Soft Voting")]
    soft_smote = smote_vote[smote_vote["model"].str.contains("Soft Voting")]
    reference = PAPER_METRICS.set_index("model")
    our_reference_models = {
        "Decision Tree": "Decision Tree",
        "Random Forest": "Random Forest",
        "SVC": "SVC",
        "KNN": "KNN",
        "XGBoost": "XGBoost",
    }
    lines = [
        "# Results and discussion",
        "",
        "The figures below are calculated from this run's held-out test predictions. Weighted averages are used when comparing a single scalar metric; churn-class precision, recall, and F1 are also saved in `actual_model_comparison.csv`. These are not substituted for the paper's reported values.",
        "",
        f"- Best individual classifier by weighted F1: **{best['model']}** (F1={best['f1_weighted']:.3f}, accuracy={best['accuracy']:.3f}).",
        f"- Highest observed churn recall: **{best_churn_recall['model']}** (recall={best_churn_recall['churn_recall']:.3f}, precision={best_churn_recall['churn_precision']:.3f}, churn F1={best_churn_recall['churn_f1']:.3f}).",
        f"- Best baseline voting configuration: **{best_vote['model']}** (weighted F1={best_vote['f1_weighted']:.3f}, accuracy={best_vote['accuracy']:.3f}).",
        f"- Best SMOTE voting configuration: **{best_smote_vote['model']}** (weighted F1={best_smote_vote['f1_weighted']:.3f}, accuracy={best_smote_vote['accuracy']:.3f}).",
        f"- Hard-voting SMOTE change: churn precision {hard_smote.iloc[0]['churn_precision'] - hard_baseline.iloc[0]['churn_precision']:+.3f}, churn recall {hard_smote.iloc[0]['churn_recall'] - hard_baseline.iloc[0]['churn_recall']:+.3f}, churn F1 {hard_smote.iloc[0]['churn_f1'] - hard_baseline.iloc[0]['churn_f1']:+.3f}, weighted F1 {hard_smote.iloc[0]['f1_weighted'] - hard_baseline.iloc[0]['f1_weighted']:+.3f}.",
        f"- Soft-voting SMOTE change: churn precision {soft_smote.iloc[0]['churn_precision'] - soft_baseline.iloc[0]['churn_precision']:+.3f}, churn recall {soft_smote.iloc[0]['churn_recall'] - soft_baseline.iloc[0]['churn_recall']:+.3f}, churn F1 {soft_smote.iloc[0]['churn_f1'] - soft_baseline.iloc[0]['churn_f1']:+.3f}, weighted F1 {soft_smote.iloc[0]['f1_weighted'] - soft_baseline.iloc[0]['f1_weighted']:+.3f}.",
        f"- The best SMOTE voting accuracy observed here is {best_smote_vote['accuracy']:.3f}, below the paper-reported 0.900; differences should be interpreted with the documented methodology caveats.",
        "",
        "## Interpretation and limitations",
        "",
        "- Churn recall measures the fraction of actual churners detected; churn precision measures how many predicted churners actually churned. Use the per-class reports and confusion matrices rather than accuracy alone when assessing minority-class performance.",
        "- The split ratio, random seed, estimator defaults, exact categorical handling, scaling method, and SMOTE implementation are not fully specified in the paper. This experiment documents its own choices and cannot guarantee an exact numerical reproduction.",
        "- The paper reports full-dataset class counts after balancing, whereas this implementation follows the no-leakage rule and applies SMOTE only to the 80% training split. Synthetic training counts therefore differ.",
        "- IQR boundaries and removal counts are computed descriptively over the original dataset, but the filtered full-dataset file is not used for model training. This avoids using test-set distribution to define the baseline training procedure.",
        "- Standard SMOTE is applied to the one-hot encoded training features, so synthetic rows may contain fractional indicator values. A categorical-aware sampler would be a separate implementation choice.",
        "- The paper's Table 1 metrics and our experiment's weighted metrics may use different averaging definitions. The paper does not provide enough detail here to equate them; interpret the side-by-side chart as a reference, not a strict apples-to-apples benchmark.",
        "- The experiment does not tune hyperparameters, apply formal feature selection, or train models on the test set. Any extension should use a validation protocol and preserve the untouched test set.",
        "",
        "## Paper-reported model values",
        "",
        "The values from Table 1 are stored separately in `outputs/tables/paper_reported_metrics.csv`; actual results are in `actual_model_comparison.csv`.",
    ]
    comparisons = []
    for actual_name, paper_name in our_reference_models.items():
        result = actual[actual["model"] == actual_name]
        if result.empty:
            continue
        paper_row = reference.loc[paper_name]
        metric_row = result.iloc[0]
        comparisons.append(
            f"- {actual_name}: actual accuracy={metric_row['accuracy']:.3f}, "
            f"weighted F1={metric_row['f1_weighted']:.3f}; "
            f"paper Table 1 accuracy={paper_row['accuracy']:.2f}, "
            f"F1={paper_row['f1']:.2f}."
        )
    lines.extend(comparisons)
    return "\n".join(lines)
