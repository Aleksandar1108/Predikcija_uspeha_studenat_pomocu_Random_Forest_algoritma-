"""Tačnost, preciznost, odziv, F1, matrica konfuzije, ROC AUC i unakrsna validacija."""

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import CV_FOLDS, RANDOM_STATE

CV_SCORING = {
    "accuracy": "accuracy",
    "precision_fail": make_scorer(precision_score, pos_label=0, zero_division=0),
    "recall_fail": make_scorer(recall_score, pos_label=0, zero_division=0),
    "f1_fail": make_scorer(f1_score, pos_label=0, zero_division=0),
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
}


def evaluate_model(
    name: str,
    y_true: pd.Series,
    y_pred,
    y_proba,
) -> dict:
    """Računa metrike na test skupu. Klasa 1 je položio, klasa 0 nije položio."""
    precision, recall, f1, _support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=[0, 1],
        zero_division=0,
    )
    fpr, tpr, _thresholds = roc_curve(y_true, y_proba, pos_label=1)
    return {
        "name": name,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": {0: float(precision[0]), 1: float(precision[1])},
        "recall": {0: float(recall[0]), 1: float(recall[1])},
        "f1": {0: float(f1[0]), 1: float(f1[1])},
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]),
        "fpr": fpr,
        "tpr": tpr,
    }


def to_frame(results: list[dict]) -> pd.DataFrame:
    """Tabela metrika, jedan red po modelu."""
    rows = []
    for result in results:
        rows.append(
            {
                "Model": result["name"],
                "Tačnost": result["accuracy"],
                "Preciznost (položio)": result["precision"][1],
                "Odziv (položio)": result["recall"][1],
                "F1 (položio)": result["f1"][1],
                "Preciznost (nije položio)": result["precision"][0],
                "Odziv (nije položio)": result["recall"][0],
                "F1 (nije položio)": result["f1"][0],
                "F1 macro": result["f1_macro"],
                "ROC AUC": result["roc_auc"],
            }
        )
    return pd.DataFrame(rows)


def cv_means(model, features: pd.DataFrame, target: pd.Series) -> dict[str, float]:
    """Prosek 5 stratifikovanih foldova. Ne dira odvojeni test skup."""
    scores = cross_validate(
        model,
        features,
        target,
        cv=StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE),
        scoring=CV_SCORING,
        n_jobs=-1,
    )
    return {name: float(scores[f"test_{name}"].mean()) for name in CV_SCORING}


def cv_to_frame(cv_metrics: dict[str, dict[str, float]]) -> pd.DataFrame:
    rows = []
    for name, scores in cv_metrics.items():
        rows.append(
            {
                "Model": name,
                "Tačnost": scores["accuracy"],
                "Preciznost (nije položio)": scores["precision_fail"],
                "Odziv (nije položio)": scores["recall_fail"],
                "F1 (nije položio)": scores["f1_fail"],
                "F1 macro": scores["f1_macro"],
                "ROC AUC": scores["roc_auc"],
            }
        )
    return pd.DataFrame(rows)
