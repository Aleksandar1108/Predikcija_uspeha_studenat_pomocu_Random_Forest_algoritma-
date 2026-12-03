"""GridSearchCV za Random Forest i jednostavniji modeli za poređenje."""

from dataclasses import dataclass

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS,
    DT_PARAMS,
    LR_PARAMS,
    MODEL_DT,
    MODEL_LR,
    MODEL_RF,
    RANDOM_STATE,
    RF_FIXED_PARAMS,
    RF_PARAM_GRID,
)
from src.data.preprocessor import build_preprocessor
from src.evaluation.metrics import CV_SCORING, cv_means


@dataclass
class TrainingResult:
    models: dict[str, Pipeline]
    best_params: dict[str, object]
    best_cv_score: float
    search_table: pd.DataFrame
    cv_metrics: dict[str, dict[str, float]]


def train_models(features: pd.DataFrame, target: pd.Series) -> TrainingResult:
    """Trenira tri klasifikatora na trening skupu. Vraća i tabelu GridSearch pokušaja."""
    forest = Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", RandomForestClassifier(**RF_FIXED_PARAMS)),
        ]
    )
    search = GridSearchCV(
        estimator=forest,
        param_grid=RF_PARAM_GRID,
        scoring=CV_SCORING,
        cv=StratifiedKFold(
            n_splits=CV_FOLDS,
            shuffle=True,
            random_state=RANDOM_STATE,
        ),
        n_jobs=-1,
        refit="f1_macro",
    )
    search.fit(features, target)

    logistic = Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=True)),
            ("model", LogisticRegression(**LR_PARAMS)),
        ]
    )
    tree = Pipeline(
        steps=[
            ("prep", build_preprocessor(scale_numeric=False)),
            ("model", DecisionTreeClassifier(**DT_PARAMS)),
        ]
    )
    cv_metrics = {
        MODEL_RF: _selected_cv(search),
        MODEL_LR: cv_means(logistic, features, target),
        MODEL_DT: cv_means(tree, features, target),
    }
    logistic.fit(features, target)
    tree.fit(features, target)

    return TrainingResult(
        models={
            MODEL_RF: search.best_estimator_,
            MODEL_LR: logistic,
            MODEL_DT: tree,
        },
        best_params=dict(search.best_params_),
        best_cv_score=float(search.best_score_),
        search_table=_search_table(search.cv_results_),
        cv_metrics=cv_metrics,
    )


def _selected_cv(search: GridSearchCV) -> dict[str, float]:
    row = search.best_index_
    return {
        name: float(search.cv_results_[f"mean_test_{name}"][row])
        for name in CV_SCORING
    }


def _search_table(cv_results: dict) -> pd.DataFrame:
    frame = pd.DataFrame(cv_results)
    param_columns = [column for column in frame.columns if column.startswith("param_")]
    score_columns = [
        "mean_test_f1_macro",
        "std_test_f1_macro",
        "mean_test_accuracy",
        "mean_test_roc_auc",
        "mean_test_recall_fail",
        "rank_test_f1_macro",
    ]
    table = frame[param_columns + score_columns].copy()
    table.columns = [
        column.replace("param_model__", "").replace("param_", "") for column in table.columns
    ]
    table = table.rename(
        columns={
            "mean_test_f1_macro": "f1_macro_cv",
            "std_test_f1_macro": "f1_macro_cv_std",
            "mean_test_accuracy": "tacnost_cv",
            "mean_test_roc_auc": "roc_auc_cv",
            "mean_test_recall_fail": "odziv_nije_polozio_cv",
            "rank_test_f1_macro": "rang",
        }
    )
    if "max_depth" in table.columns:
        table["max_depth"] = table["max_depth"].map(_format_depth)
    return table.sort_values("rang").reset_index(drop=True)


def _format_depth(value: object) -> object:
    if value is None or value == "None":
        return "bez ograničenja"
    try:
        if pd.isna(value):
            return "bez ograničenja"
    except TypeError:
        return value
    return value
