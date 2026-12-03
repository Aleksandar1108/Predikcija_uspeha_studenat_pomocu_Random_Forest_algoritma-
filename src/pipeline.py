"""Spaja učitavanje, pripremu, treniranje, evaluaciju i čuvanje rezultata."""

import joblib

from src.config import (
    COMPARISON_PLOT,
    CONFUSION_PLOT,
    CORRELATION_PLOT,
    CV_METRICS_PATH,
    DISTRIBUTION_PLOT,
    FIGURES_DIR,
    GRID_PATH,
    IMPORTANCE_PATH,
    IMPORTANCE_PLOT,
    METRICS_PATH,
    MODEL_PATH,
    MODEL_RF,
    OUTPUTS_DIR,
    REPORT_PATH,
    ROC_PLOT,
)
from src.data.loader import describe_dataset, load_dataset
from src.data.preprocessor import (
    features_and_target,
    prepare_dataframe,
    preprocessing_notes,
    split_dataset,
)
from src.evaluation.importance import feature_importance
from src.evaluation.metrics import cv_to_frame, evaluate_model, to_frame
from src.evaluation.report import build_report
from src.models.trainer import train_models
from src.visualization.plots import (
    save_comparison,
    save_confusion,
    save_correlation,
    save_distributions,
    save_importance,
    save_roc,
)


def run() -> None:
    print("Učitavanje podataka...")
    raw = load_dataset()
    summary = describe_dataset(raw)
    dataset = prepare_dataframe(raw)
    features, target = features_and_target(dataset)
    x_train, x_test, y_train, y_test = split_dataset(features, target)

    print("Treniranje modela (GridSearchCV može da potraje minut)...")
    training = train_models(x_train, y_train)

    results = []
    for name, model in training.models.items():
        predicted = model.predict(x_test)
        probabilities = model.predict_proba(x_test)
        classes = list(model.named_steps["model"].classes_)
        positive_index = classes.index(1)
        results.append(
            evaluate_model(name, y_test, predicted, probabilities[:, positive_index])
        )

    importance = feature_importance(training.models[MODEL_RF])
    metrics = to_frame(results)
    cv_table = cv_to_frame(training.cv_metrics)
    report = build_report(
        data_summary=summary,
        preprocessing=preprocessing_notes(),
        y_train=y_train,
        y_test=y_test,
        best_params=training.best_params,
        best_cv_score=training.best_cv_score,
        combination_count=len(training.search_table),
        cv_table=cv_table,
        metrics=metrics,
        results=results,
        importance=importance,
    )

    print("Čuvanje modela, metrika i grafika...")
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(training.models[MODEL_RF], MODEL_PATH)
    metrics.to_csv(METRICS_PATH, index=False, encoding="utf-8-sig", float_format="%.4f")
    cv_table.to_csv(CV_METRICS_PATH, index=False, encoding="utf-8-sig", float_format="%.4f")
    training.search_table.to_csv(
        GRID_PATH, index=False, encoding="utf-8-sig", float_format="%.4f"
    )
    importance.to_csv(
        IMPORTANCE_PATH, index=False, encoding="utf-8-sig", float_format="%.4f"
    )
    save_distributions(dataset, DISTRIBUTION_PLOT)
    save_correlation(dataset, CORRELATION_PLOT)
    save_confusion(results, CONFUSION_PLOT)
    save_roc(results, ROC_PLOT)
    save_importance(importance, IMPORTANCE_PLOT)
    save_comparison(
        _cv_plot_rows(training.cv_metrics),
        COMPARISON_PLOT,
        title="Poređenje modela, 5-struka unakrsna validacija",
    )
    REPORT_PATH.write_text(report, encoding="utf-8")

    print()
    print(report)
    print("Aplikacija: streamlit run app.py")


def _cv_plot_rows(cv_metrics: dict[str, dict[str, float]]) -> list[dict]:
    rows = []
    for name, scores in cv_metrics.items():
        rows.append(
            {
                "name": name,
                "accuracy": scores["accuracy"],
                "f1_macro": scores["f1_macro"],
                "recall": {0: scores["recall_fail"]},
                "roc_auc": scores["roc_auc"],
            }
        )
    return rows
