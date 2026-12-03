"""Tekstualni izveštaj za odbranu: podaci, podešavanja, metrike, važnost."""

import pandas as pd

from src.config import (
    ARTIFACTS,
    CLASS_NAMES,
    CV_FOLDS,
    DT_PARAMS,
    LR_PARAMS,
    MODEL_RF,
    RF_FIXED_PARAMS,
    ROOT,
    TEST_SIZE,
)


def build_report(
    data_summary: str,
    preprocessing: str,
    y_train: pd.Series,
    y_test: pd.Series,
    best_params: dict,
    best_cv_score: float,
    combination_count: int,
    cv_table: pd.DataFrame,
    metrics: pd.DataFrame,
    results: list[dict],
    importance: pd.DataFrame,
) -> str:
    sections = [
        _section("Podaci", data_summary),
        _section("Priprema", preprocessing),
        _section("Podela", _split_text(y_train, y_test)),
        _section("Modeli", _model_text(best_params, best_cv_score, combination_count)),
        _section("Unakrsna validacija", _cv_text(cv_table, y_test)),
        _section("Rezultati na test skupu", _metrics_text(metrics, results, y_train, y_test)),
        _section("Matrice konfuzije", _confusion_text(results)),
        _section("Važnost atributa", _importance_text(importance)),
        _section("Sačuvani fajlovi", _artifact_text()),
    ]
    return "\n\n".join(sections) + "\n"


def _section(title: str, body: str) -> str:
    return f"{title}\n{'-' * len(title)}\n{body}"


def _split_text(y_train: pd.Series, y_test: pd.Series) -> str:
    train_share = int(round((1 - TEST_SIZE) * 100))
    test_share = int(round(TEST_SIZE * 100))
    return "\n".join(
        [
            _count_line("Trening", y_train),
            _count_line("Test", y_test),
            f"Odnos {train_share}:{test_share}, stratifikovano.",
        ]
    )


def _count_line(title: str, target: pd.Series) -> str:
    passed = int((target == 1).sum())
    failed = int((target == 0).sum())
    return f"{title}: {len(target)} zapisa (položio {passed}, nije položio {failed})."


def _model_text(best_params: dict, best_cv_score: float, combination_count: int) -> str:
    lines = [
        "Random Forest je ansambl stabala: bootstrap uzorkovanje (bagging),",
        "Gini nečistoća, slučajan skup atributa pri svakoj podeli i glasanje većine.",
        "Fiksna podešavanja Random Forest:",
    ]
    lines.extend(_format_params(RF_FIXED_PARAMS))
    lines.append(
        f"Hiperparametri su birani {CV_FOLDS}-strukom stratifikovanom unakrsnom validacijom, metrika F1-macro."
    )
    lines.append(f"Ispitano kombinacija: {combination_count}.")
    lines.append(f"Najbolji CV F1-macro: {best_cv_score:.3f}.")
    lines.append("Izabrana kombinacija:")
    for key, value in best_params.items():
        label = key.replace("model__", "")
        shown = "bez ograničenja" if value is None else value
        lines.append(f"  {label}: {shown}")
    lines.append("Logistička regresija:")
    lines.extend(_format_params(LR_PARAMS))
    lines.append("Stablo odlučivanja:")
    lines.extend(_format_params(DT_PARAMS))
    lines.append(f"Model koji se čuva za aplikaciju: {MODEL_RF}.")
    return "\n".join(lines)


def _format_params(params: dict) -> list[str]:
    return [f"  {key}: {value}" for key, value in params.items()]


def _cv_text(table: pd.DataFrame, y_test: pd.Series) -> str:
    failed = int((y_test == 0).sum())
    rendered = table.to_string(index=False, float_format=lambda value: f"{value:.3f}")
    return "\n".join(
        [
            rendered,
            "",
            (
                f"Prosek {CV_FOLDS} stratifikovanih foldova na trening skupu. "
                "Hiperparametri Random Forest modela birani su po F1-macro."
            ),
            (
                f"Test skup ima samo {failed} učenika koji nisu položili, "
                "pa je unakrsna validacija stabilnija procena."
            ),
        ]
    )


def _metrics_text(
    metrics: pd.DataFrame,
    results: list[dict],
    y_train: pd.Series,
    y_test: pd.Series,
) -> str:
    majority = int(y_train.value_counts().idxmax())
    baseline = float((y_test == majority).mean())
    by_f1 = max(results, key=lambda item: item["f1_macro"])
    by_recall = max(results, key=lambda item: item["recall"][0])
    table = metrics.to_string(index=False, float_format=lambda value: f"{value:.3f}")
    notes = [
        table,
        "",
        (
            f"Tačnost većinskog modela (uvek '{CLASS_NAMES[majority]}') na test skupu: "
            f"{baseline:.3f}."
        ),
        "Klase su neuravnotežene, pa se tačnost čita zajedno sa odzivom za učenike koji nisu položili.",
        "Matrica konfuzije i ROC kriva odnose se na ovaj test skup.",
        f"Najveći F1-macro: {by_f1['name']} ({by_f1['f1_macro']:.3f}).",
        (
            f"Najveći odziv za klasu nije položio: {by_recall['name']} "
            f"({by_recall['recall'][0]:.3f})."
        ),
        "Raspodela i korelacija računaju se na celom skupu. Tabela iznad računa se samo na test skupu.",
    ]
    return "\n".join(notes)


def _confusion_text(results: list[dict]) -> str:
    blocks = []
    for result in results:
        matrix = result["confusion_matrix"]
        blocks.append(
            "\n".join(
                [
                    result["name"],
                    f"  stvarno nije položio, predviđeno nije položio: {int(matrix[0, 0])}",
                    f"  stvarno nije položio, predviđeno položio: {int(matrix[0, 1])}",
                    f"  stvarno položio, predviđeno nije položio: {int(matrix[1, 0])}",
                    f"  stvarno položio, predviđeno položio: {int(matrix[1, 1])}",
                ]
            )
        )
    return "\n".join(blocks)


def _importance_text(importance: pd.DataFrame) -> str:
    lines = ["Deset atributa sa najvećom važnošću (udeo, zbir je 1):"]
    for _, row in importance.head(10).iterrows():
        lines.append(f"  {row['naziv']}: {row['vaznost']:.3f}")
    lines.append("Nominalni atributi su zbir važnosti svojih one-hot kolona.")
    return "\n".join(lines)


def _artifact_text() -> str:
    return "\n".join(f"- {path.relative_to(ROOT)}" for path in ARTIFACTS)
