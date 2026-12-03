"""Važnost originalnih atributa iz Random Forest modela."""

import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import FEATURE_LABELS, NOMINAL_COLUMNS


def feature_importance(pipeline: Pipeline) -> pd.DataFrame:
    """Zbira Gini važnost one-hot kolona nazad na originalni atribut."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        raise TypeError("Važnost atributa računa se za model zasnovan na stablima.")

    encoded_names = pipeline.named_steps["prep"].get_feature_names_out()
    detailed = pd.DataFrame(
        {
            "kod": encoded_names,
            "vaznost": model.feature_importances_,
        }
    )
    detailed["atribut"] = detailed["kod"].map(_original_attribute)
    grouped = (
        detailed.groupby("atribut", as_index=False)["vaznost"]
        .sum()
        .sort_values("vaznost", ascending=False)
        .reset_index(drop=True)
    )
    grouped["naziv"] = grouped["atribut"].map(lambda name: FEATURE_LABELS.get(name, name))
    total = float(grouped["vaznost"].sum())
    if total > 0:
        grouped["vaznost"] = grouped["vaznost"] / total
    return grouped[["atribut", "naziv", "vaznost"]]


def _original_attribute(encoded_name: str) -> str:
    prefix, raw = encoded_name.split("__", 1)
    if prefix == "nom":
        for column in NOMINAL_COLUMNS:
            if raw.startswith(f"{column}_"):
                return column
    return raw
