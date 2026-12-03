"""Učitava sačuvani model i vraća ishod sa verovatnoćom."""

from collections.abc import Mapping
from pathlib import Path

import joblib
import pandas as pd

from src.config import CLASS_NAMES, FEATURE_COLUMNS, MODEL_PATH


def load_model(path: Path = MODEL_PATH):
    if not path.exists():
        raise FileNotFoundError(
            "Model nije sačuvan. Prvo pokrenite: python main.py"
        )
    return joblib.load(path)


def predict_student(model, features: Mapping) -> dict:
    """Predviđa ishod iz sirovih vrednosti, istim kolonama kao pri treniranju."""
    missing = [column for column in FEATURE_COLUMNS if column not in features]
    if missing:
        raise ValueError(f"Nedostaju atributi: {missing}")

    frame = pd.DataFrame([{column: features[column] for column in FEATURE_COLUMNS}])
    probabilities = model.predict_proba(frame)[0]
    classes = [int(label) for label in model.named_steps["model"].classes_]
    by_class = {label: float(probability) for label, probability in zip(classes, probabilities)}
    predicted = int(model.predict(frame)[0])
    return {
        "klasa": predicted,
        "ishod": CLASS_NAMES[predicted],
        "verovatnoca_polaganja": by_class.get(1, 0.0),
        "verovatnoca_pada": by_class.get(0, 0.0),
    }
