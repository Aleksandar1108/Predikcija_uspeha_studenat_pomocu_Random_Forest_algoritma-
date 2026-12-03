"""Kodiranje atributa, ciljna klasa i stratifikovana podela."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    BINARY_CATEGORIES,
    BINARY_COLUMNS,
    EXCLUDED_GRADE_COLUMNS,
    FEATURE_COLUMNS,
    NOMINAL_COLUMNS,
    NUMERIC_COLUMNS,
    PASS_THRESHOLD,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)


def preprocessing_notes() -> str:
    """Opis pripreme, u istom obliku u kom je priprema i urađena."""
    return "\n".join(
        [
            f"Ciljna klasa: položio ako je G3 >= {PASS_THRESHOLD}, inače nije položio.",
            "G1 i G2 nisu ulaz. Veza sa završnom ocenom je jaka, pa bi model delovao tačnije nego što jeste.",
            "Nominalni atributi (zanimanje roditelja, razlog izbora škole, staratelj) kodiraju se one-hot postupkom.",
            "Binarni atributi kodiraju se vrednostima 0 i 1.",
            "Duplikati se uklanjaju pre podele. Ekstremni izostanci se proveravaju i zadržavaju.",
            "Random Forest i stablo odlučivanja ne skaliraju numeričke atribute.",
            "Logistička regresija standardizuje numeričke atribute jer joj skala ulaza menja rezultat.",
            "Podela na trening i test je stratifikovana zbog neuravnoteženih klasa.",
            "Svi modeli koriste class_weight='balanced'.",
        ]
    )


def prepare_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    """Proverava potpunost skupa i uklanja duplikate."""
    missing = int(frame.isna().sum().sum())
    if missing:
        raise ValueError(
            f"Skup ima {missing} nedostajućih vrednosti, a očekuje se potpun skup."
        )
    required = FEATURE_COLUMNS + EXCLUDED_GRADE_COLUMNS + [TARGET_COLUMN]
    absent = [column for column in required if column not in frame.columns]
    if absent:
        raise ValueError(f"Nedostaju kolone: {absent}")
    return frame.drop_duplicates().reset_index(drop=True)


def features_and_target(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Izdvaja ulaz bez G1 i G2 i binarnu ciljnu klasu."""
    features = frame[FEATURE_COLUMNS].copy()
    target = (frame[TARGET_COLUMN] >= PASS_THRESHOLD).astype(int)
    target.name = "polozio"
    return features, target


def split_dataset(
    features: pd.DataFrame,
    target: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Deli skup 80:20 uz očuvanje udela klasa."""
    return train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Sastavlja kodiranje. Skaliranje je uključeno samo za logističku regresiju."""
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    categories = [BINARY_CATEGORIES[column] for column in BINARY_COLUMNS]
    return ColumnTransformer(
        transformers=[
            ("num", numeric_step, NUMERIC_COLUMNS),
            ("bin", OrdinalEncoder(categories=categories), BINARY_COLUMNS),
            (
                "nom",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                NOMINAL_COLUMNS,
            ),
        ]
    )
