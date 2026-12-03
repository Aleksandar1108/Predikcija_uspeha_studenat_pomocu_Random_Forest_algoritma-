"""Putanje, skup atributa i podešavanja koja dele svi moduli."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET_PAGE = "https://archive.ics.uci.edu/dataset/320/student+performance"
DATASET_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student.zip"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CV_FOLDS = 5
PASS_THRESHOLD = 10

CLASS_FAILED = 0
CLASS_PASSED = 1
CLASS_NAMES = {
    CLASS_FAILED: "Nije položio",
    CLASS_PASSED: "Položio",
}

MODEL_RF = "Random Forest"
MODEL_LR = "Logistička regresija"
MODEL_DT = "Stablo odlučivanja"

TARGET_COLUMN = "G3"
EXCLUDED_GRADE_COLUMNS = ["G1", "G2"]

NUMERIC_COLUMNS = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]

# Redosled kategorija određuje kodove 0 i 1.
BINARY_CATEGORIES = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "schoolsup": ["no", "yes"],
    "famsup": ["no", "yes"],
    "paid": ["no", "yes"],
    "activities": ["no", "yes"],
    "nursery": ["no", "yes"],
    "higher": ["no", "yes"],
    "internet": ["no", "yes"],
    "romantic": ["no", "yes"],
}
BINARY_COLUMNS = list(BINARY_CATEGORIES)

NOMINAL_COLUMNS = ["Mjob", "Fjob", "reason", "guardian"]

FEATURE_COLUMNS = NUMERIC_COLUMNS + BINARY_COLUMNS + NOMINAL_COLUMNS

FEATURE_LABELS = {
    "school": "Škola",
    "sex": "Pol",
    "age": "Starost",
    "address": "Mesto stanovanja",
    "famsize": "Veličina porodice",
    "Pstatus": "Status roditelja",
    "Medu": "Obrazovanje majke",
    "Fedu": "Obrazovanje oca",
    "Mjob": "Zanimanje majke",
    "Fjob": "Zanimanje oca",
    "reason": "Razlog izbora škole",
    "guardian": "Staratelj",
    "traveltime": "Vreme putovanja do škole",
    "studytime": "Vreme učenja",
    "failures": "Broj prethodnih padova",
    "schoolsup": "Dodatna školska podrška",
    "famsup": "Porodična podrška",
    "paid": "Plaćeni časovi",
    "activities": "Vanškolske aktivnosti",
    "nursery": "Pohađao vrtić",
    "higher": "Želja za nastavkom školovanja",
    "internet": "Internet kod kuće",
    "romantic": "Romantična veza",
    "famrel": "Kvalitet porodičnih odnosa",
    "freetime": "Slobodno vreme",
    "goout": "Izlazak sa prijateljima",
    "Dalc": "Alkohol radnim danima",
    "Walc": "Alkohol vikendom",
    "health": "Zdravlje",
    "absences": "Broj izostanaka",
    "G1": "Ocena u prvom periodu (G1)",
    "G2": "Ocena u drugom periodu (G2)",
    "G3": "Završna ocena (G3)",
}

NUMERIC_BOUNDS = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 3),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 32),
}

RF_FIXED_PARAMS = {
    "criterion": "gini",
    "class_weight": "balanced",
    "bootstrap": True,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}
RF_PARAM_GRID = {
    "model__n_estimators": [200, 400],
    "model__max_depth": [None, 8, 14],
    "model__min_samples_leaf": [1, 3],
    "model__max_features": ["sqrt", "log2"],
}
LR_PARAMS = {
    "solver": "lbfgs",
    "max_iter": 2000,
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}
DT_PARAMS = {
    "criterion": "gini",
    "class_weight": "balanced",
    "random_state": RANDOM_STATE,
}

DATA_DIR = ROOT / "data" / "raw"
DATA_PATH = DATA_DIR / "student-por.csv"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "random_forest.joblib"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
REPORT_PATH = OUTPUTS_DIR / "rezultati.txt"
METRICS_PATH = OUTPUTS_DIR / "metrike.csv"
GRID_PATH = OUTPUTS_DIR / "grid_search.csv"
IMPORTANCE_PATH = OUTPUTS_DIR / "vaznost_atributa.csv"
CV_METRICS_PATH = OUTPUTS_DIR / "metrike_cv.csv"
DISTRIBUTION_PLOT = FIGURES_DIR / "raspodela.png"
CORRELATION_PLOT = FIGURES_DIR / "korelacija.png"
CONFUSION_PLOT = FIGURES_DIR / "matrica_konfuzije.png"
ROC_PLOT = FIGURES_DIR / "roc_kriva.png"
IMPORTANCE_PLOT = FIGURES_DIR / "vaznost_atributa.png"
COMPARISON_PLOT = FIGURES_DIR / "poredjenje_modela.png"

ARTIFACTS = [
    MODEL_PATH,
    REPORT_PATH,
    METRICS_PATH,
    CV_METRICS_PATH,
    GRID_PATH,
    IMPORTANCE_PATH,
    DISTRIBUTION_PLOT,
    CORRELATION_PLOT,
    CONFUSION_PLOT,
    ROC_PLOT,
    IMPORTANCE_PLOT,
    COMPARISON_PLOT,
]


def _validate_config() -> None:
    if len(FEATURE_COLUMNS) != len(set(FEATURE_COLUMNS)):
        raise RuntimeError("Lista atributa ima duplikate.")
    missing_labels = [name for name in FEATURE_COLUMNS if name not in FEATURE_LABELS]
    if missing_labels:
        raise RuntimeError(f"Nedostaju nazivi atributa: {missing_labels}")
    missing_bounds = [name for name in NUMERIC_COLUMNS if name not in NUMERIC_BOUNDS]
    if missing_bounds:
        raise RuntimeError(f"Nedostaju opsezi numeričkih atributa: {missing_bounds}")


_validate_config()
