"""Streamlit forma: unos podataka o učeniku i predikcija sa verovatnoćom."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.config import FEATURE_LABELS, MODEL_PATH, NUMERIC_BOUNDS
from src.prediction.predictor import load_model, predict_student

YES_NO = {"Da": "yes", "Ne": "no"}
SCHOOLS = {
    "Gabriel Pereira (GP)": "GP",
    "Mousinho da Silveira (MS)": "MS",
}
SEX = {"Ženski": "F", "Muški": "M"}
ADDRESS = {"Grad": "U", "Selo": "R"}
FAMILY_SIZE = {"Do 3 člana": "LE3", "Više od 3 člana": "GT3"}
PARENTS = {"Žive zajedno": "T", "Razdvojeni": "A"}
JOBS = {
    "Nastavnik": "teacher",
    "Zdravstvo": "health",
    "Javne službe": "services",
    "Kod kuće": "at_home",
    "Drugo": "other",
}
REASONS = {
    "Smer": "course",
    "Blizina kuće": "home",
    "Reputacija škole": "reputation",
    "Drugo": "other",
}
GUARDIANS = {"Majka": "mother", "Otac": "father", "Drugo": "other"}
EDUCATION = {
    "0 — bez formalnog obrazovanja": 0,
    "1 — osnovno (4. razred)": 1,
    "2 — od 5. do 9. razreda": 2,
    "3 — srednje": 3,
    "4 — visoko": 4,
}
SCALE_HELP = "1 = veoma malo / loše, 5 = veoma mnogo / odlično"
STUDY_HELP = "1: manje od 2 sata, 2: 2–5, 3: 5–10, 4: više od 10 sati nedeljno"
TRAVEL_HELP = "1: do 15 min, 2: 15–30 min, 3: 30–60 min, 4: više od 1 sata"


def _choice(label: str, mapping: dict, default):
    labels = list(mapping)
    values = list(mapping.values())
    selected = st.selectbox(label, labels, index=values.index(default))
    return mapping[selected]


def _yes_no(column: str, default: str) -> str:
    return _choice(FEATURE_LABELS[column], YES_NO, default)


def _number(column: str, default: int, help_text: str | None = None) -> int:
    low, high = NUMERIC_BOUNDS[column]
    return int(
        st.number_input(
            FEATURE_LABELS[column],
            min_value=low,
            max_value=high,
            value=default,
            step=1,
            help=help_text,
        )
    )


@st.cache_resource
def _cached_model(_mtime: float):
    return load_model()


st.set_page_config(page_title="Predikcija uspeha studenata", layout="wide")
st.title("Predikcija uspeha studenata")
st.caption(
    "Random Forest treniran na UCI skupu Student Performance (student-por.csv, portugalski jezik). "
    "Ocene G1 i G2 se ne unose."
)

if not MODEL_PATH.exists():
    st.warning("Model još nije istreniran. U terminalu, iz korena projekta, pokrenite: python main.py")
    st.stop()

model = _cached_model(MODEL_PATH.stat().st_mtime)

with st.form("unos"):
    st.subheader("Škola i učenje")
    first, second, third = st.columns(3)
    with first:
        school = _choice(FEATURE_LABELS["school"], SCHOOLS, "GP")
        reason = _choice(FEATURE_LABELS["reason"], REASONS, "course")
        address = _choice(FEATURE_LABELS["address"], ADDRESS, "U")
    with second:
        traveltime = _number("traveltime", 1, TRAVEL_HELP)
        studytime = _number("studytime", 2, STUDY_HELP)
        failures = _number("failures", 0, "Broj predmeta koje je učenik ranije pao.")
    with third:
        absences = _number("absences", 4, "Broj izostanaka u ovom skupu ide od 0 do 32.")
        higher = _yes_no("higher", "yes")
        schoolsup = _yes_no("schoolsup", "no")

    st.subheader("Učenik")
    first, second, third = st.columns(3)
    with first:
        sex = _choice(FEATURE_LABELS["sex"], SEX, "F")
        age = _number("age", 17)
        health = _number("health", 3, SCALE_HELP)
    with second:
        freetime = _number("freetime", 3, SCALE_HELP)
        goout = _number("goout", 3, SCALE_HELP)
        romantic = _yes_no("romantic", "no")
    with third:
        activities = _yes_no("activities", "yes")
        internet = _yes_no("internet", "yes")
        nursery = _yes_no("nursery", "yes")

    st.subheader("Porodica")
    first, second, third = st.columns(3)
    with first:
        famsize = _choice(FEATURE_LABELS["famsize"], FAMILY_SIZE, "GT3")
        pstatus = _choice(FEATURE_LABELS["Pstatus"], PARENTS, "T")
        guardian = _choice(FEATURE_LABELS["guardian"], GUARDIANS, "mother")
    with second:
        medu = _choice(FEATURE_LABELS["Medu"], EDUCATION, 2)
        mjob = _choice(FEATURE_LABELS["Mjob"], JOBS, "other")
        famsup = _yes_no("famsup", "yes")
    with third:
        fedu = _choice(FEATURE_LABELS["Fedu"], EDUCATION, 2)
        fjob = _choice(FEATURE_LABELS["Fjob"], JOBS, "other")
        famrel = _number("famrel", 4, SCALE_HELP)

    st.subheader("Dodatno")
    first, second, third = st.columns(3)
    with first:
        paid = _yes_no("paid", "no")
    with second:
        dalc = _number("Dalc", 1, SCALE_HELP)
    with third:
        walc = _number("Walc", 2, SCALE_HELP)

    submitted = st.form_submit_button("Predvidi ishod", type="primary")

if submitted:
    result = predict_student(
        model,
        {
            "school": school,
            "sex": sex,
            "age": age,
            "address": address,
            "famsize": famsize,
            "Pstatus": pstatus,
            "Medu": medu,
            "Fedu": fedu,
            "Mjob": mjob,
            "Fjob": fjob,
            "reason": reason,
            "guardian": guardian,
            "traveltime": traveltime,
            "studytime": studytime,
            "failures": failures,
            "schoolsup": schoolsup,
            "famsup": famsup,
            "paid": paid,
            "activities": activities,
            "nursery": nursery,
            "higher": higher,
            "internet": internet,
            "romantic": romantic,
            "famrel": famrel,
            "freetime": freetime,
            "goout": goout,
            "Dalc": dalc,
            "Walc": walc,
            "health": health,
            "absences": absences,
        },
    )
    if result["klasa"] == 1:
        st.success("Model procenjuje da će učenik položiti.")
    else:
        st.warning(
            "Model procenjuje da učenik neće položiti i da mu može trebati dodatna podrška."
        )
    left, right = st.columns(2)
    left.metric("Verovatnoća polaganja", f"{result['verovatnoca_polaganja']:.1%}")
    right.metric("Verovatnoća da ne položi", f"{result['verovatnoca_pada']:.1%}")

st.caption(
    "Alat je pomoćno sredstvo za prepoznavanje učenika kojima može trebati podrška. "
    "Nije namenjen ocenjivanju."
)
