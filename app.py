"""Streamlit forma: unos podataka o učeniku i predikcija sa verovatnoćom."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.config import MODEL_PATH, NUMERIC_BOUNDS
from src.prediction.predictor import load_model, predict_student

SCHOOLS = {
    "Gabriel Pereira": "GP",
    "Mousinho da Silveira": "MS",
}
SEX = {"Žensko": "F", "Muško": "M"}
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
    "Smer koji želi": "course",
    "Blizina kuće": "home",
    "Ugled škole": "reputation",
    "Drugo": "other",
}
GUARDIANS = {"Majka": "mother", "Otac": "father", "Neko drugi": "other"}
# Kodovi 0–4 su iz portugalskog upitnika. Ne menjati ih: model je na njima učen.
EDUCATION = {
    "Nema škole": 0,
    "Do 4. razreda": 1,
    "Završena osnovna": 2,
    "Srednja škola": 3,
    "Fakultet": 4,
}
TRAVEL = {
    "Do 15 minuta": 1,
    "15–30 minuta": 2,
    "30–60 minuta": 3,
    "Duže od sata": 4,
}
STUDY = {
    "Manje od 2 sata": 1,
    "2–5 sati": 2,
    "5–10 sati": 3,
    "Više od 10 sati": 4,
}
FAILURES = {
    "Nijedan": 0,
    "Jedanput": 1,
    "Dvaput": 2,
    "Tri ili više": 3,
}
HEALTH = {
    "Veoma loše": 1,
    "Loše": 2,
    "Osrednje": 3,
    "Dobro": 4,
    "Odlično": 5,
}
FREE_TIME = {
    "Veoma malo": 1,
    "Malo": 2,
    "Umereno": 3,
    "Dosta": 4,
    "Veoma mnogo": 5,
}
GOING_OUT = {
    "Gotovo nikad": 1,
    "Retko": 2,
    "Ponekad": 3,
    "Često": 4,
    "Skoro svaki dan": 5,
}
ALCOHOL = {
    "Nikako": 1,
    "Retko": 2,
    "Umereno": 3,
    "Često": 4,
    "Svaki dan": 5,
}
RELATIONS = {
    "Veoma loši": 1,
    "Loši": 2,
    "Osrednji": 3,
    "Dobri": 4,
    "Odlični": 5,
}
EDUCATION_NOTE = (
    "Obrazovanje majke i oca nije srpska lestvica. Podaci su iz dve portugalske škole. "
    "Tamo obavezna škola traje 9 razreda, kod nas 8. "
    "„Do 4. razreda“ znači da osnovna nije završena. "
    "„Završena osnovna“ je kraj te škole: u Portugalu 9. razred, kod nas 8."
)


def _theme() -> None:
    css = (ROOT / "assets" / "apple.css").read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def _section(step: str, title: str, note: str | None = None) -> None:
    st.markdown(
        f'<p class="group-label"><span>{step}</span>{title}</p>',
        unsafe_allow_html=True,
    )
    if note:
        st.markdown(f'<p class="group-note">{note}</p>', unsafe_allow_html=True)


def _choice(label: str, mapping: dict, default, help_text: str | None = None):
    labels = list(mapping)
    values = list(mapping.values())
    selected = st.selectbox(
        label,
        labels,
        index=values.index(default),
        help=help_text,
    )
    return mapping[selected]


def _toggle(label: str, enabled: bool) -> str:
    return "yes" if st.toggle(label, value=enabled, width="stretch") else "no"


def _age(default: int) -> int:
    low, high = NUMERIC_BOUNDS["age"]
    return int(
        st.number_input(
            "Godine",
            min_value=low,
            max_value=high,
            value=default,
            step=1,
            help="U bazi su učenici od 15 do 22 godine.",
        )
    )


def _absences(default: int) -> int:
    low, high = NUMERIC_BOUNDS["absences"]
    return int(
        st.number_input(
            "Broj izostanaka",
            min_value=low,
            max_value=high,
            value=default,
            step=1,
            help="Koliko časova je propustio u toku godine. Od 0 do 32.",
        )
    )


def _verdict_html(result: dict, anchor: bool, bare: bool = False) -> str:
    passed = result["klasa"] == 1
    tone = "pass" if passed else "risk"
    if bare:
        tone = f"{tone} bare"
    chance = result["verovatnoca_polaganja"] * 100
    other = result["verovatnoca_pada"] * 100
    title = "Verovatno će položiti" if passed else "Verovatno neće položiti"
    if passed:
        detail = (
            f"{other:.0f}% je šansa da ne položi. "
            "Ovo je procena modela, nije školska ocena."
        )
    else:
        detail = (
            f"{other:.0f}% je šansa da ne položi. "
            "Učeniku može trebati podrška. Ovo nije školska ocena."
        )
    tag = ' id="rezultat"' if anchor else ""
    return f"""
        <section class="result {tone}"{tag}>
          <p class="eyebrow">Šansa da položi</p>
          <p class="figure">{chance:.0f}<span>%</span></p>
          <div class="meter"><span style="width:{chance:.1f}%"></span></div>
          <h2>{title}</h2>
          <p class="aside">{detail}</p>
        </section>
    """


def _hero(result: dict | None) -> None:
    if result is None:
        st.markdown(
            """
            <header class="hero">
              <p class="eyebrow">Random Forest</p>
              <h1>Hoće li položiti?</h1>
              <p class="lede">Pet kratkih grupa. Nijedno polje nije školska ocena. Dugme otvara procenu preko stranice.</p>
            </header>
            """,
            unsafe_allow_html=True,
        )
        return
    st.markdown(_verdict_html(result, anchor=True), unsafe_allow_html=True)


def _scroll_to_result() -> None:
    st.html(
        """
        <script>
          const root = window.parent && window.parent.document ? window.parent.document : document;
          const el = root.getElementById("rezultat");
          if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
        </script>
        """,
        unsafe_allow_javascript=True,
    )


def _remember_result() -> None:
    st.session_state["scroll_result"] = True


@st.dialog("Procena", width=480, on_dismiss=_remember_result)
def _show_verdict(result: dict) -> None:
    st.markdown(_verdict_html(result, anchor=False, bare=True), unsafe_allow_html=True)
    if st.button("U redu", type="primary", use_container_width=True):
        st.session_state["scroll_result"] = True
        st.rerun()


@st.cache_resource
def _cached_model(_mtime: float):
    return load_model()


st.set_page_config(
    page_title="Predikcija uspeha",
    layout="centered",
    initial_sidebar_state="collapsed",
)
_theme()

if not MODEL_PATH.exists():
    _hero(None)
    st.warning("Model još nije istreniran. U terminalu pokrenite: python main.py")
    st.stop()

model = _cached_model(MODEL_PATH.stat().st_mtime)
fresh = st.session_state.pop("open_dialog", False)
scroll_result = st.session_state.pop("scroll_result", False)
prediction = st.session_state.get("prediction")
_hero(None if fresh else prediction)

with st.form("unos"):
    _section(
        "01",
        "Učenik",
        "Godine se kucaju kao broj, od 15 do 22. Pad razreda jeste u bazi: nijedan, jedanput, dvaput, ili tri i više.",
    )
    with st.container(key="ios_ucenik"):
        sex = _choice("Pol", SEX, "F")
        age = _age(17)
        failures = _choice("Koliko puta je pao razred", FAILURES, 0)
        absences = _absences(4)

    _section(
        "02",
        "Škola",
        "Put i učenje u bazi nisu tačan sat i minut. Učenik je birao jedan od ovih opsega.",
    )
    with st.container(key="ios_skola"):
        school = _choice("Škola", SCHOOLS, "GP")
        reason = _choice("Zašto je izabrana škola", REASONS, "course")
        address = _choice("Gde stanuje", ADDRESS, "U")
        traveltime = _choice("Put do škole", TRAVEL, 1)
        studytime = _choice("Učenje nedeljno", STUDY, 2)

    _section(
        "03",
        "Navike",
        "Slobodno vreme u bazi nije broj sati. Učenik je birao od veoma malo do veoma mnogo. Isto važi za zdravlje, izlaske i alkohol.",
    )
    with st.container(key="ios_navike"):
        health = _choice("Zdravlje", HEALTH, 3)
        freetime = _choice("Slobodno vreme", FREE_TIME, 3)
        goout = _choice("Izlasci sa prijateljima", GOING_OUT, 3)
        dalc = _choice("Alkohol radnim danima", ALCOHOL, 1)
        walc = _choice("Alkohol vikendom", ALCOHOL, 2)

    _section("04", "Podrška", "Uključeno znači da. Isključeno znači ne.")
    with st.container(key="ios_podrska"):
        higher = _toggle("Želi da nastavi školovanje", True)
        schoolsup = _toggle("Ima dodatnu nastavu u školi", False)
        famsup = _toggle("Porodica pomaže oko škole", True)
        paid = _toggle("Ide na plaćene časove", False)
        activities = _toggle("Ima vanškolske aktivnosti", True)
        nursery = _toggle("Išao je u vrtić", True)
        internet = _toggle("Ima internet kod kuće", True)
        romantic = _toggle("U vezi je", False)

    _section("05", "Porodica", EDUCATION_NOTE)
    with st.container(key="ios_porodica"):
        famsize = _choice("Veličina porodice", FAMILY_SIZE, "GT3")
        pstatus = _choice("Roditelji", PARENTS, "T")
        guardian = _choice("Ko brine o učeniku", GUARDIANS, "mother")
        medu = _choice("Obrazovanje majke", EDUCATION, 2)
        fedu = _choice("Obrazovanje oca", EDUCATION, 2)
        mjob = _choice("Posao majke", JOBS, "other")
        fjob = _choice("Posao oca", JOBS, "other")
        famrel = _choice("Odnosi u porodici", RELATIONS, 4)

    st.markdown(
        '<p class="group-note">Dugme otvara procenu. Veliki broj je šansa da učenik položi, ne ocena.</p>',
        unsafe_allow_html=True,
    )
    submitted = st.form_submit_button("Prikaži procenu", type="primary")

if submitted:
    st.session_state["prediction"] = predict_student(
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
    st.session_state["open_dialog"] = True
    st.rerun()

if scroll_result and prediction:
    _scroll_to_result()

if fresh and prediction:
    _show_verdict(prediction)

st.markdown(
    '<p class="legal">Alat pomaže da se prepozna učenik kome može trebati podrška. Ne služi za ocenjivanje.</p>',
    unsafe_allow_html=True,
)
