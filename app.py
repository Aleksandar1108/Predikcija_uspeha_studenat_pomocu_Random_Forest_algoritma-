"""Streamlit forma: unos podataka o učeniku i predikcija sa verovatnoćom."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from src.config import (
    COMPARISON_PLOT,
    CONFUSION_PLOT,
    CORRELATION_PLOT,
    DISTRIBUTION_PLOT,
    IMPORTANCE_PLOT,
    MODEL_PATH,
    NUMERIC_BOUNDS,
    ROC_PLOT,
)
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


def _card(title: str, note: str | None = None) -> None:
    note_html = f'<p class="card-note">{note}</p>' if note else ""
    st.markdown(
        f'<p class="card-title">{title}</p>{note_html}',
        unsafe_allow_html=True,
    )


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
            help="Klikni u polje i ukucaj broj od 15 do 22.",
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
            help="Klikni u polje i ukucaj broj od 0 do 32.",
        )
    )


def _verdict_html(result: dict, anchor: bool, bare: bool = False) -> str:
    passed = result["klasa"] == 1
    tone = "pass" if passed else "risk"
    extra = " bare" if bare else " live"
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
        <section class="stage {tone}{extra}"{tag}>
          <div class="stage-score">
            <p class="eyebrow">Šansa da položi</p>
            <p class="figure">{chance:.0f}<span>%</span></p>
          </div>
          <div class="stage-copy">
            <h2>{title}</h2>
            <p class="aside">{detail}</p>
            <div class="meter"><span style="width:{chance:.1f}%"></span></div>
          </div>
        </section>
    """


def _idle_stage() -> None:
    st.markdown(
        """
        <section class="stage idle">
          <div class="stage-score">
            <p class="eyebrow">Šansa da položi</p>
            <p class="figure">—<span>%</span></p>
          </div>
          <div class="stage-copy">
            <h2>Hoće li položiti?</h2>
            <p class="aside">Ukucaj godine i izostanke. Ostalo izaberi iz lista. Klik otvara procenu na ovom panou i u prozoru.</p>
            <div class="meter"><span style="width:0%"></span></div>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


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


@st.dialog("Procena", width="large", on_dismiss=_remember_result)
def _show_verdict(result: dict) -> None:
    st.markdown(_verdict_html(result, anchor=False, bare=True), unsafe_allow_html=True)
    if st.button("U redu", type="primary", width="stretch"):
        st.session_state["scroll_result"] = True
        st.rerun()


def _chart(title: str, note: str, path: Path) -> None:
    with st.container(key=f"chart_{path.stem}"):
        st.markdown(
            f'<p class="chart-kicker">Grafik</p><h3>{title}</h3><p class="chart-note">{note}</p>',
            unsafe_allow_html=True,
        )
        if path.exists():
            st.image(path, width="stretch")
        else:
            st.info("Slika još ne postoji. U terminalu pokrenite: python main.py")


def _gallery() -> None:
    st.markdown(
        """
        <header class="page-head">
          <div>
            <p class="kicker">Iz treninga</p>
            <h2>Grafici modela</h2>
          </div>
          <p class="lede">Raspodela, korelacija, konfuzija, ROC kriva, važnost atributa i poređenje modela. Isti crteži nastaju kad se model trenira.</p>
        </header>
        """,
        unsafe_allow_html=True,
    )
    _chart(
        "Raspodela",
        "Završna ocena, ishod, izostanci, prethodni padovi, vreme učenja i nastavak školovanja.",
        DISTRIBUTION_PLOT,
    )
    _chart(
        "Matrica konfuzije",
        "Koliko je svaki model na testu pogodio učenike koji su položili i one koji nisu.",
        CONFUSION_PLOT,
    )
    pair_left, pair_right = st.columns(2, gap="medium")
    with pair_left:
        _chart(
            "ROC kriva",
            "Koliko dobro model razdvaja učenike koji će položiti. Veći AUC znači bolje razdvajanje.",
            ROC_PLOT,
        )
    with pair_right:
        _chart(
            "Važnost atributa",
            "Koliko Random Forest oslanja odluku na svaki podatak o učeniku.",
            IMPORTANCE_PLOT,
        )
    _chart(
        "Poređenje modela",
        "Tačnost, F1, odziv za učenike koji nisu položili i ROC AUC, na istom test skupu.",
        COMPARISON_PLOT,
    )
    _chart(
        "Korelacija",
        "Veza između atributa. Ocene G1 i G2 su tu radi uvida i nisu ulaz u model.",
        CORRELATION_PLOT,
    )


@st.cache_resource
def _cached_model(_mtime: float):
    return load_model()


st.set_page_config(
    page_title="Predikcija uspeha",
    layout="wide",
    initial_sidebar_state="collapsed",
)
_theme()
st.markdown(
    """
    <header class="topbar">
      <div class="brand-mark">P</div>
      <div>
        <p class="brand">Predikcija uspeha</p>
        <p class="brand-note">Random Forest · portugalski skup učenika</p>
      </div>
    </header>
    """,
    unsafe_allow_html=True,
)

if not MODEL_PATH.exists():
    _idle_stage()
    st.warning("Model još nije istreniran. U terminalu pokrenite: python main.py")
    st.stop()

model = _cached_model(MODEL_PATH.stat().st_mtime)
fresh = st.session_state.pop("open_dialog", False)
scroll_result = st.session_state.pop("scroll_result", False)
prediction = st.session_state.get("prediction")

procena, grafici = st.tabs(["Procena", "Grafici"])

with procena:
    if prediction and not fresh:
        st.markdown(_verdict_html(prediction, anchor=True), unsafe_allow_html=True)
    else:
        _idle_stage()

    with st.form("unos"):
        left, right = st.columns(2, gap="medium")
        with left:
            with st.container(key="pane_ucenik"):
                _card(
                    "Učenik",
                    "Godine 15–22, izostanci 0–32. Klikni u polje i ukucaj broj. Pad razreda: nijedan, jedanput, dvaput, ili tri i više.",
                )
                age_col, abs_col = st.columns(2)
                with age_col:
                    age = _age(17)
                with abs_col:
                    absences = _absences(4)
                sex_col, fail_col = st.columns(2)
                with sex_col:
                    sex = _choice("Pol", SEX, "F")
                with fail_col:
                    failures = _choice("Koliko puta je pao razred", FAILURES, 0)
            with st.container(key="pane_navike"):
                _card(
                    "Navike",
                    "Slobodno vreme nije broj sati. U bazi je izbor od veoma malo do veoma mnogo.",
                )
                n1, n2 = st.columns(2)
                with n1:
                    health = _choice("Zdravlje", HEALTH, 3)
                    goout = _choice("Izlasci sa prijateljima", GOING_OUT, 3)
                    walc = _choice("Alkohol vikendom", ALCOHOL, 2)
                with n2:
                    freetime = _choice("Slobodno vreme", FREE_TIME, 3)
                    dalc = _choice("Alkohol radnim danima", ALCOHOL, 1)
        with right:
            with st.container(key="pane_skola"):
                _card(
                    "Škola",
                    "Put i učenje u bazi nisu tačan sat i minut, nego jedan od ovih opsega.",
                )
                s1, s2 = st.columns(2)
                with s1:
                    school = _choice("Škola", SCHOOLS, "GP")
                    address = _choice("Gde stanuje", ADDRESS, "U")
                    studytime = _choice("Učenje nedeljno", STUDY, 2)
                with s2:
                    reason = _choice("Zašto je izabrana škola", REASONS, "course")
                    traveltime = _choice("Put do škole", TRAVEL, 1)
            with st.container(key="pane_porodica"):
                _card("Porodica", EDUCATION_NOTE)
                p1, p2 = st.columns(2)
                with p1:
                    famsize = _choice("Veličina porodice", FAMILY_SIZE, "GT3")
                    guardian = _choice("Ko brine o učeniku", GUARDIANS, "mother")
                    medu = _choice("Obrazovanje majke", EDUCATION, 2)
                    mjob = _choice("Posao majke", JOBS, "other")
                with p2:
                    pstatus = _choice("Roditelji", PARENTS, "T")
                    famrel = _choice("Odnosi u porodici", RELATIONS, 4)
                    fedu = _choice("Obrazovanje oca", EDUCATION, 2)
                    fjob = _choice("Posao oca", JOBS, "other")

        with st.container(key="switch_podrska"):
            _card("Podrška", "Uključeno znači da. Isključeno znači ne.")
            t1, t2, t3, t4 = st.columns(4)
            with t1:
                higher = _toggle("Želi da nastavi školovanje", True)
                schoolsup = _toggle("Ima dodatnu nastavu u školi", False)
            with t2:
                famsup = _toggle("Porodica pomaže oko škole", True)
                paid = _toggle("Ide na plaćene časove", False)
            with t3:
                activities = _toggle("Ima vanškolske aktivnosti", True)
                nursery = _toggle("Išao je u vrtić", True)
            with t4:
                internet = _toggle("Ima internet kod kuće", True)
                romantic = _toggle("U vezi je", False)

        hint, action = st.columns([1.7, 1])
        with hint:
            st.markdown(
                '<p class="submit-hint">Dugme otvara procenu. Veliki broj je šansa da učenik položi, ne ocena.</p>',
                unsafe_allow_html=True,
            )
        with action:
            submitted = st.form_submit_button("Prikaži procenu", type="primary")

with grafici:
    _gallery()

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
