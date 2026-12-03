# Predikcija uspeha studenata pomoću Random Forest algoritma

Binarna klasifikacija (položio / nije položio) na UCI skupu Student Performance, datoteka `student-por.csv`. Ulaz nema ocene G1 i G2. Pored Random Forest modela računaju se logistička regresija i jedno stablo odlučivanja.

## Pokretanje

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python main.py
.venv\Scripts\streamlit run app.py
```

`main.py` trenira modele i upisuje metrike i grafike u `outputs/`, a model za aplikaciju u `models/random_forest.joblib`.

Ako `data/raw/student-por.csv` ne postoji, program ga preuzima sa UCI repozitorijuma.

## Moduli

- `src/data/loader.py` — učitavanje CSV datoteke i pregled skupa
- `src/data/preprocessor.py` — kodiranje, ciljna klasa, podela na trening i test
- `src/models/trainer.py` — Random Forest (GridSearchCV) i modeli za poređenje
- `src/evaluation` — metrike, važnost atributa i tekstualni izveštaj
- `src/visualization/plots.py` — raspodela, korelacija, matrica konfuzije, ROC, važnost atributa
- `src/prediction/predictor.py` — predikcija za jednog učenika
- `app.py` — Streamlit forma
