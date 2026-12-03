"""Učitavanje student-por.csv i pregled kvaliteta skupa."""

import io
import urllib.request
import zipfile
from pathlib import Path
from urllib.error import URLError

import numpy as np
import pandas as pd

from src.config import (
    DATA_PATH,
    DATASET_PAGE,
    DATASET_URL,
    PASS_THRESHOLD,
    TARGET_COLUMN,
)


def ensure_dataset(path: Path = DATA_PATH) -> Path:
    """Vraća lokalni CSV, a preuzima ga sa UCI adrese ako fajl ne postoji."""
    if path.exists():
        return path

    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(DATASET_URL, timeout=60) as response:
            payload = response.read()
        archive = zipfile.ZipFile(io.BytesIO(payload))
    except (OSError, URLError, zipfile.BadZipFile, TimeoutError) as error:
        raise RuntimeError(
            f"Preuzimanje skupa nije uspelo ({DATASET_PAGE}). {error}"
        ) from error

    with archive:
        member = next(
            (name for name in archive.namelist() if name.endswith("student-por.csv")),
            None,
        )
        if member is None:
            raise RuntimeError("Arhiva ne sadrži student-por.csv.")
        path.write_bytes(archive.read(member))
    return path


def load_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Učitava portugalski skup. Separator u UCI datoteci je tačka-zarez."""
    frame = pd.read_csv(ensure_dataset(path), sep=";")
    expected = set(frame.columns)
    if TARGET_COLUMN not in expected:
        raise ValueError(f"CSV nema kolonu {TARGET_COLUMN}.")
    return frame


def describe_dataset(frame: pd.DataFrame) -> str:
    """Tekstualni pregled: veličina, promašaji, duplikati, balans i izostanci."""
    target = (frame[TARGET_COLUMN] >= PASS_THRESHOLD).astype(int)
    passed = int((target == 1).sum())
    failed = int((target == 0).sum())
    absences = frame["absences"].to_numpy(dtype=float)
    q1, q3 = np.quantile(absences, [0.25, 0.75])
    upper = float(q3 + 1.5 * (q3 - q1))
    extreme = int(np.sum(absences > upper))
    missing = int(frame.isna().sum().sum())
    duplicates = int(frame.duplicated().sum())

    lines = [
        "Izvor: UCI Machine Learning Repository, Student Performance (student-por.csv).",
        f"Adresa: {DATASET_PAGE}",
        f"Broj zapisa: {len(frame)}",
        f"Broj atributa: {frame.shape[1]}",
        f"Nedostajuće vrednosti: {missing}",
        f"Duplikati: {duplicates}",
        f"Položio (G3 >= {PASS_THRESHOLD}): {passed} ({passed / len(frame):.1%})",
        f"Nije položio: {failed} ({failed / len(frame):.1%})",
        f"Izostanci: min {int(absences.min())}, max {int(absences.max())}.",
        f"Izostanci iznad gornje IQR granice ({upper:.1f}): {extreme}. Zadržani su u skupu.",
        (
            f"Korelacija G1 sa klasom položio: {frame['G1'].corr(target):.3f}; "
            f"G2: {frame['G2'].corr(target):.3f}."
        ),
    ]
    return "\n".join(lines)
