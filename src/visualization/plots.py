"""Čuvanje grafika koje specifikacija traži."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.config import (
    BINARY_CATEGORIES,
    BINARY_COLUMNS,
    FEATURE_LABELS,
    NUMERIC_COLUMNS,
    PASS_THRESHOLD,
)

COLOR_MAIN = "#3D5A80"
COLOR_PASS = "#2A9D8F"
COLOR_FAIL = "#E76F51"

sns.set_theme(style="whitegrid")
plt.rcParams["font.family"] = "DejaVu Sans"


def save_distributions(frame: pd.DataFrame, path: Path) -> None:
    outcome = (frame["G3"] >= PASS_THRESHOLD).map({True: "Položio", False: "Nije položio"})
    higher = frame["higher"].map({"yes": "Da", "no": "Ne"})
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))

    sns.histplot(data=frame, x="G3", discrete=True, ax=axes[0, 0], color=COLOR_MAIN)
    axes[0, 0].axvline(PASS_THRESHOLD - 0.5, color=COLOR_FAIL, linestyle="--", label="Prag 10")
    axes[0, 0].set_title("Završna ocena (G3)")
    axes[0, 0].set_xlabel("Ocena")
    axes[0, 0].set_ylabel("Broj učenika")
    axes[0, 0].legend()

    balance = pd.DataFrame({"Ishod": outcome})
    sns.countplot(
        data=balance,
        x="Ishod",
        hue="Ishod",
        order=["Položio", "Nije položio"],
        palette={"Položio": COLOR_PASS, "Nije položio": COLOR_FAIL},
        legend=False,
        ax=axes[0, 1],
    )
    axes[0, 1].set_title("Balans klasa")
    axes[0, 1].set_xlabel("")
    axes[0, 1].set_ylabel("Broj učenika")
    _label_bars(axes[0, 1])

    sns.histplot(data=frame, x="absences", discrete=True, ax=axes[0, 2], color=COLOR_MAIN)
    axes[0, 2].set_title("Izostanci")
    axes[0, 2].set_xlabel("Broj izostanaka")
    axes[0, 2].set_ylabel("Broj učenika")

    sns.countplot(data=frame, x="failures", color=COLOR_MAIN, ax=axes[1, 0])
    axes[1, 0].set_title("Prethodni padovi")
    axes[1, 0].set_xlabel("Broj padova")
    axes[1, 0].set_ylabel("Broj učenika")
    _label_bars(axes[1, 0])

    sns.countplot(data=frame, x="studytime", color=COLOR_MAIN, ax=axes[1, 1])
    axes[1, 1].set_title("Vreme učenja (1–4)")
    axes[1, 1].set_xlabel("Kategorija")
    axes[1, 1].set_ylabel("Broj učenika")
    _label_bars(axes[1, 1])

    higher_frame = pd.DataFrame({"Nastavak školovanja": higher})
    sns.countplot(
        data=higher_frame,
        x="Nastavak školovanja",
        hue="Nastavak školovanja",
        order=["Da", "Ne"],
        palette={"Da": COLOR_MAIN, "Ne": "#98C1D9"},
        legend=False,
        ax=axes[1, 2],
    )
    axes[1, 2].set_title("Želja za nastavkom školovanja")
    axes[1, 2].set_xlabel("")
    axes[1, 2].set_ylabel("Broj učenika")
    _label_bars(axes[1, 2])

    fig.suptitle("Raspodela podataka", fontsize=14)
    fig.tight_layout()
    _save(fig, path)


def save_correlation(frame: pd.DataFrame, path: Path) -> None:
    columns = NUMERIC_COLUMNS + BINARY_COLUMNS + ["G1", "G2"]
    matrix = frame[columns].copy()
    for column, categories in BINARY_CATEGORIES.items():
        mapping = {category: index for index, category in enumerate(categories)}
        matrix[column] = matrix[column].map(mapping)
    matrix["Položio"] = (frame["G3"] >= PASS_THRESHOLD).astype(int)
    matrix = matrix.rename(columns=FEATURE_LABELS)
    correlation = matrix.corr(numeric_only=True)

    fig, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        correlation,
        cmap="vlag",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.2,
        ax=ax,
        cbar_kws={"shrink": 0.6},
    )
    ax.set_title("Matrica korelacije\nG1 i G2 su prikazani radi uvida i nisu ulaz u model")
    ax.tick_params(axis="x", labelrotation=90, labelsize=8)
    ax.tick_params(axis="y", labelrotation=0, labelsize=8)
    fig.tight_layout()
    _save(fig, path)


def save_confusion(results: list[dict], path: Path) -> None:
    vmax = max(int(result["confusion_matrix"].max()) for result in results)
    fig, axes = plt.subplots(1, len(results), figsize=(13, 4.2))
    labels = ["Nije položio", "Položio"]
    for ax, result in zip(axes, results):
        sns.heatmap(
            result["confusion_matrix"],
            annot=True,
            fmt="d",
            cmap="Blues",
            vmin=0,
            vmax=vmax,
            xticklabels=labels,
            yticklabels=labels,
            cbar=False,
            ax=ax,
        )
        ax.set_title(result["name"])
        ax.set_xlabel("Predviđeno")
        ax.set_ylabel("Stvarno")
    fig.suptitle("Matrice konfuzije na test skupu", fontsize=14)
    fig.tight_layout()
    _save(fig, path)


def save_roc(results: list[dict], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    colors = sns.color_palette("colorblind", n_colors=len(results))
    for result, color in zip(results, colors):
        ax.plot(
            result["fpr"],
            result["tpr"],
            color=color,
            linewidth=2,
            label=f"{result['name']} (AUC = {result['roc_auc']:.3f})",
        )
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Slučajan model")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Stopa lažno pozitivnih")
    ax.set_ylabel("Stopa istinito pozitivnih")
    ax.set_title("ROC kriva na test skupu (pozitivna klasa: položio)")
    ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
    fig.tight_layout()
    _save(fig, path)


def save_importance(importance: pd.DataFrame, path: Path) -> None:
    ordered = importance.sort_values("vaznost", ascending=True)
    fig, ax = plt.subplots(figsize=(8, 10))
    sns.barplot(data=ordered, y="naziv", x="vaznost", color=COLOR_MAIN, ax=ax)
    ax.set_xlabel("Udeo u ukupnoj važnosti")
    ax.set_ylabel("")
    ax.set_title("Važnost atributa (Random Forest)\nNominalni atributi: zbir one-hot kolona")
    fig.tight_layout()
    _save(fig, path)


def save_comparison(
    results: list[dict],
    path: Path,
    title: str = "Poređenje modela na test skupu",
) -> None:
    rows = []
    for result in results:
        rows.extend(
            [
                {"Model": result["name"], "Metrika": "Tačnost", "Vrednost": result["accuracy"]},
                {"Model": result["name"], "Metrika": "F1 macro", "Vrednost": result["f1_macro"]},
                {
                    "Model": result["name"],
                    "Metrika": "Odziv (nije položio)",
                    "Vrednost": result["recall"][0],
                },
                {"Model": result["name"], "Metrika": "ROC AUC", "Vrednost": result["roc_auc"]},
            ]
        )
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 5))
    sns.barplot(
        data=frame,
        x="Model",
        y="Vrednost",
        hue="Metrika",
        hue_order=["Tačnost", "F1 macro", "Odziv (nije položio)", "ROC AUC"],
        order=[result["name"] for result in results],
        ax=ax,
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel("")
    ax.set_ylabel("Vrednost")
    ax.set_title(title)
    ax.legend(title="", loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    _save(fig, path)


def _label_bars(ax) -> None:
    for container in ax.containers:
        ax.bar_label(container, fontsize=8)


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
