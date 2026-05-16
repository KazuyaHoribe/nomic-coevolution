from __future__ import annotations

import matplotlib as mpl

DISPLAY_LABELS = {
    "0.8b": "0.8B",
    "2b": "2B",
    "4b": "4B",
    "9b": "9B",
    "27b": "27B",
    "hetero": "Hetero",
}

MODEL_COLORS = {
    "0.8b": "#1F77B4",
    "2b": "#17BECF",
    "4b": "#9467BD",
    "9b": "#E377C2",
    "27b": "#2F2F2F",
    "hetero": "#7B2D8E",
}

OUTCOME_COLORS = {
    "Adopted": "#2A9D8F",
    "Vote Rejected": "#C68642",
    "Judge Invalid": "#BC4749",
}

CHANGE_TYPE_COLORS = {
    "ADD": "#E9C46A",
    "AMEND": "#90BE6D",
    "REPEAL": "#F28482",
    "TRANSMUTE": "#F4A261",
}

OUTCOME_HATCHES = {
    "Adopted": "//",
    "Vote Rejected": "\\\\",
    "Judge Invalid": "xx",
}

CHANGE_TYPE_HATCHES = {
    "ADD": "//",
    "AMEND": "..",
    "REPEAL": "xx",
    "TRANSMUTE": "++",
}

ECONOMY_COLORS = {
    "Dice generation": "#4C9F95",
    "Dissent bonus": "#4C78A8",
    "Rejection penalty": "#E45756",
    "Net total positive": "#355070",
    "Net total negative": "#6C757D",
}


def normalize_model_key(model: str) -> str:
    key = model.strip().replace("qwen3.5:", "").lower()
    return key


def model_label(model: str) -> str:
    key = normalize_model_key(model)
    return DISPLAY_LABELS.get(key, model)


def model_color(model: str) -> str:
    key = normalize_model_key(model)
    return MODEL_COLORS.get(key, "#4C78A8")


def apply_paper_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 12,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "axes.linewidth": 0.9,
            "axes.edgecolor": "#333333",
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 10,
            "legend.title_fontsize": 11,
            "grid.color": "#AAB2BD",
            "grid.alpha": 0.22,
            "grid.linewidth": 0.8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
        }
    )
