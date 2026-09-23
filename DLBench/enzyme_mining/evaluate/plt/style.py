"""Shared plot labels and paths."""

from __future__ import annotations

import csv
from pathlib import Path

from matplotlib.lines import Line2D

EVALUATE_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = EVALUATE_DIR / "output" / "results"
FIGURE_DIR = Path(__file__).resolve().parent / "figures"
INPUT_CSV = EVALUATE_DIR.parent / "data" / "input" / "enzyme_list.csv"

PIPELINE_MODELS = {"SynbioForge", "Biomni", "STELLA"}

MODEL_DISPLAY_NAMES = {
    "SynbioForge": "Origo",
    "Biomni": "Biomni",
    "STELLA": "STELLA",
    "anthropic__claude-opus-4.8": "Claude Opus 4.8",
    "openai__gpt-5.5": "GPT-5.5",
    "google__gemini-3.5-flash": "Gemini 3.5 Flash",
    "deepseek__deepseek-v4-pro": "DeepSeek V4 Pro",
    "moonshotai__kimi-k2.6": "Kimi K2.6",
    "z-ai__glm-5.2": "GLM-5.2",
    "qwen__qwen3.7-max": "Qwen3.7 Max",
}

MODEL_COLORS = {
    "SynbioForge": "#0072B2",
    "Biomni": "#D55E00",
    "STELLA": "#009E73",
    "anthropic__claude-opus-4.8": "#CC79A7",
    "openai__gpt-5.5": "#E69F00",
    "google__gemini-3.5-flash": "#56B4E9",
    "deepseek__deepseek-v4-pro": "#332288",
    "moonshotai__kimi-k2.6": "#999933",
    "z-ai__glm-5.2": "#882255",
    "qwen__qwen3.7-max": "#44AA99",
}

ENZYME_SHORT_NAMES = {
    "Q8L5K3": "LS",
    "A0A0A1C3I2": "HMGR",
    "P15496": "IDI",
    "P08524": "ERG20",
    "Q92236": "GGPPS",
    "P24481": "PAL",
    "Q3IWB0": "TAL",
    "Q9S725": "4CL-Q9S725",
    "P30074": "CHS",
    "Q8VZW3": "CHI",
    "Q9S818": "F3H",
    "Q96330": "FLS",
    "Q9FI21": "BBE",
    "P32282": "NRDA",
    "P06785": "CDC21",
    "P11156": "NRDB",
    "P54973": "CrtZ",
    "O65572": "CCD1",
    "O24540": "4CL-O24540",
    "Q6QDB6": "UGT73B6",
    "Q9Y7X5": "UGE",
    "O65677": "KCS17",
}


def model_label(model: str) -> str:
    if model in MODEL_DISPLAY_NAMES:
        return MODEL_DISPLAY_NAMES[model]
    return model.replace("__", "/").replace("_", " ")


def model_color(model: str, index: int = 0) -> str:
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    fallback = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#332288",
        "#999933",
        "#882255",
        "#44AA99",
    ]
    return fallback[index % len(fallback)]


def enzyme_label(query_id: str) -> str:
    return ENZYME_SHORT_NAMES.get(query_id.upper(), query_id.upper())


def load_enzyme_order() -> list[str]:
    if not INPUT_CSV.exists():
        return []
    order: list[str] = []
    with INPUT_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            clean = {k.strip(): v.strip() for k, v in row.items() if k}
            uid = clean.get("uniprot_id", "").upper()
            if uid:
                order.append(uid)
    return order


def apply_plot_style() -> None:
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 8.5,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def legend_line_proxies(ax) -> tuple[list[Line2D], list[str]]:
    """Legend handles without markers so dashed styles stay even."""
    handles, labels = ax.get_legend_handles_labels()
    proxies = []
    for handle in handles:
        linestyle = handle.get_linestyle()
        proxy = Line2D(
            [0],
            [0],
            color=handle.get_color(),
            linewidth=handle.get_linewidth(),
            linestyle=linestyle,
            marker="None",
            solid_capstyle="butt",
            dash_capstyle="butt",
        )
        if linestyle in {"--", "dashed"} or (isinstance(linestyle, tuple) and linestyle[1]):
            proxy.set_dashes([2.2, 1.4])
        proxies.append(proxy)
    return proxies, labels
