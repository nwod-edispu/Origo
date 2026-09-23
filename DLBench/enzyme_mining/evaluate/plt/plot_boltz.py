"""Plot Boltz confidence metrics (pTM, pLDDT, ipTM, ipLDDT)."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

try:
    from .style import (
        EVALUATE_DIR,
        FIGURE_DIR,
        PIPELINE_MODELS,
        apply_plot_style,
        model_color,
        model_label,
    )
except ImportError:
    from style import (  # type: ignore[no-redef]
        EVALUATE_DIR,
        FIGURE_DIR,
        PIPELINE_MODELS,
        apply_plot_style,
        model_color,
        model_label,
    )

BOLTZ_DIR = EVALUATE_DIR / "output" / "boltz"
LLM_COLOR = "#BDBDBD"

METRICS = (
    ("mean_complex_plddt", "pLDDT"),
    ("mean_complex_iplddt", "ipLDDT"),
    ("mean_ptm", "pTM"),
    ("mean_iptm", "ipTM"),
)


def paper_label(model: str) -> str:
    return model_label(model)


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def load_boltz_means(boltz_dir: Path) -> dict[str, dict[str, float]]:
    means: dict[str, dict[str, float]] = {}

    if not boltz_dir.exists():
        return means

    for model_dir in sorted(path for path in boltz_dir.iterdir() if path.is_dir()):
        path = model_dir / "boltz_summary.csv"
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        model = model_dir.name
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row.get("query_uniprot_id", "").strip() != "MEAN":
                    continue
                values: dict[str, float] = {}
                for field, _label in METRICS:
                    value = parse_float(row.get(field))
                    if value is not None:
                        values[field] = value
                if values:
                    means[model] = values
    return means


def sort_models(means: dict[str, dict[str, float]]) -> list[str]:
    preferred = {"SynbioForge": 0, "Biomni": 1, "STELLA": 2}

    def average(model: str) -> float:
        return sum(means[model][field] for field, _label in METRICS) / len(METRICS)

    return sorted(
        means,
        key=lambda model: (-average(model), preferred.get(model, 10), paper_label(model)),
    )


def format_score(value: float) -> str:
    return f"{value:.4f}".rstrip("0").rstrip(".")


def axis_limits(values: list[float]) -> tuple[float, float]:
    low = min(values)
    high = max(values)
    x_min = max(0.60, low - 0.03)
    x_max = min(0.98, high + 0.03)
    if x_max - x_min < 0.12:
        x_max = x_min + 0.12
    return x_min, x_max


def draw_lollipop_panel(
    ax: plt.Axes,
    values: list[float],
    colors: list[str],
    *,
    xlabel: str,
    y: np.ndarray,
) -> None:
    x_min, x_max = axis_limits(values)
    label_pad = max((x_max - x_min) * 0.015, 0.004)

    for yi, value, color in zip(y, values, colors):
        ax.plot([x_min, value], [yi, yi], color=color, linewidth=1.8, solid_capstyle="butt", zorder=1)
        ax.scatter(
            value,
            yi,
            s=48,
            color=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=2,
        )
        ax.text(
            min(value + label_pad, x_max - 0.002),
            yi,
            format_score(value),
            ha="left",
            va="center",
            fontsize=6.5,
            color="#333333",
        )

    ax.set_xlabel(xlabel)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.6, len(y) - 0.4)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.tick_params(axis="y", length=0, labelleft=False)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)


def plot_boltz_lollipops(means: dict[str, dict[str, float]], out_dir: Path) -> Path:
    models = list(reversed(sort_models(means)))
    colors = [model_color(model) if model in PIPELINE_MODELS else LLM_COLOR for model in models]
    y = np.arange(len(models))

    fig = plt.figure(figsize=(12.8, 0.32 * len(models) + 1.25))
    gs = GridSpec(1, 4, figure=fig, wspace=0.04)
    axes = [fig.add_subplot(gs[0, index]) for index in range(4)]

    for ax, (field, label) in zip(axes, METRICS):
        values = [means[model][field] for model in models]
        draw_lollipop_panel(ax, values, colors, xlabel=label, y=y)

    axes[0].set_yticklabels([paper_label(model) for model in models], fontsize=9)
    axes[0].tick_params(axis="y", labelleft=True, length=0, pad=1)

    fig.subplots_adjust(left=0.12, right=0.995, top=0.96, bottom=0.12)

    out_path = out_dir / "boltz_confidence_lollipops"
    save_kwargs = {"bbox_inches": "tight", "pad_inches": 0.04}
    fig.savefig(out_path.with_suffix(".png"), **save_kwargs)
    try:
        fig.savefig(out_path.with_suffix(".pdf"), **save_kwargs)
    except PermissionError:
        print(f"[warn] could not overwrite {out_path.with_suffix('.pdf')} (file in use)")
    plt.close(fig)
    return out_path.with_suffix(".png")


def write_mean_table(means: dict[str, dict[str, float]], out_dir: Path) -> Path:
    path = out_dir / "boltz_confidence_means.csv"
    fieldnames = ["model", "display_name", *[field for field, _label in METRICS]]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for model in sort_models(means):
            row = {
                "model": model,
                "display_name": paper_label(model),
            }
            for field, _label in METRICS:
                row[field] = round(means[model][field], 4)
            writer.writerow(row)
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot Boltz confidence metric lollipops.")
    parser.add_argument("--boltz-dir", type=Path, default=BOLTZ_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args(argv)

    boltz_dir = args.boltz_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    means = load_boltz_means(boltz_dir)
    if not means:
        raise SystemExit(f"No boltz_summary.csv MEAN rows found under {boltz_dir}")

    apply_plot_style()
    plot_path = plot_boltz_lollipops(means, out_dir)
    table_path = write_mean_table(means, out_dir)
    print(f"Wrote: {plot_path}")
    print(f"Wrote: {plot_path.with_suffix('.pdf')}")
    print(f"Wrote: {table_path}")


if __name__ == "__main__":
    main()
