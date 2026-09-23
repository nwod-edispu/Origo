"""Plot UniProt ID validity rates."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from .style import (
        FIGURE_DIR,
        PIPELINE_MODELS,
        RESULTS_DIR,
        apply_plot_style,
        enzyme_label,
        load_enzyme_order,
        model_color,
        model_label,
    )
except ImportError:
    from style import (  # type: ignore[no-redef]
        FIGURE_DIR,
        PIPELINE_MODELS,
        RESULTS_DIR,
        apply_plot_style,
        enzyme_label,
        load_enzyme_order,
        model_color,
        model_label,
    )

LLM_COLOR = "#BDBDBD"
X_MIN = 0.65
X_MAX = 1.06
LINE_WIDTH = 1.8
MARKER_SIZE = 48


def paper_label(model: str) -> str:
    return model_label(model)


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def load_validity(
    results_dir: Path,
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    means: dict[str, float] = {}
    per_query: dict[str, dict[str, float]] = {}

    for model_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
        path = model_dir / "validity_summary.csv"
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        model = model_dir.name
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                query_id = row.get("query_uniprot_id", "").strip()
                rate = parse_float(row.get("validity_rate"))
                if rate is None:
                    continue
                if query_id == "MEAN":
                    means[model] = rate
                    continue
                query_id = query_id.upper()
                if query_id:
                    per_query.setdefault(model, {})[query_id] = rate
    return means, per_query


def sort_models(means: dict[str, float]) -> list[str]:
    preferred = {"SynbioForge": 0, "Biomni": 1, "STELLA": 2}
    return sorted(
        means,
        key=lambda model: (-means[model], preferred.get(model, 10), paper_label(model)),
    )


def format_rate(value: float) -> str:
    if abs(value - 1.0) < 1e-6:
        return "1.00"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def plot_validity_bars(means: dict[str, float], out_dir: Path) -> Path:
    models = list(reversed(sort_models(means)))
    y = np.arange(len(models))
    values = [means[model] for model in models]
    colors = [model_color(model) if model in PIPELINE_MODELS else LLM_COLOR for model in models]
    label_pad = max((X_MAX - X_MIN) * 0.015, 0.004)

    fig, ax = plt.subplots(figsize=(7.0, 0.38 * len(models) + 1.5))
    for yi, value, color in zip(y, values, colors):
        ax.plot([X_MIN, value], [yi, yi], color=color, linewidth=LINE_WIDTH, solid_capstyle="butt", zorder=1)
        ax.scatter(
            value,
            yi,
            s=MARKER_SIZE,
            color=color,
            edgecolors="white",
            linewidths=0.45,
            zorder=2,
        )
        ax.text(
            min(value + label_pad, X_MAX - 0.002),
            yi,
            format_rate(value),
            ha="left",
            va="center",
            fontsize=8,
            color="#333333",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([paper_label(model) for model in models])
    ax.set_xlabel("Validity rate")
    ax.set_xlim(X_MIN, X_MAX)
    ax.set_ylim(-0.6, len(models) - 0.4)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    fig.tight_layout()

    out_path = out_dir / "validity_rate_bars"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def plot_validity_heatmap(means: dict[str, float], per_query: dict[str, dict[str, float]], out_dir: Path) -> Path:
    models = [model for model in sort_models(means) if model in per_query]
    enzyme_order = load_enzyme_order()
    query_ids = enzyme_order or sorted({uid for scores in per_query.values() for uid in scores})
    query_ids = [uid for uid in query_ids if any(uid in per_query[model] for model in models)]

    matrix = np.full((len(models), len(query_ids)), np.nan)
    for i, model in enumerate(models):
        for j, query_id in enumerate(query_ids):
            if query_id in per_query[model]:
                matrix[i, j] = per_query[model][query_id]

    fig_width = max(10.5, 0.42 * len(query_ids) + 3.2)
    fig, ax = plt.subplots(figsize=(fig_width, 0.48 * len(models) + 2.2))
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#f0f0f0")
    image = ax.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, cmap=cmap)

    ax.set_xticks(range(len(query_ids)))
    ax.set_xticklabels([enzyme_label(uid) for uid in query_ids], rotation=55, ha="right")
    ax.set_yticks(range(len(models)))
    ax.set_yticklabels([paper_label(model) for model in models])
    ax.set_xlabel("Reference enzyme")
    ax.set_ylabel("Method")
    ax.set_title("UniProt ID validity rate per reference enzyme")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_color("#bbbbbb")

    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("Validity rate")
    cbar.outline.set_linewidth(0.6)
    fig.tight_layout()

    out_path = out_dir / "validity_rate_heatmap"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def write_mean_table(means: dict[str, float], out_dir: Path) -> Path:
    path = out_dir / "validity_rate_means.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "display_name", "validity_rate"])
        writer.writeheader()
        for model in sort_models(means):
            writer.writerow(
                {
                    "model": model,
                    "display_name": paper_label(model),
                    "validity_rate": round(means[model], 4),
                }
            )
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot UniProt ID validity results.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args(argv)

    results_dir = args.results_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    means, per_query = load_validity(results_dir)
    if not means:
        raise SystemExit(f"No validity_summary.csv files found under {results_dir}")

    apply_plot_style()
    bar_path = plot_validity_bars(means, out_dir)
    heat_path = plot_validity_heatmap(means, per_query, out_dir)
    table_path = write_mean_table(means, out_dir)
    print(f"Wrote: {bar_path}")
    print(f"Wrote: {bar_path.with_suffix('.pdf')}")
    print(f"Wrote: {heat_path}")
    print(f"Wrote: {heat_path.with_suffix('.pdf')}")
    print(f"Wrote: {table_path}")


if __name__ == "__main__":
    main()
