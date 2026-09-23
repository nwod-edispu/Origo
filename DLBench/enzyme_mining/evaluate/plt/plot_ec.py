"""Plot EC-level accuracy across models.

Reads ``evaluate/output/results/<model>/ec_summary.csv`` and writes:

- line plot of mean EC1–EC4 accuracy
- heatmap of per-query EC4 accuracy
- CSV table of mean accuracies
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from .style import (
        FIGURE_DIR,
        INPUT_CSV,
        PIPELINE_MODELS,
        RESULTS_DIR,
        enzyme_label,
        model_color,
        model_label,
        legend_line_proxies,
    )
except ImportError:
    from style import (  # type: ignore[no-redef]
        FIGURE_DIR,
        INPUT_CSV,
        PIPELINE_MODELS,
        RESULTS_DIR,
        enzyme_label,
        model_color,
        model_label,
        legend_line_proxies,
    )

EC_LEVELS = (1, 2, 3, 4)
ACCURACY_FIELDS = {level: f"ec{level}_accuracy" for level in EC_LEVELS}


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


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


def load_ec_summaries(results_dir: Path) -> tuple[dict[str, dict[int, float]], dict[str, dict[str, float]]]:
    means: dict[str, dict[int, float]] = {}
    per_query: dict[str, dict[str, float]] = {}

    for model_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
        csv_path = model_dir / "ec_summary.csv"
        if not csv_path.exists():
            print(f"[skip] missing {csv_path}")
            continue

        model = model_dir.name
        with csv_path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                query_id = row.get("query_uniprot_id", "").strip()
                if query_id == "MEAN":
                    level_vals = {}
                    for level, field in ACCURACY_FIELDS.items():
                        value = parse_float(row.get(field))
                        if value is not None:
                            level_vals[level] = value
                    if level_vals:
                        means[model] = level_vals
                    continue

                query_id = query_id.upper()
                value = parse_float(row.get("ec4_accuracy"))
                if query_id and value is not None:
                    per_query.setdefault(model, {})[query_id] = value

    return means, per_query


def sort_models(models: list[str], means: dict[str, dict[int, float]]) -> list[str]:
    return sorted(models, key=lambda model: (-means.get(model, {}).get(4, -1.0), model_label(model)))


def apply_style() -> None:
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


def plot_ec_lines(means: dict[str, dict[int, float]], out_dir: Path) -> Path:
    models = sort_models(list(means), means)
    fig, ax = plt.subplots(figsize=(8.6, 4.4))
    x = np.array(EC_LEVELS, dtype=float)

    for index, model in enumerate(models):
        ys = [means[model].get(level) for level in EC_LEVELS]
        if any(value is None for value in ys):
            continue
        ax.plot(
            x,
            ys,
            marker="o",
            markersize=5,
            linewidth=2.0 if model in PIPELINE_MODELS else 1.4,
            linestyle="-" if model in PIPELINE_MODELS else "--",
            color=model_color(model, index),
            label=model_label(model),
            zorder=3 if model in PIPELINE_MODELS else 2,
        )

    ax.set_xticks(list(EC_LEVELS))
    ax.set_xticklabels([f"EC{level}" for level in EC_LEVELS])
    ax.set_xlabel("EC level")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(-0.02, 1.05)
    ax.set_xlim(0.85, 4.15)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    legend_handles, legend_labels = legend_line_proxies(ax)
    ax.legend(
        legend_handles,
        legend_labels,
        frameon=False,
        ncol=1,
        loc="upper left",
        bbox_to_anchor=(1.02, 1.02),
        borderaxespad=0.0,
        handlelength=2.4,
        handletextpad=0.6,
        labelspacing=0.35,
    )
    fig.tight_layout()

    out_path = out_dir / "ec_accuracy_by_level"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def plot_ec4_heatmap(
    per_query: dict[str, dict[str, float]],
    means: dict[str, dict[int, float]],
    out_dir: Path,
) -> Path:
    models = sort_models(list(per_query), means)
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
    ax.set_yticklabels([model_label(model) for model in models])
    ax.set_xlabel("Reference enzyme")
    ax.set_ylabel("Method")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.6)
        spine.set_color("#bbbbbb")

    cbar = fig.colorbar(image, ax=ax, fraction=0.025, pad=0.02)
    cbar.set_label("EC4 accuracy")
    cbar.outline.set_linewidth(0.6)

    fig.tight_layout()
    out_path = out_dir / "ec4_accuracy_heatmap"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def write_mean_table(means: dict[str, dict[int, float]], out_dir: Path) -> Path:
    path = out_dir / "ec_accuracy_means.csv"
    models = sort_models(list(means), means)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "display_name", "ec1_accuracy", "ec2_accuracy", "ec3_accuracy", "ec4_accuracy"],
        )
        writer.writeheader()
        for model in models:
            writer.writerow(
                {
                    "model": model,
                    "display_name": model_label(model),
                    "ec1_accuracy": round(means[model].get(1, float("nan")), 4),
                    "ec2_accuracy": round(means[model].get(2, float("nan")), 4),
                    "ec3_accuracy": round(means[model].get(3, float("nan")), 4),
                    "ec4_accuracy": round(means[model].get(4, float("nan")), 4),
                }
            )
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot EC evaluation results.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR, help="Directory of per-model result folders.")
    parser.add_argument("--out-dir", type=Path, default=FIGURE_DIR, help="Directory for figures and tables.")
    args = parser.parse_args(argv)

    results_dir = args.results_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    means, per_query = load_ec_summaries(results_dir)
    if not means:
        raise SystemExit(f"No ec_summary.csv files found under {results_dir}")

    apply_style()
    line_path = plot_ec_lines(means, out_dir)
    heat_path = plot_ec4_heatmap(per_query, means, out_dir)
    table_path = write_mean_table(means, out_dir)
    print(f"Wrote: {line_path}")
    print(f"Wrote: {line_path.with_suffix('.pdf')}")
    print(f"Wrote: {heat_path}")
    print(f"Wrote: {heat_path.with_suffix('.pdf')}")
    print(f"Wrote: {table_path}")


if __name__ == "__main__":
    main()
