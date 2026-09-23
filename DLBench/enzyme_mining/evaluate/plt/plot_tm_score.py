"""Plot structure and pocket TM-score results."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

try:
    from .style import (
        FIGURE_DIR,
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
        RESULTS_DIR,
        apply_plot_style,
        enzyme_label,
        load_enzyme_order,
        model_color,
        model_label,
    )

OVERALL_FIELD = "mean_overall_tm_score"
POCKET_FIELD = "mean_pocket_tm_score"
OVERALL_COLOR = "#4C78A8"
POCKET_COLOR = "#F58518"
LABEL_OFFSETS = {
    "google__gemini-3.5-flash": (16, -16),
    "moonshotai__kimi-k2.6": (0, 16),
    "deepseek__deepseek-v4-pro": (10, 6),
}
LABEL_ALIGN = {
    "google__gemini-3.5-flash": "left",
    "moonshotai__kimi-k2.6": "center",
}


def paper_label(model: str) -> str:
    return model_label(model)


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def load_tm_scores(
    results_dir: Path,
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, dict[str, float]]]]:
    means: dict[str, dict[str, float]] = {}
    per_query: dict[str, dict[str, dict[str, float]]] = {}

    for model_dir in sorted(path for path in results_dir.iterdir() if path.is_dir()):
        path = model_dir / "tm_score_summary.csv"
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        model = model_dir.name
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                query_id = row.get("query_uniprot_id", "").strip()
                overall = parse_float(row.get(OVERALL_FIELD))
                pocket = parse_float(row.get(POCKET_FIELD))
                if overall is None or pocket is None:
                    continue
                if query_id == "MEAN":
                    means[model] = {"overall": overall, "pocket": pocket}
                    continue
                query_id = query_id.upper()
                if query_id:
                    per_query.setdefault(model, {})[query_id] = {
                        "overall": overall,
                        "pocket": pocket,
                    }
    return means, per_query


def sort_models(means: dict[str, dict[str, float]]) -> list[str]:
    return sorted(means, key=lambda model: (-means[model]["overall"], paper_label(model)))


def plot_grouped_bars(means: dict[str, dict[str, float]], out_dir: Path) -> Path:
    models = sort_models(means)
    x = np.arange(len(models))
    width = 0.38
    overall = [means[model]["overall"] for model in models]
    pocket = [means[model]["pocket"] for model in models]

    fig, ax = plt.subplots(figsize=(10.6, 4.4))
    ax.bar(x - width / 2, overall, width, color=OVERALL_COLOR, label="Structure TM-score", zorder=2)
    ax.bar(x + width / 2, pocket, width, color=POCKET_COLOR, label="Pocket TM-score (5 Å)", zorder=2)
    ax.set_xticks(x)
    ax.set_xticklabels([paper_label(model) for model in models], rotation=35, ha="right")
    ax.set_ylabel("TM-score")
    ax.set_ylim(0.0, 1.02)
    ax.set_title("Structure and pocket similarity to the reference enzyme")
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()

    out_path = out_dir / "tm_score_grouped_bars"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def plot_tm_scatter(means: dict[str, dict[str, float]], out_dir: Path) -> Path:
    models = sort_models(means)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    for index, model in enumerate(models):
        ax.scatter(
            means[model]["overall"],
            means[model]["pocket"],
            s=70,
            color=model_color(model, index),
            edgecolors="white",
            linewidths=0.5,
            zorder=3,
            label=paper_label(model),
        )
        ax.annotate(
            paper_label(model),
            (means[model]["overall"], means[model]["pocket"]),
            textcoords="offset points",
            xytext=LABEL_OFFSETS.get(model, (6, 4)),
            ha=LABEL_ALIGN.get(model, "left"),
            fontsize=8,
            color="#333333",
        )

    ax.set_xlabel("Structure TM-score")
    ax.set_ylabel("Pocket TM-score (5 Å)")
    ax.set_xlim(0.25, 0.98)
    ax.set_ylim(0.12, 0.72)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.45)
    ax.set_axisbelow(True)
    fig.tight_layout()

    out_path = out_dir / "tm_score_overall_vs_pocket"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def plot_tm_heatmaps(
    means: dict[str, dict[str, float]],
    per_query: dict[str, dict[str, dict[str, float]]],
    out_dir: Path,
) -> Path:
    models = [model for model in sort_models(means) if model in per_query]
    enzyme_order = load_enzyme_order()
    query_ids = enzyme_order or sorted({uid for scores in per_query.values() for uid in scores})
    query_ids = [uid for uid in query_ids if any(uid in per_query[model] for model in models)]

    fig_width = max(10.8, 0.42 * len(query_ids) + 3.4)
    fig, axes = plt.subplots(2, 1, figsize=(fig_width, 0.92 * len(models) + 3.4), sharex=True)
    cmap = plt.cm.YlGnBu.copy()
    cmap.set_bad(color="#f0f0f0")

    panels = (
        ("overall", "Structure TM-score per reference enzyme", "Structure TM-score"),
        ("pocket", "Pocket TM-score (5 Å) per reference enzyme", "Pocket TM-score"),
    )
    for ax, (field, title, cbar_label) in zip(axes, panels):
        matrix = np.full((len(models), len(query_ids)), np.nan)
        for i, model in enumerate(models):
            for j, query_id in enumerate(query_ids):
                if query_id in per_query[model]:
                    matrix[i, j] = per_query[model][query_id][field]
        image = ax.imshow(matrix, aspect="auto", vmin=0.0, vmax=1.0, cmap=cmap)
        ax.set_yticks(range(len(models)))
        ax.set_yticklabels([paper_label(model) for model in models])
        ax.set_title(title)
        ax.tick_params(length=0)
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.6)
            spine.set_color("#bbbbbb")
        cbar = fig.colorbar(image, ax=ax, fraction=0.02, pad=0.015)
        cbar.set_label(cbar_label)
        cbar.outline.set_linewidth(0.6)

    axes[-1].set_xticks(range(len(query_ids)))
    axes[-1].set_xticklabels([enzyme_label(uid) for uid in query_ids], rotation=55, ha="right")
    axes[-1].set_xlabel("Reference enzyme")
    fig.tight_layout()

    out_path = out_dir / "tm_score_heatmaps"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def write_mean_table(means: dict[str, dict[str, float]], out_dir: Path) -> Path:
    path = out_dir / "tm_score_means.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["model", "display_name", "structure_tm_score", "pocket_tm_score"],
        )
        writer.writeheader()
        for model in sort_models(means):
            writer.writerow(
                {
                    "model": model,
                    "display_name": paper_label(model),
                    "structure_tm_score": round(means[model]["overall"], 6),
                    "pocket_tm_score": round(means[model]["pocket"], 6),
                }
            )
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot TM-score evaluation results.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args(argv)

    results_dir = args.results_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    means, per_query = load_tm_scores(results_dir)
    if not means:
        raise SystemExit(f"No tm_score_summary.csv files found under {results_dir}")

    apply_plot_style()
    bar_path = plot_grouped_bars(means, out_dir)
    scatter_path = plot_tm_scatter(means, out_dir)
    heat_path = plot_tm_heatmaps(means, per_query, out_dir)
    table_path = write_mean_table(means, out_dir)
    print(f"Wrote: {bar_path}")
    print(f"Wrote: {bar_path.with_suffix('.pdf')}")
    print(f"Wrote: {scatter_path}")
    print(f"Wrote: {scatter_path.with_suffix('.pdf')}")
    print(f"Wrote: {heat_path}")
    print(f"Wrote: {heat_path.with_suffix('.pdf')}")
    print(f"Wrote: {table_path}")


if __name__ == "__main__":
    main()
