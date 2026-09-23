"""Plot EC4-matched CatPred / CataPro kinetics for bio-agent methods."""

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
    )
except ImportError:
    from style import (  # type: ignore[no-redef]
        FIGURE_DIR,
        RESULTS_DIR,
        apply_plot_style,
        enzyme_label,
        load_enzyme_order,
        model_color,
    )

BIO_AGENTS = ("SynbioForge", "Biomni", "STELLA")
BIO_AGENT_LABELS = {
    "STELLA": "STELLA",
    "Biomni": "Biomni",
    "SynbioForge": "Origo",
}

PREDICTORS = (
    ("CatPred", "catpred_kinetics_on_true_enzyme_summary.csv"),
    ("CataPro", "catapro_kinetics_on_true_enzyme_summary.csv"),
)

METRICS = (
    ("mean_kcat", r"$\log(k_{\mathrm{cat}})$"),
    ("mean_km", r"$\log(K_{\mathrm{m}})$"),
    ("mean_kcat_km", r"$\log(k_{\mathrm{cat}}/K_{\mathrm{m}})$"),
)


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def load_kinetics(
    results_dir: Path,
    filename: str,
) -> tuple[dict[str, dict[str, float]], dict[str, list[dict[str, float | str]]]]:
    means: dict[str, dict[str, float]] = {}
    per_enzyme: dict[str, list[dict[str, float | str]]] = {model: [] for model in BIO_AGENTS}

    for model in BIO_AGENTS:
        path = results_dir / model / filename
        if not path.exists():
            print(f"[skip] missing {path}")
            continue
        with path.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                query_id = row.get("query_uniprot_id", "").strip()
                values: dict[str, float] = {}
                for field, _ in METRICS:
                    value = parse_float(row.get(field))
                    if value is not None:
                        values[field] = value
                if len(values) != len(METRICS):
                    continue
                if query_id == "MEAN":
                    means[model] = values
                    continue
                if query_id:
                    per_enzyme[model].append({"query_id": query_id.upper(), **values})
    return means, per_enzyme


def column_limits_from_values(values: list[float]) -> tuple[float, float, float]:
    ymin, ymax = min(values), max(values)
    span = max(abs(ymax), abs(ymin), ymax - ymin, 1e-6)
    pad = max(0.12 * span, 0.04)
    lower = ymin - pad
    upper = ymax + pad
    if ymin >= 0:
        lower = min(0.0, lower)
    elif ymax <= 0:
        upper = max(0.0, upper)
    return lower, upper, pad


def plot_kinetics(
    predictor: str,
    table: dict[str, dict[str, float]],
    out_dir: Path,
    *,
    metrics: tuple[tuple[str, str], ...] | None = None,
    out_name: str | None = None,
    large_fonts: bool = False,
) -> Path:
    selected = metrics if metrics is not None else METRICS
    n_cols = len(selected)
    fig, axes = plt.subplots(1, n_cols, figsize=(3.2 * n_cols + 0.4 if n_cols == 1 else 9.4, 3.2))
    if n_cols == 1:
        axes = [axes]
    x = np.arange(len(BIO_AGENTS))
    width = 0.62
    colors = [model_color(model) for model in BIO_AGENTS]
    labels = [BIO_AGENT_LABELS[model] for model in BIO_AGENTS]
    slug = predictor.lower()
    title_fs = 16 if large_fonts else 12
    label_fs = 14 if large_fonts else 11
    tick_fs = 12 if large_fonts else 9
    value_fs = 11 if large_fonts else 7.5

    for col, (field, title) in enumerate(selected):
        ax = axes[col]
        values = [table[model][field] for model in BIO_AGENTS]
        lower, upper, pad = column_limits_from_values(values)
        if upper < 0:
            bars = ax.bar(
                x,
                [value - upper for value in values],
                bottom=upper,
                width=width,
                color=colors,
                edgecolor="white",
                linewidth=0.6,
            )
        else:
            bars = ax.bar(x, values, width=width, color=colors, edgecolor="white", linewidth=0.6)
            ax.axhline(0.0, color="#888888", linewidth=0.7, zorder=0)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=tick_fs)
        ax.tick_params(axis="y", labelsize=tick_fs)
        if predictor == "CataPro":
            ax.set_ylabel(title, fontsize=label_fs)
        else:
            ax.set_title(title, fontsize=title_fs)
            if col == 0:
                ax.set_ylabel(predictor, fontsize=label_fs)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        ax.set_ylim(lower, upper)

        for bar, value in zip(bars, values):
            if upper < 0:
                va = "top"
                offset = -0.12 * pad
            elif value >= 0:
                va = "bottom"
                offset = 0.12 * pad
            else:
                va = "top"
                offset = -0.12 * pad
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                value + offset,
                f"{value:.3f}",
                ha="center",
                va=va,
                fontsize=value_fs,
                color="#333333",
            )

    fig.tight_layout()

    out_path = out_dir / (out_name or f"kinetics_ec4_{slug}")
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def plot_kinetics_scatter(
    predictor: str,
    means: dict[str, dict[str, float]],
    points: dict[str, list[dict[str, float | str]]],
    out_dir: Path,
) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.4))
    x = np.arange(len(BIO_AGENTS))
    width = 0.58
    colors = [model_color(model) for model in BIO_AGENTS]
    labels = [BIO_AGENT_LABELS[model] for model in BIO_AGENTS]
    rng = np.random.default_rng(0)
    slug = predictor.lower()

    for col, (field, title) in enumerate(METRICS):
        ax = axes[col]
        values = [means[model][field] for model in BIO_AGENTS]
        all_values = list(values) + [float(row[field]) for model in BIO_AGENTS for row in points[model]]
        lower, upper, _ = column_limits_from_values(all_values)
        ax.bar(
            x,
            values,
            width=width,
            color=colors,
            alpha=0.28,
            edgecolor=colors,
            linewidth=0.8,
            zorder=1,
        )
        if lower < 0 < upper:
            ax.axhline(0.0, color="#888888", linewidth=0.7, zorder=0)

        for index, model in enumerate(BIO_AGENTS):
            ys = np.array([float(item[field]) for item in points[model]], dtype=float)
            if ys.size == 0:
                continue
            xs = index + rng.uniform(-0.14, 0.14, size=ys.size)
            ax.scatter(
                xs,
                ys,
                s=18,
                color=colors[index],
                alpha=0.8,
                edgecolors="white",
                linewidths=0.35,
                zorder=3,
            )
        ax.scatter(
            x,
            values,
            marker="D",
            s=26,
            facecolors="white",
            edgecolors="#222222",
            linewidths=0.8,
            zorder=4,
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        if predictor == "CataPro":
            ax.set_ylabel(title)
        else:
            ax.set_title(title)
            if col == 0:
                ax.set_ylabel(predictor)
        ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
        ax.set_ylim(lower, upper)
        ax.set_xlim(-0.55, len(BIO_AGENTS) - 0.45)

    fig.tight_layout()

    out_path = out_dir / f"kinetics_ec4_{slug}_per_enzyme"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def plot_kcat_km_by_enzyme(
    predictor: str,
    points: dict[str, list[dict[str, float | str]]],
    out_dir: Path,
) -> Path:
    enzyme_order = load_enzyme_order()
    field = "mean_kcat_km"
    offsets = np.linspace(-0.22, 0.22, len(BIO_AGENTS))
    markers = {"STELLA": "o", "Biomni": "s", "SynbioForge": "D"}
    colors = {model: model_color(model) for model in BIO_AGENTS}
    slug = predictor.lower()

    present: list[str] = []
    for query_id in enzyme_order:
        if any(str(row["query_id"]) == query_id for model in BIO_AGENTS for row in points[model]):
            present.append(query_id)
    if not present:
        present = sorted({str(row["query_id"]) for model in BIO_AGENTS for row in points[model]})

    fig, ax = plt.subplots(figsize=(max(10.8, 0.46 * len(present) + 2.4), 3.8))
    lookup = {
        model: {str(row["query_id"]): float(row[field]) for row in points[model]}
        for model in BIO_AGENTS
    }
    all_values: list[float] = []
    for index, model in enumerate(BIO_AGENTS):
        xs = []
        ys = []
        for enzyme_index, query_id in enumerate(present):
            if query_id in lookup[model]:
                xs.append(enzyme_index + offsets[index])
                ys.append(lookup[model][query_id])
        all_values.extend(ys)
        ax.scatter(
            xs,
            ys,
            s=42,
            marker=markers[model],
            color=colors[model],
            edgecolors="white",
            linewidths=0.4,
            label=BIO_AGENT_LABELS[model],
            zorder=3,
        )
    ax.axhline(0.0, color="#888888", linewidth=0.7, zorder=0)
    ylabel = rf"$\log(k_{{\mathrm{{cat}}}}/K_{{\mathrm{{m}}}})$" if predictor == "CataPro" else rf"{predictor} $\log(k_{{\mathrm{{cat}}}}/K_{{\mathrm{{m}}}})$"
    ax.set_ylabel(ylabel)
    ax.yaxis.grid(True, linestyle=":", linewidth=0.6, alpha=0.7)
    ax.xaxis.grid(True, linestyle=":", linewidth=0.5, alpha=0.45)
    ax.set_axisbelow(True)
    ax.set_xticks(range(len(present)))
    ax.set_xticklabels([enzyme_label(query_id) for query_id in present], rotation=55, ha="right")
    ax.set_xlabel("Reference enzyme")
    ax.legend(frameon=False, ncol=3, loc="upper right")
    if all_values:
        lower, upper, _ = column_limits_from_values(all_values)
        ax.set_ylim(lower, upper)
        ax.set_xlim(-0.6, len(present) - 0.4)

    fig.tight_layout()

    out_path = out_dir / f"kinetics_ec4_{slug}_kcat_km_by_enzyme"
    fig.savefig(out_path.with_suffix(".png"))
    fig.savefig(out_path.with_suffix(".pdf"))
    plt.close(fig)
    return out_path.with_suffix(".png")


def write_table(
    predictor: str,
    table: dict[str, dict[str, float]],
    out_dir: Path,
) -> Path:
    path = out_dir / f"kinetics_ec4_{predictor.lower()}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["predictor", "model", "display_name", "log_kcat", "log_km", "log_kcat_km"],
        )
        writer.writeheader()
        for model in BIO_AGENTS:
            writer.writerow(
                {
                    "predictor": predictor,
                    "model": model,
                    "display_name": BIO_AGENT_LABELS[model],
                    "log_kcat": round(table[model]["mean_kcat"], 6),
                    "log_km": round(table[model]["mean_km"], 6),
                    "log_kcat_km": round(table[model]["mean_kcat_km"], 6),
                }
            )
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot EC4-matched CatPred/CataPro kinetics.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args(argv)

    results_dir = args.results_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    catpred_means, catpred_points = load_kinetics(results_dir, PREDICTORS[0][1])
    catapro_means, catapro_points = load_kinetics(results_dir, PREDICTORS[1][1])
    missing = [
        model
        for model in BIO_AGENTS
        if model not in catpred_means or model not in catapro_means
    ]
    if missing:
        raise SystemExit(f"Missing kinetics means for: {', '.join(missing)}")

    apply_plot_style()
    written: list[Path] = []
    for predictor, means, points in (
        ("CatPred", catpred_means, catpred_points),
        ("CataPro", catapro_means, catapro_points),
    ):
        written.append(plot_kinetics(predictor, means, out_dir))
        if predictor == "CatPred":
            written.append(
                plot_kinetics(
                    predictor,
                    means,
                    out_dir,
                    metrics=METRICS[-1:],
                    out_name="kinetics_ec4_catpred_kcat_km",
                    large_fonts=True,
                )
            )
        else:
            written.append(plot_kinetics_scatter(predictor, means, points, out_dir))
            written.append(plot_kcat_km_by_enzyme(predictor, points, out_dir))
        written.append(write_table(predictor, means, out_dir))
    for path in written:
        print(f"Wrote: {path}")
        if path.suffix == ".png":
            print(f"Wrote: {path.with_suffix('.pdf')}")


if __name__ == "__main__":
    main()
