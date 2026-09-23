"""Plot Validity and Boltz confidence metrics as two separate figures."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from .plot_boltz import BOLTZ_DIR, load_boltz_means, plot_boltz_lollipops, write_mean_table as write_boltz_table
    from .plot_validity import load_validity, plot_validity_bars, write_mean_table as write_validity_table
    from .style import FIGURE_DIR, RESULTS_DIR, apply_plot_style
except ImportError:
    from plot_boltz import (  # type: ignore[no-redef]
        BOLTZ_DIR,
        load_boltz_means,
        plot_boltz_lollipops,
        write_mean_table as write_boltz_table,
    )
    from plot_validity import (  # type: ignore[no-redef]
        load_validity,
        plot_validity_bars,
        write_mean_table as write_validity_table,
    )
    from style import FIGURE_DIR, RESULTS_DIR, apply_plot_style  # type: ignore[no-redef]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Plot Validity and Boltz metrics as separate figures.")
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--boltz-dir", type=Path, default=BOLTZ_DIR)
    parser.add_argument("--out-dir", type=Path, default=FIGURE_DIR)
    args = parser.parse_args(argv)

    results_dir = args.results_dir.resolve()
    boltz_dir = args.boltz_dir.resolve()
    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    validity_means, _ = load_validity(results_dir)
    boltz_means = load_boltz_means(boltz_dir)
    if not validity_means:
        raise SystemExit(f"No validity_summary.csv files found under {results_dir}")
    if not boltz_means:
        raise SystemExit(f"No boltz_summary.csv MEAN rows found under {boltz_dir}")

    apply_plot_style()
    validity_path = plot_validity_bars(validity_means, out_dir)
    boltz_path = plot_boltz_lollipops(boltz_means, out_dir)
    validity_table = write_validity_table(validity_means, out_dir)
    boltz_table = write_boltz_table(boltz_means, out_dir)

    print(f"Wrote: {validity_path}")
    print(f"Wrote: {validity_path.with_suffix('.pdf')}")
    print(f"Wrote: {boltz_path}")
    print(f"Wrote: {boltz_path.with_suffix('.pdf')}")
    print(f"Wrote: {validity_table}")
    print(f"Wrote: {boltz_table}")


if __name__ == "__main__":
    main()
