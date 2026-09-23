"""Evaluate kinetics with CataPro only for EC4-matched candidate enzymes."""

import asyncio
import csv
from collections import defaultdict
from pathlib import Path

from mcp import ClientSession

from .common import (
    construct_fasta,
    extract_uniprot_id,
    fasta_sequence_count,
    load_ground_truth,
    load_smiles_list,
    mcp_session,
    model_output_dir,
    parse_results,
    write_csv,
)
from .ec import ec_match

FILTERED_FASTA_DIR = Path(__file__).resolve().parent / "output" / "kinetics_on_true_enzyme" / "fasta"

RESULT_FIELDS = [
    "query_uniprot_id",
    "model",
    "candidate_uniprot_id",
    "kcat",
    "km",
    "kcat_km",
]
SUMMARY_FIELDS = [
    "query_uniprot_id",
    "model",
    "n_predictions",
    "mean_kcat",
    "mean_km",
    "mean_kcat_km",
]


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def round_or_empty(value: float | None) -> str | float:
    return round(value, 6) if value is not None else ""


def load_ec4_matched_candidates(query_id: str, model: str) -> set[str]:
    ec_path = model_output_dir(model) / "ec_results.csv"
    if not ec_path.exists():
        print(f"[skip] no EC results: {ec_path}")
        return set()

    matched: set[str] = set()
    with ec_path.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("query_uniprot_id", "").strip().upper() != query_id.upper():
                continue
            if row.get("model", "").strip() != model:
                continue
            pred_ec = row.get("predicted_ec", "").strip()
            truth_ec = row.get("ground_truth_ec", "").strip()
            candidate_uid = row.get("candidate_uniprot_id", "").strip().upper()
            if candidate_uid and ec_match(pred_ec, truth_ec, 4):
                matched.add(candidate_uid)
    return matched


def filter_fasta(source: Path, keep_ids: set[str], dest: Path) -> int:
    blocks: list[str] = []
    header: str | None = None
    parts: list[str] = []

    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if header is not None and extract_uniprot_id(header) in keep_ids:
                blocks.append(f">{header}\n{''.join(parts)}")
            header = line[1:].strip()
            parts = []
        else:
            parts.append(line.strip())

    if header is not None and extract_uniprot_id(header) in keep_ids:
        blocks.append(f">{header}\n{''.join(parts)}")

    if not blocks:
        return 0

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(blocks) + "\n", encoding="utf-8")
    return len(blocks)


def kinetics_means(results: list[dict]) -> tuple[float | None, float | None, float | None]:
    kcats, kms, effs = [], [], []
    for item in results:
        if (v := parse_float(item.get("kcat"))) is not None:
            kcats.append(v)
        if (v := parse_float(item.get("km"))) is not None:
            kms.append(v)
        if (v := parse_float(item.get("kcat/km"))) is not None:
            effs.append(v)
    return mean(kcats), mean(kms), mean(effs)


def average_kinetics_across_smiles(runs: list[list[dict]]) -> list[dict]:
    if not runs:
        return []
    if len(runs) == 1:
        return runs[0]

    grouped: dict[str, list[dict]] = defaultdict(list)
    for run in runs:
        for item in run:
            grouped[str(item.get("name", ""))].append(item)

    averaged: list[dict] = []
    for name, items in grouped.items():
        kcats = [v for item in items if (v := parse_float(item.get("kcat"))) is not None]
        kms = [v for item in items if (v := parse_float(item.get("km"))) is not None]
        effs = [v for item in items if (v := parse_float(item.get("kcat/km"))) is not None]
        averaged.append({
            "name": name,
            "kcat": round_or_empty(mean(kcats)),
            "km": round_or_empty(mean(kms)),
            "kcat/km": round_or_empty(mean(effs)),
        })
    return averaged


async def run_catapro(
        session: ClientSession,
        fasta_path,
        smiles: str,
        n_seq: int,
) -> list[dict]:
    response = await session.call_tool(
        "run_catapro_prediction",
        {
            "sequence_path": str(fasta_path.resolve()),
            "smiles_list": [smiles] * n_seq,
        },
    )
    result = response.structuredContent["result"]
    if result["status"] != "success":
        raise RuntimeError(result.get("error_message", "CataPro failed"))
    return parse_results(result["enzyme kinetic parameters"])


def result_rows(query_id: str, model: str, kinetic_params: list[dict]) -> list[dict]:
    rows = []
    for item in kinetic_params:
        rows.append({
            "query_uniprot_id": query_id,
            "model": model,
            "candidate_uniprot_id": extract_uniprot_id(item.get("name", "")),
            "kcat": item.get("kcat", ""),
            "km": item.get("km", ""),
            "kcat_km": item.get("kcat/km", ""),
        })
    return rows


def summary_row(query_id: str, model: str, kinetic_params: list[dict]) -> dict:
    mean_kcat, mean_km, mean_eff = kinetics_means(kinetic_params)
    return {
        "query_uniprot_id": query_id,
        "model": model,
        "n_predictions": len(kinetic_params),
        "mean_kcat": round_or_empty(mean_kcat),
        "mean_km": round_or_empty(mean_km),
        "mean_kcat_km": round_or_empty(mean_eff),
    }


def mean_summary_row(rows: list[dict], model: str) -> dict:
    def avg_field(field: str) -> str | float:
        values = [v for row in rows if (v := parse_float(row[field])) is not None]
        return round_or_empty(mean(values))

    n = len(rows)
    return {
        "query_uniprot_id": "MEAN",
        "model": model,
        "n_predictions": round(sum(r["n_predictions"] for r in rows) / n, 4) if n else "",
        "mean_kcat": avg_field("mean_kcat"),
        "mean_km": avg_field("mean_km"),
        "mean_kcat_km": avg_field("mean_kcat_km"),
    }


def print_kinetics(kinetic_params: list[dict], means: tuple[float | None, float | None, float | None]) -> None:
    for item in kinetic_params:
        uid = extract_uniprot_id(item.get("name", ""))
        print(
            f"  {uid}: kcat={item.get('kcat')}, Km={item.get('km')}, kcat/Km={item.get('kcat/km')}"
        )
    mean_kcat, mean_km, mean_eff = means
    print(f"  Mean: kcat={mean_kcat}, Km={mean_km}, kcat/Km={mean_eff}")


def write_model_outputs(model: str, result_rows: list[dict], summary_rows: list[dict]) -> None:
    out_dir = model_output_dir(model)
    write_csv(out_dir / "kinetics_on_true_enzyme_results.csv", RESULT_FIELDS, result_rows)
    write_csv(
        out_dir / "kinetics_on_true_enzyme_summary.csv",
        SUMMARY_FIELDS,
        summary_rows + [mean_summary_row(summary_rows, model)],
    )


async def main() -> None:
    truth = load_ground_truth()
    jobs = construct_fasta(truth)
    if not jobs:
        print("No FASTA files to evaluate.")
        return

    results_by_model: dict[str, list[dict]] = defaultdict(list)
    summary_by_model: dict[str, list[dict]] = defaultdict(list)

    async with mcp_session() as session:
        for fasta_path, query_id, model in jobs:
            if "STELLA" not in model:
                continue
            smiles_list = load_smiles_list(query_id)
            if not smiles_list:
                continue

            matched_ids = load_ec4_matched_candidates(query_id, model)
            if not matched_ids:
                print(f"[skip] no EC4-matched candidates: {query_id} | {model}")
                continue

            filtered_fasta = FILTERED_FASTA_DIR / query_id / f"{model}.fasta"
            n_seq = filter_fasta(fasta_path, matched_ids, filtered_fasta)
            if n_seq == 0:
                print(f"[skip] EC4 matches not found in FASTA: {fasta_path.name}")
                continue

            print(
                f"\n=== CataPro (EC4 matched): {query_id} | {model} | "
                f"{n_seq}/{fasta_sequence_count(fasta_path)} sequences | "
                f"{len(smiles_list)} SMILES ==="
            )
            print(f"  matched: {', '.join(sorted(matched_ids))}")

            runs: list[list[dict]] = []
            for idx, smiles in enumerate(smiles_list, start=1):
                print(f"  SMILES {idx}/{len(smiles_list)}")
                try:
                    runs.append(await run_catapro(session, filtered_fasta, smiles, n_seq))
                except (RuntimeError, ValueError, SyntaxError) as e:
                    print(f"  [warn] SMILES {idx} failed: {e}")

            if not runs:
                print(f"[skip] all SMILES failed for {filtered_fasta.name}")
                continue

            kinetic_params = average_kinetics_across_smiles(runs)
            means = kinetics_means(kinetic_params)
            print(f"Query: {query_id} | Model: {model} | N={len(kinetic_params)}")
            print_kinetics(kinetic_params, means)

            results_by_model[model].extend(result_rows(query_id, model, kinetic_params))
            summary_by_model[model].append(summary_row(query_id, model, kinetic_params))

    if not results_by_model:
        print("No kinetics results to write.")
        return

    for model in sorted(results_by_model):
        write_model_outputs(model, results_by_model[model], summary_by_model[model])


if __name__ == "__main__":
    asyncio.run(main())
