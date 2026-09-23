"""Evaluate EC predictions with CLEAN."""

import asyncio
import csv
from collections import defaultdict
from pathlib import Path

from .common import (
    TOP_N,
    construct_fasta,
    load_ground_truth,
    extract_uniprot_id,
    mcp_session,
    model_output_dir,
    parse_results,
    write_csv,
)

RESULT_FIELDS = [
    "query_uniprot_id",
    "model",
    "ground_truth_ec",
    "candidate_uniprot_id",
    "predicted_ec",
]
SUMMARY_FIELDS = [
    "query_uniprot_id",
    "model",
    "ground_truth_ec",
    "n_predictions",
    "ec1_correct",
    "ec2_correct",
    "ec3_correct",
    "ec4_correct",
    "ec1_accuracy",
    "ec2_accuracy",
    "ec3_accuracy",
    "ec4_accuracy",
]

# Temporary patch: rerun only this missing job and merge it into existing outputs.
PATCH_MODEL = "Biomni"
PATCH_QUERY = "O65677"


def truth_ec_parts(truth_ec: str) -> list[str]:
    parts = [p.strip() for p in truth_ec.strip().split(".") if p.strip()]
    if parts and parts[-1].lower() == "x":
        parts = parts[:-1]
    return parts


def ec_match(pred_ec: str, truth_ec: str, level: int) -> bool:
    truth_parts = truth_ec_parts(truth_ec)
    pred_parts = [p.strip() for p in pred_ec.strip().split(".") if p.strip()]
    if not truth_parts:
        return False
    if level <= len(truth_parts):
        return pred_parts[:level] == truth_parts[:level]
    return pred_parts[: len(truth_parts)] == truth_parts


def ec_accuracy(predictions: list[dict], truth_ec: str, n: int = TOP_N) -> tuple[dict[int, float], dict[int, int], int]:
    valid = [p for p in predictions if str(p.get("EC", "")).strip()]
    correct = {level: 0 for level in range(1, 5)}
    for item in valid:
        pred_ec = str(item["EC"]).strip()
        for level in range(1, 5):
            if ec_match(pred_ec, truth_ec, level):
                correct[level] += 1
    accuracy = {level: (correct[level] / n) for level in range(1, 5)}
    return accuracy, correct, n


def result_rows(query_id: str, model: str, truth_ec: str, predictions: list[dict]) -> list[dict]:
    rows = []
    for item in predictions:
        pred_ec = str(item.get("EC", "")).strip()
        if not pred_ec:
            continue
        rows.append({
            "query_uniprot_id": query_id,
            "model": model,
            "ground_truth_ec": truth_ec,
            "candidate_uniprot_id": extract_uniprot_id(item.get("name", "")),
            "predicted_ec": pred_ec,
        })
    return rows


def summary_row(query_id: str, model: str, truth_ec: str, predictions: list[dict]) -> dict:
    accuracy, correct, total = ec_accuracy(predictions, truth_ec)
    row = {
        "query_uniprot_id": query_id,
        "model": model,
        "ground_truth_ec": truth_ec,
        "n_predictions": total,
    }
    for level in range(1, 5):
        row[f"ec{level}_correct"] = correct[level]
        row[f"ec{level}_accuracy"] = round(accuracy[level], 4)
    return row


def mean_summary_row(rows: list[dict], model: str) -> dict:
    n = len(rows)
    mean_row = {
        "query_uniprot_id": "MEAN",
        "model": model,
        "ground_truth_ec": "",
        "n_predictions": round(sum(r["n_predictions"] for r in rows) / n, 4),
    }
    for level in range(1, 5):
        mean_row[f"ec{level}_correct"] = round(sum(r[f"ec{level}_correct"] for r in rows) / n, 4)
        mean_row[f"ec{level}_accuracy"] = round(sum(r[f"ec{level}_accuracy"] for r in rows) / n, 4)
    return mean_row


def print_accuracy(query_id: str, model: str, truth_ec: str, accuracy: dict[int, float], correct: dict[int, int], n: int) -> None:
    print(f"Query: {query_id} | Model: {model} | Ground truth EC: {truth_ec} | N={n}")
    for level in range(1, 5):
        pct = accuracy[level] * 100
        print(f"  EC{level}: {pct:.1f}% ({correct[level]}/{n})")


def as_number(value: object):
    number = float(str(value).strip())
    return int(number) if number.is_integer() else number


def load_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def merge_patch_rows(existing: list[dict], new_rows: list[dict], query_id: str) -> list[dict]:
    kept = [
        row
        for row in existing
        if row.get("query_uniprot_id", "").strip().upper() not in {query_id.upper(), "MEAN"}
    ]
    return kept + new_rows


def write_model_outputs(model: str, result_rows_new: list[dict], summary_rows_new: list[dict]) -> None:
    out_dir = model_output_dir(model)
    merged_results = merge_patch_rows(load_csv_rows(out_dir / "ec_results.csv"), result_rows_new, PATCH_QUERY)

    summary_rows = []
    for row in merge_patch_rows(load_csv_rows(out_dir / "ec_summary.csv"), summary_rows_new, PATCH_QUERY):
        row = dict(row)
        row["n_predictions"] = as_number(row["n_predictions"])
        for level in range(1, 5):
            row[f"ec{level}_correct"] = as_number(row[f"ec{level}_correct"])
            row[f"ec{level}_accuracy"] = as_number(row[f"ec{level}_accuracy"])
        summary_rows.append(row)

    write_csv(out_dir / "ec_results.csv", RESULT_FIELDS, merged_results)
    write_csv(
        out_dir / "ec_summary.csv",
        SUMMARY_FIELDS,
        summary_rows + [mean_summary_row(summary_rows, model)],
    )
    print(f"Summary queries: {len(summary_rows)} (including patched {PATCH_QUERY})")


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
            if PATCH_MODEL not in model or query_id.upper() != PATCH_QUERY:
                continue
            truth_ec = truth.get(query_id)
            if not truth_ec:
                print(f"[skip] no ground truth EC for {query_id}")
                continue

            print(f"\n=== CLEAN: {fasta_path} ===")
            response = await session.call_tool(
                "run_clean_prediction",
                {"fasta_path": str(fasta_path.resolve())},
            )
            clean_results = response.structuredContent["result"]
            if clean_results["status"] != "success":
                print(clean_results)
                print(f"CLEAN error for {fasta_path.name}")
                continue

            try:
                predictions = parse_results(clean_results["enzyme EC number parameters"])
            except (ValueError, SyntaxError) as e:
                print(f"[skip] invalid CLEAN output for {fasta_path.name}: {e}")
                continue

            accuracy, correct, total = ec_accuracy(predictions, truth_ec)
            print_accuracy(query_id, model, truth_ec, accuracy, correct, total)

            results_by_model[model].extend(result_rows(query_id, model, truth_ec, predictions))
            summary_by_model[model].append(summary_row(query_id, model, truth_ec, predictions))

    if not results_by_model:
        print("No EC results to write.")
        return

    for model in sorted(results_by_model):
        write_model_outputs(model, results_by_model[model], summary_by_model[model])


if __name__ == "__main__":
    asyncio.run(main())
