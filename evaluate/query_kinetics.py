"""Evaluate CataPro kinetics for retrieval query sequences under ligands."""

import asyncio
from pathlib import Path

from mcp import ClientSession

from .common import (
    INPUT_FASTA_DIR,
    load_ground_truth,
    load_smiles_list,
    mcp_session,
    parse_results,
    write_csv,
)

QUERY_OUTPUT_DIR = Path(__file__).resolve().parent / "output" / "query"

RESULT_FIELDS = [
    "query_uniprot_id",
    "n_substrates",
    "kcat",
    "km",
    "kcat_km",
]
SUMMARY_FIELDS = [
    "query_uniprot_id",
    "n_substrates",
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


def average_kinetics_across_smiles(runs: list[list[dict]]) -> dict | None:
    if not runs:
        return None

    kcats, kms, effs = [], [], []
    for run in runs:
        for item in run:
            if (v := parse_float(item.get("kcat"))) is not None:
                kcats.append(v)
            if (v := parse_float(item.get("km"))) is not None:
                kms.append(v)
            if (v := parse_float(item.get("kcat/km"))) is not None:
                effs.append(v)

    if not kcats and not kms and not effs:
        return None

    return {
        "kcat": round_or_empty(mean(kcats)),
        "km": round_or_empty(mean(kms)),
        "kcat/km": round_or_empty(mean(effs)),
    }


async def run_catapro(
    session: ClientSession,
    fasta_path: Path,
    smiles: str,
) -> list[dict]:
    response = await session.call_tool(
        "run_catapro_prediction",
        {
            "sequence_path": str(fasta_path.resolve()),
            "smiles_list": [smiles],
        },
    )
    result = response.structuredContent["result"]
    if result["status"] != "success":
        raise RuntimeError(result.get("error_message", "CataPro failed"))
    return parse_results(result["enzyme kinetic parameters"])


def result_row(query_id: str, n_substrates: int, kinetic: dict) -> dict:
    return {
        "query_uniprot_id": query_id,
        "n_substrates": n_substrates,
        "kcat": kinetic.get("kcat", ""),
        "km": kinetic.get("km", ""),
        "kcat_km": kinetic.get("kcat/km", ""),
    }


def summary_row(query_id: str, n_substrates: int, kinetic: dict) -> dict:
    return {
        "query_uniprot_id": query_id,
        "n_substrates": n_substrates,
        "mean_kcat": kinetic.get("kcat", ""),
        "mean_km": kinetic.get("km", ""),
        "mean_kcat_km": kinetic.get("kcat/km", ""),
    }


def mean_summary_row(rows: list[dict]) -> dict:
    def avg_field(field: str) -> str | float:
        values = [v for row in rows if (v := parse_float(row[field])) is not None]
        return round_or_empty(mean(values))

    n = len(rows)
    return {
        "query_uniprot_id": "MEAN",
        "n_substrates": round(sum(r["n_substrates"] for r in rows) / n, 4) if n else "",
        "mean_kcat": avg_field("mean_kcat"),
        "mean_km": avg_field("mean_km"),
        "mean_kcat_km": avg_field("mean_kcat_km"),
    }


def print_kinetics(query_id: str, kinetic: dict) -> None:
    print(
        f"  {query_id}: kcat={kinetic.get('kcat')}, Km={kinetic.get('km')}, "
        f"kcat/Km={kinetic.get('kcat/km')}"
    )


async def main() -> None:
    truth = load_ground_truth()
    if not truth:
        print("No ground-truth enzymes to evaluate.")
        return

    QUERY_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_rows: list[dict] = []
    summary_rows: list[dict] = []

    async with mcp_session() as session:
        for query_id in sorted(truth):
            fasta_path = INPUT_FASTA_DIR / f"{query_id}.fasta"
            if not fasta_path.exists():
                print(f"[skip] no query FASTA: {fasta_path}")
                continue

            smiles_list = load_smiles_list(query_id)
            if not smiles_list:
                continue

            print(f"\n=== CataPro query: {query_id} | {len(smiles_list)} substrates ===")
            runs: list[list[dict]] = []
            for idx, smiles in enumerate(smiles_list, start=1):
                print(f"  substrate {idx}/{len(smiles_list)}")
                try:
                    runs.append(await run_catapro(session, fasta_path, smiles))
                except (RuntimeError, ValueError, SyntaxError) as e:
                    print(f"  [warn] substrate {idx} failed: {e}")

            kinetic = average_kinetics_across_smiles(runs)
            if not kinetic:
                print(f"[skip] all substrates failed for {query_id}")
                continue

            print_kinetics(query_id, kinetic)
            result_rows.append(result_row(query_id, len(smiles_list), kinetic))
            summary_rows.append(summary_row(query_id, len(smiles_list), kinetic))

    if not result_rows:
        print("No query kinetics results to write.")
        return

    write_csv(QUERY_OUTPUT_DIR / "query_kinetics_results.csv", RESULT_FIELDS, result_rows)
    write_csv(
        QUERY_OUTPUT_DIR / "query_kinetics_summary.csv",
        SUMMARY_FIELDS,
        summary_rows + [mean_summary_row(summary_rows)],
    )


if __name__ == "__main__":
    asyncio.run(main())
