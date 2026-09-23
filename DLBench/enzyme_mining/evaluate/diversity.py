"""Evaluate sequence diversity of LLM candidate proteins."""

from collections import defaultdict
from itertools import combinations
from pathlib import Path

from Bio import pairwise2

from .common import (
    FASTA_DIR,
    LLM_DIR,
    TOP_N,
    build_fasta_text,
    load_candidate_ids,
    load_ground_truth,
    model_output_dir,
    write_csv,
)

PAIR_FIELDS = [
    "query_uniprot_id",
    "model",
    "uniprot_id_1",
    "uniprot_id_2",
    "identity",
]
SUMMARY_FIELDS = [
    "query_uniprot_id",
    "model",
    "n_sequences",
    "n_pairs",
    "mean_identity",
    "diversity",
]


def parse_fasta(text: str) -> dict[str, str]:
    seqs: dict[str, str] = {}
    current_id: str | None = None
    parts: list[str] = []

    for line in text.splitlines():
        if line.startswith(">"):
            if current_id and parts:
                seqs[current_id] = "".join(parts)
            header = line[1:].strip()
            if "|" in header:
                current_id = header.split("|")[1].strip().upper()
            else:
                current_id = header.split()[0].upper()
            parts = []
        else:
            parts.append(line.strip())

    if current_id and parts:
        seqs[current_id] = "".join(parts)
    return seqs


def sequence_identity(seq1: str, seq2: str) -> float:
    best = pairwise2.align.globalxx(seq1, seq2)[0]
    matches = sum(a == b for a, b in zip(best.seqA, best.seqB))
    return matches / len(best.seqA)


def load_sequences(query_id: str, model: str, json_path: Path, ids: list[str]) -> dict[str, str]:
    fasta_path = FASTA_DIR / query_id / f"{model}.fasta"
    if fasta_path.exists() and fasta_path.read_text(encoding="utf-8").strip():
        return parse_fasta(fasta_path.read_text(encoding="utf-8"))

    _, missing, text = build_fasta_text(ids)
    if missing:
        print(f"[warn] {json_path.name}: not found on UniProt: {', '.join(missing)}")
    if not text:
        return {}
    return parse_fasta(text)


def compute_diversity(seqs: dict[str, str]) -> tuple[list[dict], dict]:
    ids = sorted(seqs)
    if len(ids) < 2:
        return [], {
            "n_sequences": len(ids),
            "n_pairs": 0,
            "mean_identity": "",
            "diversity": "",
        }

    pair_rows = []
    identities: list[float] = []
    for id1, id2 in combinations(ids, 2):
        identity = sequence_identity(seqs[id1], seqs[id2])
        identities.append(identity)
        pair_rows.append({
            "uniprot_id_1": id1,
            "uniprot_id_2": id2,
            "identity": round(identity, 6),
        })

    mean_identity = sum(identities) / len(identities)
    return pair_rows, {
        "n_sequences": len(ids),
        "n_pairs": len(identities),
        "mean_identity": round(mean_identity, 6),
        "diversity": round(1 - mean_identity, 6),
    }


def mean_summary_row(rows: list[dict], model: str) -> dict:
    n = len(rows)
    if not n:
        return {
            "query_uniprot_id": "MEAN",
            "model": model,
            "n_sequences": "",
            "n_pairs": "",
            "mean_identity": "",
            "diversity": "",
        }

    def avg(field: str) -> float:
        return sum(float(r[field]) for r in rows) / n

    mean_identity = avg("mean_identity")
    return {
        "query_uniprot_id": "MEAN",
        "model": model,
        "n_sequences": round(sum(r["n_sequences"] for r in rows) / n, 4),
        "n_pairs": round(sum(r["n_pairs"] for r in rows) / n, 4),
        "mean_identity": round(mean_identity, 6),
        "diversity": round(1 - mean_identity, 6),
    }


def write_model_outputs(model: str, pair_rows: list[dict], summary_rows: list[dict]) -> None:
    out_dir = model_output_dir(model)
    write_csv(out_dir / "diversity_pairs.csv", PAIR_FIELDS, pair_rows)
    write_csv(out_dir / "diversity_summary.csv", SUMMARY_FIELDS, summary_rows + [mean_summary_row(summary_rows, model)])


def main() -> None:
    truth = load_ground_truth()
    pairs_by_model: dict[str, list[dict]] = defaultdict(list)
    summary_by_model: dict[str, list[dict]] = defaultdict(list)

    for query_id in truth:
        result_dir = LLM_DIR / query_id
        if not result_dir.is_dir():
            print(f"[skip] no LLM results: {result_dir}")
            continue

        for json_path in sorted(result_dir.glob("*.json")):
            model = json_path.stem
            if "STELLA" not in model:
                continue
            ids = load_candidate_ids(json_path)
            if not ids:
                continue

            print(f"\n=== Diversity: {query_id} | {model} ===")
            seqs = load_sequences(query_id, model, json_path, ids)
            if len(seqs) < 2:
                print(f"[skip] need >= 2 sequences, got {len(seqs)}")
                continue

            pair_rows, summary = compute_diversity(seqs)
            print(
                f"N={summary['n_sequences']} pairs={summary['n_pairs']} "
                f"mean_identity={summary['mean_identity']} diversity={summary['diversity']}"
            )

            for row in pair_rows:
                pairs_by_model[model].append({
                    "query_uniprot_id": query_id,
                    "model": model,
                    **row,
                })
            summary_by_model[model].append({
                "query_uniprot_id": query_id,
                "model": model,
                **summary,
            })

    if not pairs_by_model:
        print("No diversity results to write.")
        return

    for model in sorted(pairs_by_model):
        write_model_outputs(model, pairs_by_model[model], summary_by_model[model])


if __name__ == "__main__":
    main()
