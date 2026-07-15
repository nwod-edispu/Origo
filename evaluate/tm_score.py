"""Evaluate TM-score between query and candidate Boltz co-folded structures."""

from __future__ import annotations

import argparse
import os
import re
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from Bio.PDB import MMCIFParser, PDBIO, Select

from .boltz import (
    YAML_NAME,
    build_input_yaml,
    find_structure_file,
    load_confidence,
    model_key,
    parse_fasta_records,
    predict_complex,
    run_boltz,
    run_dir as candidate_run_dir,
)
from .common import (
    INPUT_FASTA_DIR,
    construct_fasta,
    extract_uniprot_id,
    load_ground_truth,
    load_local_fasta,
    load_smiles_list,
    model_output_dir,
    write_csv,
)

ROOT = Path(__file__).resolve().parent.parent
EVALUATE_DIR = Path(__file__).resolve().parent
TM_SCORE_DIR = EVALUATE_DIR / "output" / "tm_score"
USALIGN_BIN = EVALUATE_DIR / "USalign"
PROTEIN_CHAIN_ID = "A"
POCKET_CUTOFF_ANGSTROM = 5.0

RESULT_FIELDS = [
    "query_uniprot_id",
    "model",
    "candidate_uniprot_id",
    "overall_tm_score",
    "pocket_tm_score",
    "n_pocket_residues_query",
    "n_pocket_residues_candidate",
    "query_structure_path",
    "candidate_structure_path",
    "status",
    "error_message",
]
SUMMARY_FIELDS = [
    "query_uniprot_id",
    "model",
    "n_comparisons",
    "mean_overall_tm_score",
    "mean_pocket_tm_score",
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


def rel_path(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def usalign_executable() -> str:
    if USALIGN_BIN.exists():
        return str(USALIGN_BIN.resolve())
    return os.environ.get("USALIGN_BIN", "USalign")


def query_run_dir(query_id: str) -> Path:
    return TM_SCORE_DIR / "runs" / query_id / "query"


def derived_structure_dir(query_id: str, model: str, candidate_uid: str) -> Path:
    return TM_SCORE_DIR / "structures" / query_id / model_key(model) / candidate_uid


def load_query_sequence(query_id: str) -> str | None:
    fasta_text = load_local_fasta(query_id)
    if not fasta_text:
        path = INPUT_FASTA_DIR / f"{query_id}.fasta"
        if not path.exists():
            return None
        fasta_text = path.read_text(encoding="utf-8")
    records = []
    header: str | None = None
    parts: list[str] = []
    for line in fasta_text.splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((extract_uniprot_id(header), "".join(parts)))
            header = line[1:].strip()
            parts = []
        else:
            parts.append(line.strip())
    if header is not None:
        records.append((extract_uniprot_id(header), "".join(parts)))
    if not records:
        return None
    for uid, sequence in records:
        if uid == query_id.upper():
            return sequence
    return records[0][1]


def ensure_boltz_complex(
    run_path: Path,
    sequence: str,
    smiles_list: list[str],
    override: bool,
) -> tuple[Path | None, str]:
    run_path.mkdir(parents=True, exist_ok=True)
    yaml_path = run_path / YAML_NAME
    yaml_path.write_text(build_input_yaml(sequence, smiles_list), encoding="utf-8")

    existing = find_structure_file(run_path)
    if not override and existing is not None and load_confidence(run_path) is not None:
        return existing, ""

    ok, error_message, _ = run_boltz(yaml_path, run_path, override=override)
    if not ok:
        return None, error_message

    structure = find_structure_file(run_path)
    if structure is None:
        return None, "boltz finished without structure output"
    return structure, ""


def ensure_query_structure(
    query_id: str,
    smiles_list: list[str],
    override: bool,
) -> tuple[Path | None, str]:
    sequence = load_query_sequence(query_id)
    if not sequence:
        return None, f"query sequence not found for {query_id}"
    return ensure_boltz_complex(query_run_dir(query_id), sequence, smiles_list, override)


def ensure_candidate_structure(
    query_id: str,
    model: str,
    candidate_uid: str,
    sequence: str,
    smiles_list: list[str],
    override: bool,
) -> tuple[Path | None, str]:
    run_path = candidate_run_dir(query_id, model, candidate_uid)
    existing = find_structure_file(run_path)
    if not override and existing is not None and load_confidence(run_path) is not None:
        return existing, ""

    row = predict_complex(
        query_id=query_id,
        model=model,
        candidate_uid=candidate_uid,
        sequence=sequence,
        smiles_list=smiles_list,
        override=override,
    )
    if row["status"] != "success":
        return None, row.get("error_message", "candidate boltz prediction failed")
    structure = find_structure_file(run_path)
    if structure is None:
        return None, "candidate boltz structure missing"
    return structure, ""


def load_structure(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".cif":
        return MMCIFParser(QUIET=True).get_structure(path.stem, str(path))

    from Bio.PDB import PDBParser

    return PDBParser(QUIET=True).get_structure(path.stem, str(path))


class ProteinChainSelect(Select):
    def __init__(self, chain_id: str = PROTEIN_CHAIN_ID) -> None:
        self.chain_id = chain_id

    def accept_chain(self, chain) -> bool:
        return chain.id == self.chain_id

    def accept_residue(self, residue) -> bool:
        return residue.id[0] == " "


class ResidueSubsetSelect(Select):
    def __init__(self, allowed: set[tuple[str, object]]) -> None:
        self.allowed = allowed

    def accept_residue(self, residue) -> bool:
        return (residue.parent.id, residue.id) in self.allowed


def ligand_atoms(structure, protein_chain_id: str = PROTEIN_CHAIN_ID) -> list:
    atoms = []
    model = structure[0]
    for chain in model:
        if chain.id == protein_chain_id:
            continue
        for residue in chain:
            for atom in residue:
                atoms.append(atom)
    return atoms


def pocket_residue_keys(
    structure,
    protein_chain_id: str = PROTEIN_CHAIN_ID,
    cutoff: float = POCKET_CUTOFF_ANGSTROM,
) -> set[tuple[str, object]]:
    model = structure[0]
    if protein_chain_id not in model:
        return set()
    ligands = ligand_atoms(structure, protein_chain_id)
    if not ligands:
        return set()

    pocket: set[tuple[str, object]] = set()
    protein_chain = model[protein_chain_id]
    for residue in protein_chain:
        if residue.id[0] != " ":
            continue
        for atom in residue:
            if any(atom - lig_atom < cutoff for lig_atom in ligands):
                pocket.add((protein_chain.id, residue.id))
                break
    return pocket


def write_structure_subset(
    source: Path,
    dest: Path,
    selector: Select,
) -> None:
    structure = load_structure(source)
    dest.parent.mkdir(parents=True, exist_ok=True)
    io = PDBIO()
    io.set_structure(structure)
    io.save(str(dest), selector)


def write_protein_pdb(source: Path, dest: Path) -> None:
    write_structure_subset(source, dest, ProteinChainSelect(PROTEIN_CHAIN_ID))


def write_pocket_pdb(source: Path, dest: Path) -> set[tuple[str, object]]:
    structure = load_structure(source)
    pocket = pocket_residue_keys(structure)
    if not pocket:
        raise ValueError(f"no pocket residues found within {POCKET_CUTOFF_ANGSTROM}A in {source}")
    write_structure_subset(source, dest, ResidueSubsetSelect(pocket))
    return pocket


def _extract_aligned_sequences(lines: list[str]) -> tuple[str, str] | None:
    seq_like = re.compile(r"^[A-Za-z\-]+$")
    candidates = [line.strip() for line in lines if seq_like.match(line.strip())]
    if len(candidates) < 2:
        return None
    return candidates[-2], candidates[-1]


def run_usalign(struct_a: Path, struct_b: Path) -> float | None:
    if not (struct_a.is_file() and struct_b.is_file()):
        return None

    result = subprocess.run(
        [usalign_executable(), str(struct_a.resolve()), str(struct_b.resolve())],
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        return None

    scores: list[float] = []
    for line in result.stdout.splitlines():
        if line.startswith("TM-score="):
            parts = line.split()
            if len(parts) >= 2:
                try:
                    scores.append(float(parts[1]))
                except ValueError:
                    continue

    aligned = _extract_aligned_sequences(result.stdout.splitlines())
    if not scores or aligned is None:
        return None
    return statistics.mean(scores)


def compare_structures(query_complex: Path, candidate_complex: Path, work_dir: Path) -> dict:
    row = {
        "overall_tm_score": "",
        "pocket_tm_score": "",
        "n_pocket_residues_query": "",
        "n_pocket_residues_candidate": "",
        "status": "failed",
        "error_message": "",
    }
    work_dir.mkdir(parents=True, exist_ok=True)

    query_protein = work_dir / "query_protein.pdb"
    candidate_protein = work_dir / "candidate_protein.pdb"
    query_pocket = work_dir / "query_pocket.pdb"
    candidate_pocket = work_dir / "candidate_pocket.pdb"

    try:
        write_protein_pdb(query_complex, query_protein)
        write_protein_pdb(candidate_complex, candidate_protein)
        overall = run_usalign(query_protein, candidate_protein)
        if overall is None:
            row["error_message"] = "USalign failed for overall protein structures"
            return row

        query_pocket_keys = write_pocket_pdb(query_complex, query_pocket)
        candidate_pocket_keys = write_pocket_pdb(candidate_complex, candidate_pocket)
        pocket = run_usalign(query_pocket, candidate_pocket)
        if pocket is None:
            row["error_message"] = "USalign failed for pocket structures"
            row["overall_tm_score"] = round_or_empty(overall)
            row["n_pocket_residues_query"] = len(query_pocket_keys)
            row["n_pocket_residues_candidate"] = len(candidate_pocket_keys)
            return row

        row["overall_tm_score"] = round_or_empty(overall)
        row["pocket_tm_score"] = round_or_empty(pocket)
        row["n_pocket_residues_query"] = len(query_pocket_keys)
        row["n_pocket_residues_candidate"] = len(candidate_pocket_keys)
        row["status"] = "success"
        return row
    except (OSError, ValueError, KeyError) as exc:
        row["error_message"] = str(exc)[:500]
        return row


def summary_row(query_id: str, model: str, rows: list[dict]) -> dict:
    successful = [row for row in rows if row.get("status") == "success"]
    overall = [
        v for row in successful if (v := parse_float(row.get("overall_tm_score"))) is not None
    ]
    pocket = [
        v for row in successful if (v := parse_float(row.get("pocket_tm_score"))) is not None
    ]
    return {
        "query_uniprot_id": query_id,
        "model": model,
        "n_comparisons": len(successful),
        "mean_overall_tm_score": round_or_empty(mean(overall)),
        "mean_pocket_tm_score": round_or_empty(mean(pocket)),
    }


def mean_summary_row(rows: list[dict], model: str) -> dict:
    def avg_field(field: str) -> str | float:
        values = [v for row in rows if (v := parse_float(row[field])) is not None]
        return round_or_empty(mean(values))

    n = len(rows)
    if not n:
        return {
            "query_uniprot_id": "MEAN",
            "model": model,
            "n_comparisons": "",
            "mean_overall_tm_score": "",
            "mean_pocket_tm_score": "",
        }
    return {
        "query_uniprot_id": "MEAN",
        "model": model,
        "n_comparisons": round(sum(r["n_comparisons"] for r in rows) / n, 4),
        "mean_overall_tm_score": avg_field("mean_overall_tm_score"),
        "mean_pocket_tm_score": avg_field("mean_pocket_tm_score"),
    }


def write_model_outputs(model: str, result_rows: list[dict], summary_rows: list[dict]) -> None:
    out_dir = model_output_dir(model)
    write_csv(out_dir / "tm_score_results.csv", RESULT_FIELDS, result_rows)
    write_csv(
        out_dir / "tm_score_summary.csv",
        SUMMARY_FIELDS,
        summary_rows + [mean_summary_row(summary_rows, model)],
    )


def print_summary(row: dict) -> None:
    print(
        f"  comparisons={row['n_comparisons']} | "
        f"mean overall TM={row.get('mean_overall_tm_score', '')} | "
        f"mean pocket TM={row.get('mean_pocket_tm_score', '')}"
    )


def collect_jobs(args: argparse.Namespace) -> list[tuple[Path, str, str]]:
    truth = load_ground_truth()
    jobs = construct_fasta(truth)
    filtered: list[tuple[Path, str, str]] = []
    for fasta_path, query_id, model in jobs:
        if args.query and query_id.upper() != args.query.upper():
            continue
        if args.model and model != args.model:
            continue
        if not load_smiles_list(query_id):
            continue
        if not parse_fasta_records(fasta_path):
            print(f"[skip] empty FASTA: {fasta_path}")
            continue
        filtered.append((fasta_path, query_id, model))
    return filtered


def run_query_boltz_phase(jobs: list[tuple[Path, str, str]], override: bool) -> dict[str, Path]:
    query_ids = sorted({query_id for _, query_id, _ in jobs})
    query_structure_cache: dict[str, Path] = {}

    print(f"\n========== Phase 1: Boltz query co-fold ({len(query_ids)} queries) ==========")
    for query_id in query_ids:
        smiles_list = load_smiles_list(query_id)
        if not smiles_list:
            continue

        print(f"\n=== Boltz query co-fold: {query_id} | {len(smiles_list)} substrates ===")
        query_structure, error = ensure_query_structure(query_id, smiles_list, override)
        if query_structure is None:
            print(f"[skip] query boltz failed for {query_id}: {error}")
            continue

        query_structure_cache[query_id] = query_structure
        print(f"  query structure: {rel_path(query_structure)}")

    return query_structure_cache


def run_tm_score_phase(
    jobs: list[tuple[Path, str, str]],
    query_structure_cache: dict[str, Path],
    override: bool,
) -> tuple[dict[str, list[dict]], dict[str, list[dict]]]:
    results_by_model: dict[str, list[dict]] = defaultdict(list)
    summary_by_model: dict[str, list[dict]] = defaultdict(list)

    print(f"\n========== Phase 2: TM-score ({len(jobs)} model jobs) ==========")
    for fasta_path, query_id, model in jobs:
        query_structure = query_structure_cache.get(query_id)
        if query_structure is None:
            print(f"[skip] no query structure for {query_id}")
            continue

        smiles_list = load_smiles_list(query_id)
        records = parse_fasta_records(fasta_path)

        print(
            f"\n=== TM-score: {query_id} | {model} | "
            f"{len(records)} candidates | {len(smiles_list)} substrates ==="
        )

        query_rows: list[dict] = []
        for candidate_uid, sequence in records:
            print(f"  {candidate_uid}")
            candidate_structure, error = ensure_candidate_structure(
                query_id=query_id,
                model=model,
                candidate_uid=candidate_uid,
                sequence=sequence,
                smiles_list=smiles_list,
                override=override,
            )
            base = {
                "query_uniprot_id": query_id,
                "model": model,
                "candidate_uniprot_id": candidate_uid,
                "query_structure_path": rel_path(query_structure),
                "candidate_structure_path": rel_path(candidate_structure),
                "overall_tm_score": "",
                "pocket_tm_score": "",
                "n_pocket_residues_query": "",
                "n_pocket_residues_candidate": "",
                "status": "failed",
                "error_message": "",
            }
            if candidate_structure is None:
                base["error_message"] = error
                print(f"    [warn] {error}")
                query_rows.append(base)
                results_by_model[model].append(base)
                continue

            metrics = compare_structures(
                query_structure,
                candidate_structure,
                derived_structure_dir(query_id, model, candidate_uid),
            )
            base.update(metrics)
            if base["status"] != "success":
                print(f"    [warn] {base['error_message']}")
            else:
                print(
                    f"    overall TM={base['overall_tm_score']} | "
                    f"pocket TM={base['pocket_tm_score']} | "
                    f"pocket residues={base['n_pocket_residues_query']}/"
                    f"{base['n_pocket_residues_candidate']}"
                )
            query_rows.append(base)
            results_by_model[model].append(base)

        summary = summary_row(query_id, model, query_rows)
        summary_by_model[model].append(summary)
        print_summary(summary)

    return results_by_model, summary_by_model


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compute TM-score for Boltz co-folded structures.")
    parser.add_argument("--override", action="store_true", help="Re-run Boltz predictions even if cached.")
    parser.add_argument("--query", help="Only run for this query UniProt ID.")
    parser.add_argument("--model", help="Only run for this model name (JSON/FASTA stem).")
    args = parser.parse_args(argv)

    jobs = collect_jobs(args)
    if not jobs:
        print("No FASTA files to evaluate.")
        return

    TM_SCORE_DIR.mkdir(parents=True, exist_ok=True)

    query_structure_cache = run_query_boltz_phase(jobs, args.override)
    if not query_structure_cache:
        print("No query Boltz structures available for TM-score.")
        return

    results_by_model, summary_by_model = run_tm_score_phase(
        jobs,
        query_structure_cache,
        args.override,
    )

    if not results_by_model:
        print("No TM-score results to write.")
        return

    for model_name in sorted(results_by_model):
        write_model_outputs(model_name, results_by_model[model_name], summary_by_model[model_name])


if __name__ == "__main__":
    main(sys.argv[1:])
