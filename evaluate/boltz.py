"""Evaluate protein-ligand complex structures with Boltz."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from .common import (
    construct_fasta,
    extract_uniprot_id,
    load_ground_truth,
    load_smiles_list,
    write_csv,
)

ROOT = Path(__file__).resolve().parent.parent
BOLTZ_DIR = Path(__file__).resolve().parent / "output" / "boltz"
CONDA_ENV = "boltz"
YAML_NAME = "input.yaml"
AFFINITY_CACHE_NAME = "affinity_cache.json"

CONFIDENCE_FIELDS = [
    "confidence_score",
    "ptm",
    "iptm",
    "ligand_iptm",
    "protein_iptm",
    "complex_plddt",
    "complex_iplddt",
    "complex_pde",
    "complex_ipde",
]

AFFINITY_FIELDS = [
    "affinity_pred_value",
    "affinity_probability_binary",
]

AFFINITY_RESULT_FIELDS = [
    "mean_affinity_pred_value",
    "mean_affinity_probability_binary",
    "affinity_by_ligand",
]

RESULT_FIELDS = [
    "query_uniprot_id",
    "model",
    "candidate_uniprot_id",
    "n_substrates",
    *CONFIDENCE_FIELDS,
    *AFFINITY_RESULT_FIELDS,
    "structure_path",
    "status",
    "error_message",
]

SUMMARY_FIELDS = [
    "query_uniprot_id",
    "model",
    "n_predictions",
    "n_substrates",
    *[f"mean_{field}" for field in CONFIDENCE_FIELDS],
    "mean_affinity_pred_value",
    "mean_affinity_probability_binary",
]


def parse_float(value: object) -> float | None:
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def round_or_empty(value: float | None) -> str | float:
    return round(value, 6) if value is not None else ""


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def model_key(model: str) -> str:
    return model.replace("/", "__")


def model_output_dir(model: str) -> Path:
    return BOLTZ_DIR / model_key(model)


def run_dir(query_id: str, model: str, candidate_uid: str) -> Path:
    return BOLTZ_DIR / "runs" / query_id / model_key(model) / candidate_uid


def parse_fasta_records(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    header: str | None = None
    parts: list[str] = []

    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith(">"):
            if header is not None:
                records.append((extract_uniprot_id(header), "".join(parts)))
            header = line[1:].strip()
            parts = []
        else:
            parts.append(line.strip())

    if header is not None:
        records.append((extract_uniprot_id(header), "".join(parts)))
    return records


def ligand_chain_id(index: int) -> str:
    return chr(ord("B") + index)


def build_input_yaml(
    sequence: str,
    smiles_list: list[str],
    affinity_binder: str | None = None,
) -> str:
    lines = [
        "version: 1",
        "sequences:",
        "  - protein:",
        "      id: A",
        f"      sequence: {sequence}",
    ]
    for index, smiles in enumerate(smiles_list):
        lines.extend([
            "  - ligand:",
            f"      id: {ligand_chain_id(index)}",
            f"      smiles: {json.dumps(smiles)}",
        ])
    if affinity_binder is not None:
        lines.extend([
            "properties:",
            "  - affinity:",
            f"      binder: {affinity_binder}",
        ])
    return "\n".join(lines) + "\n"


def ligand_chain_ids(smiles_list: list[str]) -> list[str]:
    return [ligand_chain_id(index) for index in range(len(smiles_list))]


def affinity_cache_path(run_path: Path) -> Path:
    return run_path / AFFINITY_CACHE_NAME


def load_affinity_cache(run_path: Path) -> dict[str, dict]:
    path = affinity_cache_path(run_path)
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def save_affinity_cache(run_path: Path, cache: dict[str, dict]) -> None:
    affinity_cache_path(run_path).write_text(
        json.dumps(cache, indent=2) + "\n",
        encoding="utf-8",
    )


def affinity_complete(run_path: Path, smiles_list: list[str]) -> bool:
    cache = load_affinity_cache(run_path)
    return all(chain_id in cache for chain_id in ligand_chain_ids(smiles_list))


def boltz_result_roots(run_path: Path) -> list[Path]:
    """Return Boltz output roots (layout varies by boltz version)."""
    stem = Path(YAML_NAME).stem
    roots: list[Path] = []
    seen: set[str] = set()

    def add(path: Path) -> None:
        key = str(path.resolve())
        if key not in seen and path.is_dir():
            seen.add(key)
            roots.append(path)

    add(run_path / f"boltz_results_{stem}")
    add(run_path)
    for path in sorted(run_path.glob("boltz_results_*")):
        add(path)
    return roots


def processed_dir(run_path: Path) -> Path | None:
    for root in boltz_result_roots(run_path):
        candidate = root / "processed"
        if candidate.is_dir():
            return candidate
    return None


def invalidate_processed_record(run_path: Path, record_id: str | None = None) -> bool:
    """Drop cached processed record so Boltz re-parses YAML affinity properties."""
    processed = processed_dir(run_path)
    if processed is None:
        return False
    record_id = record_id or Path(YAML_NAME).stem
    record_file = processed / "records" / f"{record_id}.json"
    if not record_file.exists():
        return False
    record_file.unlink()
    return True


def prediction_dir(run_path: Path) -> Path | None:
    stem = Path(YAML_NAME).stem
    for root in boltz_result_roots(run_path):
        direct = root / "predictions" / stem
        if direct.is_dir():
            return direct
        predictions = root / "predictions"
        if predictions.is_dir():
            subdirs = sorted(path for path in predictions.iterdir() if path.is_dir())
            if len(subdirs) == 1:
                return subdirs[0]
    return None


def find_confidence_file(run_path: Path) -> Path | None:
    pred_dir = prediction_dir(run_path)
    if pred_dir is not None:
        for pattern in ("confidence_*_model_0.json", "confidence_*.json"):
            matches = sorted(pred_dir.glob(pattern))
            if matches:
                return matches[0]

    for pattern in ("**/confidence_*_model_0.json", "**/confidence_*.json"):
        matches = sorted(run_path.glob(pattern))
        if matches:
            return matches[0]
    return None


def load_confidence(run_path: Path) -> dict | None:
    confidence_file = find_confidence_file(run_path)
    if confidence_file is None:
        return None
    return json.loads(confidence_file.read_text(encoding="utf-8"))


def find_affinity_file(run_path: Path) -> Path | None:
    pred_dir = prediction_dir(run_path)
    if pred_dir is not None:
        matches = sorted(pred_dir.glob("affinity_*.json"))
        if matches:
            return matches[0]

    matches = sorted(run_path.glob("**/affinity_*.json"))
    return matches[0] if matches else None


def load_affinity(run_path: Path) -> dict | None:
    affinity_file = find_affinity_file(run_path)
    if affinity_file is None:
        return None
    return json.loads(affinity_file.read_text(encoding="utf-8"))


def find_structure_file(run_path: Path) -> Path | None:
    pred_dir = prediction_dir(run_path)
    search_roots = [root for root in (pred_dir, run_path) if root is not None and root.is_dir()]

    for root in search_roots:
        for pattern in ("*_model_0.cif", "*_model_0.pdb", "*.cif", "*.pdb"):
            matches = sorted(root.glob(pattern))
            if matches:
                return matches[0]
        for pattern in ("**/*_model_0.cif", "**/*_model_0.pdb"):
            matches = sorted(root.glob(pattern))
            if matches:
                return matches[0]
    return None


def missing_confidence_message(run_path: Path) -> str:
    roots = [str(path.relative_to(run_path)) for path in boltz_result_roots(run_path)]
    if not roots:
        return "boltz finished without confidence output"
    return (
        "boltz finished without confidence output "
        f"(checked under {', '.join(roots)})"
    )


def rel_path(path: Path | None) -> str:
    if path is None:
        return ""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def confidence_values(confidence: dict) -> dict[str, str | float]:
    row: dict[str, str | float] = {}
    for field in CONFIDENCE_FIELDS:
        row[field] = round_or_empty(parse_float(confidence.get(field)))
    return row


def empty_confidence_values() -> dict[str, str | float]:
    return {field: "" for field in CONFIDENCE_FIELDS}


def empty_affinity_result_values() -> dict[str, str | float]:
    return {field: "" for field in AFFINITY_RESULT_FIELDS}


def aggregate_affinity_values(cache: dict[str, dict]) -> dict[str, str | float]:
    entries = list(cache.values())
    result: dict[str, str | float] = {}
    for field in AFFINITY_FIELDS:
        values = [
            value
            for entry in entries
            if (value := parse_float(entry.get(field))) is not None
        ]
        result[f"mean_{field}"] = round_or_empty(mean(values))
    result["affinity_by_ligand"] = json.dumps(cache) if cache else ""
    return result


def run_affinity_for_ligands(
    run_path: Path,
    sequence: str,
    smiles_list: list[str],
    override: bool = False,
) -> tuple[dict[str, dict], str]:
    cache = {} if override else load_affinity_cache(run_path)
    yaml_path = run_path / YAML_NAME
    errors: list[str] = []
    last_attempted_chain: str | None = None

    for chain_id in ligand_chain_ids(smiles_list):
        if chain_id in cache and not override:
            continue

        last_attempted_chain = chain_id
        yaml_path.write_text(
            build_input_yaml(sequence, smiles_list, affinity_binder=chain_id),
            encoding="utf-8",
        )
        print(f"    [affinity] updated {yaml_path.name} with binder={chain_id}")

        if not invalidate_processed_record(run_path):
            print("    [affinity] warning: no processed record cache found to invalidate")

        ok, error_message, boltz_log = run_boltz(yaml_path, run_path, override=False)
        if not ok:
            errors.append(f"{chain_id}: {error_message}")
            continue

        affinity = load_affinity(run_path)
        if not affinity:
            log_tail = " | ".join(boltz_log.splitlines()[-4:])[:500]
            errors.append(
                f"{chain_id}: boltz finished without affinity output"
                + (f" ({log_tail})" if log_tail else "")
            )
            continue

        cache[chain_id] = {
            field: round_or_empty(parse_float(affinity.get(field)))
            for field in AFFINITY_FIELDS
        }

        affinity_file = find_affinity_file(run_path)
        if affinity_file is not None:
            affinity_file.unlink()

    if cache:
        save_affinity_cache(run_path, cache)

    completed_chains = [chain for chain in ligand_chain_ids(smiles_list) if chain in cache]
    if completed_chains:
        yaml_path.write_text(
            build_input_yaml(sequence, smiles_list, affinity_binder=completed_chains[-1]),
            encoding="utf-8",
        )
    elif last_attempted_chain is not None:
        yaml_path.write_text(
            build_input_yaml(sequence, smiles_list, affinity_binder=last_attempted_chain),
            encoding="utf-8",
        )
    else:
        yaml_path.write_text(build_input_yaml(sequence, smiles_list), encoding="utf-8")
    return cache, "; ".join(errors)


def extract_boltz_error(log: str) -> str:
    """Pick a useful error line from conda/boltz combined output."""
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    if not lines:
        return "boltz predict failed"

    noise_prefixes = (
        "ERROR conda.cli.main_run",
        "See above for error",
    )
    meaningful = [
        line for line in lines
        if not any(line.startswith(prefix) for prefix in noise_prefixes)
    ]
    candidates = meaningful or lines
    for line in reversed(candidates):
        lowered = line.lower()
        if any(token in lowered for token in ("error", "exception", "traceback", "failed")):
            return line[:500]
    return candidates[-1][:500]


def run_boltz(yaml_path: Path, out_dir: Path, override: bool) -> tuple[bool, str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "conda",
        "run",
        "-n",
        CONDA_ENV,
        "--no-capture-output",
        "boltz",
        "predict",
        str(yaml_path.resolve()),
        "--out_dir",
        str(out_dir.resolve()),
        "--use_msa_server",
        "--msa_server_username",
        "myuser",
        "--msa_server_password",
        "mypassword",
        "--output_format",
        "mmcif",
    ]
    if override:
        cmd.append("--override")
    print(" ".join(cmd))
    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        return False, "conda executable not found", ""

    log = (completed.stderr or completed.stdout or "").strip()
    if completed.returncode != 0:
        if log:
            print("    [boltz] command failed; output tail:")
            for line in log.splitlines()[-12:]:
                print(f"      {line}")
        return False, extract_boltz_error(log), log

    return True, "", log


def predict_complex(
    query_id: str,
    model: str,
    candidate_uid: str,
    sequence: str,
    smiles_list: list[str],
    override: bool,
    compute_affinity: bool = True,
) -> dict:
    base = {
        "query_uniprot_id": query_id,
        "model": model,
        "candidate_uniprot_id": candidate_uid,
        "n_substrates": len(smiles_list),
        **empty_confidence_values(),
        **empty_affinity_result_values(),
        "structure_path": "",
        "status": "failed",
        "error_message": "",
    }

    if not sequence:
        base["error_message"] = "empty protein sequence"
        return base
    if not smiles_list:
        base["error_message"] = "empty substrate list"
        return base

    run_path = run_dir(query_id, model, candidate_uid)
    run_path.mkdir(parents=True, exist_ok=True)
    yaml_path = run_path / YAML_NAME

    has_confidence = load_confidence(run_path) is not None
    has_affinity = not compute_affinity or affinity_complete(run_path, smiles_list)

    if not override and has_confidence and has_affinity:
        confidence = load_confidence(run_path)
        structure = find_structure_file(run_path)
        base.update(confidence_values(confidence or {}))
        base["structure_path"] = rel_path(structure)
        if compute_affinity:
            base.update(aggregate_affinity_values(load_affinity_cache(run_path)))
        base["status"] = "success" if confidence else "failed"
        if not confidence:
            base["error_message"] = "cached run missing confidence output"
        return base

    if override or not has_confidence:
        yaml_path.write_text(build_input_yaml(sequence, smiles_list), encoding="utf-8")
        ok, error_message, _ = run_boltz(yaml_path, run_path, override=override)
        if not ok:
            base["error_message"] = error_message
            return base

        confidence = load_confidence(run_path)
        if not confidence:
            base["error_message"] = missing_confidence_message(run_path)
            return base
    else:
        confidence = load_confidence(run_path)

    structure = find_structure_file(run_path)
    base.update(confidence_values(confidence or {}))
    base["structure_path"] = rel_path(structure)

    if compute_affinity:
        if override:
            affinity_cache_path(run_path).unlink(missing_ok=True)
        if has_confidence and not has_affinity:
            print(f"    [affinity] structure cached, running affinity for {len(smiles_list)} ligands")
        cache, affinity_errors = run_affinity_for_ligands(
            run_path,
            sequence,
            smiles_list,
            override=override,
        )
        if cache:
            base.update(aggregate_affinity_values(cache))
        if affinity_errors:
            base["error_message"] = affinity_errors
            if not cache:
                return base

    base["status"] = "success"
    return base


def summary_row(
    query_id: str,
    model: str,
    rows: list[dict],
    n_substrates: int,
) -> dict:
    successful = [row for row in rows if row.get("status") == "success"]
    summary = {
        "query_uniprot_id": query_id,
        "model": model,
        "n_predictions": len(successful),
        "n_substrates": n_substrates,
    }
    for field in CONFIDENCE_FIELDS:
        values = [
            v for row in successful if (v := parse_float(row.get(field))) is not None
        ]
        summary[f"mean_{field}"] = round_or_empty(mean(values))
    for field in ("mean_affinity_pred_value", "mean_affinity_probability_binary"):
        values = [
            v for row in successful if (v := parse_float(row.get(field))) is not None
        ]
        summary[field] = round_or_empty(mean(values))
    return summary


def mean_summary_row(rows: list[dict], model: str) -> dict:
    def avg_field(field: str) -> str | float:
        values = [v for row in rows if (v := parse_float(row[field])) is not None]
        return round_or_empty(mean(values))

    n = len(rows)
    if not n:
        return {
            "query_uniprot_id": "MEAN",
            "model": model,
            "n_predictions": "",
            "n_substrates": "",
            **{f"mean_{field}": "" for field in CONFIDENCE_FIELDS},
            "mean_affinity_pred_value": "",
            "mean_affinity_probability_binary": "",
        }

    return {
        "query_uniprot_id": "MEAN",
        "model": model,
        "n_predictions": round(sum(r["n_predictions"] for r in rows) / n, 4),
        "n_substrates": round(sum(r["n_substrates"] for r in rows) / n, 4),
        **{f"mean_{field}": avg_field(f"mean_{field}") for field in CONFIDENCE_FIELDS},
        "mean_affinity_pred_value": avg_field("mean_affinity_pred_value"),
        "mean_affinity_probability_binary": avg_field("mean_affinity_probability_binary"),
    }


def write_model_outputs(model: str, result_rows: list[dict], summary_rows: list[dict]) -> None:
    out_dir = model_output_dir(model)
    write_csv(out_dir / "boltz_results.csv", RESULT_FIELDS, result_rows)
    write_csv(
        out_dir / "boltz_summary.csv",
        SUMMARY_FIELDS,
        summary_rows + [mean_summary_row(summary_rows, model)],
    )


def print_summary(row: dict) -> None:
    print(
        f"  success={row['n_predictions']} candidates | "
        f"substrates={row['n_substrates']} | "
        f"mean pTM={row.get('mean_ptm', '')} | "
        f"mean complex_pLDDT={row.get('mean_complex_plddt', '')} | "
        f"mean ligand_iptm={row.get('mean_ligand_iptm', '')} | "
        f"mean affinity={row.get('mean_affinity_pred_value', '')}"
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Boltz complex predictions for evaluate.")
    parser.add_argument("--override", action="store_true", help="Re-run predictions even if cached.")
    parser.add_argument(
        "--no-affinity",
        action="store_true",
        help="Skip binding affinity prediction (structure/confidence only).",
    )
    parser.add_argument("--query", help="Only run for this query UniProt ID.")
    parser.add_argument("--model", help="Only run for this model name (JSON/FASTA stem).")
    args = parser.parse_args(argv)
    compute_affinity = not args.no_affinity

    truth = load_ground_truth()
    jobs = construct_fasta(truth)
    if not jobs:
        print("No FASTA files to evaluate.")
        return

    BOLTZ_DIR.mkdir(parents=True, exist_ok=True)
    results_by_model: dict[str, list[dict]] = defaultdict(list)
    summary_by_model: dict[str, list[dict]] = defaultdict(list)

    for fasta_path, query_id, model in jobs:
        if args.query and query_id.upper() != args.query.upper():
            continue
        if args.model and model != args.model:
            continue

        smiles_list = load_smiles_list(query_id)
        if not smiles_list:
            continue

        records = parse_fasta_records(fasta_path)
        if not records:
            print(f"[skip] empty FASTA: {fasta_path}")
            continue

        print(
            f"\n=== Boltz: {query_id} | {model} | "
            f"{len(records)} sequences + {len(smiles_list)} substrates/complex ==="
        )

        query_rows: list[dict] = []
        for candidate_uid, sequence in records:
            print(f"  {candidate_uid} | {len(smiles_list)} substrates in one complex")
            row = predict_complex(
                query_id=query_id,
                model=model,
                candidate_uid=candidate_uid,
                sequence=sequence,
                smiles_list=smiles_list,
                override=args.override,
                compute_affinity=compute_affinity,
            )
            if row["status"] != "success":
                print(f"    [warn] {row['error_message']}")
            else:
                affinity_msg = ""
                if compute_affinity:
                    affinity_msg = (
                        f" affinity={row['mean_affinity_pred_value']} "
                        f"affinity_prob={row['mean_affinity_probability_binary']}"
                    )
                print(
                    f"    pTM={row['ptm']} ipTM={row['iptm']} "
                    f"complex_pLDDT={row['complex_plddt']} ligand_iptm={row['ligand_iptm']}"
                    f"{affinity_msg}"
                )
                if row.get("error_message"):
                    print(f"    [warn] {row['error_message']}")
            query_rows.append(row)
            results_by_model[model].append(row)

        summary = summary_row(query_id, model, query_rows, len(smiles_list))
        summary_by_model[model].append(summary)
        print_summary(summary)

    if not results_by_model:
        print("No Boltz results to write.")
        return

    for model in sorted(results_by_model):
        write_model_outputs(model, results_by_model[model], summary_by_model[model])


if __name__ == "__main__":
    main(sys.argv[1:])
