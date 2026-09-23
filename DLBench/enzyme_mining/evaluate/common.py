import ast
import csv
import json
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from mcp import ClientSession
from mcp.client.sse import sse_client

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_DIR = Path(__file__).resolve().parent / "output"
INPUT_CSV = ROOT / "data" / "input" / "enzyme_list.csv"
SMILES_DIR = ROOT / "data" / "input" / "smiles"
INPUT_FASTA_DIR = ROOT / "data" / "input" / "fasta"
LLM_DIR = ROOT / "data" / "llm"
FASTA_DIR = ROOT / "data" / "fasta"
TOP_N = 10
UNIPROT_STREAM = "https://rest.uniprot.org/uniprotkb/stream"
MCP_SSE_URL = "http://localhost:7176/sse"


def load_ground_truth() -> dict[str, str]:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"CSV not found: {INPUT_CSV}")
    truth: dict[str, str] = {}
    with INPUT_CSV.open(newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            clean = {k.strip(): v.strip() for k, v in row.items() if k}
            uid = clean.get("uniprot_id", "").upper()
            ec = clean.get("ec_number", "").strip()
            if not uid:
                print(f"[skip] {INPUT_CSV}:{line_no} missing uniprot_id")
                continue
            if not ec:
                print(f"[skip] {INPUT_CSV}:{line_no} missing ec_number")
                continue
            truth[uid] = ec
    return truth


def load_candidate_ids(json_path: Path) -> list[str]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and data.get("error"):
        print(f"[skip] {json_path.name}: {data['error']}")
        return []
    if not isinstance(data, list):
        print(f"[skip] {json_path}: expected a JSON list")
        return []

    ids: list[str] = []
    for idx, item in enumerate(data):
        if not isinstance(item, dict):
            print(f"[warn] {json_path.name}[{idx}]: expected object")
            continue
        uid = str(item.get("uniprot_id", "")).strip().upper()
        if not uid:
            print(f"[warn] {json_path.name}[{idx}]: missing uniprot_id")
            continue
        ids.append(uid)
    return ids[:TOP_N]


def load_local_fasta(uid: str) -> str | None:
    path = INPUT_FASTA_DIR / f"{uid}.fasta"
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8").strip()
    return text + "\n" if text.startswith(">") else None


def fetch_fasta(ids: list[str]) -> tuple[str, list[str]]:
    query = " OR ".join(f"accession:{uid}" for uid in ids)
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(UNIPROT_STREAM, params={"format": "fasta", "query": query})
        resp.raise_for_status()
    text = resp.text.strip()
    found = {
        line.split("|")[1].upper()
        for line in text.splitlines()
        if line.startswith(">") and "|" in line
    }
    missing = [uid for uid in ids if uid not in found]
    return text, missing


def parse_fasta_ids(text: str) -> set[str]:
    ids: set[str] = set()
    for line in text.splitlines():
        if not line.startswith(">"):
            continue
        header = line[1:].strip()
        if "|" in header:
            ids.add(header.split("|")[1].strip().upper())
        elif header:
            ids.add(header.split()[0].upper())
    return ids


def resolve_candidate_ids(ids: list[str]) -> tuple[list[str], list[str], str]:
    """Return valid ids, missing ids, and combined FASTA text."""
    chunks: list[str] = []
    valid: list[str] = []
    to_fetch: list[str] = []

    for uid in ids:
        local = load_local_fasta(uid)
        if local:
            valid.append(uid)
            chunks.append(local.strip())
        else:
            to_fetch.append(uid)

    missing = list(to_fetch)
    if to_fetch:
        fetched, missing = fetch_fasta(to_fetch)
        if fetched:
            chunks.append(fetched.strip())
            valid.extend(uid for uid in to_fetch if uid not in missing)

    missing = [uid for uid in ids if uid not in valid]
    text = "\n".join(chunks) + "\n" if chunks else ""
    return valid, missing, text


def build_fasta_text(ids: list[str]) -> tuple[list[str], list[str], str]:
    return resolve_candidate_ids(ids)


def validity_detail_rows(query_id: str, model: str, ids: list[str], valid: list[str]) -> list[dict]:
    valid_set = set(valid)
    return [
        {
            "query_uniprot_id": query_id,
            "model": model,
            "candidate_uniprot_id": uid,
            "valid": int(uid in valid_set),
        }
        for uid in ids
    ]


def validity_summary_row(query_id: str, model: str, ids: list[str], valid: list[str]) -> dict:
    n_valid = len(valid)
    return {
        "query_uniprot_id": query_id,
        "model": model,
        "n_candidates": len(ids),
        "n_valid": n_valid,
        "validity_rate": round(n_valid / TOP_N, 4),
    }


def validity_mean_summary_row(rows: list[dict], model: str) -> dict:
    n = len(rows)
    if not n:
        return {
            "query_uniprot_id": "MEAN",
            "model": model,
            "n_candidates": "",
            "n_valid": "",
            "validity_rate": "",
        }
    return {
        "query_uniprot_id": "MEAN",
        "model": model,
        "n_candidates": round(sum(r["n_candidates"] for r in rows) / n, 4),
        "n_valid": round(sum(r["n_valid"] for r in rows) / n, 4),
        "validity_rate": round(sum(r["validity_rate"] for r in rows) / n, 4),
    }


VALIDITY_DETAIL_FIELDS = [
    "query_uniprot_id",
    "model",
    "candidate_uniprot_id",
    "valid",
]
VALIDITY_SUMMARY_FIELDS = [
    "query_uniprot_id",
    "model",
    "n_candidates",
    "n_valid",
    "validity_rate",
]


def write_validity_reports(
    details_by_model: dict[str, list[dict]],
    summary_by_model: dict[str, list[dict]],
) -> None:
    for model in sorted(details_by_model):
        out_dir = model_output_dir(model)
        write_csv(out_dir / "validity_details.csv", VALIDITY_DETAIL_FIELDS, details_by_model[model])
        summary_rows = summary_by_model[model]
        write_csv(
            out_dir / "validity_summary.csv",
            VALIDITY_SUMMARY_FIELDS,
            summary_rows + [validity_mean_summary_row(summary_rows, model)],
        )


def construct_fasta(truth: dict[str, str]) -> list[tuple[Path, str, str]]:
    FASTA_DIR.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[Path, str, str]] = []
    validity_details: dict[str, list[dict]] = {}
    validity_summary: dict[str, list[dict]] = {}

    for query_id in truth:
        result_dir = LLM_DIR / query_id
        if not result_dir.is_dir():
            print(f"[skip] no LLM results: {result_dir}")
            continue

        for json_path in sorted(result_dir.glob("*.json")):
            ids = load_candidate_ids(json_path)
            if not ids:
                continue

            model = json_path.stem

            out_path = FASTA_DIR / query_id / f"{model}.fasta"

            if out_path.exists() and out_path.read_text(encoding="utf-8").strip():
                print(f"[skip] exists: {out_path}")
                valid = [uid for uid in ids if uid in parse_fasta_ids(out_path.read_text(encoding="utf-8"))]
                missing = [uid for uid in ids if uid not in valid]
                jobs.append((out_path, query_id, model))
            else:
                try:
                    valid, missing, fasta_text = build_fasta_text(ids)
                except httpx.HTTPError as e:
                    print(f"[skip] UniProt fetch failed for {json_path.name}: {e}")
                    continue

                if missing:
                    print(f"[warn] {json_path.name}: not found on UniProt: {', '.join(missing)}")
                if not fasta_text:
                    print(f"[skip] no sequences fetched: {json_path.name}")
                    continue

                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(fasta_text, encoding="utf-8")
                print(f"Wrote: {out_path}")
                jobs.append((out_path, query_id, model))

            validity_details.setdefault(model, []).extend(
                validity_detail_rows(query_id, model, ids, valid)
            )
            validity_summary.setdefault(model, []).append(
                validity_summary_row(query_id, model, ids, valid)
            )
            print(
                f"Validity: {query_id} | {model} | "
                f"{len(valid)}/{TOP_N} ({len(valid) / TOP_N:.1%})"
            )

    if validity_details:
        write_validity_reports(validity_details, validity_summary)

    return jobs


def parse_results(raw: object) -> list[dict]:
    if isinstance(raw, str):
        raw = ast.literal_eval(raw)
    if not isinstance(raw, list):
        raise ValueError(f"expected list, got {type(raw).__name__}")
    return raw


def load_smiles_list(query_id: str) -> list[str]:
    path = SMILES_DIR / f"{query_id}.txt"
    if not path.exists():
        print(f"[skip] no SMILES file at {path}")
        return []
    smiles = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not smiles:
        print(f"[skip] empty SMILES file {path}")
    return smiles


def fasta_sequence_count(path: Path) -> int:
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.startswith(">"))


def extract_uniprot_id(name: object) -> str:
    text = str(name).strip()
    if "|" in text:
        parts = text.split("|")
        if len(parts) >= 2 and parts[1].strip():
            return parts[1].strip().upper()
    return text.split()[0].upper() if text else ""


def model_output_dir(model: str) -> Path:
    return OUTPUT_DIR / model.replace("/", "__")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote: {path}")
    return path


@asynccontextmanager
async def mcp_session():
    async with sse_client(MCP_SSE_URL, sse_read_timeout=60 * 12000) as streams:
        async with ClientSession(*streams) as session:
            await session.initialize()
            yield session
