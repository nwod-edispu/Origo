"""Report UniProt ID validity for LLM candidate proteins."""

from collections import defaultdict

from .common import (
    FASTA_DIR,
    LLM_DIR,
    TOP_N,
    build_fasta_text,
    load_candidate_ids,
    load_ground_truth,
    parse_fasta_ids,
    validity_detail_rows,
    validity_summary_row,
    write_validity_reports,
)

import httpx

MAX_ATTEMPTS = 3


def fetch_with_retry(ids: list[str]) -> tuple[list[str], list[str], str]:
    """Fetch UniProt sequences, retrying on transient network errors."""
    last_error: httpx.HTTPError | None = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return build_fasta_text(ids)
        except httpx.HTTPError as e:
            last_error = e
            if attempt < MAX_ATTEMPTS:
                print(f"[retry] UniProt fetch failed (attempt {attempt}/{MAX_ATTEMPTS}): {e}")
    raise last_error  # type: ignore[misc]


def validate_ids(ids: list[str]) -> tuple[list[str], list[str]]:
    """Validate UniProt IDs, retrying fetches for IDs that may have failed transiently."""
    valid, missing, _ = fetch_with_retry(ids)

    for attempt in range(2, MAX_ATTEMPTS + 1):
        if not missing:
            break
        retry_valid, retry_missing, _ = fetch_with_retry(missing)
        valid.extend(retry_valid)
        missing = retry_missing
        if retry_valid and attempt < MAX_ATTEMPTS:
            print(
                f"[retry] recovered {len(retry_valid)} ID(s) on attempt {attempt}/{MAX_ATTEMPTS}"
            )

    return valid, missing


def main() -> None:
    truth = load_ground_truth()
    details_by_model: dict[str, list[dict]] = defaultdict(list)
    summary_by_model: dict[str, list[dict]] = defaultdict(list)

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
            if "STELLA" not in model:
                continue
            fasta_path = FASTA_DIR / query_id / f"{model}.fasta"

            print(f"\n=== Validity: {query_id} | {model} ===")
            if False:#fasta_path.exists() and fasta_path.read_text(encoding="utf-8").strip():
                present = parse_fasta_ids(fasta_path.read_text(encoding="utf-8"))
                valid = [uid for uid in ids if uid in present]
            else:
                try:
                    valid, missing = validate_ids(ids)
                except httpx.HTTPError as e:
                    print(f"[skip] UniProt fetch failed for {json_path.name}: {e}")
                    continue
                if missing:
                    print(f"[warn] not found on UniProt: {', '.join(missing)}")

            print(f"Valid: {len(valid)}/{TOP_N} ({len(valid) / TOP_N:.1%})")
            details_by_model[model].extend(validity_detail_rows(query_id, model, ids, valid))
            summary_by_model[model].append(validity_summary_row(query_id, model, ids, valid))

    if not details_by_model:
        print("No validity results to write.")
        return

    write_validity_reports(details_by_model, summary_by_model)


if __name__ == "__main__":
    main()
