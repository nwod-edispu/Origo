#!/usr/bin/env python3
"""Download FASTA sequences for uniprot_id entries in data/input/enzyme_list.csv."""

import csv
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
INPUT_CSV = ROOT / "data" / "input" / "enzyme_list.csv"
OUTPUT_DIR = ROOT / "data" / "input" / "fasta"
UNIPROT_FASTA = "https://rest.uniprot.org/uniprotkb/{uid}.fasta"


def load_uniprot_ids() -> list[str]:
    if not INPUT_CSV.exists():
        raise FileNotFoundError(f"CSV not found: {INPUT_CSV}")

    ids: list[str] = []
    seen: set[str] = set()
    with INPUT_CSV.open(newline="", encoding="utf-8") as f:
        for line_no, row in enumerate(csv.DictReader(f), start=2):
            clean = {k.strip(): v.strip() for k, v in row.items() if k}
            uid = clean.get("uniprot_id", "").upper()
            if not uid:
                print(f"[skip] {INPUT_CSV}:{line_no} missing uniprot_id")
                continue
            if uid in seen:
                continue
            seen.add(uid)
            ids.append(uid)
    return ids


def download_fasta(uid: str) -> str:
    with httpx.Client(timeout=60.0) as client:
        resp = client.get(UNIPROT_FASTA.format(uid=uid))
        resp.raise_for_status()
    text = resp.text.strip()
    if not text.startswith(">"):
        raise ValueError("invalid FASTA response")
    return text + "\n"


def main() -> None:
    ids = load_uniprot_ids()
    if not ids:
        print("No uniprot_id entries found.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ok, skipped, failed = 0, 0, 0

    for uid in ids:
        out_path = OUTPUT_DIR / f"{uid}.fasta"
        if out_path.exists():
            print(f"[skip] exists: {out_path}")
            skipped += 1
            continue
        try:
            out_path.write_text(download_fasta(uid), encoding="utf-8")
            print(f"Wrote: {out_path}")
            ok += 1
        except httpx.HTTPStatusError as e:
            print(f"[fail] {uid}: HTTP {e.response.status_code}")
            failed += 1
        except Exception as e:
            print(f"[fail] {uid}: {e}")
            failed += 1

    print(f"Done: {ok} downloaded, {skipped} skipped, {failed} failed")


if __name__ == "__main__":
    main()
