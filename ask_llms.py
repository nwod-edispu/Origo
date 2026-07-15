#!/usr/bin/env python3
"""Read enzymes from CSV and query OpenRouter for UniProt candidates."""

import argparse
import csv
import json
import os
from pathlib import Path

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field, field_validator, AliasChoices

load_dotenv()

BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_CSV = Path(__file__).resolve().parent / "data" / "input" / "enzyme_list.csv"
OUTPUT_DIR = Path(__file__).resolve().parent / "data" / "llm"
DEFAULT_MODELS = [
    "z-ai/glm-5.2",
    "moonshotai/kimi-k2.6",
    "qwen/qwen3.7-max",
    "google/gemini-3.5-flash"
    "openai/gpt-5.5",
    "anthropic/claude-opus-4.8",
    "deepseek/deepseek-v4-pro",
]

QUERY = (
    "Identify specific protein candidates that are likely to possess EC {ec_number}-like "
    "activity and are functionally related to {enzyme_name} (UniProt: {reference_uniprot}). Return the result as valid JSON."
    "For each candidate, provide 10 UniProt accession and concise evidence for selection."
)


class EnzymeCandidate(BaseModel):
    uniprot_id: str = Field(validation_alias=AliasChoices(
            "uniprot_id",
            "uniprot_accession",
            "accession"
        ),description="UniProt accession ID, e.g. P12345")
    evidence: str = Field(description="Evidence supporting this candidate")

    @field_validator("uniprot_id", mode="before")
    @classmethod
    def normalize_id(cls, value: object) -> str:
        return str(value).strip().upper()


class EnzymeCandidates(BaseModel):
    candidates: list[EnzymeCandidate] = Field(description="Discovered enzyme candidates")


def api_key() -> str:
    key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise ValueError("OPENROUTER_API_KEY not set")
    return key


def load_enzymes(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    with path.open(newline="", encoding="utf-8") as f:
        rows = []
        for row in csv.DictReader(f):
            clean = {k.strip(): v.strip() for k, v in row.items() if k and v.strip()}
            rows.append(clean)
    required = {"enzyme_name", "ec_number", "uniprot_id"}
    for i, row in enumerate(rows, start=2):
        missing = required - row.keys()
        if missing:
            raise ValueError(f"{path}:{i} missing columns: {', '.join(sorted(missing))}")
    return rows


def build_prompt(ec_number: str, enzyme_name: str, reference_uniprot: str) -> str:
    return QUERY.format(
        ec_number=ec_number,
        enzyme_name=enzyme_name,
        reference_uniprot=reference_uniprot.strip().upper(),
    )


def model_filename(model: str) -> str:
    return f"{model.replace('/', '__')}.json"


def save_result(query_uniprot_id: str, model: str, data: object) -> Path:
    out_dir = OUTPUT_DIR / query_uniprot_id.strip().upper()
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / model_filename(model)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def ask(model: str, prompt: str) -> list[dict[str, str]]:
    llm = ChatOpenAI(
        model=model,
        api_key=api_key(),
        base_url=os.getenv("OPENROUTER_BASE_URL", BASE_URL),
        temperature=0,
    )
    structured = llm.with_structured_output(EnzymeCandidates, method="json_schema")
    result: EnzymeCandidates = structured.invoke(prompt)
    return [c.model_dump() for c in result.candidates]


def main() -> None:
    p = argparse.ArgumentParser(description="Batch UniProt candidate search from CSV")
    p.add_argument("--csv", type=Path, default=DEFAULT_CSV, help="Input CSV path")
    p.add_argument("--models", nargs="+", help="OpenRouter model IDs")
    args = p.parse_args()

    enzymes = load_enzymes(args.csv)
    models = args.models or DEFAULT_MODELS
    error_list = []
    for enzyme in enzymes:
        name = enzyme["enzyme_name"]
        ec = enzyme["ec_number"]
        ref = enzyme["uniprot_id"].upper()
        if ref not in ["Q3IWB0"]:
            continue
        print(f"\n=== {name} | EC {ec} | {ref} ===")
        prompt = build_prompt(ec, name, ref)
        for model in models:
            print(f"\n--- {model} ---")
            try:
                result = ask(model, prompt)
                path = save_result(ref, model, result)
                print(json.dumps(result, indent=2, ensure_ascii=False))
                print(f"Saved: {path}")
            except Exception as e:
                error = {"error": str(e)}
                path = save_result(ref, model, error)
                error_list.append(f"uniprot id: {ref} on model {model} error!")
                print(json.dumps(error, indent=2, ensure_ascii=False))
                print(f"Saved: {path}")
    for err in error_list:
        print(err)


if __name__ == "__main__":
    main()
