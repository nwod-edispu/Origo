# Enyzme Mining Evaluation

Toolkit for collecting UniProt enzyme candidates from LLMs and evaluating them against reference enzymes on validity, EC consistency, sequence diversity, complex structure confidence, kinetics, and structural / pocket similarity.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # set OPENROUTER_API_KEY
```

Some evaluation steps also need:

- install tools (CLEAN, CatPred, CataPro, boltz)
- [US-align](https://zhanggroup.org/US-align/) available as `evaluate/USalign` or via `USALIGN_BIN`

Run commands from the repository root.

---

## Inputs

| Path | Role |
|------|------|
| `data/input/enzyme_list.csv` | Reference enzymes. Required columns: `enzyme_name`, `ec_number`, `uniprot_id` |
| `data/input/smiles/{uniprot_id}.txt` | Substrate SMILES for that query (one SMILES per line). Used by Boltz, kinetics, and TM-score |
| `data/input/fasta/{uniprot_id}.fasta` | Optional local FASTA cache for query / candidate sequences |
| `data/llm/{uniprot_id}/*.json` | Candidate lists produced by `ask_llms.py` (or other pipelines). Each JSON is a list of objects with at least `uniprot_id` |

Example `enzyme_list.csv` row:

```csv
enzyme_name, ec_number, uniprot_id
TAL (Tyrosine ammonia-lyase), 4.3.1.23, Q3IWB0
```

Example LLM candidate JSON:

```json
[
  {
    "uniprot_id": "A5FJN4",
    "evidence": "..."
  }
]
```

Generated sequence files are written to `data/fasta/{query_id}/{model}.fasta` during evaluation when needed.

---

## Collect LLM candidates

```bash
python ask_llms.py
python ask_llms.py --csv data/input/enzyme_list.csv --models openai/gpt-5.5 anthropic/claude-opus-4.8
```

Queries each OpenRouter model for up to 10 UniProt candidates per reference enzyme and saves results under `data/llm/{query_uniprot_id}/`. Model IDs with `/` are stored as filenames with `__` (e.g. `openai/gpt-5.5` → `openai__gpt-5.5.json`).

Requires `OPENROUTER_API_KEY` in `.env`.

---

## Evaluation modules

Shared helpers live in `evaluate/common.py` (ground-truth loading, UniProt FASTA fetch, CSV writers, MCP session). Most scripts take at most the top 10 candidates per JSON (`TOP_N = 10`).

| Module | Purpose |
|--------|---------|
| `evaluate/validity.py` | Checks whether candidate UniProt IDs exist (via cached FASTA or UniProt REST). Writes validity detail / summary CSVs |
| `evaluate/diversity.py` | Pairwise global sequence identity among valid candidates; reports mean identity and diversity \(= 1 - \text{mean identity}\) |
| `evaluate/ec.py` | Builds FASTA if needed, runs CLEAN via MCP, compares predicted EC to ground truth at levels 1–4 |
| `evaluate/boltz.py` | Co-folds each candidate with query substrates using Boltz; records structure confidence (and optional binding affinity) |
| `evaluate/CatPred_kinetics_on_true_enzyme.py` | Runs CatPred (MCP) only on **EC4-matched** candidates; averages kinetics across substrates |
| `evaluate/CataPro_kinetics_on_true_enzyme.py` | Same EC4 filter, then CataPro (MCP) kinetics averaged across SMILES |
| `evaluate/tm_score.py` | Boltz co-fold for query and candidates, then US-align overall TM-score and pocket TM-score (residues within 5 Å of any ligand) |
| `evaluate/query_kinetics.py` | CataPro kinetics for the **reference** query sequences under their ligands (baseline vs candidates) |

Outputs are written per model under `evaluate/output/` (gitignored).

**Suggested order**

1. `ask_llms.py` → fill `data/llm/`
2. `validity` / `diversity` (independent; diversity needs sequences)
3. `ec` (required before kinetics-on-true-enzyme)
4. `boltz` (useful before / alongside `tm_score`)
5. `CatPred_kinetics_on_true_enzyme` / `CataPro_kinetics_on_true_enzyme`
6. `tm_score`
7. Optional: `query_kinetics` for reference-enzyme kinetics

---

## How to run

Prefer module form from the repo root:

```bash
# Validity of UniProt IDs
python -m evaluate.validity

# Sequence diversity
python -m evaluate.diversity

# EC accuracy (MCP + CLEAN)
python -m evaluate.ec

# Boltz complexes
python -m evaluate.boltz
python -m evaluate.boltz --query Q3IWB0 --model SynbioForge
python -m evaluate.boltz --override              # re-run cached jobs
python -m evaluate.boltz --no-affinity           # structure / confidence only

# Kinetics on EC4-matched candidates
python -m evaluate.CatPred_kinetics_on_true_enzyme
python -m evaluate.CataPro_kinetics_on_true_enzyme

# Overall + pocket TM-score
python -m evaluate.tm_score
python -m evaluate.tm_score --query Q3IWB0 --model SynbioForge --override

# CataPro on reference query enzymes
python -m evaluate.query_kinetics
```

Equivalent script form:

```bash
python evaluate/validity.py
python evaluate/diversity.py
python evaluate/ec.py
python evaluate/boltz.py
python evaluate/CatPred_kinetics_on_true_enzyme.py
python evaluate/CataPro_kinetics_on_true_enzyme.py
python evaluate/tm_score.py
python evaluate/query_kinetics.py
```

### CLI notes

- **`--query` / `--model`** (`boltz`, `tm_score`): restrict to one UniProt query ID and/or one candidate JSON stem (e.g. `openai__gpt-5.5`, `SynbioForge`).
- **`--override`**: force re-running Boltz instead of using cached structures.
- **`--no-affinity`**: skip Boltz affinity stage.
- Kinetics-on-true-enzyme scripts expect `ec_results.csv` from a prior `ec` run and non-empty SMILES files.
- MCP-backed steps (`ec`, CatPred, CataPro, `query_kinetics`) need the SSE server reachable at `http://localhost:7176/sse`.
