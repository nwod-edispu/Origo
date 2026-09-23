# DLBench

Benchmark for digital microbial life design. It has two tracks:

| Directory | Status |
|-----------|--------|
| [`enzyme_mining/`](enzyme_mining/) | Reaction-level enzyme mining. Each method returns up to 10 UniProt candidates for each of 22 rate-limiting query enzymes. |
| [`gem_generation/`](gem_generation/) | Empty. GEM-generation scoring will be added here. |

Origo is the method introduced in the paper. In released candidate files its JSON stem is `SynbioForge` (for example `enzyme_mining/data/llm/Q3IWB0/SynbioForge.json`). Plots display that stem as Origo.

## Enzyme mining

Run commands from `DLBench/enzyme_mining/`.

```bash
pip install -r requirements.txt
cp .env.example .env   # set OPENROUTER_API_KEY
```

Some steps also need CLEAN, CatPred, CataPro, and Boltz, plus [US-align](https://zhanggroup.org/US-align/) as `evaluate/USalign` or `USALIGN_BIN`. MCP steps expect an SSE server at `http://localhost:7176/sse`.

## Inputs

| Path | Role |
|------|------|
| `data/input/enzyme_list.csv` | Reference enzymes (`enzyme_name`, `ec_number`, `uniprot_id`) |
| `data/input/smiles/{uniprot_id}.txt` | Substrate SMILES, one per line |
| `data/input/fasta/{uniprot_id}.fasta` | Optional local FASTA cache |
| `data/llm/{uniprot_id}/*.json` | Candidate lists. Each JSON is a list of objects with at least `uniprot_id` |

Generated sequences are written to `data/fasta/{query_id}/{model}.fasta`.

## Collect LLM candidates

```bash
python ask_llms.py
python ask_llms.py --csv data/input/enzyme_list.csv --models openai/gpt-5.5 anthropic/claude-opus-4.8
```

Requires `OPENROUTER_API_KEY`. Model IDs containing `/` are stored with `__` (for example `openai/gpt-5.5` → `openai__gpt-5.5.json`).

## Evaluation

Shared helpers are in `evaluate/common.py`. Scripts use at most the top 10 candidates (`TOP_N = 10`).

| Module | Purpose |
|--------|---------|
| `evaluate/validity.py` | Whether candidate UniProt IDs resolve |
| `evaluate/diversity.py` | Pairwise sequence identity; diversity = 1 − mean identity |
| `evaluate/ec.py` | CLEAN EC prediction versus the query enzyme at EC1–EC4 |
| `evaluate/boltz.py` | Protein–substrate co-folding and confidence |
| `evaluate/CatPred_kinetics_on_true_enzyme.py` | CatPred kinetics on EC4-matched candidates |
| `evaluate/CataPro_kinetics_on_true_enzyme.py` | CataPro kinetics on EC4-matched candidates |
| `evaluate/tm_score.py` | Overall TM-score and 5 Å pocket TM-score |
| `evaluate/query_kinetics.py` | CataPro kinetics of the reference enzymes |

Suggested order: `ask_llms.py`, then validity and diversity, then `ec`, then Boltz, kinetics, and TM-score.

```bash
python -m evaluate.validity
python -m evaluate.diversity
python -m evaluate.ec
python -m evaluate.boltz
python -m evaluate.boltz --query Q3IWB0 --model SynbioForge
python -m evaluate.CatPred_kinetics_on_true_enzyme
python -m evaluate.CataPro_kinetics_on_true_enzyme
python -m evaluate.tm_score
python -m evaluate.plt.plot_ec
python -m evaluate.plt.plot_kinetics_ec4
python -m evaluate.plt.plot_tm_score
python -m evaluate.plt.plot_validity
python -m evaluate.plt.plot_boltz
```

`--model SynbioForge` selects Origo's candidate file. `--override` reruns cached Boltz jobs. `--no-affinity` skips Boltz affinity. Kinetics scripts need a prior `ec_results.csv` and non-empty SMILES files.

Outputs go to `evaluate/output/` (gitignored). Figures go to `evaluate/plt/figures/`.
