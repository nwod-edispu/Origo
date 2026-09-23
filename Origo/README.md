# Origo

Multi-agent system for digital microbial life design. Given a target molecule, Origo constructs a simulation-ready genome-scale metabolic model and identifies enzyme candidates for the reactions on that route.

The workflow is not an open-ended tool dump. Domain experts define a primitive task pool. Each task is bound to the MCP tools it needs. Coordination agents decompose the query and assign those tasks; execution agents run them; a report agent and a critic agent assemble the result.

## Workflows

**GEM generation** (`denovo_sbml_generation`)

1. `GEMs_Pathway_Design` — select core and product-specific KEGG pathways
2. `GEMs_Assemble` — map reactions (MetaNetX / SEED), write SBML, run FBA
3. `GEMs_Repair` — fill blocking gaps until the target is connected and exported
4. `GEMs_Refinement` — set flux bounds and remove blocked reactions

**Enzyme mining** (`enzyme_mining`)

1. `enzyme_structure_analysis` — Foldseek structural homologs of the query enzyme
2. `enzyme_sequence_analysis` — MMseqs2 search of Swiss-Prot, then clustering
3. `enzyme_candidate_clustering` — ProstT5 embeddings and a phylogenetic tree
4. `enzyme_screening` — Boltz structures ranked by TM-score against the query

Only these eight tasks are in `config/synbio_tasks.yaml`.

## Setup

Python 3.12+. Set the environment, then install the Python packages imported by `app.py` / `main.py` (CrewAI, Streamlit, and their dependencies) into a virtual environment.

```bash
cd Origo
export OPENAI_API_KEY="your-openai-api-key"
export OPENAI_API_BASE="https://api.openai.com/v1"  # optional
export NODE_BIN="node"  # Node.js for MCP stdio servers (KEGG, UniProt, PDB)
```

`NODE_BIN` can be a full path if Node is installed via nvm.

## Run

```bash
streamlit run app.py          # web UI at http://localhost:8501
python main.py                # command line
```

## Configuration

| File | Role |
|------|------|
| `config/global_setting.yaml` | Hierarchical mode and agent memory |
| `config/system_agents.yaml` | Task breakdown, assignment, report writer, and critic |
| `config/synbio_agents.yaml` | GEM and enzyme-mining execution agents |
| `config/system_tasks.yaml` | Coordination and report tasks |
| `config/synbio_tasks.yaml` | Primitive task pool |
| `config/knowledge_templates.yaml` | GEM and enzyme-mining templates |
| `config/mcp_servers.yaml` | MCP tool servers |
