# Origo and DLBench

This repository accompanies the paper *From Target Molecule to Simulation-Ready Digital Microbial Life*.

Origo turns a target molecule into a simulation-ready microbial design. DLBench evaluates that design at two levels: whether the metabolic network can be simulated, and whether the enzyme candidates are biologically plausible.

| Directory | What it is |
|-----------|------------|
| [`Origo/`](Origo/) | Multi-agent system. An expert primitive-task pool, task-scoped MCP tools, and hierarchical agents build genome-scale metabolic models (GEMs) and mine enzyme candidates. |
| [`DLBench/enzyme_mining/`](DLBench/enzyme_mining/) | Reaction-level enzyme-mining track (22 rate-limiting enzymes): validity, EC accuracy, Boltz confidence, CatPred / CataPro kinetics, and overall / pocket TM-score. |
| [`DLBench/gem_generation/`](DLBench/gem_generation/) | Placeholder for GEM-generation scoring (SBML validity, growth, product flux, Memote, and expert review). |

The method previously referred to as SynbioForge is **Origo**. Released enzyme-mining result folders may still use the stem `SynbioForge`.
