# Governance Effectiveness Gap

First empirical test of healthcare AI governance framework effectiveness against computable clinical safety metrics.

Target: npj Digital Medicine Collection "Impact of Agentic AI on Care Delivery" (deadline July 12, 2026)

## Quick Start

1. Install: pip install numpy openai requests
2. Configure model endpoints in run_experiment.py
3. Place EMG data: data/vignettes.json + data/baselines.json
4. Run: python run_experiment.py --condition nist --model claude_sonnet --topology chain
5. Analyze: python analysis/framework_comparison.py --results-dir results/

## Structure

- governance_controls/ - Framework controllers (NIST, CHAI, WHO, GAIF-4)
- configs/ - Operationalization JSON specs
- governed_pipeline.py - Pipeline with chain + star topologies
- run_experiment.py - Main runner (6 conditions x 4 models x 2 topologies)
- analysis/ - Statistical comparison scripts

## Integration with EMG

Extends EMG codebase. Copy your LLM call functions, vignettes, and baselines.
