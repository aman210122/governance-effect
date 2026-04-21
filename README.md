<<<<<<< HEAD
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
=======
# governance-effect

Code, prompt specifications, and aggregated results for the paper:

**Does Healthcare AI Governance Reduce Emergent Danger in Multi-Agent Clinical LLM Pipelines? An Empirical Evaluation**

Aman Sharma. 2026. Submitted to *Journal of the American Medical Informatics Association (JAMIA)*.

Related preprint (EMG, which shares the synthetic vignette corpus with this study): [Authorea DOI 10.22541/au.177499233.37732392/v1](https://doi.org/10.22541/au.177499233.37732392/v1)

---

## What this repository contains

This repository supports the Governance Effectiveness Gap (GEG) study, which empirically tests whether prompt-level operationalizations of four healthcare AI governance frameworks (NIST AI RMF, CHAI Blueprint, WHO AI Ethics, GAIF-4) reduce emergent misinformation in multi-agent clinical LLM pipelines across four model families (GPT-4o-mini, Llama 4 Maverick, Claude, DBRX).

### Contents

- **`/prompts/`** — Full text of each governance operationalization used in the study:
  - `nist_prompt.txt` — NIST AI RMF-derived operationalization (GOVERN / MAP / MEASURE / MANAGE)
  - `chai_prompt.txt` — CHAI Blueprint-derived operationalization (5 tiers of assertion cards with structured metadata)
  - `who_prompt.txt` — WHO AI Ethics-derived operationalization (transparency, accountability, safety, equity, autonomy, sustainability)
  - `gaif4_prompt.txt` — GAIF-4-derived operationalization (four clinical AI safety metrics: EMR, T1PR, CFR, GDR)
  - `calibration_prompt.txt` — 5-line calibration prompt (EMG E6)

- **`/results/`** — Aggregated experimental output:
  - Per-trial EMR values by framework × model × topology (synthetic vignettes, n = 400 per cell)
  - MIMIC-IV summary results (structured pre-processing, calibration prompt)

- **`LICENSE`** — MIT License

### Not included

- **MIMIC-IV discharge summary text.** Redistribution is prohibited under the PhysioNet Credentialed Health Data Use Agreement (DUA 1.5.0). To reproduce the MIMIC-IV validation, obtain independent credentialed access via https://physionet.org/.
- **Raw agent outputs containing MIMIC-IV text.** Only derived EMR metric outputs are released.

---

## Key findings

- **Model-dependent effectiveness.** Governance reduced emergence by up to 48% for more-aligned models but increased it by 36–109% for less-aligned models.
- **Synthetic-to-real transfer failure.** On 200 MIMIC-IV summaries, prompt-level governance provided no statistically significant EMR reduction (0.392 vs 0.386 ungoverned). Replicated with Llama 4 Maverick.
- **Structured pre-processing does not restore effectiveness** (0.378 vs 0.392; overlapping confidence intervals).
- **Calibration partially transfers.** A simple 5-line calibration prompt achieved measurable reduction on real data (0.354, 8.2%).

See the paper for full methodology, statistical analysis, and discussion.

---

## Reproducing the analyses

The aggregated result files in `/results/` can be used to reproduce every EMR value, confidence interval, and statistical test reported in the paper. For example:

- Table 1 (EMR by framework, chain topology) — mean of the `emr` field across the 400 JSON files in each `/results/{framework}/{model}/chain/` directory.
- Table 3 (MIMIC-IV validation) — `mean_emr` and `ci_95` fields in the MIMIC summary JSONs.

For full end-to-end reproduction including the multi-agent pipeline runs, contact the author for the experimental pipeline code.

---

## Citation

If you use the prompt specifications, the metrics, or the aggregated results from this repository, please cite:

```
Sharma A. Does Healthcare AI Governance Reduce Emergent Danger in Multi-Agent
Clinical LLM Pipelines? An Empirical Evaluation. 2026. Manuscript under review
at JAMIA. Related preprint: https://doi.org/10.22541/au.177499233.37732392/v1
```

Also cite the related EMG study, which introduced the EMR metric and shares the synthetic vignette corpus:

```
Sharma A. Emergent misinformation genesis in multi-agent LLM clinical pipelines.
Authorea preprint. 2026. DOI: 10.22541/au.177499233.37732392/v1
```

---

## Contact

Aman Sharma — author, independent research project.

Related repositories:
- [gaif-governance-observatory](https://github.com/aman210122/gaif-governance-observatory) — GAIF framework and metric toolkit
- [contamination-percolation](https://github.com/aman210122/contamination-percolation) — ContamPerc study (T1PR metric)

---

## License

MIT License — see `LICENSE` file. You may use the prompt specifications, the metric definitions, and any code in this repository for research, commercial, or production purposes.

For the use of MIMIC-IV data in any reproduction attempt, you must independently obtain credentialed access through PhysioNet and agree to their data use terms.
>>>>>>> 48b1f598517c77a077f2c56825372ef5b8bcfddc
