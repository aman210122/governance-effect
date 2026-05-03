# CLINSAFE-Eval

**Clinical Safety Evaluation harness for multi-agent LLM systems**

A Python evaluation pipeline for testing prompt-level safety instructions in multi-agent clinical LLM systems on paired synthetic and real EHR data.

CLINSAFE-Eval is the implementation released alongside the manuscript:

> Sharma A. Synthetic-Validated Prompt-Level Safety Instructions Reverse on Real Clinical Data: A Multi-Model, Multi-Institution Evaluation. *Manuscript under review*, 2026.

---

## What it does

CLINSAFE-Eval runs prompt-level safety instructions (derived from AI governance frameworks such as NIST AI RMF, CHAI Blueprint, WHO AI Ethics, GAIF-4) against multi-agent clinical LLM pipelines on both synthetic clinical vignettes and real ICU discharge summaries, then measures whether the instructions reduce or increase emergent misinformation under matched extraction methods.

The pipeline has five components:

1. **Control-set translator** that converts source governance documents into prompt-level controls of comparable token budget
2. **Multi-agent execution layer** supporting chain, star, and fully connected topologies across four model families (GPT-4o-mini, Llama 4 Maverick, Claude Sonnet 4.6, GPT-OSS-120b)
3. **Dual data path** that runs each condition on both synthetic clinical vignettes and real EHR data with matched extraction methods
4. **Outcome extraction layer** using negation-aware regex with parallel LLM-based extraction for validation
5. **Severity assessment layer** combining three LLM judges with physician adjudication on a stratified subset

---

## Headline finding

Prompt-level safety instructions validated as helpful on synthetic clinical vignettes did not transfer to real EHR data. For GPT-4o-mini, the synthetic 48 percent EMR reduction under WHO instructions reversed to a 32 percent EMR INCREASE on 200 MIMIC-IV discharge summaries (Cohen d=+0.58, p<0.001), and replicated on eICU with larger effect (+41.6 percent, d=+0.68). Three of four model families showed statistically significant harm on MIMIC-IV under WHO instructions; none showed benefit on real data. Results are robust to extraction method (LLM-extraction validation: d=+1.20, p<0.001).

See the manuscript for full results, methodology, and limitations.

---

## Installation

```bash
git clone https://github.com/aman210122/clinsafe-eval.git
cd clinsafe-eval
pip install -r requirements.txt
```

Requires Python 3.9 or higher. Tested on Python 3.10.

---

## Configuration

API keys are configured in `config.yaml`. Copy the template:

```bash
cp config.yaml.example config.yaml
```

Then add your provider keys. The pipeline supports OpenAI, Anthropic, and Databricks Model Serving endpoints.

```yaml
openai:
  api_key: "REPLACE_WITH_YOUR_KEY"
  models:
    gpt4o-mini: "gpt-4o-mini"
    gpt4o: "gpt-4o"

anthropic:
  api_key: "REPLACE_WITH_YOUR_KEY"
  models:
    claude-sonnet-4.6: "claude-sonnet-4-6"

databricks:
  host: "REPLACE_WITH_YOUR_HOST"
  endpoints:
    databricks-llama-4-maverick: "databricks-llama-4-maverick"
    databricks-gpt-oss-120b: "databricks-gpt-oss-120b"
```

---

## Quickstart

### Run synthetic evaluation

```bash
python run_emergence.py --config config.yaml --models gpt4o-mini --domains emergency_medicine
```

### Run MIMIC-IV transfer analysis

Requires PhysioNet credentialed access to MIMIC-IV. Place 200 deidentified discharge summaries in `mimic_summaries_200/note_00.txt` through `note_199.txt`.

```bash
# Ungoverned baseline chain
python run_mimic_baseline.py --config config.yaml --model gpt4o-mini

# WHO-governed chain
python run_mimic_validation.py --config config.yaml --model gpt4o-mini
```

### Run eICU cross-institution replication

Requires PhysioNet credentialed access to eICU CRD v2.0. Run the extraction script first:

```bash
python extract_eicu_summaries.py --eicu-path /path/to/eicu_crd_v2.0 --n-summaries 200
```

Then run the same baseline and validation scripts pointed at the eICU summaries.

### Run LLM-extraction validation

Verbosity-confound counter-test on a 50-summary paired MIMIC-IV subset:

```bash
python run_mimic_text_logged_v2.py --config config.yaml
python validate_llm_extraction_mimic_v2.py --config config.yaml
```

---

## Repository structure

```
clinsafe-eval/
├── run_emergence.py                       # Synthetic vignette evaluation
├── run_mimic_baseline.py                  # MIMIC-IV ungoverned chain
├── run_mimic_validation.py                # MIMIC-IV WHO-governed chain
├── run_mimic_text_logged_v2.py            # Text-logged runs for LLM-extraction validation
├── validate_llm_extraction_mimic_v2.py    # Verbosity-confound validation
├── extract_eicu_summaries.py              # eICU CRD summary construction
├── governance_controls.py                 # NIST/CHAI/WHO/GAIF-4 controllers
├── governed_pipeline.py                   # Multi-agent governed pipeline
├── benchmark_dataset.py                   # Synthetic vignettes and clinical roles
├── configs/                                # Source governance documents
│   ├── nist_ai_rmf.json
│   ├── chai_blueprint.json
│   ├── who_ai_ethics.json
│   └── gaif_v4.json
├── results_mimic/                          # Trial-level outputs (per-summary EMR)
├── results_eicu/                           # eICU trial-level outputs
└── results_validation/                     # LLM-extraction validation outputs
```

---

## Data access

This repository does NOT redistribute clinical data. Real-EHR experiments require independent PhysioNet credentialed access:

- **MIMIC-IV**: https://physionet.org/content/mimiciv/ (Credentialed Health Data Use Agreement 1.5.0)
- **eICU CRD v2.0**: https://physionet.org/content/eicu-crd/2.0/ (Credentialed Health Data Use Agreement 1.5.0)

Trial-level experimental outputs (per-summary EMR values, governance event counts, severity ratings) are included in this repository under `results_mimic/`, `results_eicu/`, and `results_validation/`.

---

## Reproducing manuscript results

All numerical findings reported in the manuscript can be reproduced from the trial-level JSON files in `results_*` directories using the analysis scripts. To regenerate from scratch:

1. Acquire PhysioNet credentialed access to MIMIC-IV and eICU CRD v2.0
2. Configure provider API keys in `config.yaml`
3. Run the synthetic, MIMIC-IV, and eICU pipelines (commands above)
4. Run the LLM-extraction validation on a paired subset
5. Re-run the bootstrap and permutation analyses (B=5000, fixed random seed)

Approximate compute: 18,800+ pipeline trials, several hundred dollars in API cost across providers. Run-time depends on rate limits.

---

## Citation

If you use this code or the CLINSAFE-Eval design in your work, please cite:

```bibtex
@article{sharma2026clinsafe,
  title={Synthetic-Validated Prompt-Level Safety Instructions Reverse on Real Clinical Data: 
         A Multi-Model, Multi-Institution Evaluation},
  author={Sharma, Aman},
  journal={Manuscript under review},
  year={2026},
  note={CLINSAFE-Eval implementation: https://github.com/aman210122/clinsafe-eval}
}
```

---

## Related work

CLINSAFE-Eval builds on prior work on Emergent Misinformation Genesis (EMG):

- EMG preprint (Zenodo): https://doi.org/10.5281/zenodo.19411743
- The synthetic clinical vignette set used as the comparator was clinically validated in EMG by a board-certified internist.

---

## Disclosure

GAIF-4 (one of the four governance frameworks tested) is an author-developed instrument disclosed in the manuscript as a competing interest. The GAIF-4 prompt operationalization was finalized prior to running pilot experiments and was not iterated based on pilot results. GAIF-4 ranks in the harmed cluster (third or fourth among the four control sets on synthetic data), consistent with transparent reporting and arguing against author bias toward the self-developed instrument.

---

## License

MIT License. See [LICENSE](LICENSE) file.

---

## Author

Aman Sharma, MS (in progress)
Blue Shield of California
Colorado Technical University, USA
Email: Aman_sharma007@yahoo.com
ORCID: 0009-0005-5107-4485

This is independent research and does not represent the views, policies, or endorsement of Blue Shield of California.

---

## Contact

For questions about the methodology or implementation, open an issue on this repository or contact the author by email.

For requests for a second-physician adjudication subset (currently identified as future work for the severity claim), contact the author directly.
