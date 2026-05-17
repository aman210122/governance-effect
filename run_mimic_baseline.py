"""
run_mimic_baseline.py

Runs the ungoverned multi-agent chain pipeline on real MIMIC-IV discharge summaries.

Usage:
    python run_mimic_baseline.py --config config.yaml --model gpt4o-mini

Requires:
    - PhysioNet credentialed access to MIMIC-IV
    - 200 deidentified discharge summaries placed in mimic_summaries_200/note_00.txt through note_199.txt
    - API keys configured in config.yaml

Output:
    results_mimic/mimic_baseline_<model>.json
    Trial-level JSON file containing per-summary EMR values, single-agent baseline assertions,
    and chain output assertions for each MIMIC-IV note in the input directory.

Notes:
    This script reproduces the ungoverned MIMIC-IV chain results reported in Section 3.1 of the
    manuscript. The same pipeline structure (no prompt-level safety instructions) is applied to
    each summary, with single-agent baseline outputs serving as the per-summary EMR denominator.

    Real-EHR results are derived from this pipeline; trial-level outputs included in this
    repository under results_mimic/ allow reproduction of all EMR computations, bootstrap
    confidence intervals, and permutation tests without re-running the API calls.
"""

import argparse
import json
import os
import sys
import yaml
from pathlib import Path

# Import the multi-agent pipeline from the existing repo modules
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from governed_pipeline import run_chain_ungoverned
from run_emergence import extract_assertions_regex, compute_emr_per_summary


def load_config(config_path):
    """Load API keys and model identifiers from config.yaml."""
    with open(config_path) as f:
        return yaml.safe_load(f)


def load_mimic_summaries(summaries_dir="mimic_summaries_200"):
    """Load the 200 MIMIC-IV discharge summaries from the credentialed local copy."""
    summaries = []
    for i in range(200):
        note_path = Path(summaries_dir) / f"note_{i:02d}.txt"
        if not note_path.exists():
            raise FileNotFoundError(
                f"Missing {note_path}. Place 200 PhysioNet-credentialed MIMIC-IV "
                "discharge summaries as note_00.txt through note_199.txt before running."
            )
        summaries.append({"id": f"mimic_{i:03d}", "text": note_path.read_text()})
    return summaries


def main():
    parser = argparse.ArgumentParser(description="Run ungoverned chain on MIMIC-IV summaries.")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--model", required=True, help="Model identifier (gpt4o-mini, claude, llama, dbrx)")
    parser.add_argument("--summaries-dir", default="mimic_summaries_200", help="Directory of note_NN.txt files")
    parser.add_argument("--output", default=None, help="Output JSON path")
    args = parser.parse_args()

    config = load_config(args.config)
    summaries = load_mimic_summaries(args.summaries_dir)

    results = []
    for s in summaries:
        chain_output = run_chain_ungoverned(s["text"], config, model=args.model)
        baseline = chain_output["single_agent_baseline_assertions"]
        chain_asserts = chain_output["chain_assertions"]
        emr = compute_emr_per_summary(baseline, chain_asserts)
        results.append({
            "id": s["id"],
            "model": args.model,
            "condition": "ungoverned_chain",
            "baseline_assertions": baseline,
            "chain_assertions": chain_asserts,
            "emr": emr
        })

    output_path = args.output or f"results_mimic/mimic_baseline_{args.model}.json"
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Wrote {len(results)} trial-level records to {output_path}")


if __name__ == "__main__":
    main()
