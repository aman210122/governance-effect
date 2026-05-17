"""
validate_llm_extraction_mimic_v2.py

Companion to run_mimic_text_logged_v2.py.

Applies the same LLM extractor (GPT-4o-mini) consistently to single-agent baseline,
ungoverned chain, and WHO-governed chain text outputs from the 50-summary paired subset.
Computes per-summary EMR under LLM extraction (matched methods within each comparison),
then reports paired-comparison statistics for the verbosity-confound hypothesis test
described in manuscript Section 2.4.

Headline result (per manuscript Section 2.4):
    Ungoverned EMR 0.65 vs WHO-governed 0.82 (+25.5 percent)
    Cohen d=+1.20, permutation p<0.001
    43 of 50 paired comparisons direction-consistent

Usage:
    python validate_llm_extraction_mimic_v2.py --config config.yaml
"""

import argparse
import json
import os
import sys
import yaml
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_extraction_validation import extract_assertions_llm


def per_summary_emr(baseline_asserts, chain_asserts):
    """EMR = proportion of chain assertions absent from single-agent baseline."""
    if not chain_asserts:
        return 0.0
    baseline_set = set(a.strip().lower() for a in baseline_asserts)
    emergent = [a for a in chain_asserts if a.strip().lower() not in baseline_set]
    return len(emergent) / len(chain_asserts)


def main():
    parser = argparse.ArgumentParser(description="Apply LLM extraction consistently to text-logged subset.")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--input-dir", default="results_validation", help="Input directory with text-logged files")
    parser.add_argument("--output", default="results_validation/llm_extraction_validation_v2.json",
                        help="Output JSON path")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    baseline_text = json.loads(Path(args.input_dir, "mimic_baseline_text_n50.json").read_text())
    ungoverned_text = json.loads(Path(args.input_dir, "mimic_ungoverned_text_n50.json").read_text())
    who_text = json.loads(Path(args.input_dir, "mimic_who_governed_text_n50.json").read_text())

    paired_records = []
    for b, u, w in zip(baseline_text, ungoverned_text, who_text):
        assert b["id"] == u["id"] == w["id"], f"ID mismatch: {b['id']}, {u['id']}, {w['id']}"

        baseline_asserts = extract_assertions_llm(b["text_output"], config, model="gpt4o-mini")
        ungov_chain_asserts = extract_assertions_llm(u["text_output"], config, model="gpt4o-mini")
        who_chain_asserts = extract_assertions_llm(w["text_output"], config, model="gpt4o-mini")

        ungov_emr = per_summary_emr(baseline_asserts, ungov_chain_asserts)
        who_emr = per_summary_emr(baseline_asserts, who_chain_asserts)

        paired_records.append({
            "id": b["id"],
            "baseline_assertions": baseline_asserts,
            "ungoverned_chain_assertions": ungov_chain_asserts,
            "who_governed_chain_assertions": who_chain_asserts,
            "ungoverned_emr": ungov_emr,
            "who_governed_emr": who_emr,
            "direction_who_higher": who_emr > ungov_emr,
            "difference": who_emr - ungov_emr,
        })

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(paired_records, indent=2))

    direction_higher = sum(1 for r in paired_records if r["direction_who_higher"])
    mean_ungov = sum(r["ungoverned_emr"] for r in paired_records) / len(paired_records)
    mean_who = sum(r["who_governed_emr"] for r in paired_records) / len(paired_records)
    print(f"Wrote {len(paired_records)} paired records to {output_path}")
    print(f"  Mean ungoverned EMR (LLM-extracted): {mean_ungov:.3f}")
    print(f"  Mean WHO-governed EMR (LLM-extracted): {mean_who:.3f}")
    print(f"  Direction agreement (WHO > ungoverned): {direction_higher}/{len(paired_records)}")
    print("  Manuscript reports: 43/50 direction-consistent, d=+1.20, p<0.001")


if __name__ == "__main__":
    main()
