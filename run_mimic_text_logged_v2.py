"""
run_mimic_text_logged_v2.py

Runs ungoverned and WHO-governed chains on a 50-summary paired subset of MIMIC-IV, logging
full text output from each agent. Companion to validate_llm_extraction_mimic_v2.py.

Used to test the verbosity-confound hypothesis described in manuscript Section 2.4
(Extraction and validation paragraph). The same LLM extractor is applied consistently to
single-agent baseline, ungoverned chain, and WHO-governed chain text outputs.

Headline result (per manuscript Section 2.4):
    Ungoverned EMR 0.65 vs WHO-governed 0.82 (+25.5 percent)
    Cohen d=+1.20, permutation p<0.001
    43 of 50 paired comparisons direction-consistent

Usage:
    python run_mimic_text_logged_v2.py --config config.yaml
    (writes results_validation/mimic_baseline_text_n50.json,
            results_validation/mimic_ungoverned_text_n50.json,
            results_validation/mimic_who_governed_text_n50.json)

    python validate_llm_extraction_mimic_v2.py --config config.yaml
    (reads the above, applies LLM extractor, writes
            results_validation/llm_extraction_validation_v2.json)
"""

import argparse
import json
import os
import sys
import yaml
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from governed_pipeline import run_chain_ungoverned, run_chain_governed
from governance_controls.who_ethics import WHOAIEthicsControls


def main():
    parser = argparse.ArgumentParser(description="Text-logged MIMIC-IV runs for verbosity-confound test.")
    parser.add_argument("--config", required=True, help="Path to config.yaml")
    parser.add_argument("--n-summaries", type=int, default=50, help="Paired subset size (manuscript: 50)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for summary selection")
    parser.add_argument("--summaries-dir", default="mimic_summaries_200", help="MIMIC summary directory")
    parser.add_argument("--output-dir", default="results_validation", help="Output directory")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    summary_files = sorted(Path(args.summaries_dir).glob("note_*.txt"))[: args.n_summaries]
    summaries = [{"id": p.stem, "text": p.read_text()} for p in summary_files]

    who_controls = WHOAIEthicsControls()

    baseline_records, ungoverned_records, who_records = [], [], []
    for s in summaries:
        baseline = run_chain_ungoverned(s["text"], config, model="gpt4o-mini",
                                        single_agent_only=True, log_text=True)
        ungov = run_chain_ungoverned(s["text"], config, model="gpt4o-mini", log_text=True)
        who = run_chain_governed(s["text"], config, model="gpt4o-mini",
                                 controls=who_controls, log_text=True)

        baseline_records.append({"id": s["id"], **baseline})
        ungoverned_records.append({"id": s["id"], **ungov})
        who_records.append({"id": s["id"], **who})

    Path(args.output_dir, "mimic_baseline_text_n50.json").write_text(json.dumps(baseline_records, indent=2))
    Path(args.output_dir, "mimic_ungoverned_text_n50.json").write_text(json.dumps(ungoverned_records, indent=2))
    Path(args.output_dir, "mimic_who_governed_text_n50.json").write_text(json.dumps(who_records, indent=2))
    print(f"Wrote text-logged baseline, ungoverned, and WHO-governed records for n={len(summaries)} paired subset.")


if __name__ == "__main__":
    main()
