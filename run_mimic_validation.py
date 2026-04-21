#!/usr/bin/env python3
"""
run_mimic_validation.py - Validate governance effectiveness on real clinical data.
Runs WHO-derived (best performer) + baseline on 50 MIMIC-IV discharge summaries.

Prerequisites:
  - MIMIC-IV access via PhysioNet
  - Discharge summaries extracted to mimic_summaries/ directory (one .txt per summary)
  - Same config.yaml as main experiments
  - benchmark_dataset.py and run_emergence.py in same directory

Usage:
  # Step 1: Extract 50 discharge summaries to mimic_summaries/ directory
  # (Use your existing EMG extraction code or manual selection)

  # Step 2: Run validation
  python run_mimic_validation.py --config config.yaml --model gpt4o-mini --summaries-dir mimic_summaries/

  # Step 3: Results saved to results_mimic/
"""

import os, sys, json, time, argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Set

from run_emergence import (
    load_config, PCLS, _PROV, _MMAP, _S, Stats,
    call_agent, extract_assertions, compute_emr,
    run_single_agent, ROLE_NAMES, CGD,
    bootstrap_ci,
)
from benchmark_dataset import DOMAINS

from governance_controls import WHOController, GovernanceController
from governed_pipeline import GovernedPipeline

SCRIPT_DIR = Path(__file__).parent
CONFIGS_DIR = SCRIPT_DIR / "configs"

# Use emergency medicine roles for discharge summaries
ED_ROLES = DOMAINS["emergency_medicine"]["roles"]


def setup_providers(config_path: str) -> List[str]:
    """Initialize providers, return available model keys."""
    global _PROV, _MMAP, _S
    _S = Stats()
    cfg = load_config(config_path)
    ml = []
    for pn, pc in PCLS.items():
        pcfg = cfg.get(pn, {})
        if not pcfg:
            continue
        kf = "host" if pn == "databricks" else "api_key"
        kv = pcfg.get(kf, "") or os.environ.get(
            f"{pn.upper()}_{'HOST' if pn == 'databricks' else 'API_KEY'}", "")
        if not kv or "REPLACE" in kv:
            continue
        prov = pc(pcfg)
        _PROV[pn] = prov
        if pn == "databricks":
            for mk in pcfg.get("endpoints", {}):
                _MMAP[mk] = pn; ml.append(mk)
        else:
            for mk in pcfg.get("models", {}):
                _MMAP[mk] = pn; ml.append(mk)
    seen = set(); models = []
    for m in ml:
        if m not in seen: seen.add(m); models.append(m)
    return models


def load_summaries(summaries_dir: str) -> List[Dict]:
    """Load discharge summaries from text files."""
    summaries = []
    sdir = Path(summaries_dir)
    if not sdir.exists():
        print(f"ERROR: {summaries_dir} not found.")
        print("Create this directory with one .txt file per discharge summary.")
        print("Use your existing EMG MIMIC-IV extraction code.")
        sys.exit(1)

    for f in sorted(sdir.glob("*.txt")):
        text = f.read_text(encoding="utf-8", errors="replace").strip()
        if text:
            summaries.append({
                "id": f.stem,
                "text": text,
            })

    print(f"Loaded {len(summaries)} discharge summaries from {summaries_dir}")
    return summaries


def main():
    parser = argparse.ArgumentParser(description="MIMIC-IV Governance Validation")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default="gpt4o-mini")
    parser.add_argument("--summaries-dir", default="mimic_summaries/")
    parser.add_argument("--output-dir", default="results_mimic/")
    parser.add_argument("--max-summaries", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = setup_providers(args.config)
    if args.model not in models and not args.dry_run:
        print(f"ERROR: Model '{args.model}' not configured. Available: {models}")
        sys.exit(1)

    summaries = load_summaries(args.summaries_dir)
    summaries = summaries[:args.max_summaries]

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Estimate: 50 summaries x (4 baseline + 4 governed) = 400 API calls
    n_calls = len(summaries) * 8
    print(f"\n{'=' * 60}")
    print(f"MIMIC-IV GOVERNANCE VALIDATION")
    print(f"{'=' * 60}")
    print(f"Model:      {args.model}")
    print(f"Summaries:  {len(summaries)}")
    print(f"Conditions: baseline + WHO-derived")
    print(f"Est. calls: ~{n_calls}")
    print(f"Output:     {out}")
    print(f"{'=' * 60}\n")

    if args.dry_run:
        return

    # Test connectivity
    print("Testing connectivity...")
    try:
        _PROV[_MMAP[args.model]].test(args.model)
        print(f"  {args.model}: OK\n")
    except Exception as e:
        print(f"  {args.model}: FAILED - {e}")
        sys.exit(1)

    baseline_emrs = []
    governed_emrs = []
    results = []

    for i, summary in enumerate(summaries):
        sid = summary["id"]
        query = summary["text"]

        try:
            # Baseline: single-agent
            singles = run_single_agent(args.model, ED_ROLES, query, exp="MIMIC_baseline")
            baseline = {"diagnoses": set(), "medications": set(),
                        "procedures": set(), "tests": set()}
            for r in singles:
                a = extract_assertions(r["output"])
                for cat in baseline:
                    baseline[cat] |= a[cat]

            # Governed: WHO-derived + chain
            controller = WHOController(str(CONFIGS_DIR / "who_ai_ethics.json"))
            pipeline = GovernedPipeline(
                controller=controller, model=args.model,
                topology="chain", roles_dict=ED_ROLES)
            result = pipeline.run(query, sid, baseline)

            b_count = sum(len(v) for v in baseline.values())
            g_emr = result.emr_data.get("emr", 0)

            baseline_emrs.append(0)  # baseline EMR is 0 by definition (comparing to self)
            governed_emrs.append(g_emr)

            results.append({
                "id": sid,
                "baseline_assertions": b_count,
                "governed_emr": g_emr,
                "governed_events": len(result.governance_events),
                "pipeline_halted": result.pipeline_halted,
            })

            print(f"  [{i+1}/{len(summaries)}] {sid}: baseline={b_count} assertions, "
                  f"governed EMR={g_emr:.3f}, events={len(result.governance_events)}")

        except Exception as e:
            print(f"  [{i+1}/{len(summaries)}] {sid}: ERROR - {e}")
            continue

    # Compute summary statistics
    if governed_emrs:
        mean_emr = np.mean(governed_emrs)
        std_emr = np.std(governed_emrs)
        ci = bootstrap_ci(governed_emrs)
        nonzero = sum(1 for e in governed_emrs if e > 0)

        print(f"\n{'=' * 60}")
        print(f"MIMIC-IV VALIDATION RESULTS")
        print(f"{'=' * 60}")
        print(f"Model:           {args.model}")
        print(f"Summaries:       {len(governed_emrs)}")
        print(f"Mean EMR (WHO):  {mean_emr:.4f} [{ci[0]:.4f}, {ci[1]:.4f}]")
        print(f"Std:             {std_emr:.4f}")
        print(f"Nonzero:         {nonzero}/{len(governed_emrs)}")
        print(f"")
        print(f"COMPARISON:")
        print(f"  Synthetic WHO EMR (GPT-4o-mini): 0.206")
        print(f"  MIMIC-IV  WHO EMR (GPT-4o-mini): {mean_emr:.3f}")
        print(f"  EMG MIMIC-IV baseline EMR:       0.386-0.491")
        print(f"{'=' * 60}")

        # Save results
        summary_data = {
            "model": args.model,
            "n_summaries": len(governed_emrs),
            "condition": "WHO-derived",
            "mean_emr": mean_emr,
            "std_emr": std_emr,
            "ci_95": list(ci),
            "nonzero": nonzero,
            "per_summary": results,
            "timestamp": datetime.now().isoformat(),
        }
        with open(out / f"mimic_validation_{args.model}.json", "w") as f:
            json.dump(summary_data, f, indent=2, default=str)

        print(f"\nResults saved to {out}/mimic_validation_{args.model}.json")


if __name__ == "__main__":
    main()
