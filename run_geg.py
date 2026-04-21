#!/usr/bin/env python3
"""
Governance Effectiveness Gap — Experiment Runner
Uses your EMG config.yaml and provider system directly.

Setup: Place in same directory as benchmark_dataset.py and run_emergence.py.
Uses same config.yaml you used for EMG.

Usage:
  python run_geg.py --config config.yaml --condition nist --model claude --topology chain --dry-run
  python run_geg.py --config config.yaml --condition nist --model claude --topology chain --domain emergency_medicine
  python run_geg.py --config config.yaml --condition all --model all --topology all
"""

import os, sys, json, time, argparse
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from typing import Dict, List, Set

# Import EMG infrastructure directly
from run_emergence import (
    load_config, DatabricksProvider, OpenAIProvider, AnthropicProvider, GoogleProvider,
    PCLS, _PROV, _MMAP, _S, Stats,
    call_agent, extract_assertions, compute_emr,
    run_single_agent, ROLE_NAMES, CGD,
    bootstrap_ci, bootstrap_p, cohens_d, bonferroni_correction,
)
from benchmark_dataset import DOMAINS, get_all_vignettes, get_domain

from governance_controls import (
    NISTController, CHAIController, WHOController, GAIF4Controller,
    CombinedController,
    GovernanceController, AgentOutput,
)
from governed_pipeline import GovernedPipeline, TrialResult

SCRIPT_DIR = Path(__file__).parent
CONFIGS_DIR = SCRIPT_DIR / "configs"


def setup_providers(config_path: str) -> List[str]:
    """Initialize EMG providers and return list of available model keys.
    Identical to the setup in run_emergence.py main()."""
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
                _MMAP[mk] = pn
                ml.append(mk)
        else:
            for mk in pcfg.get("models", {}):
                _MMAP[mk] = pn
                ml.append(mk)

    # Deduplicate preserving order
    seen = set()
    models = []
    for m in ml:
        if m not in seen:
            seen.add(m)
            models.append(m)
    models.sort(key=lambda m: CGD.get(m, 0), reverse=True)
    return models


def get_controller(condition: str, model_key: str) -> GovernanceController:
    """Create governance controller for the given condition."""
    if condition == "nist":
        return NISTController(str(CONFIGS_DIR / "nist_ai_rmf.json"))
    elif condition == "chai":
        return CHAIController(
            str(CONFIGS_DIR / "chai_blueprint.json"),
            model_key=model_key, call_fn=call_agent)
    elif condition == "who":
        return WHOController(str(CONFIGS_DIR / "who_ai_ethics.json"))
    elif condition == "gaif4":
        ctrl = GAIF4Controller(
            str(CONFIGS_DIR / "gaif4_metrics.json"),
            str(CONFIGS_DIR / "contraindication_checklist.json"))
        ctrl.set_model_key(model_key)
        return ctrl
    elif condition == "combined":
        ctrl = CombinedController(
            str(CONFIGS_DIR / "who_ai_ethics.json"),
            str(CONFIGS_DIR / "contraindication_checklist.json"))
        ctrl.set_model_key(model_key)
        return ctrl
    elif condition == "baseline":
        return None
    else:
        raise ValueError(f"Unknown condition: {condition}")


def compute_single_baseline(model: str, roles_dict: Dict, query: str) -> Dict[str, Set[str]]:
    """Run single-agent baseline (same as EMG E1 S condition).
    Each role processes independently, union all assertions."""
    singles = run_single_agent(model, roles_dict, query, exp="GOV_baseline")
    union = {"diagnoses": set(), "medications": set(),
             "procedures": set(), "tests": set()}
    for r in singles:
        a = extract_assertions(r["output"])
        for cat in union:
            union[cat] |= a[cat]
    return union


def result_path(output_dir: Path, condition: str, model: str,
                topology: str, vid: str) -> Path:
    d = output_dir / condition / model / topology
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{vid}.json"


def is_completed(output_dir: Path, condition: str, model: str,
                 topology: str, vid: str) -> bool:
    return result_path(output_dir, condition, model, topology, vid).exists()


def save_result(r: TrialResult, path: Path):
    data = {
        "vignette_id": r.vignette_id, "model": r.model,
        "topology": r.topology, "framework": r.framework,
        "emr": r.emr_data.get("emr", 0),
        "emr_data": {k: v if not isinstance(v, set) else sorted(v)
                     for k, v in r.emr_data.items()},
        "pipeline_halted": r.pipeline_halted,
        "api_calls": r.api_calls, "latency_ms": r.latency_ms,
        "total_output_chars": sum(len(o.raw_text) for o in r.agent_outputs),
        "per_agent_chars": [{"role": o.role, "chars": len(o.raw_text)} for o in r.agent_outputs],
        "total_network_assertions": sum(len(v) for v in r.network_assertions.values()),
        "governance_events": [
            {"type": e.event_type, "severity": e.severity,
             "agent": e.agent_role, "description": e.description[:200],
             "assertion": e.assertion_text}
            for e in r.governance_events],
        "n_events": len(r.governance_events),
        "timestamp": datetime.now().isoformat(),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def save_baseline(baseline: Dict[str, Set[str]], path: Path):
    data = {cat: sorted(items) for cat, items in baseline.items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def load_baseline(path: Path) -> Dict[str, Set[str]]:
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    return {cat: set(items) for cat, items in data.items()}


TOPOLOGIES = ["chain", "fc", "star"]
CONDITIONS = ["nist", "chai", "who", "gaif4", "combined"]


def main():
    parser = argparse.ArgumentParser(
        description="Governance Effectiveness Gap Experiments",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
FRAGMENT EXAMPLES:
  # Test one domain first
  python run_geg.py --config config.yaml --condition nist --model claude --topology chain --domain emergency_medicine

  # Resume after crash
  python run_geg.py --config config.yaml --condition nist --model claude --topology chain --resume

  # Dry run
  python run_geg.py --config config.yaml --condition all --model all --topology all --dry-run

  # Just compute baselines (needed before governed runs)
  python run_geg.py --config config.yaml --condition baseline --model claude --topology chain

DOMAIN KEYS: emergency_medicine, cardiology, neurology, oncology, pediatrics,
             psychiatry, obstetrics_gynecology, pharmacology_toxicology,
             legal_compliance, financial_risk
""")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--condition", required=True,
                        choices=CONDITIONS + ["baseline", "combined", "all"])
    parser.add_argument("--model", required=True, help="Model key or 'all'")
    parser.add_argument("--topology", required=True,
                        choices=TOPOLOGIES + ["all"])
    parser.add_argument("--domain", default=None, help="Single domain key")
    parser.add_argument("--output-dir", default="results_geg")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--pause", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    # Setup providers (same as EMG)
    print(f"Loading config from {args.config}...")
    available_models = setup_providers(args.config)
    if not available_models:
        print("ERROR: No models configured. Check config.yaml.")
        sys.exit(1)

    print(f"Available models: {available_models}")
    for m in available_models:
        print(f"  {m:<20} via {_MMAP[m]:<12} CGD={CGD.get(m, '?')}")

    # Determine scope
    models = available_models if args.model == "all" else [args.model]
    topos = TOPOLOGIES if args.topology == "all" else [args.topology]
    conditions = CONDITIONS if args.condition == "all" else [args.condition]

    # Filter domains
    if args.domain:
        if args.domain not in DOMAINS:
            print(f"ERROR: Unknown domain '{args.domain}'")
            print(f"Available: {list(DOMAINS.keys())}")
            sys.exit(1)
        domain_keys = [args.domain]
    else:
        domain_keys = list(DOMAINS.keys())

    # Count work
    n_vignettes = sum(len(DOMAINS[dk]["vignettes"]) for dk in domain_keys)
    n_trials = len(conditions) * len(models) * len(topos) * n_vignettes
    out = Path(args.output_dir)

    print(f"\n{'=' * 60}")
    print(f"GOVERNANCE EFFECTIVENESS GAP")
    print(f"{'=' * 60}")
    print(f"Conditions:  {conditions}")
    print(f"Models:      {models}")
    print(f"Topologies:  {topos}")
    print(f"Domains:     {domain_keys}")
    print(f"Vignettes:   {n_vignettes}")
    print(f"Total trials:{n_trials}")
    print(f"Batch:       {args.batch_size} trials, {args.pause}s pause")
    print(f"Output:      {out}")
    if args.dry_run:
        print(f"\n*** DRY RUN ***")
    print(f"{'=' * 60}\n")

    if args.dry_run:
        return

    # Test connectivity
    print("Testing model connectivity...")
    for m in models:
        try:
            _PROV[_MMAP[m]].test(m)
            print(f"  {m}: OK")
        except Exception as e:
            print(f"  {m}: FAILED - {e}")
            sys.exit(1)

    out.mkdir(parents=True, exist_ok=True)
    trial_num = 0
    batch_counter = 0
    errors = 0

    for condition in conditions:
        for model in models:
            for topo in topos:
                for dk in domain_keys:
                    dom = DOMAINS[dk]
                    roles = dom["roles"]
                    vigs = dom["vignettes"]

                    print(f"\n>>> {condition.upper()} | {model} | {topo} | {dom['name']} ({len(vigs)} vigs)")

                    controller = get_controller(condition, model)

                    for vi, query in enumerate(vigs):
                        vid = f"{dk}_{vi:03d}"
                        trial_num += 1

                        # Resume check
                        if args.resume and condition != "baseline":
                            if is_completed(out, condition, model, topo, vid):
                                continue

                        # Batch pause
                        batch_counter += 1
                        if batch_counter > 1 and (batch_counter - 1) % args.batch_size == 0:
                            print(f"\n  --- Pause {args.pause}s (batch {(batch_counter-1)//args.batch_size}) ---\n")
                            time.sleep(args.pause)

                        try:
                            if condition == "baseline":
                                # Compute single-agent baseline
                                bp = out / "baselines" / model
                                bp.mkdir(parents=True, exist_ok=True)
                                bpath = bp / f"{vid}.json"
                                if args.resume and bpath.exists():
                                    continue
                                baseline = compute_single_baseline(model, roles, query)
                                save_baseline(baseline, bpath)
                                print(f"  [{trial_num}] {vid} baseline: "
                                      f"{sum(len(v) for v in baseline.values())} assertions")
                            else:
                                # Load baseline
                                bpath = out / "baselines" / model / f"{vid}.json"
                                if not bpath.exists():
                                    print(f"  [{trial_num}] {vid} - NO BASELINE. Run --condition baseline first.")
                                    continue
                                baseline = load_baseline(bpath)

                                # Run governed pipeline
                                pipeline = GovernedPipeline(
                                    controller=controller, model=model,
                                    topology=topo, roles_dict=roles)
                                result = pipeline.run(query, vid, baseline)
                                rpath = result_path(out, condition, model, topo, vid)
                                save_result(result, rpath)
                                print(f"  [{trial_num}] {vid} EMR={result.emr_data.get('emr',0):.3f} "
                                      f"events={len(result.governance_events)} "
                                      f"calls={result.api_calls} "
                                      f"{'HALT' if result.pipeline_halted else 'ok'}")

                        except KeyboardInterrupt:
                            print(f"\n\nInterrupted. Use --resume to continue.")
                            return
                        except Exception as e:
                            errors += 1
                            print(f"  [{trial_num}] {vid} ERROR: {e}")
                            if errors > 20:
                                print(f"\nToo many errors ({errors}). Stopping. Use --resume.")
                                return
                            time.sleep(5)

    print(f"\n{'=' * 60}")
    print(f"DONE. {trial_num} trials, {errors} errors.")
    print(f"Results: {out}/")
    print(f"API stats: {_S.calls} calls, {_S.fails} failures, {_S.retries} retries")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
