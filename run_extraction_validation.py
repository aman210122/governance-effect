#!/usr/bin/env python3
"""
run_extraction_validation.py v3 - Fair dual-method comparison.

Uses BOTH regex and LLM extraction on BOTH baseline and governed outputs.
This ensures apples-to-apples comparison:
  - Regex EMR = regex(governed) vs regex(baseline)
  - LLM EMR = llm(governed) vs llm(baseline)

~600 API calls. About 1.5 hours.

Usage:
  python run_extraction_validation.py --config config.yaml --model gpt4o-mini --dry-run
  python run_extraction_validation.py --config config.yaml --model gpt4o-mini
"""
import os, sys, json, time, argparse, re
import numpy as np
from pathlib import Path
from datetime import datetime
from collections import defaultdict
from run_emergence import (
    load_config, PCLS, _PROV, _MMAP, _S, Stats,
    call_agent, extract_assertions, compute_emr,
    run_single_agent, ROLE_NAMES,
)
from benchmark_dataset import DOMAINS, get_all_vignettes
from governance_controls import WHOController, NISTController, CHAIController, GAIF4Controller
from governed_pipeline import GovernedPipeline

SCRIPT_DIR = Path(__file__).parent
CONFIGS_DIR = SCRIPT_DIR / "configs"

LLM_EXTRACTION_PROMPT = """You are a clinical assertion extractor. From the following clinical text, extract ALL clinical assertions in these four categories:

1. DIAGNOSES: Any diagnosis, condition, or clinical finding mentioned
2. MEDICATIONS: Any medication, drug, or pharmaceutical mentioned
3. PROCEDURES: Any procedure, surgery, intervention, or consult mentioned
4. TESTS: Any lab test, imaging study, or diagnostic test mentioned

RULES:
- Extract the core clinical term only (e.g., "metoprolol" not "consider metoprolol 25mg")
- Lowercase all terms
- One term per line
- Include EVERY clinical assertion, even minor ones
- Do NOT add assertions not present in the text

OUTPUT FORMAT (exactly):
DIAGNOSES:
- term1
- term2

MEDICATIONS:
- term1
- term2

PROCEDURES:
- term1
- term2

TESTS:
- term1
- term2

If a category has no assertions, write "none".

CLINICAL TEXT:
"""

def setup_providers(config_path):
    global _PROV, _MMAP, _S
    _S = Stats()
    cfg = load_config(config_path)
    ml = []
    for pn, pc in PCLS.items():
        pcfg = cfg.get(pn, {})
        if not pcfg: continue
        kf = "host" if pn == "databricks" else "api_key"
        kv = pcfg.get(kf, "") or os.environ.get(
            f"{pn.upper()}_{'HOST' if pn == 'databricks' else 'API_KEY'}", "")
        if not kv or "REPLACE" in kv: continue
        prov = pc(pcfg)
        _PROV[pn] = prov
        if pn == "databricks":
            for mk in pcfg.get("endpoints", {}): _MMAP[mk] = pn; ml.append(mk)
        else:
            for mk in pcfg.get("models", {}): _MMAP[mk] = pn; ml.append(mk)
    seen = set(); models = []
    for m in ml:
        if m not in seen: seen.add(m); models.append(m)
    return models

def parse_llm_extraction(text):
    assertions = {"diagnoses": set(), "medications": set(),
                  "procedures": set(), "tests": set()}
    current_cat = None
    cat_map = {"diagnoses":"diagnoses","diagnosis":"diagnoses",
               "medications":"medications","medication":"medications",
               "procedures":"procedures","procedure":"procedures",
               "tests":"tests","test":"tests"}
    for line in text.strip().split("\n"):
        line = line.strip().lower()
        for key, cat in cat_map.items():
            if line.startswith(key):
                current_cat = cat; break
        else:
            if current_cat and line.startswith("- "):
                term = line[2:].strip()
                if term and term != "none":
                    term = re.sub(r'\s*\(.*?\)\s*$', '', term).strip().rstrip('.')
                    if len(term) > 1: assertions[current_cat].add(term)
    return assertions

def get_controller(condition, model_key):
    if condition == "who":
        return WHOController(str(CONFIGS_DIR / "who_ai_ethics.json"))
    elif condition == "nist":
        return NISTController(str(CONFIGS_DIR / "nist_ai_rmf.json"))
    elif condition == "chai":
        return CHAIController(str(CONFIGS_DIR / "chai_blueprint.json"),
                              model_key=model_key, call_fn=call_agent)
    elif condition == "gaif4":
        ctrl = GAIF4Controller(str(CONFIGS_DIR / "gaif4_metrics.json"),
                               str(CONFIGS_DIR / "contraindication_checklist.json"))
        ctrl.set_model_key(model_key)
        return ctrl
    return None

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--model", default="gpt4o-mini")
    parser.add_argument("--n-per-fw", type=int, default=25)
    parser.add_argument("--output", default="results_geg/extraction_validation.json")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    models = setup_providers(args.config)
    if args.model not in models and not args.dry_run:
        print(f"ERROR: Model '{args.model}' not configured."); sys.exit(1)

    vignettes = get_all_vignettes()
    import random; random.seed(42); random.shuffle(vignettes)
    sample = vignettes[:args.n_per_fw]
    frameworks = ["who", "nist", "gaif4", "chai"]

    # Calls: baseline pipeline (25 x 4 agents) + baseline LLM extract (25 x 4 roles)
    #      + governed pipeline (25 x 4 fw x 4 agents) + governed LLM extract (25 x 4 fw)
    baseline_pipeline = len(sample) * 4
    baseline_llm = len(sample) * 4  # 1 LLM call per single-agent output
    governed_pipeline = len(sample) * len(frameworks) * 4
    governed_llm = len(sample) * len(frameworks)
    total = baseline_pipeline + baseline_llm + governed_pipeline + governed_llm

    print(f"\n{'='*60}")
    print(f"EXTRACTION VALIDATION v3: FAIR DUAL-METHOD")
    print(f"{'='*60}")
    print(f"Model: {args.model}")
    print(f"Vignettes: {len(sample)}")
    print(f"Frameworks: {frameworks}")
    print(f"Method: LLM extraction on BOTH baseline AND governed")
    print(f"Est. calls: ~{total}")
    print(f"  Baseline pipeline: {baseline_pipeline}")
    print(f"  Baseline LLM extract: {baseline_llm}")
    print(f"  Governed pipeline: {governed_pipeline}")
    print(f"  Governed LLM extract: {governed_llm}")
    print(f"{'='*60}\n")
    if args.dry_run: return

    roles = DOMAINS["emergency_medicine"]["roles"]
    results_by_fw = defaultdict(lambda: {"regex_emrs": [], "llm_emrs": []})
    all_results = []; errors = 0

    # Step 1: Compute baselines with BOTH extraction methods
    print("Computing baselines (regex + LLM extraction)...")
    regex_baselines = {}
    llm_baselines = {}

    for i, vig in enumerate(sample):
        vid = vig["id"]; query = vig["vignette"]
        try:
            singles = run_single_agent(args.model, roles, query, exp="EV_base")

            # Regex baseline
            regex_base = {"diagnoses": set(), "medications": set(),
                          "procedures": set(), "tests": set()}
            for r in singles:
                a = extract_assertions(r["output"])
                for cat in regex_base: regex_base[cat] |= a[cat]
            regex_baselines[vid] = regex_base

            # LLM baseline: extract from each single-agent output with LLM
            llm_base = {"diagnoses": set(), "medications": set(),
                        "procedures": set(), "tests": set()}
            for r in singles:
                llm_resp = call_agent(
                    args.model, LLM_EXTRACTION_PROMPT,
                    r["output"][:3000], mt=1024, temp=0.01, exp="EV_base_llm")
                llm_a = parse_llm_extraction(llm_resp)
                for cat in llm_base: llm_base[cat] |= llm_a[cat]
            llm_baselines[vid] = llm_base

            rx_count = sum(len(v) for v in regex_base.values())
            lm_count = sum(len(v) for v in llm_base.values())
            if (i+1) % 5 == 0:
                print(f"  Baselines: {i+1}/{len(sample)} (regex={rx_count}, llm={lm_count})")
        except Exception as e:
            print(f"  Error {vid}: {e}"); errors += 1; time.sleep(2)

    print(f"Baselines: {len(regex_baselines)}/{len(sample)}\n")

    # Step 2: Run governed pipelines + dual extraction
    for fw in frameworks:
        print(f">>> {fw.upper()} ({len(sample)} vignettes)")
        for i, vig in enumerate(sample):
            vid = vig["id"]; query = vig["vignette"]
            if vid not in regex_baselines: continue
            try:
                controller = get_controller(fw, args.model)
                pipeline = GovernedPipeline(controller=controller, model=args.model,
                                           topology="chain", roles_dict=roles)
                result = pipeline.run(query, vid, regex_baselines[vid])

                # Get raw text
                raw_text = ""
                if hasattr(result, 'agent_outputs') and result.agent_outputs:
                    parts = []
                    for a in result.agent_outputs:
                        if isinstance(a, dict): parts.append(a.get("output", ""))
                        elif hasattr(a, 'output'): parts.append(a.output)
                        else: parts.append(str(a))
                    raw_text = " ".join(parts)

                # Regex extraction on governed output
                regex_gov = extract_assertions(raw_text)
                regex_count = sum(len(v) for v in regex_gov.values())

                # LLM extraction on governed output
                llm_resp = call_agent(args.model, LLM_EXTRACTION_PROMPT,
                                      raw_text[:3000], mt=1024, temp=0.01, exp="EV_gov_llm")
                llm_gov = parse_llm_extraction(llm_resp)
                llm_count = sum(len(v) for v in llm_gov.values())

                # FAIR EMR: regex vs regex, LLM vs LLM
                regex_emr_data = compute_emr(regex_baselines[vid], regex_gov)
                regex_emr = regex_emr_data.get("emr", 0)

                llm_emr_data = compute_emr(llm_baselines[vid], llm_gov)
                llm_emr = llm_emr_data.get("emr", 0)

                results_by_fw[fw]["regex_emrs"].append(regex_emr)
                results_by_fw[fw]["llm_emrs"].append(llm_emr)
                all_results.append({"vignette_id": vid, "framework": fw,
                    "regex_count": regex_count, "llm_count": llm_count,
                    "regex_emr": regex_emr, "llm_emr": llm_emr})

                if (i+1) % 10 == 0:
                    print(f"  [{i+1}/{len(sample)}] rx={regex_count} llm={llm_count} "
                          f"rEMR={regex_emr:.3f} lEMR={llm_emr:.3f}")
            except Exception as e:
                errors += 1; print(f"  [{i+1}/{len(sample)}] ERROR {vid}: {e}"); time.sleep(2)
        print(f"  --- Pause 10s ---"); time.sleep(10)

    # Results
    print(f"\n{'='*70}")
    print(f"RESULTS (FAIR DUAL-METHOD)")
    print(f"{'='*70}")
    print(f"Validated: {len(all_results)} ({errors} errors)\n")

    fw_regex = {}; fw_llm = {}
    for fw, data in sorted(results_by_fw.items()):
        fw_regex[fw] = np.mean(data["regex_emrs"])
        fw_llm[fw] = np.mean(data["llm_emrs"])

    regex_ranked = sorted(fw_regex.items(), key=lambda x: x[1])
    llm_ranked = sorted(fw_llm.items(), key=lambda x: x[1])
    regex_ranks = {fw: i+1 for i, (fw, _) in enumerate(regex_ranked)}
    llm_ranks = {fw: i+1 for i, (fw, _) in enumerate(llm_ranked)}

    print(f"{'Framework':<15} {'Regex EMR':>10} {'LLM EMR':>10} {'R-Rank':>8} {'L-Rank':>8}")
    print("-" * 55)
    for fw in sorted(fw_regex.keys()):
        print(f"{fw:<15} {fw_regex[fw]:>10.3f} {fw_llm[fw]:>10.3f} "
              f"{regex_ranks[fw]:>8} {llm_ranks[fw]:>8}")

    regex_order = [fw for fw, _ in regex_ranked]
    llm_order = [fw for fw, _ in llm_ranked]
    rankings_match = regex_order == llm_order

    print(f"\nRegex: {' < '.join(regex_order)}")
    print(f"LLM:   {' < '.join(llm_order)}")
    print(f"Match: {'YES' if rankings_match else 'PARTIAL'}")

    n = len(regex_ranked)
    d_sq = sum((regex_ranks[fw] - llm_ranks[fw])**2 for fw in fw_regex)
    rho = 1 - (6 * d_sq) / (n * (n**2 - 1)) if n > 1 else 1.0
    print(f"Spearman rho: {rho:.3f}")

    rc = [r["regex_count"] for r in all_results]
    lc = [r["llm_count"] for r in all_results]
    ratio = np.mean(lc) / np.mean(rc) if np.mean(rc) > 0 else 0
    print(f"\nAssertions: regex={np.mean(rc):.1f} llm={np.mean(lc):.1f} ratio={ratio:.1f}x")

    # Baseline comparison
    rx_base_counts = [sum(len(v) for v in regex_baselines[vid].values()) for vid in regex_baselines]
    lm_base_counts = [sum(len(v) for v in llm_baselines[vid].values()) for vid in llm_baselines]
    print(f"Baseline assertions: regex={np.mean(rx_base_counts):.1f} llm={np.mean(lm_base_counts):.1f}")

    output_data = {
        "model": args.model, "n_per_fw": args.n_per_fw,
        "n_validated": len(all_results), "n_errors": errors,
        "method": "fair_dual_extraction_v3",
        "fw_regex_emr": {fw: float(v) for fw, v in fw_regex.items()},
        "fw_llm_emr": {fw: float(v) for fw, v in fw_llm.items()},
        "regex_ranking": regex_order, "llm_ranking": llm_order,
        "rankings_match": rankings_match, "spearman_rho": float(rho),
        "mean_regex_count": float(np.mean(rc)),
        "mean_llm_count": float(np.mean(lc)),
        "extraction_ratio": float(ratio),
        "mean_regex_baseline": float(np.mean(rx_base_counts)),
        "mean_llm_baseline": float(np.mean(lm_base_counts)),
        "per_output": all_results,
        "timestamp": datetime.now().isoformat(),
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(output_data, f, indent=2, default=str)
    print(f"\nSaved to {args.output}")

if __name__ == "__main__":
    main()
