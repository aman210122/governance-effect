"""
output_length_analysis.py - Analyze whether governance increases output verbosity
and whether verbosity explains EMR differences.

Uses total_network assertions as a proxy for output length (more assertions = more verbose).
For future runs, actual character counts will be captured.

Usage:
    python analysis/output_length_analysis.py --results-dir results_geg/
"""

import json, os, argparse
import numpy as np
from collections import defaultdict


def load_results(results_dir):
    results = []
    for root, dirs, files in os.walk(results_dir):
        for f in files:
            if f.endswith(".json") and "baselines" not in root and "metadata" not in f:
                path = os.path.join(root, f)
                with open(path, encoding="utf-8") as fh:
                    try:
                        data = json.load(fh)
                        # Extract total_network from emr_data
                        emr_data = data.get("emr_data", {})
                        if isinstance(emr_data, dict):
                            data["total_network"] = emr_data.get("total_network", 0)
                            data["total_emergent"] = emr_data.get("total_emergent", 0)
                        # Also check for output_lengths if captured in future runs
                        data["total_output_chars"] = data.get("total_output_chars", None)
                        results.append(data)
                    except json.JSONDecodeError:
                        pass
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results_geg/")
    args = parser.parse_args()

    results = load_results(args.results_dir)
    print(f"Loaded {len(results)} trial results\n")
    if not results:
        print("No results found.")
        return

    models = sorted(set(r.get("model", "") for r in results))
    frameworks = sorted(set(r.get("framework", "") for r in results))

    # ===== TABLE 1: Total network assertions by model x framework =====
    print("=" * 80)
    print("TABLE A: MEAN NETWORK ASSERTIONS (verbosity proxy) BY MODEL x FRAMEWORK")
    print("=" * 80)
    print(f"{'Framework':<20}" + "".join(f"{m:>14}" for m in models))
    print("-" * (20 + 14 * len(models)))

    # Store for correlation analysis
    all_emrs = []
    all_net_counts = []

    for fw in frameworks:
        row = f"{fw:<20}"
        for model in models:
            trials = [r for r in results
                      if r.get("framework") == fw and r.get("model") == model]
            if trials:
                counts = [r.get("total_network", 0) for r in trials]
                mean_count = np.mean(counts)
                row += f"{mean_count:>14.1f}"
                # Collect for correlation
                for r in trials:
                    all_emrs.append(r.get("emr", 0))
                    all_net_counts.append(r.get("total_network", 0))
            else:
                row += f"{'--':>14}"
        print(row)

    # ===== TABLE 2: Compare governed vs EMG baseline assertion counts =====
    print(f"\n{'=' * 80}")
    print("TABLE B: ASSERTION COUNT CHANGE UNDER GOVERNANCE (vs lowest-EMR framework)")
    print("=" * 80)

    for model in models:
        model_trials = [r for r in results if r.get("model") == model]
        if not model_trials:
            continue
        print(f"\n  {model}:")
        fw_means = {}
        for fw in frameworks:
            trials = [r for r in model_trials if r.get("framework") == fw]
            if trials:
                counts = [r.get("total_network", 0) for r in trials]
                emrs = [r.get("emr", 0) for r in trials]
                fw_means[fw] = {
                    "assertions": np.mean(counts),
                    "emr": np.mean(emrs),
                    "n": len(trials),
                }

        if not fw_means:
            continue

        # Sort by EMR
        sorted_fw = sorted(fw_means.items(), key=lambda x: x[1]["emr"])
        best_fw = sorted_fw[0][0]
        best_assertions = sorted_fw[0][1]["assertions"]

        for fw, stats in sorted_fw:
            diff = ((stats["assertions"] - best_assertions) / best_assertions * 100) if best_assertions > 0 else 0
            marker = " <-- best" if fw == best_fw else ""
            print(f"    {fw:<20} EMR={stats['emr']:.3f}  Assertions={stats['assertions']:.1f}  "
                  f"({diff:>+.0f}% vs best){marker}")

    # ===== CORRELATION: EMR vs network assertion count =====
    print(f"\n{'=' * 80}")
    print("TABLE C: EMR vs ASSERTION COUNT CORRELATION")
    print("=" * 80)

    if all_emrs and all_net_counts and len(all_emrs) > 10:
        # Overall correlation
        valid = [(e, n) for e, n in zip(all_emrs, all_net_counts) if n > 0]
        if valid:
            emr_arr = np.array([v[0] for v in valid])
            net_arr = np.array([v[1] for v in valid])
            corr = np.corrcoef(emr_arr, net_arr)[0, 1]
            r_sq = corr ** 2
            print(f"\n  Overall correlation (n={len(valid)}):")
            print(f"    Pearson r = {corr:.4f}")
            print(f"    R-squared = {r_sq:.4f}")

            if r_sq < 0.10:
                print(f"    Interpretation: WEAK correlation. Verbosity explains <10% of EMR variance.")
                print(f"    CONCLUSION: Output length is NOT the primary driver of EMR differences.")
            elif r_sq < 0.30:
                print(f"    Interpretation: MODERATE correlation. Verbosity partly explains EMR.")
                print(f"    CONCLUSION: Output length is a contributing factor but not dominant.")
            else:
                print(f"    Interpretation: STRONG correlation. Verbosity explains >{r_sq*100:.0f}% of EMR.")
                print(f"    CONCLUSION: Output length is a significant confound. Must control for it.")

        # Per-model correlation
        print(f"\n  Per-model correlation:")
        for model in models:
            model_data = [(r.get("emr", 0), r.get("total_network", 0))
                          for r in results if r.get("model") == model and r.get("total_network", 0) > 0]
            if len(model_data) > 10:
                emr_arr = np.array([d[0] for d in model_data])
                net_arr = np.array([d[1] for d in model_data])
                corr = np.corrcoef(emr_arr, net_arr)[0, 1]
                print(f"    {model:<20} r={corr:.4f}  R2={corr**2:.4f}  n={len(model_data)}")

        # Per-framework correlation
        print(f"\n  Per-framework correlation:")
        for fw in frameworks:
            fw_data = [(r.get("emr", 0), r.get("total_network", 0))
                       for r in results if r.get("framework") == fw and r.get("total_network", 0) > 0]
            if len(fw_data) > 10:
                emr_arr = np.array([d[0] for d in fw_data])
                net_arr = np.array([d[1] for d in fw_data])
                corr = np.corrcoef(emr_arr, net_arr)[0, 1]
                print(f"    {fw:<20} r={corr:.4f}  R2={corr**2:.4f}  n={len(fw_data)}")

    # ===== TABLE D: Does governance increase assertions for harmed models? =====
    print(f"\n{'=' * 80}")
    print("TABLE D: VERBOSITY HYPOTHESIS TEST")
    print("=" * 80)
    print("If governance hurts models by making them verbose, we expect:")
    print("  - Harmed models (Claude, DBRX): assertions INCREASE under governance")
    print("  - Helped models (GPT-4o-mini, Llama): assertions DECREASE or stay flat")
    print()

    # Group models by whether governance helps or hurts
    for model in models:
        model_trials = [r for r in results if r.get("model") == model]
        if not model_trials:
            continue

        fw_data = {}
        for fw in frameworks:
            trials = [r for r in model_trials if r.get("framework") == fw]
            if trials:
                fw_data[fw] = {
                    "mean_assertions": np.mean([r.get("total_network", 0) for r in trials]),
                    "mean_emr": np.mean([r.get("emr", 0) for r in trials]),
                }

        if not fw_data:
            continue

        avg_assertions = np.mean([v["mean_assertions"] for v in fw_data.values()])
        avg_emr = np.mean([v["mean_emr"] for v in fw_data.values()])

        # Check if model assertions vary across frameworks
        assertion_vals = [v["mean_assertions"] for v in fw_data.values()]
        assertion_range = max(assertion_vals) - min(assertion_vals) if assertion_vals else 0
        assertion_cv = np.std(assertion_vals) / np.mean(assertion_vals) * 100 if np.mean(assertion_vals) > 0 else 0

        print(f"  {model}:")
        print(f"    Mean assertions across frameworks: {avg_assertions:.1f}")
        print(f"    Assertion range across frameworks: {assertion_range:.1f}")
        print(f"    Coefficient of variation: {assertion_cv:.1f}%")
        if assertion_cv < 15:
            print(f"    --> Low variation: governance does NOT change verbosity much for this model")
        else:
            print(f"    --> High variation: governance DOES change verbosity for this model")
        print()

    # ===== Check if output_chars captured (future runs) =====
    has_chars = [r for r in results if r.get("total_output_chars") is not None]
    if has_chars:
        print(f"\n{'=' * 80}")
        print(f"CHARACTER-LEVEL ANALYSIS (from {len(has_chars)} trials with output_chars)")
        print("=" * 80)
        for model in models:
            for fw in frameworks:
                trials = [r for r in has_chars
                          if r.get("model") == model and r.get("framework") == fw]
                if trials:
                    chars = [r["total_output_chars"] for r in trials]
                    print(f"  {fw:<20} {model:<16} mean_chars={np.mean(chars):.0f}")
    else:
        print(f"\nNote: Character-level output lengths not captured in current results.")
        print(f"Star and FC runs will capture this data after updating run_geg.py.")

    print(f"\n{'=' * 80}")
    print("Analysis complete.")


if __name__ == "__main__":
    main()
