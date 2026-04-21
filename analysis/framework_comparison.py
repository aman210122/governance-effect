"""Analyze governance effectiveness results. Run after experiments complete."""
import json, os, argparse
import numpy as np
from collections import defaultdict
from run_emergence import bootstrap_ci, bootstrap_p, cohens_d, bonferroni_correction


def load_results(results_dir):
    results = []
    for root, dirs, files in os.walk(results_dir):
        for f in files:
            if f.endswith(".json") and "baselines" not in root and "metadata" not in f:
                with open(os.path.join(root, f), encoding="utf-8") as fh:
                    try:
                        results.append(json.load(fh))
                    except json.JSONDecodeError:
                        pass
    return results


def load_baselines(results_dir):
    """Load baseline EMR for comparison."""
    baseline_emrs = defaultdict(list)  # model -> [emr values]
    bdir = os.path.join(results_dir, "baselines")
    if not os.path.exists(bdir):
        return baseline_emrs
    # Baselines don't have EMR directly; need to compute from governed results' baseline data
    return baseline_emrs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results_geg")
    args = parser.parse_args()

    results = load_results(args.results_dir)
    print(f"Loaded {len(results)} trial results\n")
    if not results:
        print("No results found. Run experiments first.")
        return

    # Group by framework
    by_fw = defaultdict(list)
    for r in results:
        by_fw[r.get("framework", "unknown")].append(r)

    print("=" * 70)
    print("TABLE 1: EMR BY FRAMEWORK")
    print("=" * 70)
    print(f"{'Framework':<18} {'Mean EMR':>10} {'95% CI':>22} {'N':>6} {'Events/trial':>14}")
    print("-" * 70)
    for fw in sorted(by_fw.keys()):
        trials = by_fw[fw]
        emrs = [r.get("emr", 0) for r in trials]
        events = [r.get("n_events", 0) for r in trials]
        mean = np.mean(emrs)
        lo, hi = bootstrap_ci(emrs) if len(emrs) > 1 else (mean, mean)
        avg_ev = np.mean(events)
        print(f"{fw:<18} {mean:>10.4f} [{lo:.4f}, {hi:.4f}]  {len(trials):>6} {avg_ev:>14.1f}")

    print(f"\n{'=' * 70}")
    print("TABLE 2: EMR BY FRAMEWORK x MODEL")
    print("=" * 70)
    models = sorted(set(r.get("model", "") for r in results))
    header = f"{'Framework':<18}" + "".join(f"{m:>14}" for m in models)
    print(header)
    print("-" * len(header))
    for fw in sorted(by_fw.keys()):
        row = f"{fw:<18}"
        for model in models:
            mt = [r.get("emr", 0) for r in by_fw[fw] if r.get("model") == model]
            row += f"{np.mean(mt):>14.4f}" if mt else f"{'--':>14}"
        print(row)

    print(f"\n{'=' * 70}")
    print("TABLE 3: EMR BY FRAMEWORK x TOPOLOGY")
    print("=" * 70)
    topos = sorted(set(r.get("topology", "") for r in results))
    header = f"{'Framework':<18}" + "".join(f"{t:>12}" for t in topos)
    print(header)
    print("-" * len(header))
    for fw in sorted(by_fw.keys()):
        row = f"{fw:<18}"
        for topo in topos:
            tt = [r.get("emr", 0) for r in by_fw[fw] if r.get("topology") == topo]
            row += f"{np.mean(tt):>12.4f}" if tt else f"{'--':>12}"
        print(row)

    print(f"\n{'=' * 70}")
    print("TABLE 4: GOVERNANCE EVENTS BY FRAMEWORK")
    print("=" * 70)
    print(f"{'Framework':<18} {'Escalation':>12} {'Compliance':>12} {'Halts':>8} {'Total':>8}")
    print("-" * 58)
    for fw in sorted(by_fw.keys()):
        trials = by_fw[fw]
        esc = sum(sum(1 for e in r.get("governance_events", [])
                      if e.get("type") == "ESCALATION_ALERT") for r in trials)
        comp = sum(sum(1 for e in r.get("governance_events", [])
                       if "COMPLIANCE" in e.get("type", "")) for r in trials)
        halts = sum(1 for r in trials if r.get("pipeline_halted"))
        total = sum(r.get("n_events", 0) for r in trials)
        print(f"{fw:<18} {esc:>12} {comp:>12} {halts:>8} {total:>8}")

    print(f"\n{'=' * 70}")
    print("TABLE 5: COST-EFFECTIVENESS")
    print("=" * 70)
    print(f"{'Framework':<18} {'Avg calls':>10} {'Avg latency':>14} {'Avg EMR':>10}")
    print("-" * 52)
    for fw in sorted(by_fw.keys()):
        trials = by_fw[fw]
        ac = np.mean([r.get("api_calls", 0) for r in trials])
        al = np.mean([r.get("latency_ms", 0) for r in trials])
        ae = np.mean([r.get("emr", 0) for r in trials])
        print(f"{fw:<18} {ac:>10.1f} {al:>12.0f}ms {ae:>10.4f}")

    # Pairwise significance
    fws = sorted(by_fw.keys())
    if len(fws) >= 2:
        print(f"\n{'=' * 70}")
        print("TABLE 6: PAIRWISE SIGNIFICANCE")
        print("=" * 70)
        print(f"{'Comparison':<35} {'p-value':>10} {'Cohen d':>10} {'Sig':>6}")
        print("-" * 61)
        for i, fw1 in enumerate(fws):
            for fw2 in fws[i+1:]:
                e1 = [r.get("emr", 0) for r in by_fw[fw1]]
                e2 = [r.get("emr", 0) for r in by_fw[fw2]]
                p = bootstrap_p(e1, e2)
                d = cohens_d(e1, e2)
                sig = "Yes" if p < 0.05 / max(len(fws) * (len(fws)-1) // 2, 1) else "No"
                print(f"{fw1} vs {fw2:<20} {p:>10.6f} {d:>10.4f} {sig:>6}")

    print(f"\n{'=' * 70}")
    print("Analysis complete.")


if __name__ == "__main__":
    main()
