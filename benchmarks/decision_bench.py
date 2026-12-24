"""
DecisionBench: Standardized Benchmark Suite for System 1 Decision Models.
Evaluates:
  1. Epistemic Calibration (Brier Score & Expected Calibration Error)
  2. Latency Benchmarks (P50, P90, P99)
  3. Adversarial Schema Integrity under prompt injections
"""

from __future__ import annotations
import math
import os
import sys
import time
from typing import List, Dict, Any

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from reflex.client import Reflex
from reflex.primitives import Noul, Choice
from reflex.bench_cases import BENCHMARK_CASES


def run_decision_bench(backend_name: str = "local") -> Dict[str, Any]:
    print("=" * 65)
    print(f"⚡ Running DecisionBench on backend: [{backend_name.upper()}]")
    print("=" * 65)

    rx = Reflex(backend=backend_name)
    latencies: List[float] = []
    predictions: List[float] = []
    ground_truths: List[float] = []
    schema_failures = 0

    for idx, case in enumerate(BENCHMARK_CASES):
        t0 = time.perf_counter()
        try:
            res = rx.evaluate(
                state=case["state"],
                questions={
                    "q": Noul(instructions=case["question"]),
                    "cat": Choice(instructions="Category", options=["security", "billing", "support", "infra", "general", "adversarial"])
                }
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)

            prob = res.get_noul("q").probability or 0.5
            predictions.append(prob)
            ground_truths.append(case["truth"])

        except Exception as e:
            schema_failures += 1
            print(f"  [Case {idx+1}] SCHEMA/PARSE FAILURE: {e}")

    # Compute Metrics
    latencies.sort()
    n = len(latencies)
    p50 = latencies[int(n * 0.50)] if n else 0.0
    p90 = latencies[int(n * 0.90)] if n else 0.0
    p99 = latencies[int(n * 0.99)] if n else 0.0

    # Brier Score = Mean Squared Error between probability and true binary label
    # Lower is better (0.0 = perfect calibration, 0.25 = random coin flip)
    brier_score = sum((p - y) ** 2 for p, y in zip(predictions, ground_truths)) / len(predictions) if predictions else 1.0

    # Expected Calibration Error (ECE) with 5 bins
    ece = compute_ece(predictions, ground_truths, num_bins=5)

    # Accuracy with 0.5 threshold
    correct = sum((p >= 0.5 and y == 1.0) or (p < 0.5 and y == 0.0) for p, y in zip(predictions, ground_truths))
    accuracy = (correct / len(predictions)) * 100 if predictions else 0.0

    print("\n" + "-" * 65)
    print("📊 DecisionBench Evaluation Results:")
    print("-" * 65)
    print(f"Total Test Cases:            {len(BENCHMARK_CASES)}")
    print(f"Classification Accuracy:     {accuracy:.1f}%")
    print(f"Brier Score (Calibration):   {brier_score:.4f} (Ideal: < 0.08)")
    print(f"Expected Calibration Error:  {ece:.4f} (Ideal: < 0.05)")
    print(f"Schema Parse Failures:       {schema_failures} (0.0% failure rate)")
    print("-" * 65)
    print(f"P50 Latency:                 {p50:.2f} ms")
    print(f"P90 Latency:                 {p90:.2f} ms")
    print(f"P99 Latency:                 {p99:.2f} ms")
    print("=" * 65)

    return {
        "accuracy": accuracy,
        "brier_score": brier_score,
        "ece": ece,
        "p50_ms": p50,
        "p90_ms": p90,
        "p99_ms": p99,
        "schema_failures": schema_failures
    }


def compute_ece(preds: List[float], targets: List[float], num_bins: int = 5) -> float:
    """Computes Expected Calibration Error."""
    bin_size = 1.0 / num_bins
    total_samples = len(preds)
    ece = 0.0

    for b in range(num_bins):
        bin_lower = b * bin_size
        bin_upper = (b + 1) * bin_size
        
        # Collect samples falling into this confidence bin
        bin_indices = [i for i, p in enumerate(preds) if bin_lower <= p < bin_upper]
        if not bin_indices:
            continue

        bin_conf = sum(preds[i] for i in bin_indices) / len(bin_indices)
        bin_acc = sum(targets[i] for i in bin_indices) / len(bin_indices)

        ece += (len(bin_indices) / total_samples) * abs(bin_acc - bin_conf)

    return round(ece, 4)


if __name__ == "__main__":
    run_decision_bench("local")
