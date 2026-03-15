"""
benchmark.py — Classical vs Quantum Performance Comparison
===========================================================
Implements classical linear search and provides tooling to compare
its O(N) average-case complexity directly against Grover's O(√N).

Produces timing data, statistical analysis, and comparison tables
across a range of dataset sizes.

Author : Quantum Search Project
"""

import time
import random
import math
import numpy as np
from dataclasses import dataclass, field


# ─────────────────────────────────────────────
#  Classical Search Implementations
# ─────────────────────────────────────────────

def linear_search(database: list, target) -> tuple[int, int]:
    """
    Naive linear search — O(N) worst case.

    Returns
    -------
    (index, comparisons)  where index = -1 if not found.
    """
    for i, item in enumerate(database):
        if item == target:
            return i, i + 1
    return -1, len(database)


def random_search(database: list, target) -> tuple[int, int]:
    """
    Random unstructured search — expected N/2 comparisons.
    Simulates the fair comparison baseline for Grover's algorithm
    (unordered, no structure exploited).

    Returns
    -------
    (index, comparisons)
    """
    indices = list(range(len(database)))
    random.shuffle(indices)
    for steps, idx in enumerate(indices, 1):
        if database[idx] == target:
            return idx, steps
    return -1, len(database)


# ─────────────────────────────────────────────
#  Benchmark Data Classes
# ─────────────────────────────────────────────

@dataclass
class BenchmarkResult:
    n_qubits: int
    N: int
    target: int

    # Classical stats
    classical_avg_comparisons: float = 0.0
    classical_worst: int = 0
    classical_best: int = 1
    classical_std: float = 0.0
    classical_time_us: float = 0.0   # microseconds per search

    # Quantum (theoretical)
    quantum_iterations: int = 0
    quantum_circuit_depth: int = 0
    quantum_speedup: float = 0.0
    theoretical_prob: float = 0.0

    # Empirical quantum result (from Qiskit)
    empirical_prob: float = 0.0
    empirical_iterations: int = 0

    trials: int = 0


# ─────────────────────────────────────────────
#  Core Benchmark Runner
# ─────────────────────────────────────────────

def run_classical_benchmark(
    n_qubits: int,
    target: int,
    trials: int = 5000,
) -> BenchmarkResult:
    """
    Measure classical unstructured search statistics via Monte Carlo.

    Parameters
    ----------
    n_qubits : int
    target : int
    trials : int
        Number of random search trials to average over.

    Returns
    -------
    BenchmarkResult with classical fields populated.
    """
    N = 2 ** n_qubits
    database = list(range(N))
    comparison_counts = []

    t_start = time.perf_counter()
    for _ in range(trials):
        _, comps = random_search(database, target)
        comparison_counts.append(comps)
    t_total = time.perf_counter() - t_start

    arr = np.array(comparison_counts)
    optimal_k = max(1, int(np.round(np.pi / 4 * np.sqrt(N))))
    theta = math.asin(1 / math.sqrt(N))
    ideal_prob = math.sin((2 * optimal_k + 1) * theta) ** 2

    return BenchmarkResult(
        n_qubits=n_qubits,
        N=N,
        target=target,
        classical_avg_comparisons=float(arr.mean()),
        classical_worst=int(arr.max()),
        classical_best=int(arr.min()),
        classical_std=float(arr.std()),
        classical_time_us=(t_total / trials) * 1e6,
        quantum_iterations=optimal_k,
        quantum_speedup=float(arr.mean()) / optimal_k,
        theoretical_prob=ideal_prob,
        trials=trials,
    )


def full_benchmark_sweep(
    qubit_sizes: list[int] | None = None,
    trials: int = 2000,
) -> list[BenchmarkResult]:
    """
    Run benchmarks across multiple qubit sizes.

    Parameters
    ----------
    qubit_sizes : list[int] | None
        List of n values. Defaults to [2, 3, 4, 5, 6, 7, 8].
    trials : int

    Returns
    -------
    list[BenchmarkResult]
    """
    from src.grover import run_grover

    qubit_sizes = qubit_sizes or [2, 3, 4, 5, 6, 7, 8]
    results = []

    print(f"\n{'─'*68}")
    print(f"  {'n':>3}  {'N':>6}  {'Quantum k':>10}  {'Classical μ':>12}  {'Speedup':>8}  {'P(target)':>10}")
    print(f"{'─'*68}")

    for n in qubit_sizes:
        N = 2 ** n
        target = random.randint(0, N - 1)

        # Classical
        res = run_classical_benchmark(n, target, trials=trials)

        # Quantum empirical (only for small n to keep runtime reasonable)
        if n <= 6:
            q_result = run_grover(n, target, shots=4096)
            res.empirical_prob = q_result["target_prob"]
            res.empirical_iterations = q_result["iterations"]

        results.append(res)

        print(
            f"  {n:>3}  {N:>6}  {res.quantum_iterations:>10}  "
            f"{res.classical_avg_comparisons:>12.1f}  "
            f"{res.quantum_speedup:>7.2f}×  "
            f"{res.theoretical_prob:>10.4f}"
        )

    print(f"{'─'*68}\n")
    return results


def print_summary_table(results: list[BenchmarkResult]) -> None:
    """Print a formatted summary table of benchmark results."""
    print("\n" + "═" * 80)
    print("  GROVER'S ALGORITHM — PERFORMANCE SUMMARY")
    print("═" * 80)
    header = f"{'n':>3} | {'N':>6} | {'Quantum k':>9} | {'Classical N/2':>13} | {'Speedup':>8} | {'P(hit)':>7} | {'Empirical':>9}"
    print(header)
    print("─" * 80)
    for r in results:
        empirical = f"{r.empirical_prob:.3f}" if r.empirical_prob > 0 else "  N/A  "
        print(
            f"  {r.n_qubits:>1} | {r.N:>6} | {r.quantum_iterations:>9} | "
            f"{r.classical_avg_comparisons:>13.1f} | {r.quantum_speedup:>7.2f}× | "
            f"{r.theoretical_prob:>6.3f} | {empirical:>9}"
        )
    print("═" * 80)
    print()
    if results:
        best = max(results, key=lambda r: r.quantum_speedup)
        print(f"  Peak speedup: {best.quantum_speedup:.1f}× at n={best.n_qubits} (N={best.N})")
        print(f"  Grover's algorithm reduces O(N) → O(√N) quadratic speedup.")
    print()


if __name__ == "__main__":
    print("Running benchmark sweep (n = 2–6) ...")
    results = full_benchmark_sweep(qubit_sizes=[2, 3, 4, 5, 6], trials=1000)
    print_summary_table(results)
