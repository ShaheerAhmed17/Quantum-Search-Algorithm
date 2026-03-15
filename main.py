"""
main.py — Grover's Quantum Search Algorithm — Full Pipeline
============================================================
Entry point for the complete Grover's algorithm project.

Runs all components end-to-end:
  1. Build and display quantum circuits
  2. Simulate amplitude evolution across iterations
  3. Run measurement sampling with Qiskit Aer
  4. Compare against classical search benchmarks
  5. Analyse noise/decoherence effects
  6. Save all visualizations to outputs/

Usage
-----
    python main.py                     # Full run (n=3, target=5)
    python main.py --qubits 4          # Custom qubit count
    python main.py --target 7          # Custom target state
    python main.py --noise medium      # Include noise analysis
    python main.py --shots 16384       # More measurement shots
    python main.py --benchmark         # Run full benchmark sweep

Author : Quantum Search Project
"""

import argparse
import sys
from pathlib import Path

# Ensure src is on the path when running from project root
sys.path.insert(0, str(Path(__file__).parent))

from src.grover import (
    build_grover_circuit,
    get_amplitude_evolution,
    run_grover,
)
from src.noise_model import (
    build_noisy_simulator,
    noise_fidelity_sweep,
    NOISE_PRESETS,
)
from src.benchmark import full_benchmark_sweep, print_summary_table
from src.visualizer import (
    plot_circuit,
    plot_amplitude_evolution,
    plot_probability_curve,
    plot_complexity_comparison,
    plot_noise_fidelity,
    plot_measurement_histogram,
)


# ─────────────────────────────────────────────
#  CLI Arguments
# ─────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Grover's Quantum Search Algorithm — Full Simulation Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py
  python main.py --qubits 4 --target 11
  python main.py --noise medium --shots 8192
  python main.py --benchmark --qubit-sweep 2 3 4 5 6 7
        """,
    )
    parser.add_argument("--qubits",  "-n", type=int, default=3,
                        help="Number of qubits (default: 3 → N=8 states)")
    parser.add_argument("--target",  "-t", type=int, default=5,
                        help="Target state index (default: 5)")
    parser.add_argument("--shots",   "-s", type=int, default=8192,
                        help="Measurement shots (default: 8192)")
    parser.add_argument("--noise",   "-nm", default=None,
                        choices=list(NOISE_PRESETS.keys()),
                        help="Noise preset for noisy simulation")
    parser.add_argument("--benchmark", action="store_true",
                        help="Run full classical vs quantum benchmark sweep")
    parser.add_argument("--qubit-sweep", nargs="+", type=int,
                        default=[2, 3, 4, 5, 6, 7],
                        help="Qubit sizes for benchmark (default: 2–7)")
    parser.add_argument("--no-plots", action="store_true",
                        help="Skip saving plots (text output only)")
    return parser.parse_args()


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def section(title: str) -> None:
    print()
    print("╔" + "═" * (len(title) + 4) + "╗")
    print(f"║  {title}  ║")
    print("╚" + "═" * (len(title) + 4) + "╝")


def subsection(title: str) -> None:
    print(f"\n  ── {title}")


# ─────────────────────────────────────────────
#  Main Pipeline
# ─────────────────────────────────────────────

def main():
    args = parse_args()

    n       = args.qubits
    target  = args.target
    shots   = args.shots
    N       = 2 ** n

    if target >= N:
        print(f"ERROR: target={target} is out of range for {n} qubits (max={N-1})")
        sys.exit(1)

    print()
    print("  ██████  ██████   ██████  ██    ██ ███████ ██████  ")
    print("  ██       ██   ██ ██    ██ ██    ██ ██      ██   ██ ")
    print("  ██   ███ ██████  ██    ██ ██    ██ █████   ██████  ")
    print("  ██    ██ ██   ██ ██    ██  ██  ██  ██      ██   ██ ")
    print("   ██████  ██   ██  ██████    ████   ███████ ██   ██ ")
    print()
    print("  Quantum Search Algorithm — Grover's O(√N) Implementation")
    print("  Built with Qiskit · AerSimulator · NumPy · Matplotlib")
    print()
    print(f"  Config: n={n} qubits | N={N} states | target={target} | shots={shots:,}")
    if args.noise:
        print(f"  Noise:  {args.noise} — {NOISE_PRESETS[args.noise]['description']}")
    print()

    # ── 1. Circuit Construction ──────────────────────────────────────────

    section("1 · Circuit Construction")
    circuit, k_used = build_grover_circuit(n, target)
    print(f"  Circuit depth   : {circuit.depth()}")
    print(f"  Gate count      : {circuit.count_ops()}")
    print(f"  Qubit registers : {circuit.num_qubits}")
    print(f"  Grover iters    : {k_used}")
    print()
    print(circuit.draw(output="text", fold=80))

    if not args.no_plots:
        subsection("Saving circuit diagram")
        plot_circuit(
            circuit,
            filename="1_circuit_diagram.png",
            title=f"Grover's Circuit  n={n}, k={k_used}, target=|{format(target, f'0{n}b')}⟩",
        )

    # ── 2. Amplitude Evolution ──────────────────────────────────────────

    section("2 · Statevector Amplitude Evolution")
    evolutions = get_amplitude_evolution(n, target, max_iterations=k_used * 2 + 2)

    import numpy as np
    print(f"  Simulating {len(evolutions)-1} iterations (2× optimal):")
    print(f"  {'Iter':>5}  {'P(target)':>10}  {'Max State':>10}")
    print(f"  {'─'*30}")
    for i, ev in enumerate(evolutions):
        max_state = int(np.argmax(ev))
        print(f"  {i:>5}  {ev[target]:>10.4f}  {max_state:>10} {'← TARGET' if max_state == target else ''}")

    if not args.no_plots:
        subsection("Saving amplitude evolution plot")
        plot_amplitude_evolution(evolutions, target, n, "2_amplitude_evolution.png")

        subsection("Saving probability curve")
        plot_probability_curve(evolutions, target, n, "3_probability_curve.png")

    # ── 3. Ideal Simulation ─────────────────────────────────────────────

    section("3 · Ideal Quantum Simulation (No Noise)")
    result_ideal = run_grover(n, target, shots=shots)
    print(f"  Target state    : |{result_ideal['target_bitstring']}⟩  (index {target})")
    print(f"  Shots           : {shots:,}")
    print(f"  Found count     : {result_ideal['counts'].get(result_ideal['target_bitstring'], 0):,}")
    print(f"  P(target)       : {result_ideal['target_prob']:.4f}  ({result_ideal['target_prob']*100:.1f}%)")
    print(f"  Optimal iters   : {result_ideal['optimal_k']}")
    print(f"  Used iters      : {result_ideal['iterations']}")

    if not args.no_plots:
        subsection("Saving measurement histogram")
        plot_measurement_histogram(result_ideal, "4_measurement_histogram.png")

    # ── 4. Noisy Simulation ─────────────────────────────────────────────

    if args.noise:
        section(f"4 · Noisy Simulation — Preset: '{args.noise}'")
        noisy_sim = build_noisy_simulator(preset=args.noise)
        result_noisy = run_grover(n, target, shots=shots, simulator=noisy_sim)
        degradation = result_ideal["target_prob"] - result_noisy["target_prob"]
        print(f"  Ideal P(target)  : {result_ideal['target_prob']:.4f}")
        print(f"  Noisy P(target)  : {result_noisy['target_prob']:.4f}")
        print(f"  Fidelity loss    : {degradation:.4f}  ({degradation*100:.1f} pp)")

        subsection("Running noise sweep (this may take a moment...)")
        noise_data = noise_fidelity_sweep(n, target, shots=2048)

        if not args.no_plots:
            plot_noise_fidelity(noise_data, "5_noise_fidelity.png")
    else:
        print("\n  (Skipping noise analysis — pass --noise <preset> to enable)")

    # ── 5. Benchmark ────────────────────────────────────────────────────

    section("5 · Classical vs Quantum Benchmark")

    if args.benchmark:
        print(f"  Running sweep over n = {args.qubit_sweep} ...")
        bench_results = full_benchmark_sweep(qubit_sizes=args.qubit_sweep, trials=1000)
        print_summary_table(bench_results)
    else:
        # Quick single comparison
        from src.benchmark import run_classical_benchmark
        bench = run_classical_benchmark(n, target, trials=5000)
        print(f"  n={n}, N={N}, target={target}")
        print(f"  Classical avg comparisons : {bench.classical_avg_comparisons:.1f}  (σ={bench.classical_std:.1f})")
        print(f"  Grover iterations         : {bench.quantum_iterations}")
        print(f"  Quantum speedup           : {bench.quantum_speedup:.2f}×")
        print(f"  Theoretical P(target)     : {bench.theoretical_prob:.4f}")
        print(f"\n  (Pass --benchmark for full sweep across qubit sizes)")

    if not args.no_plots:
        subsection("Saving complexity comparison chart")
        plot_complexity_comparison(filename="6_complexity_benchmark.png")

    # ── Done ─────────────────────────────────────────────────────────────

    section("Complete")
    print(f"  All outputs saved to: outputs/")
    print()
    output_files = sorted(Path("outputs").glob("*.png"))
    for f in output_files:
        print(f"    {f.name}")
    print()
    print("  Summary:")
    print(f"    Grover's k = {result_ideal['optimal_k']}  vs  Classical N/2 = {N//2}")
    print(f"    Quadratic speedup: O(N) → O(√N)")
    print(f"    P(target) achieved: {result_ideal['target_prob']*100:.1f}%")
    print()


if __name__ == "__main__":
    main()
