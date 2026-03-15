# src/__init__.py
"""
Grover's Quantum Search — Source Package
"""
from .grover import build_grover_circuit, run_grover, get_amplitude_evolution
from .noise_model import build_noise_model, build_noisy_simulator
from .benchmark import run_classical_benchmark, full_benchmark_sweep
from .visualizer import (
    plot_circuit,
    plot_amplitude_evolution,
    plot_probability_curve,
    plot_complexity_comparison,
    plot_noise_fidelity,
    plot_measurement_histogram,
)

__all__ = [
    "build_grover_circuit", "run_grover", "get_amplitude_evolution",
    "build_noise_model", "build_noisy_simulator",
    "run_classical_benchmark", "full_benchmark_sweep",
    "plot_circuit", "plot_amplitude_evolution", "plot_probability_curve",
    "plot_complexity_comparison", "plot_noise_fidelity", "plot_measurement_histogram",
]
