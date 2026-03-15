"""
noise_model.py — Quantum Noise & Decoherence Simulation
=========================================================
Simulates realistic quantum hardware noise using Qiskit Aer's noise
framework. Models gate errors, decoherence (T1/T2), and readout errors
to study how noise degrades Grover's algorithm fidelity.

Author : Quantum Search Project
"""

import numpy as np
from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    depolarizing_error,
    thermal_relaxation_error,
    ReadoutError,
)
from qiskit_aer.noise.errors import pauli_error
from qiskit.circuit.library import QFT


# ─────────────────────────────────────────────
#  Noise Model Presets
# ─────────────────────────────────────────────

NOISE_PRESETS = {
    "ideal": {
        "description": "No noise — perfect quantum computer",
        "p1": 0.0,
        "p2": 0.0,
        "t1": None,
        "t2": None,
        "p_meas": 0.0,
    },
    "low": {
        "description": "Low noise — near-term superconducting qubit (best case)",
        "p1": 0.0005,
        "p2": 0.005,
        "t1": 100e-6,   # 100 µs
        "t2": 80e-6,    # 80 µs
        "p_meas": 0.01,
    },
    "medium": {
        "description": "Medium noise — current NISQ device typical",
        "p1": 0.002,
        "p2": 0.02,
        "t1": 50e-6,    # 50 µs
        "t2": 30e-6,    # 30 µs
        "p_meas": 0.03,
    },
    "high": {
        "description": "High noise — heavily decoherent or old hardware",
        "p1": 0.01,
        "p2": 0.05,
        "t1": 10e-6,    # 10 µs
        "t2": 5e-6,     # 5 µs
        "p_meas": 0.08,
    },
}

# Approximate gate times for superconducting qubits
GATE_TIMES = {
    "u1": 0,          # virtual gate (0 ns)
    "u2": 50e-9,      # 50 ns
    "u3": 100e-9,     # 100 ns
    "cx": 300e-9,     # 300 ns (CNOT)
    "x": 50e-9,
    "h": 50e-9,
    "z": 0,
    "s": 0,
    "t": 0,
    "measure": 1e-6,  # 1 µs
}


# ─────────────────────────────────────────────
#  Build Noise Model
# ─────────────────────────────────────────────

def build_noise_model(
    preset: str = "medium",
    p1: float | None = None,
    p2: float | None = None,
    p_meas: float | None = None,
    t1: float | None = None,
    t2: float | None = None,
) -> NoiseModel:
    """
    Build a Qiskit Aer noise model with gate and readout errors.

    Supports three error channels:
      1. Depolarizing error on single-qubit gates (p1)
      2. Depolarizing error on two-qubit gates (p2)
      3. Thermal relaxation (T1/T2 decoherence)
      4. Readout / measurement error (p_meas)

    Parameters
    ----------
    preset : str
        One of 'ideal', 'low', 'medium', 'high'. Overridden by explicit params.
    p1 : float | None
        Single-qubit gate depolarizing probability (0–1).
    p2 : float | None
        Two-qubit gate depolarizing probability (0–1).
    p_meas : float | None
        Probability of bit-flip on readout.
    t1 : float | None
        Relaxation time T1 in seconds.
    t2 : float | None
        Dephasing time T2 in seconds (must satisfy T2 ≤ 2·T1).

    Returns
    -------
    NoiseModel
    """
    cfg = NOISE_PRESETS.get(preset, NOISE_PRESETS["medium"]).copy()
    if p1 is not None:    cfg["p1"] = p1
    if p2 is not None:    cfg["p2"] = p2
    if p_meas is not None: cfg["p_meas"] = p_meas
    if t1 is not None:    cfg["t1"] = t1
    if t2 is not None:    cfg["t2"] = t2

    noise_model = NoiseModel()

    # Single-qubit gate depolarizing error
    if cfg["p1"] > 0:
        err1 = depolarizing_error(cfg["p1"], 1)
        noise_model.add_all_qubit_quantum_error(
            err1, ["h", "x", "z", "s", "t", "u1", "u2", "u3"]
        )

    # Two-qubit gate depolarizing error
    if cfg["p2"] > 0:
        err2 = depolarizing_error(cfg["p2"], 2)
        noise_model.add_all_qubit_quantum_error(err2, ["cx", "cz"])

    # Thermal relaxation (T1/T2 decoherence)
    if cfg["t1"] is not None and cfg["t1"] > 0:
        t1_val = cfg["t1"]
        t2_val = min(cfg["t2"] or t1_val, 2 * t1_val)  # enforce T2 ≤ 2T1

        for gate, gate_time in GATE_TIMES.items():
            if gate_time > 0:
                thermal_err = thermal_relaxation_error(t1_val, t2_val, gate_time)
                if gate in ["cx"]:
                    noise_model.add_all_qubit_quantum_error(thermal_err.expand(thermal_err), [gate])
                else:
                    noise_model.add_all_qubit_quantum_error(thermal_err, [gate])

    # Readout / measurement error
    if cfg["p_meas"] > 0:
        p = cfg["p_meas"]
        readout_error = ReadoutError([[1 - p, p], [p, 1 - p]])
        noise_model.add_all_qubit_readout_error(readout_error)

    return noise_model


def build_noisy_simulator(preset: str = "medium", **kwargs) -> AerSimulator:
    """
    Return an AerSimulator configured with the specified noise model.

    Parameters
    ----------
    preset : str
        Noise preset name.
    **kwargs
        Passed to build_noise_model for parameter overrides.

    Returns
    -------
    AerSimulator
    """
    nm = build_noise_model(preset=preset, **kwargs)
    return AerSimulator(noise_model=nm)


# ─────────────────────────────────────────────
#  Noise Sweep — Fidelity vs Noise Level
# ─────────────────────────────────────────────

def noise_fidelity_sweep(
    n_qubits: int,
    target: int,
    noise_levels: list[float] | None = None,
    shots: int = 4096,
) -> dict:
    """
    Sweep over depolarizing error rates and measure target probability.

    Runs Grover's algorithm at each noise level to produce a fidelity
    degradation curve — showing how decoherence reduces search accuracy.

    Parameters
    ----------
    n_qubits : int
    target : int
    noise_levels : list[float] | None
        List of single-qubit gate error rates to sweep. Defaults to 10 points.
    shots : int

    Returns
    -------
    dict with keys:
        noise_levels   — list of p1 values tested
        target_probs   — measured P(target) at each noise level
        ideal_prob     — theoretical noiseless probability
        n_qubits       — n
        N              — 2^n
        target         — target index
    """
    from src.grover import run_grover

    if noise_levels is None:
        noise_levels = np.linspace(0, 0.08, 12).tolist()

    target_probs = []

    for p1 in noise_levels:
        if p1 == 0:
            sim = AerSimulator()
        else:
            nm = build_noise_model(p1=p1, p2=p1 * 5, p_meas=p1 * 2)
            sim = AerSimulator(noise_model=nm)

        result = run_grover(n_qubits, target, shots=shots, simulator=sim)
        target_probs.append(result["target_prob"])

    # Theoretical ideal probability
    N = 2 ** n_qubits
    k_opt = max(1, int(np.round(np.pi / 4 * np.sqrt(N))))
    theta = np.arcsin(1 / np.sqrt(N))
    ideal_prob = np.sin((2 * k_opt + 1) * theta) ** 2

    return {
        "noise_levels": noise_levels,
        "target_probs": target_probs,
        "ideal_prob": ideal_prob,
        "n_qubits": n_qubits,
        "N": N,
        "target": target,
    }


# ─────────────────────────────────────────────
#  Decoherence Time Study
# ─────────────────────────────────────────────

def t1_sensitivity_study(
    n_qubits: int,
    target: int,
    t1_values: list[float] | None = None,
    shots: int = 4096,
) -> dict:
    """
    Study how T1 relaxation time affects algorithm fidelity.

    Parameters
    ----------
    n_qubits : int
    target : int
    t1_values : list[float] | None
        T1 times in seconds. Defaults to log-spaced 1µs–200µs.
    shots : int

    Returns
    -------
    dict with keys:
        t1_values, target_probs, n_qubits, target
    """
    from src.grover import run_grover

    if t1_values is None:
        t1_values = np.logspace(-6, np.log10(200e-6), 12).tolist()

    target_probs = []
    for t1 in t1_values:
        t2 = min(t1, 0.8 * t1)
        nm = build_noise_model(t1=t1, t2=t2, p1=0.001, p2=0.005, p_meas=0.01)
        sim = AerSimulator(noise_model=nm)
        result = run_grover(n_qubits, target, shots=shots, simulator=sim)
        target_probs.append(result["target_prob"])

    return {
        "t1_values": t1_values,
        "target_probs": target_probs,
        "n_qubits": n_qubits,
        "target": target,
    }


if __name__ == "__main__":
    print("Noise Model Presets:")
    print("-" * 50)
    for name, cfg in NOISE_PRESETS.items():
        print(f"  [{name:8s}] {cfg['description']}")
    print()
    print("Building medium noise model...")
    nm = build_noise_model("medium")
    print(f"  Basis gates: {nm.basis_gates}")
    print(f"  Noise qubits: {nm.noise_qubits}")
    print("Done.")
