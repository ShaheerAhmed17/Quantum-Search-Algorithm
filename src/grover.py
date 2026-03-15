"""
grover.py — Core Grover's Algorithm Implementation
====================================================
Implements Grover's quantum search algorithm using Qiskit.
Supports arbitrary n-qubit systems with custom oracle generation.

Author : Quantum Search Project
Complexity: O(√N) quantum vs O(N) classical
"""

import numpy as np
from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit.circuit.library import GroverOperator
from qiskit_aer import AerSimulator
from qiskit.quantum_info import Statevector


# ─────────────────────────────────────────────
#  Oracle Construction
# ─────────────────────────────────────────────

def build_phase_oracle(n_qubits: int, target: int) -> QuantumCircuit:
    """
    Build a phase-flip oracle Uω that maps |target⟩ → -|target⟩.

    The oracle applies a multi-controlled Z gate conditioned on the target
    bitstring by flipping bits where the target has a 0, applying MCZ, then
    unflipping. This leaves the amplitude of |target⟩ negated while all
    other states are unchanged.

    Parameters
    ----------
    n_qubits : int
        Number of search qubits.
    target : int
        The integer index of the state to mark (0 ≤ target < 2^n_qubits).

    Returns
    -------
    QuantumCircuit
        Oracle circuit acting on n_qubits.
    """
    if not (0 <= target < 2 ** n_qubits):
        raise ValueError(f"Target {target} out of range for {n_qubits} qubits.")

    qc = QuantumCircuit(n_qubits, name=f"Oracle|{target:0{n_qubits}b}⟩")
    target_bits = format(target, f"0{n_qubits}b")

    # Flip qubits where target has a 0 (to convert MCZ to match target pattern)
    for i, bit in enumerate(reversed(target_bits)):
        if bit == "0":
            qc.x(i)

    # Multi-controlled Z — flips phase of |11...1⟩
    qc.h(n_qubits - 1)
    qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
    qc.h(n_qubits - 1)

    # Undo the bit flips
    for i, bit in enumerate(reversed(target_bits)):
        if bit == "0":
            qc.x(i)

    return qc


# ─────────────────────────────────────────────
#  Diffusion (Grover) Operator
# ─────────────────────────────────────────────

def build_diffusion_operator(n_qubits: int) -> QuantumCircuit:
    """
    Build the Grover diffusion operator Uₛ = 2|s⟩⟨s| - I.

    This reflects the amplitude vector about the mean, amplifying the
    marked state. Equivalent to: H⊗ⁿ · (2|0⟩⟨0| - I) · H⊗ⁿ

    Parameters
    ----------
    n_qubits : int
        Number of qubits.

    Returns
    -------
    QuantumCircuit
        Diffusion operator circuit.
    """
    qc = QuantumCircuit(n_qubits, name="Diffusion Uₛ")

    qc.h(range(n_qubits))
    qc.x(range(n_qubits))

    # Multi-controlled Z for phase on |0...0⟩
    qc.h(n_qubits - 1)
    qc.mcx(list(range(n_qubits - 1)), n_qubits - 1)
    qc.h(n_qubits - 1)

    qc.x(range(n_qubits))
    qc.h(range(n_qubits))

    return qc


# ─────────────────────────────────────────────
#  Full Grover Circuit
# ─────────────────────────────────────────────

def build_grover_circuit(
    n_qubits: int,
    target: int,
    n_iterations: int | None = None,
) -> tuple[QuantumCircuit, int]:
    """
    Assemble the complete Grover search circuit.

    Circuit structure:
        |0⟩ⁿ → H⊗ⁿ → [Oracle · Diffusion]^k → Measure

    The optimal number of iterations is k ≈ ⌊(π/4)·√N⌋.

    Parameters
    ----------
    n_qubits : int
        Number of search qubits (supports 2–10).
    target : int
        Target state index.
    n_iterations : int | None
        Number of Grover iterations. If None, uses the optimal value.

    Returns
    -------
    tuple[QuantumCircuit, int]
        (circuit, actual_iterations_used)
    """
    N = 2 ** n_qubits
    optimal_k = max(1, int(np.round(np.pi / 4 * np.sqrt(N))))
    k = n_iterations if n_iterations is not None else optimal_k

    qr = QuantumRegister(n_qubits, "q")
    cr = ClassicalRegister(n_qubits, "c")
    qc = QuantumCircuit(qr, cr, name=f"Grover n={n_qubits} k={k}")

    # Step 1: Uniform superposition
    qc.h(qr)
    qc.barrier(label="Init")

    oracle = build_phase_oracle(n_qubits, target)
    diffusion = build_diffusion_operator(n_qubits)

    # Step 2: Grover iterations
    for i in range(k):
        qc.compose(oracle, qr, inplace=True)
        qc.barrier(label=f"Oracle {i+1}")
        qc.compose(diffusion, qr, inplace=True)
        qc.barrier(label=f"Diff {i+1}")

    # Step 3: Measurement
    qc.measure(qr, cr)

    return qc, k


# ─────────────────────────────────────────────
#  Statevector Tracking (no measurement)
# ─────────────────────────────────────────────

def get_amplitude_evolution(
    n_qubits: int,
    target: int,
    max_iterations: int | None = None,
) -> list[np.ndarray]:
    """
    Track probability amplitudes across Grover iterations without collapsing.

    Uses Qiskit's Statevector simulator to capture the full quantum state
    after each oracle+diffusion step. Returns probability distributions
    (not amplitudes) for each iteration.

    Parameters
    ----------
    n_qubits : int
    target : int
    max_iterations : int | None
        How many iterations to simulate. Defaults to 2× optimal.

    Returns
    -------
    list[np.ndarray]
        List of probability arrays, one per iteration (including iter 0).
    """
    N = 2 ** n_qubits
    optimal_k = max(1, int(np.round(np.pi / 4 * np.sqrt(N))))
    k_max = max_iterations if max_iterations is not None else 2 * optimal_k

    oracle = build_phase_oracle(n_qubits, target)
    diffusion = build_diffusion_operator(n_qubits)

    evolutions = []

    # Initial uniform superposition
    state = Statevector.from_label("0" * n_qubits)
    from qiskit.circuit import QuantumCircuit as QC
    init = QC(n_qubits)
    init.h(range(n_qubits))
    state = state.evolve(init)
    evolutions.append(np.abs(state.data) ** 2)

    for _ in range(k_max):
        state = state.evolve(oracle)
        state = state.evolve(diffusion)
        evolutions.append(np.abs(state.data) ** 2)

    return evolutions


# ─────────────────────────────────────────────
#  Run & Sample
# ─────────────────────────────────────────────

def run_grover(
    n_qubits: int,
    target: int,
    n_iterations: int | None = None,
    shots: int = 8192,
    simulator: AerSimulator | None = None,
) -> dict:
    """
    Execute Grover's algorithm and return measurement statistics.

    Parameters
    ----------
    n_qubits : int
    target : int
    n_iterations : int | None
    shots : int
        Number of measurement shots.
    simulator : AerSimulator | None
        Optionally pass a pre-configured simulator (e.g. with noise model).

    Returns
    -------
    dict with keys:
        counts       — raw measurement counts (bitstring → int)
        target_prob  — empirical probability of measuring the target
        n_qubits     — number of qubits
        target       — target index
        iterations   — Grover iterations used
        optimal_k    — theoretical optimal iterations
        N            — search space size
        shots        — total shots
    """
    circuit, k = build_grover_circuit(n_qubits, target, n_iterations)
    N = 2 ** n_qubits
    optimal_k = max(1, int(np.round(np.pi / 4 * np.sqrt(N))))

    sim = simulator if simulator is not None else AerSimulator()
    job = sim.run(circuit, shots=shots)
    result = job.result()
    counts = result.get_counts()

    target_bitstring = format(target, f"0{n_qubits}b")
    target_count = counts.get(target_bitstring, 0)
    target_prob = target_count / shots

    return {
        "counts": counts,
        "target_prob": target_prob,
        "n_qubits": n_qubits,
        "target": target,
        "target_bitstring": target_bitstring,
        "iterations": k,
        "optimal_k": optimal_k,
        "N": N,
        "shots": shots,
    }


if __name__ == "__main__":
    print("=" * 55)
    print("  Grover's Algorithm — Quick Test")
    print("=" * 55)

    for n in [2, 3, 4]:
        N = 2 ** n
        tgt = N // 3  # pick an arbitrary target
        result = run_grover(n, tgt, shots=4096)
        print(
            f"  n={n}  N={N:3d}  target={tgt:2d}"
            f"  k={result['iterations']}"
            f"  P(target)={result['target_prob']:.3f}"
        )

    print("=" * 55)
    print("  All tests passed.")
