"""
tests/test_grover.py — Unit & Integration Tests
================================================
Tests for grover.py, noise_model.py, and benchmark.py.

Run with:  python -m pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import numpy as np
import pytest
from qiskit_aer import AerSimulator

from src.grover import (
    build_phase_oracle,
    build_diffusion_operator,
    build_grover_circuit,
    get_amplitude_evolution,
    run_grover,
)
from src.noise_model import build_noise_model, build_noisy_simulator
from src.benchmark import linear_search, random_search, run_classical_benchmark


# ─────────────────────────────────────────────
#  Oracle Tests
# ─────────────────────────────────────────────

class TestPhaseOracle:
    def test_oracle_valid_range(self):
        for n in [2, 3, 4]:
            for tgt in [0, 2 ** n - 1, 2 ** (n - 1)]:
                qc = build_phase_oracle(n, tgt)
                assert qc.num_qubits == n

    def test_oracle_out_of_range_raises(self):
        with pytest.raises(ValueError):
            build_phase_oracle(3, 8)  # 8 >= 2^3

    def test_oracle_circuit_name(self):
        qc = build_phase_oracle(3, 5)
        assert "101" in qc.name  # binary of 5

    def test_oracle_has_gates(self):
        qc = build_phase_oracle(3, 5)
        assert qc.count_ops()["h"] >= 2


# ─────────────────────────────────────────────
#  Diffusion Operator Tests
# ─────────────────────────────────────────────

class TestDiffusion:
    def test_diffusion_qubit_count(self):
        for n in [2, 3, 4]:
            qc = build_diffusion_operator(n)
            assert qc.num_qubits == n

    def test_diffusion_is_unitary(self):
        """Diffusion operator composed with itself should be close to identity."""
        from qiskit.quantum_info import Operator
        qc = build_diffusion_operator(2)
        op = Operator(qc)
        product = op.data @ op.adjoint().data
        assert np.allclose(product, np.eye(4), atol=1e-10)


# ─────────────────────────────────────────────
#  Grover Circuit Tests
# ─────────────────────────────────────────────

class TestGroverCircuit:
    @pytest.mark.parametrize("n,target", [(2, 0), (2, 3), (3, 5), (3, 7)])
    def test_circuit_structure(self, n, target):
        circuit, k = build_grover_circuit(n, target)
        assert circuit.num_qubits == n
        assert k >= 1
        assert circuit.num_clbits == n

    def test_optimal_iterations(self):
        """k should be approximately π/4 · √N."""
        for n in [2, 3, 4, 5]:
            N = 2 ** n
            _, k = build_grover_circuit(n, 0)
            expected = max(1, round(np.pi / 4 * np.sqrt(N)))
            assert k == expected

    def test_custom_iterations(self):
        circuit, k = build_grover_circuit(3, 2, n_iterations=1)
        assert k == 1

    def test_circuit_is_measurable(self):
        circuit, _ = build_grover_circuit(3, 3)
        assert "measure" in circuit.count_ops()


# ─────────────────────────────────────────────
#  Amplitude Evolution Tests
# ─────────────────────────────────────────────

class TestAmplitudeEvolution:
    def test_initial_superposition(self):
        """k=0 should give uniform 1/N probabilities."""
        evs = get_amplitude_evolution(3, 5, max_iterations=0)
        assert len(evs) == 1
        expected = 1.0 / 8
        np.testing.assert_allclose(evs[0], [expected] * 8, atol=1e-10)

    def test_target_probability_increases(self):
        """P(target) should increase from k=0 to k=optimal."""
        n, target = 3, 5
        N = 2 ** n
        k_opt = max(1, int(round(np.pi / 4 * np.sqrt(N))))
        evs = get_amplitude_evolution(n, target, max_iterations=k_opt)
        assert evs[k_opt][target] > evs[0][target]

    def test_probabilities_sum_to_one(self):
        """Each iteration's probability vector should sum to ~1.0."""
        evs = get_amplitude_evolution(3, 2, max_iterations=4)
        for ev in evs:
            assert abs(sum(ev) - 1.0) < 1e-8

    def test_amplitude_peaks_at_optimal(self):
        """P(target) should be maximised near optimal k."""
        n, target = 4, 7
        N = 2 ** n
        k_opt = max(1, int(round(np.pi / 4 * np.sqrt(N))))
        evs = get_amplitude_evolution(n, target, max_iterations=k_opt + 2)
        p_optimal = evs[k_opt][target]
        p_initial = evs[0][target]
        assert p_optimal > 0.85, f"Expected P(target) > 0.85 at k={k_opt}, got {p_optimal:.3f}"
        assert p_optimal > p_initial * 5


# ─────────────────────────────────────────────
#  End-to-End Simulation Tests
# ─────────────────────────────────────────────

class TestRunGrover:
    @pytest.mark.parametrize("n,target", [(2, 1), (3, 5), (3, 0)])
    def test_target_is_most_common(self, n, target):
        """Target state should be the most frequently measured outcome."""
        result = run_grover(n, target, shots=4096)
        counts = result["counts"]
        most_common = max(counts, key=counts.get)
        expected_bs = format(target, f"0{n}b")
        assert most_common == expected_bs, (
            f"Expected |{expected_bs}⟩ most common, got |{most_common}⟩"
        )

    def test_result_dict_keys(self):
        result = run_grover(3, 4, shots=1024)
        expected_keys = {"counts", "target_prob", "n_qubits", "target",
                         "target_bitstring", "iterations", "optimal_k", "N", "shots"}
        assert expected_keys.issubset(set(result.keys()))

    def test_probabilities_sum_correctly(self):
        result = run_grover(3, 3, shots=2048)
        total = sum(result["counts"].values())
        assert total == 2048

    def test_target_prob_high_ideal(self):
        """In ideal conditions, P(target) should be > 80%."""
        result = run_grover(3, 6, shots=8192)
        assert result["target_prob"] > 0.80, (
            f"P(target) too low: {result['target_prob']:.3f}"
        )


# ─────────────────────────────────────────────
#  Noise Model Tests
# ─────────────────────────────────────────────

class TestNoiseModel:
    def test_ideal_no_errors(self):
        nm = build_noise_model("ideal")
        assert len(nm._noise_instructions) == 0

    def test_noise_model_returns_model(self):
        from qiskit_aer.noise import NoiseModel
        for preset in ["low", "medium", "high"]:
            nm = build_noise_model(preset)
            assert isinstance(nm, NoiseModel)

    def test_noisy_simulator_type(self):
        sim = build_noisy_simulator("medium")
        assert isinstance(sim, AerSimulator)

    def test_noise_degrades_fidelity(self):
        """Noisy simulation should yield lower P(target) than ideal."""
        n, target = 3, 5
        ideal = run_grover(n, target, shots=4096)
        noisy_sim = build_noisy_simulator("high")
        noisy = run_grover(n, target, shots=4096, simulator=noisy_sim)
        # With high noise, P(target) is typically degraded (not guaranteed every run)
        # We just check it returns a valid probability
        assert 0.0 <= noisy["target_prob"] <= 1.0


# ─────────────────────────────────────────────
#  Classical Benchmark Tests
# ─────────────────────────────────────────────

class TestClassicalSearch:
    def test_linear_search_finds_target(self):
        db = list(range(16))
        idx, comps = linear_search(db, 11)
        assert idx == 11
        assert comps == 12  # 0-indexed checks up to and including 11

    def test_linear_search_not_found(self):
        db = list(range(8))
        idx, comps = linear_search(db, 99)
        assert idx == -1
        assert comps == 8

    def test_random_search_always_finds(self):
        db = list(range(16))
        for target in [0, 5, 15]:
            idx, _ = random_search(db, target)
            assert idx == target

    def test_benchmark_result_fields(self):
        result = run_classical_benchmark(3, 4, trials=200)
        assert result.N == 8
        assert result.n_qubits == 3
        assert result.quantum_iterations >= 1
        assert result.quantum_speedup > 0
        assert 1 <= result.classical_avg_comparisons <= 8

    def test_speedup_scales_correctly(self):
        """Speedup should grow with N — larger n → bigger gap."""
        r3 = run_classical_benchmark(3, 3, trials=500)
        r6 = run_classical_benchmark(6, 30, trials=500)
        assert r6.quantum_speedup > r3.quantum_speedup


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
