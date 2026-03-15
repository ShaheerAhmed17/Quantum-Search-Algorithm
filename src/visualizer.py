"""
visualizer.py — Circuit Diagrams & Probability Visualizations
=============================================================
Generates publication-quality figures for Grover's algorithm analysis:
  - Quantum circuit diagrams
  - Probability amplitude evolution across iterations
  - Classical vs quantum benchmark comparison
  - Noise fidelity degradation curves
  - Bloch sphere / state evolution heatmaps

Author : Quantum Search Project
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from qiskit.visualization import circuit_drawer
from pathlib import Path

# ─── Style ───────────────────────────────────────────────────────────────────

DARK_BG  = "#0a1628"
SURFACE  = "#0f2040"
CARD     = "#162a4a"
CYAN     = "#00c8ff"
GREEN    = "#00ff9d"
AMBER    = "#fbbf24"
PURPLE   = "#a78bfa"
RED      = "#f87171"
MUTED    = "#6b93b0"
DIM      = "#2a4060"

def _apply_dark_style():
    """Apply consistent dark quantum aesthetic to all matplotlib figures."""
    plt.rcParams.update({
        "figure.facecolor":  DARK_BG,
        "axes.facecolor":    SURFACE,
        "axes.edgecolor":    DIM,
        "axes.labelcolor":   MUTED,
        "axes.titlecolor":   "#e2f4ff",
        "text.color":        "#e2f4ff",
        "xtick.color":       MUTED,
        "ytick.color":       MUTED,
        "grid.color":        DIM,
        "grid.linewidth":    0.5,
        "grid.linestyle":    "--",
        "legend.facecolor":  CARD,
        "legend.edgecolor":  DIM,
        "legend.labelcolor": "#e2f4ff",
        "font.family":       "monospace",
        "axes.spines.top":   False,
        "axes.spines.right": False,
    })

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


# ─────────────────────────────────────────────
#  1. Circuit Diagram
# ─────────────────────────────────────────────

def plot_circuit(circuit, filename: str = "circuit_diagram.png", title: str = "") -> Path:
    """
    Render a Qiskit QuantumCircuit to a styled image.

    Parameters
    ----------
    circuit : QuantumCircuit
    filename : str
    title : str

    Returns
    -------
    Path to saved image.
    """
    outpath = OUTPUT_DIR / filename

    fig = circuit_drawer(
        circuit,
        output="mpl",
        style={
            "name": "bw",
            "dpi": 150,
            "margin": [1.0, 0.1, 0.1, 0.3],
            "plotbarrier": True,
            "compress": True,
            "backgroundcolor": "#0a1628",
            "linecolor": "#00c8ff",
            "textcolor": "#e2f4ff",
            "gatetextcolor": "#e2f4ff",
            "subtextcolor": "#6b93b0",
            "creglinecolor": "#fbbf24",
            "gatefacecolor": "#162a4a",
            "barrierfacecolor": "#2a4060",
            "showindex": False,
        },
        fold=30,
    )

    if title:
        fig.suptitle(title, color="#00c8ff", fontsize=12, fontfamily="monospace", y=1.01)

    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [circuit]  Saved → {outpath}")
    return outpath


# ─────────────────────────────────────────────
#  2. Amplitude Evolution
# ─────────────────────────────────────────────

def plot_amplitude_evolution(
    evolutions: list[np.ndarray],
    target: int,
    n_qubits: int,
    filename: str = "amplitude_evolution.png",
) -> Path:
    """
    Animated grid showing probability amplitude at each Grover iteration.

    Creates a multi-panel figure where each panel shows the full probability
    distribution |ψ|² after k oracle+diffusion applications.

    Parameters
    ----------
    evolutions : list[np.ndarray]
        Probability arrays from get_amplitude_evolution().
    target : int
        Index of the marked state.
    n_qubits : int
    filename : str

    Returns
    -------
    Path
    """
    _apply_dark_style()
    N = 2 ** n_qubits
    k_total = len(evolutions) - 1
    optimal_k = max(1, int(np.round(np.pi / 4 * np.sqrt(N))))

    n_panels = min(len(evolutions), 8)
    indices = np.round(np.linspace(0, len(evolutions) - 1, n_panels)).astype(int)

    cols = min(4, n_panels)
    rows = (n_panels + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.5, rows * 3.0))
    fig.patch.set_facecolor(DARK_BG)
    axes = np.array(axes).flatten()

    state_labels = [format(i, f"0{n_qubits}b") for i in range(N)]
    bar_colors_default = [CYAN] * N
    bar_colors_target = [GREEN if i == target else CYAN for i in range(N)]

    for panel_idx, ev_idx in enumerate(indices):
        ax = axes[panel_idx]
        probs = evolutions[ev_idx]
        colors = bar_colors_target if ev_idx > 0 else bar_colors_default

        bars = ax.bar(range(N), probs, color=colors, alpha=0.85, width=0.7, linewidth=0)
        bars[target].set_color(GREEN)
        bars[target].set_alpha(1.0)

        ax.axhline(1 / N, color=MUTED, linewidth=0.8, linestyle="--", alpha=0.5, label="1/N")
        ax.set_ylim(0, max(1.05, max(probs) * 1.1))
        ax.set_facecolor(SURFACE)
        ax.set_xlabel("State |x⟩", fontsize=8, color=MUTED)
        ax.set_ylabel("Probability", fontsize=8, color=MUTED)

        if N <= 8:
            ax.set_xticks(range(N))
            ax.set_xticklabels(state_labels, fontsize=7, rotation=45)
        else:
            ax.set_xticks([0, N // 4, N // 2, 3 * N // 4, N - 1])

        flag = " ★ OPTIMAL" if ev_idx == optimal_k else ""
        label = f"k = {ev_idx}{flag}" if ev_idx > 0 else "k = 0  (init)"
        ax.set_title(label, fontsize=9, color="#e2f4ff", pad=6)

        p_tgt = probs[target]
        ax.text(
            target, p_tgt + 0.01,
            f"{p_tgt:.2f}",
            ha="center", va="bottom", fontsize=8, color=GREEN, fontweight="bold",
        )

        for spine in ax.spines.values():
            spine.set_edgecolor(DIM)
        ax.tick_params(colors=MUTED, labelsize=7)
        ax.grid(axis="y", alpha=0.3)

    # Hide unused panels
    for idx in range(n_panels, len(axes)):
        axes[idx].set_visible(False)

    target_patch = mpatches.Patch(color=GREEN, label=f"Target |{format(target, f'0{n_qubits}b')}⟩")
    other_patch  = mpatches.Patch(color=CYAN, label="Other states")
    uniform_line = plt.Line2D([0], [0], color=MUTED, linestyle="--", label="Uniform 1/N")
    fig.legend(handles=[target_patch, other_patch, uniform_line],
               loc="lower center", ncol=3, fontsize=9, framealpha=0.3,
               bbox_to_anchor=(0.5, -0.04))

    fig.suptitle(
        f"Grover's Algorithm — Amplitude Evolution  (n={n_qubits}, N={N}, target={target})",
        fontsize=12, color=CYAN, y=1.01,
    )
    plt.tight_layout()
    outpath = OUTPUT_DIR / filename
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [amplitude] Saved → {outpath}")
    return outpath


# ─────────────────────────────────────────────
#  3. Target Probability Curve
# ─────────────────────────────────────────────

def plot_probability_curve(
    evolutions: list[np.ndarray],
    target: int,
    n_qubits: int,
    filename: str = "probability_curve.png",
) -> Path:
    """
    Line plot of P(target) vs Grover iteration number.

    Shows the characteristic sinusoidal rise-and-fall of amplitude
    amplification, with the optimal stopping point marked.

    Parameters
    ----------
    evolutions : list[np.ndarray]
    target : int
    n_qubits : int
    filename : str

    Returns
    -------
    Path
    """
    _apply_dark_style()
    N = 2 ** n_qubits
    optimal_k = max(1, int(np.round(np.pi / 4 * np.sqrt(N))))

    iters = list(range(len(evolutions)))
    probs = [ev[target] for ev in evolutions]

    # Theoretical curve
    theta = np.arcsin(1 / np.sqrt(N))
    k_fine = np.linspace(0, len(evolutions) - 1, 500)
    theory = np.sin((2 * k_fine + 1) * theta) ** 2

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(SURFACE)

    ax.plot(k_fine, theory, color=CYAN, linewidth=1.5, alpha=0.5, linestyle="--", label="Theory sin²((2k+1)θ)")
    ax.plot(iters, probs, color=GREEN, linewidth=2.5, marker="o",
            markersize=7, markerfacecolor=DARK_BG, markeredgecolor=GREEN,
            markeredgewidth=2, label="Simulated P(target)", zorder=5)

    ax.axvline(optimal_k, color=AMBER, linewidth=1.5, linestyle=":", alpha=0.8,
               label=f"Optimal k = {optimal_k}")
    ax.axhline(1 / N, color=MUTED, linewidth=1, linestyle="--", alpha=0.5,
               label=f"Uniform 1/N = {1/N:.3f}")

    # Shade optimal iteration
    ax.fill_betweenx([0, 1], optimal_k - 0.3, optimal_k + 0.3,
                     alpha=0.1, color=AMBER)
    ax.annotate(
        f"P={probs[optimal_k]:.3f}",
        xy=(optimal_k, probs[optimal_k]),
        xytext=(optimal_k + 0.5, probs[optimal_k] - 0.08),
        color=AMBER, fontsize=9,
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.2),
    )

    ax.set_xlabel("Grover Iterations (k)", fontsize=10)
    ax.set_ylabel("P(target state)", fontsize=10)
    ax.set_title(
        f"Amplitude Amplification  |  n={n_qubits} qubits, N={N} states, target={target}",
        fontsize=11, color="#e2f4ff", pad=10,
    )
    ax.set_xlim(-0.2, len(evolutions) - 0.8)
    ax.set_ylim(-0.02, 1.05)
    ax.set_xticks(iters)
    ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(alpha=0.25)

    for spine in ax.spines.values():
        spine.set_edgecolor(DIM)

    plt.tight_layout()
    outpath = OUTPUT_DIR / filename
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [prob curve] Saved → {outpath}")
    return outpath


# ─────────────────────────────────────────────
#  4. Complexity Benchmark
# ─────────────────────────────────────────────

def plot_complexity_comparison(
    qubit_range: range | None = None,
    filename: str = "complexity_benchmark.png",
) -> Path:
    """
    Log-scale comparison of O(√N) quantum vs O(N) classical complexity.

    Plots:
      - Grover's optimal iterations k ≈ π/4·√N
      - Classical expected comparisons N/2
      - Speedup ratio at each point

    Parameters
    ----------
    qubit_range : range | None
        Qubit sizes to plot. Defaults to 2–20.
    filename : str

    Returns
    -------
    Path
    """
    _apply_dark_style()

    qubit_range = qubit_range or range(2, 21)
    ns = list(qubit_range)
    Ns = [2 ** n for n in ns]
    classical = [N / 2 for N in Ns]
    quantum = [max(1, int(np.round(np.pi / 4 * np.sqrt(N)))) for N in Ns]
    speedup = [c / q for c, q in zip(classical, quantum)]

    fig = plt.figure(figsize=(12, 5))
    fig.patch.set_facecolor(DARK_BG)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    # Left: complexity curves
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor(SURFACE)
    ax1.semilogy(ns, classical, color=AMBER, linewidth=2.5, marker="s",
                 markersize=5, label="Classical O(N) — N/2 comparisons")
    ax1.semilogy(ns, quantum, color=GREEN, linewidth=2.5, marker="o",
                 markersize=5, label="Grover O(√N) — π/4·√N iterations")
    ax1.fill_between(ns, quantum, classical, alpha=0.07, color=GREEN)
    ax1.set_xlabel("Number of Qubits (n)", fontsize=10)
    ax1.set_ylabel("Operations (log scale)", fontsize=10)
    ax1.set_title("Complexity: Quantum vs Classical", fontsize=11, color="#e2f4ff")
    ax1.legend(fontsize=9, framealpha=0.3)
    ax1.grid(alpha=0.25)
    ax1.set_xticks(ns[::2])
    for spine in ax1.spines.values():
        spine.set_edgecolor(DIM)

    # Right: speedup
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor(SURFACE)
    ax2.semilogy(ns, speedup, color=PURPLE, linewidth=2.5, marker="D",
                 markersize=5, label="Speedup N/(2·⌊π/4·√N⌋)")
    ax2.fill_between(ns, 1, speedup, alpha=0.1, color=PURPLE)
    ax2.axhline(1, color=MUTED, linewidth=1, linestyle="--", alpha=0.5, label="No speedup baseline")

    # Annotate a few key points
    for anno_n in [4, 8, 12, 16, 20]:
        if anno_n in ns:
            idx = ns.index(anno_n)
            ax2.annotate(
                f"{speedup[idx]:.0f}×",
                xy=(anno_n, speedup[idx]),
                xytext=(anno_n + 0.3, speedup[idx] * 1.8),
                fontsize=8, color=PURPLE,
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.8),
            )

    ax2.set_xlabel("Number of Qubits (n)", fontsize=10)
    ax2.set_ylabel("Speedup Factor (log scale)", fontsize=10)
    ax2.set_title("Quantum Speedup Ratio", fontsize=11, color="#e2f4ff")
    ax2.legend(fontsize=9, framealpha=0.3)
    ax2.grid(alpha=0.25)
    ax2.set_xticks(ns[::2])
    for spine in ax2.spines.values():
        spine.set_edgecolor(DIM)

    plt.suptitle("Grover's Algorithm — Complexity Analysis", fontsize=13, color=CYAN, y=1.01)
    outpath = OUTPUT_DIR / filename
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [benchmark] Saved → {outpath}")
    return outpath


# ─────────────────────────────────────────────
#  5. Noise Fidelity Plot
# ─────────────────────────────────────────────

def plot_noise_fidelity(
    noise_data: dict,
    filename: str = "noise_fidelity.png",
) -> Path:
    """
    Plot target probability vs noise level from a noise sweep.

    Parameters
    ----------
    noise_data : dict
        Output of noise_model.noise_fidelity_sweep().
    filename : str

    Returns
    -------
    Path
    """
    _apply_dark_style()
    noise_levels = [x * 100 for x in noise_data["noise_levels"]]  # → %
    probs = noise_data["target_probs"]
    ideal = noise_data["ideal_prob"]
    N = noise_data["N"]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(SURFACE)

    ax.fill_between(noise_levels, probs, 1 / N, alpha=0.12, color=CYAN)
    ax.plot(noise_levels, probs, color=CYAN, linewidth=2.5, marker="o",
            markersize=7, markerfacecolor=DARK_BG, markeredgecolor=CYAN,
            markeredgewidth=2, label="Noisy simulation", zorder=5)
    ax.axhline(ideal, color=GREEN, linewidth=1.5, linestyle="--",
               label=f"Ideal (noiseless) = {ideal:.3f}")
    ax.axhline(1 / N, color=MUTED, linewidth=1, linestyle=":",
               label=f"Random guess 1/N = {1/N:.3f}")

    # Shade NISQ regime
    ax.axvspan(0, 2, alpha=0.05, color=GREEN, label="NISQ regime (<2% error)")
    ax.axvspan(2, 5, alpha=0.05, color=AMBER)
    ax.axvspan(5, max(noise_levels), alpha=0.05, color=RED)

    ax.set_xlabel("Depolarizing Error Rate (%)", fontsize=10)
    ax.set_ylabel("P(target state measured)", fontsize=10)
    ax.set_title(
        f"Noise Fidelity Analysis  |  n={noise_data['n_qubits']}, N={N}",
        fontsize=11, color="#e2f4ff", pad=10,
    )
    ax.set_ylim(0, 1.05)
    ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(alpha=0.25)
    for spine in ax.spines.values():
        spine.set_edgecolor(DIM)

    plt.tight_layout()
    outpath = OUTPUT_DIR / filename
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [noise]     Saved → {outpath}")
    return outpath


# ─────────────────────────────────────────────
#  6. Measurement Histogram
# ─────────────────────────────────────────────

def plot_measurement_histogram(
    result: dict,
    filename: str = "measurement_histogram.png",
) -> Path:
    """
    Bar chart of raw measurement counts from a Grover run.

    Parameters
    ----------
    result : dict
        Output of grover.run_grover().
    filename : str

    Returns
    -------
    Path
    """
    _apply_dark_style()
    counts = result["counts"]
    target_bs = result["target_bitstring"]
    n = result["n_qubits"]
    N = result["N"]

    # Expand to show all states (including zero counts)
    all_states = [format(i, f"0{n}b") for i in range(N)]
    all_counts = [counts.get(s, 0) for s in all_states]
    colors = [GREEN if s == target_bs else CYAN for s in all_states]
    alphas = [1.0 if s == target_bs else 0.6 for s in all_states]

    fig, ax = plt.subplots(figsize=(max(7, N * 0.55), 4.5))
    fig.patch.set_facecolor(DARK_BG)
    ax.set_facecolor(SURFACE)

    bars = ax.bar(all_states, all_counts, color=colors, alpha=0.85, width=0.7, linewidth=0)
    for bar, alpha in zip(bars, alphas):
        bar.set_alpha(alpha)

    ax.axhline(result["shots"] / N, color=MUTED, linewidth=1, linestyle="--",
               alpha=0.6, label=f"Uniform baseline ({result['shots']//N} shots)")

    target_bar = bars[all_states.index(target_bs)]
    target_count = all_counts[all_states.index(target_bs)]
    ax.annotate(
        f"|{target_bs}⟩\n{target_count} shots\n({result['target_prob']:.1%})",
        xy=(target_bs, target_count),
        xytext=(target_bs, target_count + result["shots"] * 0.03),
        ha="center", fontsize=9, color=GREEN,
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1),
    )

    ax.set_xlabel("Measured State |x⟩", fontsize=10)
    ax.set_ylabel("Counts", fontsize=10)
    ax.set_title(
        f"Measurement Results  |  k={result['iterations']} iterations, {result['shots']} shots",
        fontsize=11, color="#e2f4ff", pad=10,
    )
    ax.tick_params(axis="x", rotation=45, labelsize=8)
    ax.legend(fontsize=9, framealpha=0.3)
    ax.grid(axis="y", alpha=0.25)
    for spine in ax.spines.values():
        spine.set_edgecolor(DIM)

    plt.tight_layout()
    outpath = OUTPUT_DIR / filename
    fig.savefig(outpath, dpi=150, bbox_inches="tight", facecolor=DARK_BG)
    plt.close(fig)
    print(f"  [histogram] Saved → {outpath}")
    return outpath


if __name__ == "__main__":
    print("Visualizer module loaded. Run main.py to generate all plots.")
