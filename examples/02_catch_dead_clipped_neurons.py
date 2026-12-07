"""Example 2: Catching silently dead/clipped neurons & rank collapse in a feed-forward layer.

Demonstrates why scalar loss curves miss internal signal death, and how BugScope's read-only
instruments (`audit_threshold_clipping`, `analyze_operator_spectrum`) catch it immediately:
  - Broken layer: hard excess-threshold clipping kills >65% of active neurons and collapses rank.
  - Fixed layer : smooth soft compression keeps 0% dead neurons and preserves spectral rank.

Pure NumPy (zero PyTorch dependency required).

Run:
    python examples/02_catch_dead_clipped_neurons.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from bugscope import analyze_operator_spectrum, audit_threshold_clipping  # noqa: E402


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    fig_dir = repo_root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)
    n_samples, n_neurons = 256, 64

    # Structured multi-component neural pre-activations (like a hidden layer receiving diverse inputs)
    latent = rng.standard_normal((n_samples, 12))
    proj = rng.standard_normal((12, n_neurons)) / np.sqrt(12.0)
    pre_act = np.abs(latent @ proj) + 0.15 * np.abs(rng.standard_normal((n_samples, n_neurons)))

    # 1. Broken layer: overly aggressive hard threshold / bias subtraction kills most active units
    running_mean = pre_act.mean(axis=0, keepdims=True)
    post_broken = np.maximum(0.0, pre_act - 1.15 * running_mean)

    # 2. Fixed layer: smooth divisive soft compression (bounded in [0, 1), exact 0 on silence)
    post_fixed = np.tanh(pre_act / (1.0 + running_mean))

    clip_broken = audit_threshold_clipping(pre_act, post_broken)
    clip_fixed = audit_threshold_clipping(pre_act, post_fixed)
    spec_broken = analyze_operator_spectrum(post_broken, center=True)
    spec_fixed = analyze_operator_spectrum(post_fixed, center=True)

    print("=== BugScope Layer Audit: Broken (Hard-Clipped) vs Fixed (Soft-Compressed) ===")
    print(
        f"Broken -> active clipped: {clip_broken['mean_frac_active_clipped']*100:.1f}% | "
        f"power retained: {clip_broken['power_retained_ratio']*100:.1f}% | "
        f"rank90: {spec_broken['rank90']} | top1 energy: {spec_broken['top1_energy_frac']*100:.1f}%"
    )
    print(
        f"Fixed  -> active clipped: {clip_fixed['mean_frac_active_clipped']*100:.1f}% | "
        f"power retained: {clip_fixed['power_retained_ratio']*100:.1f}% | "
        f"rank90: {spec_fixed['rank90']} | top1 energy: {spec_fixed['top1_energy_frac']*100:.1f}%"
    )

    # Render crisp dark-mode oscilloscope comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), facecolor="#0d1117")
    for ax in axes:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=9)
        for sp in ax.spines.values():
            sp.set_color("#30363d")

    # Panel 1: Active-unit extinction & power retention
    metrics = ["Active Units\nClipped Dead (%)", "Signal Power\nRetained (%)"]
    b_vals = [clip_broken["mean_frac_active_clipped"] * 100.0, clip_broken["power_retained_ratio"] * 100.0]
    f_vals = [clip_fixed["mean_frac_active_clipped"] * 100.0, clip_fixed["power_retained_ratio"] * 100.0]
    x = np.arange(len(metrics))
    w = 0.34
    axes[0].bar(x - w / 2, b_vals, w, label="Broken (Hard Clip)", color="#f85149")
    axes[0].bar(x + w / 2, f_vals, w, label="Fixed (Soft Compress)", color="#3fb950")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metrics, color="#e6edf3")
    axes[0].set_ylim(0, 105)
    axes[0].set_title("1. Threshold Clipping Audit", color="#e6edf3", fontweight="bold", fontsize=10.5)
    axes[0].legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)
    for i, (bv, fv) in enumerate(zip(b_vals, f_vals)):
        axes[0].text(i - w / 2, bv + 2.5, f"{bv:.1f}%", ha="center", color="#ff7b72", fontsize=8.5, fontweight="bold")
        axes[0].text(i + w / 2, fv + 2.5, f"{fv:.1f}%", ha="center", color="#56d364", fontsize=8.5, fontweight="bold")

    # Panel 2: Per-neuron mean activation heatmap (Broken vs Fixed)
    im_data = np.vstack([
        post_broken[:32, :32].T,
        np.full((2, 32), np.nan),
        post_fixed[:32, :32].T,
    ])
    axes[1].imshow(im_data, aspect="auto", cmap="inferno", interpolation="nearest")
    axes[1].axhline(32.5, color="#58a6ff", linewidth=1.2, linestyle="--")
    axes[1].set_yticks([16, 50])
    axes[1].set_yticklabels(["Broken\n(Mostly Dead)", "Fixed\n(Alive)"], color="#e6edf3", fontsize=9)
    axes[1].set_xlabel("Sample Index", color="#c9d1d9", fontsize=9)
    axes[1].set_title("2. Live Neuron Activity Map", color="#e6edf3", fontweight="bold", fontsize=10.5)

    # Panel 3: Centered operator singular spectrum
    s_b = np.linalg.svd(post_broken - post_broken.mean(axis=0, keepdims=True), compute_uv=False)
    s_f = np.linalg.svd(post_fixed - post_fixed.mean(axis=0, keepdims=True), compute_uv=False)
    s_b = (s_b ** 2) / max(np.sum(s_b ** 2), 1e-12)
    s_f = (s_f ** 2) / max(np.sum(s_f ** 2), 1e-12)
    k = np.arange(1, 17)
    axes[2].plot(k, np.cumsum(s_b[:16]) * 100.0, "-o", markersize=4, color="#f85149", label=f"Broken (rank90={spec_broken['rank90']})")
    axes[2].plot(k, np.cumsum(s_f[:16]) * 100.0, "-s", markersize=4, color="#3fb950", label=f"Fixed (rank90={spec_fixed['rank90']})")
    axes[2].axhline(90.0, color="#8b949e", linestyle=":", linewidth=1.0)
    axes[2].set_xlabel("Singular Mode Index", color="#c9d1d9", fontsize=9)
    axes[2].set_ylabel("Cumulative Variance (%)", color="#c9d1d9", fontsize=9)
    axes[2].set_title("3. Operator Spectrum & Rank", color="#e6edf3", fontweight="bold", fontsize=10.5)
    axes[2].legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5, loc="lower right")

    fig.suptitle(
        "BugScope — Catching Silent Dead/Clipped Neurons Before Training Fails",
        color="#f0f6fc",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out_png = fig_dir / "02_dead_clipped_neurons.png"
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved figure: {out_png}")


if __name__ == "__main__":
    main()
