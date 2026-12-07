"""Example 1: One-call continuous complex wave oscilloscope with `bugscope.observe()`.

Generates a continuous multi-band complex wave stream containing:
  - A rising harmonic chirp,
  - A phase-modulated carrier burst,
  - An embedded white-noise transient,
then runs `bugscope.observe()` to write:
  1. An offline interactive HTML workbench,
  2. Strict RFC-8259 JSON measurements,
  3. A high-resolution magnitude + phase oscilloscope strip PNG.

Run:
    python examples/01_quickstart_observe.py
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np

from bugscope import observe


def make_demo_complex_packets(n_frames: int = 24, n_bands: int = 32, t_win: int = 24, seed: int = 0) -> np.ndarray:
    """Create a realistic (N, D, T) complex128 wavefield with chirp, phase shift, and noise burst."""
    rng = np.random.default_rng(seed)
    total_t = n_frames * t_win
    t = np.arange(total_t, dtype=np.float64)
    freqs = np.linspace(0.04, 0.42, n_bands)

    # Smooth chirp center moving across bands over time
    center_band = 5.0 + 20.0 * (t / max(1.0, total_t - 1.0))
    band_idx = np.arange(n_bands, dtype=np.float64)[:, None]
    env = np.exp(-0.5 * ((band_idx - center_band[None, :]) / 2.8) ** 2)

    # Continuous complex analytic carrier + phase modulation in the middle third
    phase_mod = np.where((t >= total_t // 3) & (t < 2 * total_t // 3), 0.8 * np.sin(2.0 * np.pi * t / 18.0), 0.0)
    carrier = np.exp(1j * (2.0 * np.pi * freqs[:, None] * t[None, :] + phase_mod[None, :]))
    field = env * carrier

    # Add a brief broadband noise burst in frames 16..18 to show how BugScope reveals incoherent energy
    burst_start = 16 * t_win
    burst_end = 19 * t_win
    field[:, burst_start:burst_end] += 0.35 * (
        rng.standard_normal((n_bands, burst_end - burst_start))
        + 1j * rng.standard_normal((n_bands, burst_end - burst_start))
    )

    # Slice into (n_frames, n_bands, t_win) complex packets
    packets = np.stack([field[:, i * t_win : (i + 1) * t_win] for i in range(n_frames)], axis=0)
    return packets.astype(np.complex128)


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "examples" / "out" / "01_quickstart"
    fig_dir = repo_root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    packets = make_demo_complex_packets()
    obs = observe(
        packets={"chirp_stream": packets},
        out_dir=out_dir,
        name="quickstart",
        title="BugScope Quickstart — Continuous Complex Chirp + Noise Burst",
        max_frames=24,
        max_cols=1024,
        phase_floor_rel=0.05,
    )

    # Copy the rendered oscilloscope strip into docs/figures for the README
    strip_dst = fig_dir / "01_complex_wave_strip.png"
    shutil.copy2(obs.paths["capture_chirp_stream"], strip_dst)

    print("Quickstart observation complete:")
    print(f"  Workbench HTML : {obs.paths['workbench_html']}")
    print(f"  Numbers JSON   : {obs.paths['numbers_json']}")
    print(f"  Capture Strip  : {strip_dst}")


if __name__ == "__main__":
    main()
