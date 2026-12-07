"""Example 3: VNA Bode, THD/SFDR, Spectral Waterfall & MSO Logic Lanes on a Nonlinear Resonator.

Probes a second-order damped resonator (140 Hz, Q=4.5) followed by a soft saturator using
BugScope's hardware-style RF/DSP instruments:
  - `measure_vna_bode`          -> Magnitude |H(f)|, masked phase, group delay
  - `measure_thd_sfdr`          -> Harmonic distortion (THD, SINAD, ENOB, SFDR)
  - `compute_spectral_waterfall`-> Time-frequency power spectrogram of a chirp
  - `extract_mso_digital_lanes` -> Mixed-signal digital logic lanes with Schmitt hysteresis
  - `save_workbench_html`       -> Self-contained offline HTML oscilloscope workbench

Run:
    python examples/03_vna_bode_and_mso_workbench.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal as sp_signal  # noqa: E402

from bugscope import (  # noqa: E402
    build_workbench_bundle,
    compute_spectral_waterfall,
    extract_mso_digital_lanes,
    measure_thd_sfdr,
    measure_vna_bode,
    save_workbench_html,
)


def make_damped_resonator(fs: float = 1000.0, f0: float = 140.0, q: float = 4.5):
    """Return a pure read-only callable implementing a damped bandpass resonator + soft saturator."""
    b, a = sp_signal.iirpeak(w0=f0 / (fs / 2.0), Q=q)

    def forward(x: np.ndarray) -> np.ndarray:
        y = sp_signal.lfilter(b, a, np.asarray(x, dtype=np.float64))
        return np.tanh(0.85 * y)

    return forward


def main() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    out_dir = repo_root / "examples" / "out" / "03_vna_workbench"
    fig_dir = repo_root / "docs" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    fs = 1000.0
    dut = make_damped_resonator(fs=fs, f0=140.0, q=4.5)

    # 1. VNA Bode sweep
    freqs = np.geomspace(20.0, 420.0, 41)
    vna = measure_vna_bode(dut, freqs, sample_rate=fs, n_samples=1024, n_settle=256, amplitude=0.35)

    # 2. THD / SINAD / ENOB / SFDR at resonance
    thd = measure_thd_sfdr(fn=dut, sample_rate=fs, fundamental_hz=140.0, n_samples=2048, n_settle=256, amplitude=0.8)

    # 3. Chirp response -> Spectral Waterfall + MSO digital logic lanes
    t = np.arange(2048, dtype=np.float64) / fs
    chirp_in = sp_signal.chirp(t, f0=20.0, f1=400.0, t1=t[-1], method="linear")
    chirp_out = dut(chirp_in)
    waterfall = compute_spectral_waterfall(chirp_out, sample_rate=fs, nperseg=128, noverlap=96)
    mso = extract_mso_digital_lanes(
        {
            "resonator_env": np.abs(chirp_out),
            "saturator_hi": chirp_out,
        },
        hysteresis_low=0.15,
        hysteresis_high=0.35,
        sample_rate=fs,
    )

    # Save interactive offline HTML workbench
    bundle = build_workbench_bundle(
        title="BugScope Workbench — Damped Resonator (140 Hz, Q=4.5) + Saturator",
        vna_bode=vna,
        thd_sfdr=thd,
        spectral_waterfall=waterfall,
        mso_lanes=mso,
    )
    html_path = out_dir / "resonator_workbench.html"
    save_workbench_html(bundle, html_path)

    # Render crisp 4-panel PNG summary for the README
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 7.6), facecolor="#0d1117")
    for ax in axes.flat:
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#c9d1d9", labelsize=8.5)
        for sp in ax.spines.values():
            sp.set_color("#30363d")

    # Panel A: VNA Bode Magnitude
    f_hz = np.asarray(vna["frequencies_hz"], dtype=float)
    mag_db = np.asarray(vna["magnitude_db"], dtype=float)
    axes[0, 0].plot(f_hz, mag_db, color="#58a6ff", linewidth=2.0)
    axes[0, 0].axvline(140.0, color="#f0883e", linestyle="--", linewidth=1.1, label="Resonance 140 Hz")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_xlabel("Frequency (Hz)", color="#c9d1d9", fontsize=9)
    axes[0, 0].set_ylabel("|H(f)| (dB)", color="#c9d1d9", fontsize=9)
    axes[0, 0].set_title("VNA Bode Magnitude |H(f)|", color="#e6edf3", fontweight="bold", fontsize=10.5)
    axes[0, 0].legend(facecolor="#0d1117", edgecolor="#30363d", labelcolor="#e6edf3", fontsize=8.5)

    # Panel B: THD / SFDR Harmonic Spectrum
    spec_f = np.asarray(thd["frequencies_hz"], dtype=float)
    spec_dbc = np.asarray(thd["spectrum_dbc"], dtype=float)
    axes[0, 1].plot(spec_f, spec_dbc, color="#79c0ff", linewidth=1.2)
    axes[0, 1].set_ylim(-140, 5)
    axes[0, 1].set_xlabel("Frequency (Hz)", color="#c9d1d9", fontsize=9)
    axes[0, 1].set_ylabel("Relative Level (dBc)", color="#c9d1d9", fontsize=9)
    axes[0, 1].set_title(
        f"THD={thd['thd_db']:.1f} dB · SFDR={thd['sfdr_dbc']:.1f} dBc · ENOB={thd['enob_bits']:.2f} bits",
        color="#e6edf3",
        fontweight="bold",
        fontsize=10.0,
    )

    # Panel C: Spectral Waterfall
    wf_p = np.asarray(waterfall["power_db"], dtype=float)
    wf_t = np.asarray(waterfall["times_s"], dtype=float)
    wf_f = np.asarray(waterfall["frequencies_hz"], dtype=float)
    axes[1, 0].imshow(
        wf_p,
        origin="lower",
        aspect="auto",
        extent=[wf_t[0], wf_t[-1], wf_f[0], wf_f[-1]],
        cmap="turbo",
        vmin=-60.0,
        vmax=float(np.max(wf_p)),
    )
    axes[1, 0].set_xlabel("Time (s)", color="#c9d1d9", fontsize=9)
    axes[1, 0].set_ylabel("Frequency (Hz)", color="#c9d1d9", fontsize=9)
    axes[1, 0].set_title("Spectral Waterfall (Linear Chirp 20 -> 400 Hz)", color="#e6edf3", fontweight="bold", fontsize=10.5)

    # Panel D: MSO Digital Logic Lanes
    lanes = mso["lanes"]
    for idx, (lname, ldata) in enumerate(lanes.items()):
        bits = np.asarray(ldata["states"], dtype=float)
        offset = idx * 1.5
        axes[1, 1].step(t, offset + 0.8 * bits, where="post", linewidth=1.3, color="#3fb950" if idx == 0 else "#d2a8ff")
        axes[1, 1].text(t[0] + 0.03, offset + 0.92, f"{lname} (duty={ldata['duty_cycle']:.2f})", color="#e6edf3", fontsize=8.5)
    axes[1, 1].set_yticks([])
    axes[1, 1].set_ylim(-0.2, 2.85)
    axes[1, 1].set_xlabel("Time (s)", color="#c9d1d9", fontsize=9)
    axes[1, 1].set_title("MSO Digital Logic Lanes (Schmitt Hysteresis)", color="#e6edf3", fontweight="bold", fontsize=10.5)

    fig.suptitle(
        "BugScope RF/DSP Instruments — Damped Resonator (140 Hz, Q=4.5) + Soft Saturator",
        color="#f0f6fc",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out_png = fig_dir / "03_vna_bode_thd_waterfall.png"
    fig.savefig(out_png, dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)

    print("VNA + MSO workbench complete:")
    print(f"  THD={thd['thd_db']:.2f} dB, SFDR={thd['sfdr_dbc']:.2f} dBc, ENOB={thd['enob_bits']:.2f} bits")
    print(f"  Workbench HTML : {html_path}")
    print(f"  Summary Figure : {out_png}")


if __name__ == "__main__":
    main()
