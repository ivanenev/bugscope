# BugScope (`v0.1-alpha`)

**A read-only oscilloscope for neural networks and continuous-signal systems.**

Standard ML loggers track scalar loss curves. **BugScope** lets you probe inside any encoder, neural network, or resonant/signal-processing system to see *where* signals die, clip, lose phase, collapse in rank, or drift silently — **without modifying model code or mutating model state**.

> **Status:** Early public preview (`v0.1.0`). Built for biologically inspired / continuous-wave architectures and general PyTorch/NumPy models alike. Issues, bug reports, and PRs are welcome.

---

## Why BugScope?

1. **Strictly Read-Only (`dS == 0.0`, `sd == 0.0`):** Every input is copied into a `write=False` buffer and SHA-256 verified before and after probing. Adapters verify bitwise parameter/buffer checksums and restore every submodule's `.training` flag inside `try ... finally`.
2. **Architecture-Independent:** Zero dependencies on any external model repo (verified by AST & isolated-subprocess tests in `tests/test_independence.py`). Works with plain NumPy callables, custom resonant networks, or PyTorch `nn.Module` via `bugscope.adapters`.
3. **Hardware-Style Instruments + Offline HTML Workbench:** Includes VNA Bode / Group Delay, THD / SINAD / ENOB / SFDR, Spectral Waterfall with magnitude-masked phase, MSO Digital Logic Lanes (Schmitt hysteresis), threshold-clipping audits, operator-spectrum rank collapse, and learning-trajectory drift — all exportable to a single self-contained offline HTML workbench and strict RFC-8259 JSON.

---

## Live Examples & Visual Gallery

Every figure below was generated directly by running the scripts in [`examples/`](examples/).

### 1. Catching Silently Dead / Clipped Neurons & Rank Collapse
Scalar loss curves often hide that a gating or threshold boundary is killing most active neurons. [`examples/02_catch_dead_clipped_neurons.py`](examples/02_catch_dead_clipped_neurons.py) runs `audit_threshold_clipping()` and `analyze_operator_spectrum()` on a broken hard-clipped layer vs. a soft-compressed fix:

![Catching Dead and Clipped Neurons](docs/figures/02_dead_clipped_neurons.png)

```bash
python examples/02_catch_dead_clipped_neurons.py
```

---

### 2. One-Call Continuous Complex Wave Oscilloscope (`observe()`)
[`examples/01_quickstart_observe.py`](examples/01_quickstart_observe.py) probes a multi-band complex chirp with phase modulation and an embedded noise burst in one call, rendering both magnitude and magnitude-masked phase strips plus an interactive offline HTML workbench:

![Continuous Complex Wave Strip](docs/figures/01_complex_wave_strip.png)

```bash
python examples/01_quickstart_observe.py
```

---

### 3. VNA Bode, THD/SFDR, Spectral Waterfall & MSO Logic Lanes
[`examples/03_vna_bode_and_mso_workbench.py`](examples/03_vna_bode_and_mso_workbench.py) characterizes a nonlinear damped resonator (`140 Hz, Q=4.5` + soft saturator) with RF/DSP instruments and exports a self-contained offline HTML workbench:

![VNA Bode, THD/SFDR, Spectral Waterfall and MSO Lanes](docs/figures/03_vna_bode_thd_waterfall.png)

```bash
python examples/03_vna_bode_and_mso_workbench.py
```

---

## Installation

```bash
git clone https://github.com/ivanenev/bugscope.git
cd bugscope
pip install -e .

# Optional PyTorch adapter support:
pip install -e ".[torch]"

# Development / test suite:
pip install -e ".[dev]"
pytest -q
```

---

## 10-Line Quickstart

```python
import numpy as np
from bugscope import observe

# Complex (N_frames, N_bands, T_window) wavefield
t = np.arange(12 * 24)
wave = np.exp(1j * 2 * np.pi * 0.12 * t)
packets = np.stack([np.tile(wave[i*24:(i+1)*24], (16, 1)) for i in range(12)], axis=0)

obs = observe(packets={"stream": packets}, out_dir="bugscope_out", name="demo")
print("Open in browser:", obs.paths["workbench_html"])
print("Strict JSON    :", obs.paths["numbers_json"])
```

---

## What's Inside

| Layer / Module | Key Instruments |
| :--- | :--- |
| **One-Call API** (`bugscope.api`) | `observe()` — composes long captures, resonance audits, full oscilloscope suite, strict JSON, and offline HTML workbench. |
| **Layer 1: Signal** (`bugscope.signal_layer`) | `inspect_signal_packets`, `inspect_encoder_trace`, `probe_encoder_test_signals` (impulses, tone sweeps, harmonic stacks, noise), `audit_representation_resolution`, `audit_complex_phase_temporal_retention`. |
| **Layer 2: Network** (`bugscope.network_layer`) | `audit_threshold_clipping`, `analyze_operator_spectrum`, `evaluate_operator_null_ensemble`, `capture_packet_atlas`, `analyze_receptive_fields_and_selectivity`, `analyze_cross_modal_overlap`, `analyze_coupling_graph`, `audit_gating_utilization`. |
| **Layer 3: Learning** (`bugscope.learning_layer`) | `inspect_learning_trajectory` — ID-keyed drift, update locality, template crowding, deadening/saturation/distinction-loss flags. |
| **RF / DSP & MSO** (`frequency_layer`, `mso_layer`) | `measure_vna_bode`, `measure_broadband_coherence`, `measure_thd_sfdr`, `compute_spectral_waterfall`, `extract_mso_digital_lanes`, `probe_precision_diff`, `probe_step_refinement`. |
| **Multi-Hop Relay Alignment** (`bugscope.relay_layer`) | `probe_complex_lag_alignment`, `audit_multihop_wave_relay` — cross-hop complex lag-correlation (`re_overlap`, `abs_overlap`, `re_full`), stub-truncation vs. full-window alignment, global phase rotation vs. internal phase scrambling, per-channel lag dispersion, out-of-support leakage, and additive lag closure. |
| **Selection Funnel & Working Memory** (`bugscope.selection_layer`) | `audit_selection_funnel` — bounded volatile memory occupancy (`used_bytes` vs. cap, slots, active candidates), exact funnel attrition (`generated → trimmed / evicted_cap / expired_ttl / deferred → evaluated → rejected / committed`), accounting conservation, starvation flags, and Observed-vs-Null score separation (AUROC & Cohen's *d*). |
| **Boundary Codec Audit** (`bugscope.boundary_codec_layer`) | `audit_boundary_codec` — side-by-side `S_real` vs. round-trip `D(z_self)` vs. predicted `D(z_pred)` complex/magnitude L2, exact magnitude-vs-phase error share, Low/Mid/High & Top-K per-band error distribution, and dense/active code compression ratio. |
| **Adapters** (`bugscope.adapters`) | `PyTorchEncoderAdapter`, `PyTorchNetworkAdapter`, `analyze_pytorch_schematic`, `capture_pytorch_gradients`. |

For full instrument documentation, contracts, and API reference, see [`MANUAL.md`](MANUAL.md).

---

## Running Tests

```bash
pytest -q
```

All `143` tests verify read-only physical invariants (`dS == 0.0`, `sd == 0.0`), strict RFC-8259 JSON serialization, zero external repo coupling, and end-to-end rendering.

## License

[MIT](LICENSE)
