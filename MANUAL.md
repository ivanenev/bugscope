# `bugscope` Operator Manual

**What `bugscope` is:** A standalone, architecture-independent, read-only oscilloscope and signal/network/learning instrumentation suite (``). It works on **any** NumPy callable, **any** PyTorch `nn.Module`, or any **custom architecture** (via the read-only adapter protocols in `bugscope.contracts`) without modifying model weights or source code.

![Full bugscope Workbench Preview](docs/bugscope_workbench_preview.png)

---

## 1. Can You Rely on It? (Honest Reliability Ledger)

### What is verified and mechanically enforced
- **Zero mocks / zero shortcuts:** Every probe executes real forward passes and real math; all standalone `tests/` pass under pinned 1-thread CPU determinism (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `NUMBA_NUM_THREADS=1`) with zero `RuntimeWarning`s under `np.errstate(all="warn")`.
- **Strict read-only invariants (`dS == 0.0`, `sd == 0.0`):**
  - Inputs are copied into read-only buffers and SHA-256 verified before and after every call (`read_only_ok`).
  - Network adapters verify bitwise `state_checksum()` before and after probes; PyTorch adapters snapshot/restore every submodule's `.training` mode and remove hooks inside `try ... finally`.
  - Owned `copy=True` output guards prevent callables that reuse preallocated buffers from silently aliasing probe results.
- **IEEE-754 numerical rigor:**
  - Peak-scaled & `frexp`/`ldexp` factored ratios across `[5e-324, 1.797e308]` plus native `longdouble`/`clongdouble` support.
  - Positive underflow is **never** masked as exact `0.0` (reported as `nan` / JSON `null` so you never mistake an unrepresentable positive difference for zero).
  - Zero `RuntimeWarning`s under `np.errstate(all="warn")`; strict RFC 8259 JSON (`allow_nan=False`).
- **Honest DSP mathematics:**
  - `measure_vna_bode`: steady-state OLS phasor fit (eliminates DC offset and non-integer-cycle leakage), magnitude- & fidelity-masked phase, and 3-point non-uniform Lagrange group delay computed **only** within contiguous valid frequency runs.
  - `measure_broadband_coherence`: genuine multi-segment Welch coherence (`n_segments >= 2` enforced — refuses fake 1-segment `1.0` coherence).
  - `measure_thd_sfdr`: IEEE Std 1241 THD, THD+N, SINAD, ENOB, and mainlobe-integrated ENBW-unbiased SFDR with Nyquist harmonic aliasing folding and DC-mainlobe separation checks.

### Physical & Scientific Caveats to Keep in Mind
1. **Phase-unwrapping Nyquist rule (VNA / group delay):** Phase unwrapping is uniquely identifiable only when adjacent sweep frequencies satisfy $\Delta f < \frac{1}{2|\tau_g|}$ (so $|\Delta \phi| < \pi$ between adjacent points). If your system has a long delay $D$ samples, choose a dense frequency grid with $\Delta f < f_s / (2 D)$.
2. **Single-tone fidelity vs. Welch coherence:** `measure_vna_bode` reports `fundamental_fidelity` (variance explained by the single sinusoid vs. harmonics/noise). For genuine stochastic magnitude-squared coherence $\gamma^2(f)$, use `measure_broadband_coherence` with broadband/noisy excitation and $\ge 2$ segments.
3. **Schematics are topological, not geometric (`SCHEMATIC_NON_GEOMETRIC_NOTE`):** `analyze_callable_math_and_schematic` / `analyze_architecture` shows computational flow and empirical probes; it never claims geometric/causal proof without interventional controls.
4. **Independent verification:** All Stage 1 + Stage 2 code passed Role 2 (Math & Rigor) + Role 3 (Code & Invariants) audits (`2/2 APPROVE`, zero caveats), and all files have locked SHA-256 hashes in git (`feat/independent-oscilloscope`) for your own independent multi-model cold audit before publication.

---

## 2. How to Select ONLY the Parts You Want Measured

You never have to measure everything at once. Every layer and instrument supports fine-grained selection.

### A. Selecting Specific Taps Inside Any Forward Pass (`TapRecorder`)
Place passive `tap("stage.name", tensor)` calls (zero overhead when no recorder is active — `is_tap_active()` is `False` outside `with TapRecorder(...)`), then filter **which** taps are recorded and **which** keep full tensor copies:

```python
from bugscope import TapRecorder, tap, build_four_panel_boundary_flow

def my_pipeline(x):
    tap("enc.input", x)
    h1 = stage1(x)
    tap("enc.block1", h1)
    h2 = stage2(h1)
    tap("enc.block2", h2)
    out = head(h2)
    tap("head.logits", out)
    return out

with TapRecorder(
    allow_patterns=["enc.*", "head.*"],     # glob whitelist (None = record all)
    deny_patterns=["*.debug*"],             # glob blacklist
    store_values=True,                      # keep tensor summaries for ALL allowed taps...
    store_value_patterns=["enc.block2", "head.*"],  # ...but retain full arrays ONLY for selected taps!
    max_records=100,                        # hard memory cap
) as rec:
    y = my_pipeline(x)

flow = build_four_panel_boundary_flow(
    rec,
    sample_rate=1000.0,
    saturation_abs_limit=0.95,              # optional: enables saturation_alarm MSO lane
)
```

### B. Selecting Specific Layers in ANY PyTorch `nn.Module` (Zero Model Edits)
Pass explicit `layer_names` (matching `dict(model.named_modules()).keys()`):

```python
from bugscope.adapters import PyTorchEncoderAdapter, PyTorchNetworkAdapter

# 1. Inspect available module names in your model:
print([name for name, _ in model.named_modules() if name])

# 2. Wrap ONLY the layers you care about:
enc_adapter = PyTorchEncoderAdapter(
    model,
    name="my_cnn",
    input_spec={"shape": (1, 32, 32), "kind": "image"},
    layer_names=["conv1", "block2.relu", "proj"],  # ONLY these layers are hooked!
)

net_adapter = PyTorchNetworkAdapter(
    model,
    name="my_net",
    unit_layer="block2.relu",   # compartment / hidden-unit layer
    neuron_layer="proj",        # parent / output-neuron layer
)
```

### C. Selecting Specific Stages & Units in `custom neural architectures` (Zero Core Edits)
```python
from my_model.adapters import CustomNetworkAdapter, capture_learning_snapshot

net_adapter = CustomNetworkAdapter(
    model,
    name="my_network",
    unit_stage="unit_activations",   # receptive-unit tap
    neuron_stage="layer_output",     # output-unit tap
)
```

### D. Toggling Specific Diagnostics & Specific Units in `run_oscilloscope(...)`
Every diagnostic is independently toggleable ON/OFF, and you can inspect exact unit IDs via `unit_indices`:

```python
from bugscope import SignalBatch, run_oscilloscope

report = run_oscilloscope(
    signal_batches={"audio": SignalBatch(modality="audio", encoded=packets, labels=y, groups=speakers)},
    encoders={"audio": enc_adapter},    # omit or pass None to skip encoder probes
    network=net_adapter,                # omit or pass None to skip Layer 2
    learning_snapshots=None,            # pass [snap0, snap1, ...] to enable Layer 3
    # Fine-grained ON/OFF toggles:
    enable_packet_stats=True,
    enable_encoder_trace=True,
    enable_test_signals=False,          # OFF if you only want real-data measurements
    enable_packet_atlas=True,
    max_atlas_packets=3,
    top_k_units=6,
    unit_indices=[0, 5, 12],            # inspect THESE exact unit IDs (None = auto top-K)
    enable_selectivity=True,
    enable_cross_modal=False,           # OFF for single-modality runs
    enable_learning=False,
)
```

---

## 3. Quick Recipes for Each Stage 2 Instrument

### 1. Frequency Response (VNA Bode + Masked Phase + Group Delay)
Works on **any** 1D time-series callable `fn(x) -> y` (filter, oscillator, RNN, Conv1D, layer slice):
```python
import numpy as np
from bugscope import measure_vna_bode

# Tip: keep adjacent df < fs / (2 * max_delay_samples) for exact phase unwrapping!
vna = measure_vna_bode(
    my_1d_layer_fn,
    frequencies_hz=np.linspace(20.0, 420.0, 41),
    sample_rate=1000.0,
    n_samples=512,
    n_settle=256,           # discarded transient settling samples
    coherent_bins=True,     # snaps to exact DFT bins (zero leakage)
    phase_mask_rel_floor=1e-6,
    fidelity_floor=0.5,
)
```

### 2. Multi-Segment Welch Coherence $\gamma^2(f)$ & $H_1(f)$
```python
from bugscope import measure_broadband_coherence

coh = measure_broadband_coherence(
    x_broadband, y_broadband,
    sample_rate=1000.0,
    nperseg=256,            # requires len(x) >= 2 segments (noverlap defaults to nperseg // 2)
    coherence_floor=0.5,
)
```

### 3. Nonlinear Distortion (IEEE 1241 THD, THD+N, SINAD, ENOB, SFDR)
```python
from bugscope import measure_thd_sfdr

# Either stimulate a callable directly...
thd = measure_thd_sfdr(
    fn=my_layer_fn,
    sample_rate=1000.0,
    fundamental_bin=19,          # must clear window DC mainlobe (rect:0, hann:2, bh4:4)
    n_samples=1024,
    n_settle=256,
    window="blackman_harris",    # 'rect', 'hann', or 'blackman_harris'
    n_harmonics=9,
)

# ...or analyze an already-captured 1D signal:
thd_sig = measure_thd_sfdr(signal=captured_1d, sample_rate=1000.0, window="hann")
```

### 4. Spectral Waterfall with Magnitude-Masked Phase
```python
from bugscope import compute_spectral_waterfall

wf = compute_spectral_waterfall(
    captured_1d,
    sample_rate=1000.0,
    nperseg=128,
    noverlap=96,
    window="hann",
    phase_mask_db=-28.0,    # masks phase to null wherever |X| < peak * 10^(-28/20)
)
```

### 5. MSO Digital Logic Lanes (Gates, Spikes, Saturation, Faults)
```python
from bugscope import extract_mso_digital_lanes

mso = extract_mso_digital_lanes(
    {
        "gate_open": gate_mask_bool,          # boolean lane
        "neuron_env": np.abs(state_trace),    # analog envelope with Schmitt hysteresis
        "clip_flag": np.abs(act) >= 0.99,     # saturation alarm
    },
    hysteresis_low=0.25,
    hysteresis_high=0.65,
    sample_rate=1000.0,
)
```

### 6. Opt-In Numerical Probes (Precision Diff & Step Refinement)
Never run automatically — invoke explicitly only when auditing numerical stability:
```python
from bugscope import probe_precision_diff, probe_step_refinement

# Compare float32 vs float64 (or float64 vs longdouble; complex auto-maps to complex64/128/clongdouble)
prec = probe_precision_diff(my_layer_fn, sample_x, low_dtype=np.float32, high_dtype=np.float64)

# Measure empirical Richardson convergence order p across dt, dt/2, dt/4, dt/8
step_ref = probe_step_refinement(my_ode_step_fn, y0, dt_base=0.1, refinement_factor=2, n_levels=4)
```

### 7. Build & Save the Offline Interactive HTML Workbench
Pass **only** the instruments you actually ran — omitted panels are transparently marked `OMITTED` (never fabricated):
```python
from bugscope import build_workbench_bundle, save_workbench_html

bundle = build_workbench_bundle(
    title="My Model — Oscilloscope Run",
    four_panel_flow=flow,           # pass None to omit any panel
    vna_bode=vna,
    broadband_coherence=coh,
    thd_sfdr=thd,
    spectral_waterfall=wf,
    mso_lanes=mso,
    architecture_analysis=arch,     # from analyze_architecture(fn, sample_inputs=x)
    precision_diff=prec,
    step_refinement=step_ref,
)
save_workbench_html(bundle, "my_oscilloscope_workbench.html")
```
Open `my_oscilloscope_workbench.html` in any browser — 100% offline, zero CDN requests, interactive tabs, live waterfall Power/Masked-Phase toggle, and hover cursor readouts.

### 8. Operator Rank-Collapse, Graph Null, Clipping Fairness, Phase/Temporal Controls, Coupling Graph & Gating Utilization
```python
from bugscope import (
    LearningSnapshot,
    analyze_coupling_graph,
    analyze_operator_spectrum,
    audit_clipped_population_probes,
    audit_complex_phase_temporal_retention,
    audit_gating_utilization,
    audit_threshold_clipping,
    evaluate_operator_null_ensemble,
    inspect_learning_trajectory,
    ridge_regression_r2,
    standardize_features_train_only,
)

# Detect Perron-Frobenius / rank collapse (uncentered vs mean-centered SVD)
spec_unc = analyze_operator_spectrum(layer_output_matrix, collapse_top1_thresh=0.50, center=False)
spec_cen = analyze_operator_spectrum(layer_output_matrix, collapse_top1_thresh=0.50, center=True)

# Multi-realization (K>=10) graph-preserving non-negative operator null (1-hop or custom propagator)
null_eval = evaluate_operator_null_ensemble(drive, G_eff, n_realizations=10, seed=0)

# Quantify active-unit extinction & capacity-matched clipped vs surviving population probes
clip = audit_threshold_clipping(pre_boundary_act, post_boundary_act, active_thresh=1e-3)
clip_fair = audit_clipped_population_probes(
    pre_boundary_act, post_boundary_act, labels, train_idx, test_idx, cross_modal_targets=Y
)

# Residualized phase-over-magnitude & phase/time/noise destruction controls on (N, C, T) complex traces
phase_audit = audit_complex_phase_temporal_retention(
    Z_complex, labels=labels, train_idx=train_idx, test_idx=test_idx, cross_modal_targets=Y
)

# Coupling graph topology, E/I balance, hubs, saturation, modularity Q & gating utilization
graph_stats = analyze_coupling_graph(W_mat, group_labels=groups)
gate_stats = audit_gating_utilization(branch_sizes=bs, gate_values=g, pre_gate=pre, post_gate=post)

# Exact ID-keyed learning alignment (zero fake shift-drift under mid-array growth/pruning/reordering)
snap_t0 = LearningSnapshot(step=0, label="t0", parameter_groups={"K": K0}, unit_ids={"K": ids0})
snap_t1 = LearningSnapshot(step=1, label="t1", parameter_groups={"K": K1}, unit_ids={"K": ids1})
traj = inspect_learning_trajectory([snap_t0, snap_t1])
```

---

## 4. Remaining Missing Instruments & Roadmap (Honest Gap Ledger)

The following generic instruments are **not yet built** into `` and are logged here so future releases close every blind spot cleanly:
1. **Cross-Layer Information Bottleneck Curve (Mutual Info / Canonical Correlation / CKA):** Pairwise representation similarity (linear CKA / SVCCA) across stages alongside `audit_representation_resolution` linear/1-NN probes.
2. **Streaming / Long-Horizon Drift Dashboard in `workbench.py`:** Interactive HTML panels for Layer 3 learning trajectories (`unit_ids`-aligned drift, saturation, and selectivity-dilution curves) and operator spectrum curves.
