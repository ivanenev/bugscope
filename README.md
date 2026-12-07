# `bugscope` — Architecture-Independent 3-Layer Read-Only Network Oscilloscope

`bugscope` is a standalone, reusable diagnostic package designed to oscilloscope **any** signal encoder, neural network, or resonant architecture without importing project-specific classes or modifying model source code.

## Core Design Principles

1. **Genuine Architecture Independence:**
   - `bugscope` has **zero** imports or dependencies on any external model repository (mechanically verified by AST and isolated-subprocess tests in `tests/test_independence.py`).
   - Any architecture (CNN, MLP, Transformer, RNN, biologically-inspired networks, etc.) plugs in via lightweight read-only adapters implementing `EncoderAdapter`, `NetworkAdapter`, and/or `LearningSnapshot`.
2. **Strict Read-Only Physical Invariants (`dS == 0.0`, `sd == 0.0`):**
   - Every input is copied into a `write=False` buffer and SHA-256 verified before and after every probe.
   - Every network adapter exposes `state_checksum()` covering all mutable parameters, buffers (including non-persistent buffers), and transient caches, verified bitwise before and after every probe.
   - PyTorch adapters snapshot and restore every submodule's individual `.training` flag and clean up forward hooks inside `try ... finally`.
3. **Three Clean Diagnostic Layers:**
   - **Layer 1 — Signal Inspection** (`bugscope.signal_layer`)
   - **Layer 2 — Network Inspection** (`bugscope.network_layer`)
   - **Layer 3 — Learning Inspection** (`bugscope.learning_layer`)

---

## Installation / Usage

```bash
# Editable install (standalone package)
pip install -e .

# Or directly via PYTHONPATH (zero external repo code needed)
PYTHONPATH=src python3 -c "import bugscope; print(bugscope.__all__)"
```

---

## The Three Inspection Layers

### Layer 1: Signal Inspection (`signal_layer.py`)
- **`inspect_signal_packets(packets, labels=None, groups=None, ...)`**:
  - Complex/real distributions (`Re`, `Im`, magnitude, `imag_energy_frac`), phase circular resultant $R$, phase entropy, per-channel temporal phase-difference coherence, per-frame inter-channel phase coherence, effective temporal/channel support ($T_{\text{eff}}, D_{\text{eff}}$), complex Hermitian SVD `rank90` & scale-invariant participation ratio, and within-vs-between class/group cosine separation.
- **`inspect_encoder_trace(encoder, raw_inputs, labels=None, groups=None)`**:
  - Traces raw input $\to$ every intermediate encoder layer $\to$ final complex/real output.
  - Per-layer norms, sparsity, dead-feature fraction, complex Hermitian `rank90`, Mantel pairwise-distance preservation (`input_distance_spearman`), class/group $\eta^2$ & df-adjusted $\omega^2$, and direct input-vs-output temporal/channel alignment.
- **`probe_encoder_test_signals(encoder, seed=0, kinds=None)`**:
  - Injects standardized synthetic test signals directly at the **encoder input** (`spectrogram`, `waveform`, `image`, or `vector`):
    - `impulses`: localized spikes measuring temporal & channel spread ($T_{\text{eff}}, D_{\text{eff}}$).
    - `tone_sweep`: stepped pure tones + Nyquist-safe chirp measuring frequency-order monotonicity (Spearman $\rho$ of spectral centroid & dominant channel) and local-vs-global cosine locality.
    - `harmonic_stacks`: multi-harmonic stacks ($f_0, 2f_0, \dots, Hf_0$) measuring strict peak-spacing CV, additive channel-shift covariance, and multiplicative frequency-dilation covariance.
    - `noise`: white-noise baseline energy, tone-to-noise L2 ratio, phase entropy, and rank.
- **`audit_representation_resolution(stages_tr, y_tr, stages_te, y_te, groups_tr=None, groups_te=None)`**:
  - Quantifies exact class and group/speaker information retained vs lost across signal resolutions (e.g., raw high-res $\to$ fixed `65×24` packet $\to$ encoder layers) via Plain CEN, train-only peak-scaled standardized Ridge, cosine 1-NN, $\eta^2$, and df-adjusted $\omega^2$.
- **`audit_complex_phase_temporal_retention(traces, labels=None, train_idx=None, test_idx=None, cross_modal_targets=None, ...)`**:
  - Audits complex `(N, C, T)` traces via three destruction controls (`phase_scrambled`, `time_shuffled`, support-matched `matched_noise`) plus train-only 1D per-feature OLS residualized phase-over-magnitude probes (`mag_only`, `ri_only`, `mag_plus_res_ri`, `mag_plus_perm_res_ri`) across class, temporal-order, and cross-modal $R^2$ (`phase_incremental_over_mag` and `phase_incremental_vs_perm_residual`).

### Layer 2: Network Inspection (`network_layer.py`)
- **`capture_packet_atlas(adapter, signal, top_k_units=8)`**:
  - Same-packet oscilloscope trace: input packet, stage-by-stage norms & sparsity, hop-by-hop propagation trajectory, top-$K$ active compartments/units with their templates (`K_m`), support masks, winning window position $u^*$, and full window-position resonance curve $z_m(u)$.
- **`analyze_receptive_fields_and_selectivity(adapter, signals, labels, groups=None)`**:
  - Receptive field geometry (`channel_center`, `channel_bandwidth`, `d_eff`, pairwise template crowding).
  - Signed-safe per-compartment and per-neuron class selectivity (`1 - H/\log C` on `|class_means|`, top1-vs-top2 margin, untuned/dead count) and df-adjusted ANOVA $\omega^2$ (`class_omega2` vs `group_omega2` speaker leakage, eliminating $(C-1)/(G-1)$ cardinality bias) with per-speaker breakdowns.
- **`analyze_cross_modal_overlap(act_a, y_a, act_b, y_b, top_k=16)`**:
  - Directly tests the shared-language hypothesis: full `(C, C)` raw & centered cross-modal prototype cosine matrices (`centered_shared_language_margin`), active-only top-$K$ neuron Jaccard overlap (excluding dead/zero units), 6-way neuron taxonomy (`a_only`, `b_only`, `shared_class_aligned`, `shared_misaligned`, `shared_constant_untuned`, `silent`), and zero-shot cross-modal centroid transfer (`A -> B`, `B -> A`).
- **`analyze_operator_spectrum(matrix, collapse_top1_thresh=0.50, center=False)`**:
  - Peak-scaled (overflow/subnormal-safe) uncentered or mean-centered SVD energy concentration & Perron-Frobenius rank-collapse instrument for any real or complex 2D activation, attention, or coupling matrix: `top1_energy_frac`, `top3_energy_frac`, `rank90`, `participation_ratio`, `stable_rank`, `spectral_norm`, `frob_norm`, and `collapse_flag`.
- **`evaluate_operator_null_ensemble(drive, operator, n_realizations=10, ..., propagator=None)`**:
  - Compares observed uncentered & centered propagation spectra against a $K$-realization Maslov-Sneppen non-negative null ensemble preserving exact density, degree distribution, normalized weight shape, and spectral radius (supporting both 1-hop linear and custom multi-hop nonlinear `propagator` callbacks).
- **`audit_threshold_clipping(pre_act, post_act, active_thresh=1e-3, zero_thresh=1e-12)`**:
  - Quantifies active-unit extinction and power loss across any thresholding, gating, ReLU, or excess-drive boundary (`mean_active_pre`, `mean_frac_active_clipped`, `p90_frac_active_clipped`, `always_clipped_unit_frac`, `rel_l2_retained`, `power_retained_ratio`).
- **`audit_clipped_population_probes(pre_act, post_act, labels, train_idx, test_idx, cross_modal_targets=None, ...)`**:
  - Train-only per-neuron clipping-frequency partitioning (`frequently_clipped`, `surviving`, `combined`) with paired-subset capacity-matched probes and train-only per-column peak-scaled standardized Ridge (`standardize_features_train_only`, `ridge_regression_r2`).
- **`analyze_coupling_graph(weights, zero_thresh=1e-12, group_labels=None, max_cap=None, sat_frac_thresh=0.95)`**:
  - Peak-scaled coupling graph topology, E/I signed balance, hub Gini/top-10% share, edge saturation, spectral radius, within-vs-bridge community density, and weighted directed modularity $Q$.
- **`audit_gating_utilization(branch_sizes=None, gate_values=None, pre_gate=None, post_gate=None, ...)`**:
  - Quantifies conjunctive branch fan-in vs singleton bypass collapse, gate saturation/midband utilization, and scale-safe causal modulation with Hermitian `complex_real_corr` & `complex_mag_corr` (`None` on constant inputs).

### Layer 3: Learning Inspection (`learning_layer.py`)
- **`inspect_learning_trajectory(snapshots, cross_modal_pairs=None)`**:
  - Tracks arbitrary parameter groups across chronological `LearningSnapshot`s (including late-born, mid-array-inserted, pruned, or reordered units via optional `unit_ids` exact ID-keyed alignment, preventing positional-shift fake drift): relative L2 drift from birth snapshot, signed & magnitude cosine with init, step velocity, update locality (`frac_changed`, Gini concentration, `sparse_local` vs `dense_global` vs `grown_append_only` vs `frozen`), template crowding (`p90 |cos|`), active/dead/saturated fractions, and functional distinction preservation vs destruction (group-held-out or class-stratified centroid accuracy, class $\omega^2$, cross-modal alignment).
  - Automatically emits `structural_flags` (`CROWDING`, `DEADENING`, `SATURATION`, `DISTINCTION_LOSS`, and `SELECTIVITY_DILUTION` when unweighted mean $\omega^2$ dips solely from growing new units while accuracy improves/holds).

---

## Running the Full Suite & Fine-Grained Toggles

```python
from pathlib import Path
from bugscope import SignalBatch, run_oscilloscope, aggregate_oscilloscope_runs

report = run_oscilloscope(
    signal_batches={
        "audio": SignalBatch(modality="audio", encoded=pkt_a, raw_inputs=raw_a, labels=y_a, groups=spk_a),
        "visual": SignalBatch(modality="visual", encoded=pkt_v, raw_inputs=raw_v, labels=y_v),
    },
    encoders={"audio": enc_adapter},          # Optional: omit to skip encoder probes
    network=net_adapter,                      # Optional: omit to skip Layer 2
    learning_snapshots=[snap0, snap1],        # Optional: omit to skip Layer 3
    resolution_audits=None,                   # Optional dict of multi-resolution stage splits
    figure_dir=Path("oscilloscope_figs/"),    # Optional: renders PNG atlases when set
    # Fine-grained ON/OFF toggles (all True by default):
    enable_packet_stats=True,
    enable_encoder_trace=True,
    enable_test_signals=True,
    test_signal_kinds=("impulses", "tone_sweep", "harmonic_stacks", "noise"),
    enable_packet_atlas=True,
    max_atlas_packets=3,
    top_k_units=6,
    unit_indices=None,                        # Optional explicit compartment/unit IDs, e.g. [0, 5, 12]
    enable_selectivity=True,
    enable_cross_modal=True,
    cross_modal_pairs=None,                   # None=auto-pair, []=off, or explicit [("audio","visual")]
    enable_learning=True,
    keep_private_arrays=False,                # False -> clean JSON-serializable output
)

# Multi-seed / multi-speaker aggregation (preserves scalar metrics AND list-of-dict trajectories):
summary = aggregate_oscilloscope_runs([report_seed0, report_seed1], run_tags=[{"seed": 0}, {"seed": 1}])
```

---

## Adapters

- **Generic PyTorch (`bugscope.adapters`)**:
  - `PyTorchEncoderAdapter(module, name=..., input_spec=..., layer_names=None, complex_pair_output=False)`
  - `PyTorchNetworkAdapter(module, name=..., unit_layer=..., neuron_layer=..., complex_input_mode="real_imag_concat")`
- **Custom / Non-PyTorch Architectures**:
  - Implement `EncoderAdapter`, `NetworkAdapter`, or `LearningSnapshot` from `bugscope.contracts`, or pass any NumPy callable directly to the VNA, MSO, tap, and AST/math probes.

---

## Stage 1 Core Taps & Mathematical Analyzer

- **Passive Taps & Boundary Diffs (`taps.py`)**:
  - `TapRecorder`, `tap(name, value)`, `compare_boundary_tensors(a, b)`, `summarize_boundary_flow(records)`.
  - Overflow-, underflow-, subnormal-, and `longdouble`/`clongdouble`-safe norms, power ratios, cosine similarity, and Perfetto trace export (`to_perfetto_events()`).
  - Never masks positive underflow as exact `0.0` (emits `None` / `nan` under strict RFC 8259 JSON).
- **Callable AST Schematic & Empirical Math Prober (`analyzer.py`)**:
  - `analyze_callable_math_and_schematic(fn)`, `probe_empirical_math_properties(fn, x)`, `analyze_architecture(target, sample_inputs=...)`.
  - Extracts explicit `ComputationalSchematic` (tagged with `SCHEMATIC_NON_GEOMETRIC_NOTE`) plus read-only verified determinism, empirical affinity, scale homogeneity, scale invariance, and factored log-space local perturbation gain / relative sensitivity.

---

## Stage 2 Instruments & Offline Interactive Workbench

### VNA / Frequency-Response, Distortion, Waterfall & Opt-In Probes (`frequency_layer.py`)
- **`measure_vna_bode(fn, frequencies_hz, sample_rate, ...)`**:
  - Swept-sine steady-state OLS phasor projection (eliminating DC offset and non-integer-cycle leakage), magnitude- and fidelity-masked phase (`phase_valid`), and 3-point non-uniform Lagrange group delay (`-dphi/domega`) computed strictly within contiguous `phase_valid` runs (never bridging stopband/noise gaps; phase unwrapping requires adjacent spacing `df < 1 / (2 * |tau_g|)`).
- **`measure_broadband_coherence(x, y, sample_rate, nperseg=256, ...)`**:
  - Pure-NumPy multi-segment Welch magnitude-squared coherence $\gamma^2(f)$ and $H_1(f)$ transfer estimate (`n_segments >= 2` strictly enforced — refuses vacuous 1-segment coherence).
- **`measure_thd_sfdr(signal=... | fn=..., sample_rate=..., window="hann", ...)`**:
  - IEEE Std 1241 THD, THD+N, SINAD, ENOB, and mainlobe-integrated ENBW-unbiased SFDR with Nyquist harmonic aliasing folding, DC-mainlobe separation validation, and real/complex support.
- **`compute_spectral_waterfall(signal, sample_rate, ..., phase_mask_db=-40.0)`**:
  - Peak-scaled STFT power spectrogram (dB) with magnitude-masked instantaneous phase.
- **Opt-In Numerical Probes (default OFF — call explicitly):**
  - `probe_precision_diff(fn, x, low_dtype=np.float32, high_dtype=np.float64)` — preserves `longdouble`/`clongdouble`, guards output buffer aliasing (`copy=True`), reports relative L2 diff, max abs diff, and cosine similarity.
  - `probe_step_refinement(fn_with_dt, x, dt_base, refinement_factor=2, n_levels=3)` — factored log-space Richardson empirical convergence order $p = \log(e_k / e_{k+1}) / \log(r)$.

### MSO Digital Logic Lanes & 4-Panel Boundary Flow (`mso_layer.py`)
- **`extract_mso_digital_lanes(signals, threshold=0.0, hysteresis_low=None, hysteresis_high=None, ...)`**:
  - Boolean, threshold, Schmitt-trigger hysteresis, and complex-envelope digital lanes with rising/falling edges, duty cycle, run-length stats, and explicit `None` fault preservation for `NaN`/`Inf` (never silently coerced to `0`).
- **`build_four_panel_boundary_flow(recorder_or_records, sample_rate=1.0, saturation_abs_limit=None, ...)`**:
  - Synchronized 4-panel flow: (1) envelope/RMS & power ratios, (2) boundary `rel_l2_change`/`cos_sim` transfer, (3) peak-scaled spectral summary & magnitude-masked phase deltas, and (4) synchronized MSO health lanes (`finite_fault`, `near_zero`, `shape_changed`, `dtype_changed`, opt-in `saturation_alarm`).

### Offline Interactive HTML Workbench (`workbench.py`)
- **`build_workbench_bundle(...)`**, **`render_workbench_html(bundle)`**, **`save_workbench_html(bundle, output_path)`**:
  - Generates a 100% self-contained, zero-CDN, XSS-safe (`</script>` escaped), RFC 8259 strict-JSON interactive HTML/SVG/Canvas oscilloscope workbench with explicit `ACTIVE` vs `OMITTED` section badges, tab filtering, VNA Bode/group-delay/coherence plots, THD/SFDR spectrum, interactive Canvas waterfall (`Power dB` / `Masked Phase` toggle + cursor readout), MSO timing diagram, and schematic/probe tables.

---

## Reproducible Verification (Pinned 1-Thread CPU Determinism)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
  PYTHONPATH=src pytest -q -p no:cacheprovider tests

OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 \
```
