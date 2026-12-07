"""Step 0a/0b Slice 1 tests: centered SVD + complex phase/temporal destruction & residualized controls."""

from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from bugscope import analyze_operator_spectrum, audit_complex_phase_temporal_retention


def test_analyze_operator_spectrum_centering_removes_dc_offset():
    rng = np.random.default_rng(7)
    B, F = 80, 16
    # True rank-4 signal plus a large shared non-negative DC offset
    U = rng.standard_normal((B, 4))
    U = U - np.mean(U, axis=0, keepdims=True)
    Q, _ = np.linalg.qr(U)
    V = np.eye(4, F)
    signal = Q @ V  # exact 4 equal singular values
    dc_offset = np.full((1, F), 5.0, dtype=np.float64)
    A = signal + dc_offset

    uncentered = analyze_operator_spectrum(A)
    uncentered_explicit = analyze_operator_spectrum(A, center=False)
    centered = analyze_operator_spectrum(A, center=True)

    # Default center=False parity
    assert uncentered == uncentered_explicit
    assert uncentered["centered"] is False
    assert centered["centered"] is True

    # Uncentered is dominated by the shared DC offset
    assert uncentered["top1_energy_frac"] > 0.95
    assert uncentered["collapse_flag"] is True

    # Centered recovers the true rank-4 structure cleanly
    assert centered["rank90"] == 4
    assert abs(centered["top1_energy_frac"] - 0.25) < 1e-6
    assert centered["collapse_flag"] is False

    # Constant matrices (dyadic AND non-dyadic IEEE-754) centered yield exact zero spectrum without NaN
    for shape, val in [((10, 6), 3.25), ((7, 6), 0.1), ((10, 6), 0.3), ((11, 6), 1.0 / 3.0)]:
        const_res = analyze_operator_spectrum(np.full(shape, val, dtype=np.float64), center=True)
        assert const_res["all_finite"] is True
        assert const_res["rank90"] == 0
        assert const_res["top1_energy_frac"] == 0.0
        assert const_res["collapse_flag"] is False

    # Huge finite entries near 1e305 must not overflow np.mean when center=True
    big_res = analyze_operator_spectrum(A * 1e305, center=True)
    assert big_res["all_finite"] is True
    assert big_res["rank90"] == 4
    assert abs(big_res["top1_energy_frac"] - 0.25) < 1e-6

    # 1e308 Frobenius norm overflow must report all_finite=False, frob_norm=None, strict JSON safe
    huge_res = analyze_operator_spectrum(np.eye(4, dtype=np.float64) * 1e308, center=False)
    assert huge_res["all_finite"] is False
    assert huge_res["frob_norm"] is None
    json.dumps(huge_res, allow_nan=False)


def test_complex_phase_temporal_retention_phase_coded_synthetic():
    rng = np.random.default_rng(42)
    N, C, T = 80, 6, 12
    labels = np.array([i % 2 for i in range(N)], dtype=np.int64)
    t = np.arange(T, dtype=np.float64)[None, None, :]

    # Pure phase-coded signal: exact unit magnitude |z| == 1 everywhere
    base_phase = np.where(labels[:, None, None] == 0, 0.25, -2.10)
    freq = np.linspace(0.3, 0.9, C, dtype=np.float64)[None, :, None]
    jitter = rng.normal(0.0, 0.05, size=(N, C, T))
    Z = np.exp(1j * (base_phase + freq * t + jitter))
    Z_before = Z.copy()

    # Cross-modal target coupled directly to the complex real/imag pattern
    W_cm = rng.standard_normal((2 * C * T, 3))
    X_ri = np.concatenate([Z.real.reshape(N, -1), Z.imag.reshape(N, -1)], axis=1)
    targets = X_ri @ W_cm + rng.normal(0.0, 0.05, size=(N, 3))

    tr_idx = np.arange(0, 40, dtype=np.int64)
    te_idx = np.arange(40, 80, dtype=np.int64)

    res = audit_complex_phase_temporal_retention(
        Z,
        labels=labels,
        train_idx=tr_idx,
        test_idx=te_idx,
        cross_modal_targets=targets,
        seed=123,
        ridge_alpha=1.0,
    )

    # Read-only guarantee (dS == 0.0), exact determinism, and strict RFC 8259 JSON
    assert np.array_equal(Z, Z_before)
    res2 = audit_complex_phase_temporal_retention(
        Z,
        labels=labels,
        train_idx=tr_idx,
        test_idx=te_idx,
        cross_modal_targets=targets,
        seed=123,
        ridge_alpha=1.0,
    )
    assert res == res2
    json.dumps(res, allow_nan=False)

    # Amplitude preservation on phase_scrambled control
    assert res["all_finite"] is True
    assert res["phase_scramble_max_mag_err"] < 1e-12

    intact = res["conditions"]["intact"]
    p_scr = res["conditions"]["phase_scrambled"]
    t_shuf = res["conditions"]["time_shuffled"]
    noise = res["conditions"]["matched_noise"]
    d_phase = res["deltas_intact_minus_control"]["phase_scrambled"]
    d_time = res["deltas_intact_minus_control"]["time_shuffled"]

    # Intact phase carries near-perfect class, coherence, temporal order, and cross-modal R^2
    assert intact["temporal_phase_coherence_R"] > 0.95
    assert intact["sample_phase_coherence_R"] > 0.95
    assert intact["class_ridge_acc"] >= 0.95
    assert intact["mag_only_class_ridge_acc"] <= 0.65  # unit magnitude carries zero class info
    assert intact["temporal_order_ridge_acc"] >= 0.95
    assert intact["cross_modal_r2"] > 0.85

    # Incremental phase-over-magnitude: the RAW delta is large, and the multiplicity-adjusted
    # lower confidence bound (the reported `phase_incremental_*` value) is still positive.
    inc_mag_raw = res["phase_incremental_raw_delta"]
    inc_perm_raw = res["phase_incremental_vs_perm_raw_delta"]
    for key in ("class_ridge_acc", "temporal_order_ridge_acc", "cross_modal_r2"):
        assert inc_mag_raw[key] > 0.25, f"raw phase-over-magnitude gain too small on {key}"
        assert inc_perm_raw[key] > 0.25, f"raw permuted-residual gain too small on {key}"
        # The lower confidence bound must clear ZERO — that is the only derivable bar.
        # Requiring LCB > 0.25 would demand raw > 0.25 + z*se_k, with se_k per key because p is:
        # at n_test=40, family=4 accuracy keys (z=2.2414) that is 0.4670 for the two over_mag
        # accuracy keys (p=0.75), 0.4505 for the vs_perm class key (p=0.80), and 0.5006 at p=0.50
        # — i.e. a stronger effect bar than the 0.25 asserted above on the same raw delta.
        # Even the weakest LCB here (~0.1995 for vs_perm class_ridge_acc) is strictly > 0.0 and
        # below 0.25, so 0.0 is the only non-fitted LCB threshold.
        assert res["phase_incremental_over_mag"][key] > 0.0
        assert res["phase_incremental_vs_perm_residual"][key] > 0.0

    # Phase scrambling destroys phase coherence, class info, and cross-modal R^2
    assert p_scr["temporal_phase_coherence_R"] < 0.45
    assert p_scr["class_ridge_acc"] < 0.70
    assert d_phase["class_ridge_acc"] > 0.25
    assert d_phase["temporal_phase_coherence_R"] > 0.50
    assert d_phase["cross_modal_r2"] > 0.50

    # Time shuffling destroys forward-vs-reversed temporal order
    assert t_shuf["temporal_order_ridge_acc"] < 0.65
    assert d_time["temporal_order_ridge_acc"] > 0.30

    # Matched noise sits near random floor
    assert noise["temporal_phase_coherence_R"] < 0.45
    assert noise["class_ridge_acc"] < 0.70

    # sample_phase_coherence_R must use held-out te_idx strictly (perturbing tr_idx has 0 effect)
    Z_tr_pert = Z.copy()
    Z_tr_pert[tr_idx] = np.abs(Z_tr_pert[tr_idx]) * np.exp(1j * rng.uniform(-math.pi, math.pi, size=Z_tr_pert[tr_idx].shape))
    res_tr_pert = audit_complex_phase_temporal_retention(
        Z_tr_pert,
        labels=labels,
        train_idx=tr_idx,
        test_idx=te_idx,
        cross_modal_targets=targets,
        seed=123,
        ridge_alpha=1.0,
    )
    assert res_tr_pert["conditions"]["intact"]["sample_phase_coherence_R"] == intact["sample_phase_coherence_R"]


def test_complex_phase_temporal_retention_magnitude_only_negative_controls():
    """Step 0b negative controls: zero false positive on Z = A + 0j, Z = A*exp(i*pi/4), and Z = A*exp(i*U)."""
    rng = np.random.default_rng(2026)
    N, C, T = 100, 5, 10
    labels = np.array([i % 2 for i in range(N)], dtype=np.int64)
    tr_idx = np.arange(0, 50, dtype=np.int64)
    te_idx = np.arange(50, 100, dtype=np.int64)

    # Strong magnitude-only class signal + strong forward-vs-reversed magnitude ramp
    ramp = np.linspace(0.4, 1.6, T, dtype=np.float64)[None, None, :]
    amp = np.where(labels[:, None, None] == 0, 2.0, 0.7) * ramp + rng.normal(0.0, 0.08, size=(N, C, T))
    amp = np.maximum(amp, 0.05)

    # Cross-modal target strictly a function of magnitude |Z|
    W_cm = rng.standard_normal((C * T, 2))
    targets = amp.reshape(N, -1) @ W_cm + rng.normal(0.0, 0.05, size=(N, 2))

    # 1. Pure real magnitude-only: Z = A + 0j
    # 2. Constant non-zero phase: Z = A * exp(1j * pi/4) (temporal_phase_coherence_R == 1.0 mathematically expected)
    for name, Z_neg in [
        ("real_zero_phase", amp.astype(np.complex128)),
        ("const_phase_pi4", amp * np.exp(1j * (math.pi / 4.0))),
    ]:
        res = audit_complex_phase_temporal_retention(
            Z_neg,
            labels=labels,
            train_idx=tr_idx,
            test_idx=te_idx,
            cross_modal_targets=targets,
            seed=19,
            ridge_alpha=1.0,
        )
        assert res["all_finite"] is True
        json.dumps(res, allow_nan=False)

        intact = res["conditions"]["intact"]
        # Constant phase mathematically has temporal_phase_coherence_R == 1.0
        assert abs(intact["temporal_phase_coherence_R"] - 1.0) < 1e-12
        # Magnitude-only carries near-perfect accuracy across all 3 tasks
        reps = intact["representations"]
        assert reps["mag_only"]["class_ridge_acc"] >= 0.95
        assert reps["mag_only"]["temporal_order_ridge_acc"] >= 0.95
        assert reps["mag_only"]["cross_modal_r2"] > 0.90

        # Residualized phase-over-magnitude & permuted-residual baselines must show ZERO false positive (<= 0.02)
        for key in ("class_ridge_acc", "class_knn1_acc", "temporal_order_ridge_acc", "temporal_order_knn_acc", "cross_modal_r2"):
            assert res["phase_incremental_over_mag"][key] <= 0.02, f"{name} over_mag[{key}]={res['phase_incremental_over_mag'][key]}"
            assert res["phase_incremental_vs_perm_residual"][key] <= 0.02, f"{name} vs_perm[{key}]={res['phase_incremental_vs_perm_residual'][key]}"

    # 3. Random-phase magnitude-only: Z = A * exp(1j * U)
    Z_rand_phase = amp * np.exp(1j * rng.uniform(-math.pi, math.pi, size=amp.shape))
    res_rp = audit_complex_phase_temporal_retention(
        Z_rand_phase,
        labels=labels,
        train_idx=tr_idx,
        test_idx=te_idx,
        cross_modal_targets=targets,
        seed=23,
        ridge_alpha=1.0,
    )
    assert res_rp["all_finite"] is True
    json.dumps(res_rp, allow_nan=False)
    reps_rp = res_rp["conditions"]["intact"]["representations"]
    # mag_only recovers full signal even when ri_only is scrambled by random phase
    assert reps_rp["mag_only"]["class_ridge_acc"] >= 0.95
    assert reps_rp["mag_only"]["temporal_order_ridge_acc"] >= 0.95
    assert reps_rp["mag_only"]["cross_modal_r2"] > 0.90
    # Residualized phase adds <= 0.02 over mag_only and vs matched-dim permuted residual across all 3 tasks
    for key in ("class_ridge_acc", "temporal_order_ridge_acc", "cross_modal_r2"):
        assert res_rp["phase_incremental_over_mag"][key] <= 0.02
        assert res_rp["phase_incremental_vs_perm_residual"][key] <= 0.02


def test_complex_phase_temporal_retention_sparse_rayleigh_matching():
    """Temporally sparse random-phase traces must match support in matched_noise (no Rayleigh floor bias)."""
    rng = np.random.default_rng(88)
    N, C, T = 40, 4, 24
    # Only 4 consecutive frames active per (n, c) with random phases -> M=3 adjacent transitions
    Z_sparse = np.zeros((N, C, T), dtype=np.complex128)
    Z_sparse[:, :, 5:9] = np.exp(1j * rng.uniform(-math.pi, math.pi, size=(N, C, 4)))
    res = audit_complex_phase_temporal_retention(
        Z_sparse, train_idx=np.arange(20), test_idx=np.arange(20, 40), seed=5, mag_floor=1e-6
    )
    assert res["all_finite"] is True
    # Because matched_noise matches active support, Rayleigh coherence floor is equal (delta near 0, not > 0.15)
    d_r = abs(res["deltas_intact_minus_control"]["matched_noise"]["temporal_phase_coherence_R"])
    assert d_r < 0.12


def test_complex_phase_temporal_retention_rejects_invalid_inputs():
    Z = np.ones((10, 2, 4), dtype=np.complex128)
    with pytest.raises(ValueError, match="disjoint"):
        audit_complex_phase_temporal_retention(
            Z,
            train_idx=np.array([0, 1, 2, 3, 4]),
            test_idx=np.array([4, 5, 6, 7]),
        )
    with pytest.raises(ValueError, match="both be provided"):
        audit_complex_phase_temporal_retention(Z, train_idx=np.array([0, 1, 2]))
    with pytest.raises(ValueError, match="out of bounds"):
        audit_complex_phase_temporal_retention(
            Z, train_idx=np.array([-1, 0, 1]), test_idx=np.array([2, 3, 9])
        )
    with pytest.raises(ValueError, match="integer dtype"):
        audit_complex_phase_temporal_retention(
            Z, train_idx=np.array([True, False, True]), test_idx=np.array([False, True, False])
        )
    with pytest.raises(ValueError, match="ridge_alpha"):
        audit_complex_phase_temporal_retention(Z, ridge_alpha=-1.0)
    with pytest.raises(ValueError, match="mag_floor"):
        audit_complex_phase_temporal_retention(Z, mag_floor=float("nan"))
    with pytest.raises(ValueError, match="mag_floor"):
        audit_complex_phase_temporal_retention(Z, mag_floor=-1e-6)


def test_complex_phase_temporal_retention_edge_cases():
    rng = np.random.default_rng(314)
    # T == 0 empty time axis must not crash
    res_t0 = audit_complex_phase_temporal_retention(np.zeros((6, 2, 0), dtype=np.complex128), seed=1)
    assert res_t0["all_finite"] is True
    assert res_t0["conditions"]["intact"]["temporal_phase_coherence_R"] == 0.0
    json.dumps(res_t0, allow_nan=False)

    # T == 2 has only 1 adjacent phase difference -> temporal_phase_coherence_R must be 0.0 (not trivial 1.0)
    Z_t2 = rng.standard_normal((12, 3, 2)) + 1j * rng.standard_normal((12, 3, 2))
    res_t2 = audit_complex_phase_temporal_retention(Z_t2, seed=2)
    assert res_t2["conditions"]["intact"]["temporal_phase_coherence_R"] == 0.0
    assert res_t2["conditions"]["matched_noise"]["temporal_phase_coherence_R"] == 0.0

    # Large finite |Z| ~ 1e160 AND tiny finite |Z| ~ 1e-200 must run with ZERO warnings
    lbl = np.array([i % 2 for i in range(16)], dtype=np.int64)
    Z_unit = rng.standard_normal((16, 3, 6)) + 1j * rng.standard_normal((16, 3, 6))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="warn"):
            res_big = audit_complex_phase_temporal_retention(
                Z_unit * 1e160, labels=lbl, train_idx=np.arange(8), test_idx=np.arange(8, 16), seed=3
            )
            res_tiny = audit_complex_phase_temporal_retention(
                Z_unit * 1e-200, labels=lbl, train_idx=np.arange(8), test_idx=np.arange(8, 16), seed=3, mag_floor=0.0
            )
    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert res_big["all_finite"] is True
    assert res_tiny["all_finite"] is True
    assert np.isfinite(res_big["conditions"]["matched_noise"]["class_ridge_acc"])
    assert np.isfinite(res_tiny["conditions"]["intact"]["class_ridge_acc"])
    json.dumps(res_big, allow_nan=False)
    json.dumps(res_tiny, allow_nan=False)

    # Non-finite cross_modal_targets must report all_finite=False and strict JSON safe
    cm_bad = np.zeros((16, 2), dtype=np.float64)
    cm_bad[0, 0] = np.nan
    res_nan = audit_complex_phase_temporal_retention(
        Z_unit, cross_modal_targets=cm_bad, train_idx=np.arange(8), test_idx=np.arange(8, 16), seed=3
    )
    assert res_nan["all_finite"] is False
    json.dumps(res_nan, allow_nan=False)

    # Zero test-scale leakage: scaling a single test sample along true linear target must preserve R^2 ~ 1.0
    Z_lin = rng.standard_normal((40, 2, 4)) + 1j * rng.standard_normal((40, 2, 4))
    W_lin = rng.standard_normal((2 * 2 * 4, 2))
    Z_lin_scaled = Z_lin.copy()
    Z_lin_scaled[20] *= 100.0
    X_lin = np.concatenate([Z_lin_scaled.real.reshape(40, -1), Z_lin_scaled.imag.reshape(40, -1)], axis=1)
    Y_lin = X_lin @ W_lin
    res_noleak = audit_complex_phase_temporal_retention(
        Z_lin_scaled,
        cross_modal_targets=Y_lin,
        train_idx=np.arange(20),
        test_idx=np.arange(20, 40),
        ridge_alpha=1e-2,
        seed=4,
    )
    assert res_noleak["conditions"]["intact"]["cross_modal_r2"] > 0.999
