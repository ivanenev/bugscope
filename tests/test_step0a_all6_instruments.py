"""Step 0a/0b synthetic ground-truth validation for the remaining 4 bugscope instruments.

Covers:
  - evaluate_operator_null_ensemble (K >= 10 graph-preserving non-negative null, symmetric & directed)
  - audit_clipped_population_probes (per-neuron clip freq + capacity-matched fairness, zero leakage)
  - analyze_coupling_graph (communities/bridge density, E/I balance, hubs, edge saturation, modularity)
  - audit_gating_utilization (singleton bypass collapse vs active multi-input conjunctive gating)
  - ridge_regression_r2 (held-out multi-output R^2)
"""

from __future__ import annotations

import json
import warnings

import numpy as np
import pytest

from bugscope import (
    analyze_coupling_graph,
    audit_clipped_population_probes,
    audit_gating_utilization,
    evaluate_operator_null_ensemble,
    probe_linear_and_knn,
    ridge_regression_r2,
    standardize_features_train_only,
)


def test_evaluate_operator_null_ensemble_symmetric_and_directed():
    rng = np.random.default_rng(17)
    N, B = 24, 60

    # 1. Symmetric sparse non-negative operator with 2 strong communities (blocks 0..11 and 12..23)
    G_sym = np.zeros((N, N), dtype=np.float64)
    for blk in (range(0, 12), range(12, 24)):
        for i in blk:
            for j in blk:
                if i < j and rng.random() < 0.55:
                    w = float(rng.uniform(0.3, 1.0))
                    G_sym[i, j] = w
                    G_sym[j, i] = w
    # Sparse bridge edges
    for i in range(0, 12):
        for j in range(12, 24):
            if rng.random() < 0.05:
                w = float(rng.uniform(0.1, 0.4))
                G_sym[i, j] = w
                G_sym[j, i] = w
    np.fill_diagonal(G_sym, rng.uniform(0.1, 0.5, size=N))

    drive = np.abs(rng.standard_normal((B, N))) + 0.1
    drive_before = drive.copy()
    G_before = G_sym.copy()

    res = evaluate_operator_null_ensemble(drive, G_sym, n_realizations=10, seed=7, rewire_passes=12)
    res2 = evaluate_operator_null_ensemble(drive, G_sym, n_realizations=10, seed=7, rewire_passes=12)

    assert res == res2  # exact determinism
    assert np.array_equal(drive, drive_before)  # dS == 0.0
    assert np.array_equal(G_sym, G_before)
    assert res["all_finite"] is True
    assert res["n_realizations"] == 10

    pa = res["preservation_audit"]
    assert pa["max_density_err"] == 0.0
    assert pa["max_degree_l1_err"] == 0
    assert pa["max_spectral_radius_rel_err"] < 1e-6
    assert pa["mean_edge_rewire_frac"] > 0.25

    # Centered comparison structure present and finite
    cen_top1 = res["comparison"]["centered"]["top1_energy_frac"]
    assert np.isfinite(cen_top1["observed"])
    assert np.isfinite(cen_top1["null_mean"])
    assert cen_top1["null_std"] >= 0.0

    # 2. Directed non-negative operator
    G_dir = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            if i != j and rng.random() < 0.25:
                G_dir[i, j] = float(rng.uniform(0.2, 1.0))
    res_dir = evaluate_operator_null_ensemble(drive, G_dir, n_realizations=10, seed=9, transpose_op=True)
    pa_dir = res_dir["preservation_audit"]
    assert pa_dir["max_density_err"] == 0.0
    assert pa_dir["max_degree_l1_err"] == 0
    assert pa_dir["max_spectral_radius_rel_err"] < 1e-6
    assert pa_dir["mean_edge_rewire_frac"] > 0.40

    # Rejects negative entries
    G_bad = G_dir.copy()
    G_bad[0, 1] = -0.5
    with pytest.raises(ValueError, match="non-negative"):
        evaluate_operator_null_ensemble(drive, G_bad, n_realizations=2)


def test_audit_clipped_population_probes_capacity_matched_fairness():
    rng = np.random.default_rng(101)
    N, F = 120, 40
    labels = np.array([i % 2 for i in range(N)], dtype=np.int64)
    tr_idx = np.arange(0, 60, dtype=np.int64)
    te_idx = np.arange(60, 120, dtype=np.int64)

    # Units 0..29 (30 units): carry strong class signal in pre_act, clipped on >= 85% of samples
    # Units 30..39 (10 units): carry pure noise in pre_act, never clipped (surviving)
    pre_act = rng.normal(0.0, 0.25, size=(N, F))
    cls_sign = np.where(labels == 0, 1.0, -1.0)[:, None]
    pre_act[:, :30] += 1.2 * cls_sign + 2.5  # positive active magnitudes with strong class signal
    pre_act[:, 30:] += 2.5                   # positive active magnitudes with zero class signal

    post_act = pre_act.copy()
    # Clip units 0..29 on 90% of samples (deterministic mask)
    clip_mask = rng.random((N, 30)) < 0.90
    post_act[:, :30][clip_mask] = 0.0

    # Cross-modal target coupled strictly to clipped units 0..29
    W_cm = rng.standard_normal((30, 2))
    targets = pre_act[:, :30] @ W_cm + rng.normal(0.0, 0.1, size=(N, 2))

    pre_before = pre_act.copy()
    post_before = post_act.copy()

    res = audit_clipped_population_probes(
        pre_act,
        post_act,
        labels,
        tr_idx,
        te_idx,
        cross_modal_targets=targets,
        clip_freq_thresh=0.50,
        n_subsamples=8,
        ridge_alpha=1.0,
        seed=11,
    )
    res2 = audit_clipped_population_probes(
        pre_act,
        post_act,
        labels,
        tr_idx,
        te_idx,
        cross_modal_targets=targets,
        clip_freq_thresh=0.50,
        n_subsamples=8,
        ridge_alpha=1.0,
        seed=11,
    )
    assert res == res2
    assert np.array_equal(pre_act, pre_before)
    assert np.array_equal(post_act, post_before)

    assert res["n_frequently_clipped"] == 30
    assert res["n_surviving"] == 10
    assert res["matched_dim"] == 10

    # Capacity-matched pre_act: clipped population (at dim=10) carries real class + cross-modal signal
    m_pre_clip = res["capacity_matched_probes"]["pre_act"]["frequently_clipped"]["metrics"]
    m_pre_surv = res["capacity_matched_probes"]["pre_act"]["surviving"]["metrics"]
    m_post_clip = res["capacity_matched_probes"]["post_act"]["frequently_clipped"]["metrics"]

    assert m_pre_clip["ridge_clf"]["mean"] > 0.90
    assert m_pre_surv["ridge_clf"]["mean"] < 0.70
    assert m_pre_clip["cross_modal_r2"]["mean"] > 0.75
    assert m_pre_surv["cross_modal_r2"]["mean"] < 0.25

    # Clipping destroys the signal in post_act
    assert m_post_clip["ridge_clf"]["mean"] < m_pre_clip["ridge_clf"]["mean"] - 0.15

    with pytest.raises(ValueError, match="disjoint"):
        audit_clipped_population_probes(
            pre_act, post_act, labels, np.array([0, 1, 2]), np.array([2, 3, 4])
        )


def test_analyze_coupling_graph_communities_ei_hubs_saturation():
    N = 20
    W = np.zeros((N, N), dtype=np.float64)
    groups = np.array([0] * 10 + [1] * 10, dtype=np.int64)

    # Dense excitatory within-group blocks (some saturated at cap=1.0)
    for blk in (range(0, 10), range(10, 20)):
        for i in blk:
            for j in blk:
                if i != j:
                    W[i, j] = 1.0 if (i % 3 == 0) else 0.5
    # Sparse inhibitory cross-group bridges
    W[0, 10] = -0.4
    W[10, 0] = -0.4
    W[1, 11] = -0.4
    W[11, 1] = -0.4

    res = analyze_coupling_graph(W, group_labels=groups, max_cap=1.0, sat_frac_thresh=0.95)
    assert res["all_finite"] is True
    assert res["num_nodes"] == 20
    assert res["ei_balance"]["pos_edge_count"] == 180
    assert res["ei_balance"]["neg_edge_count"] == 4
    assert res["ei_balance"]["signed_balance"] > 0.90
    assert res["community_structure"]["within_group_density"] > res["community_structure"]["bridge_edge_density"]
    assert res["community_structure"]["modularity_Q"] > 0.40
    assert 0.30 < res["edge_saturation"]["saturated_edge_frac"] < 0.45
    assert res["spectral_radius"] > 1.0


def test_audit_gating_utilization_singleton_vs_active_conjunction():
    rng = np.random.default_rng(5)
    pre = rng.standard_normal((32, 16))

    # Case A: Phase 6E-like singleton bypass collapse + saturated gates + identity no-op
    gates_sat = np.where(rng.random((32, 16)) > 0.5, 1.0, 0.0)
    res_collapse = audit_gating_utilization(
        branch_sizes=[1] * 50,
        gate_values=gates_sat,
        pre_gate=pre,
        post_gate=pre.copy(),
    )
    assert res_collapse["topology"]["singleton_bypass_collapse_flag"] is True
    assert res_collapse["topology"]["multi_input_branch_frac"] == 0.0
    assert res_collapse["gate_activations"]["total_saturated_frac"] == 1.0
    assert res_collapse["causal_modulation"]["effective_noop_flag"] is True
    assert res_collapse["causal_modulation"]["rel_l2_modulation"] == 0.0

    # Case B: Genuine multi-input conjunctive gating with active midband modulation
    gates_mid = rng.uniform(0.25, 0.75, size=(32, 16))
    post = pre * gates_mid
    res_active = audit_gating_utilization(
        branch_sizes=[2, 3, 4, 3, 2],
        gate_values=gates_mid,
        pre_gate=pre,
        post_gate=post,
    )
    assert res_active["topology"]["singleton_bypass_collapse_flag"] is False
    assert res_active["topology"]["multi_input_branch_frac"] == 1.0
    assert res_active["gate_activations"]["midband_active_frac"] == 1.0
    assert res_active["causal_modulation"]["effective_noop_flag"] is False
    assert res_active["causal_modulation"]["rel_l2_modulation"] > 0.30


def test_ridge_regression_r2_ground_truth():
    rng = np.random.default_rng(99)
    X = rng.standard_normal((80, 6))
    W = rng.standard_normal((6, 2))
    Y = X @ W + rng.normal(0.0, 0.05, size=(80, 2))
    r2 = ridge_regression_r2(X[:40], Y[:40], X[40:], Y[40:], ridge_alpha=1e-2)
    assert r2 > 0.98

    # 1D y_tr with 2D (N, 1) y_te must match identically (no silent broadcasting corruption)
    y1 = Y[:, 0]
    r2_1d = ridge_regression_r2(X[:40], y1[:40], X[40:], y1[40:], ridge_alpha=1e-2)
    r2_mixed = ridge_regression_r2(X[:40], y1[:40], X[40:], y1[40:, None], ridge_alpha=1e-2)
    assert abs(r2_1d - r2_mixed) < 1e-12

    # Non-finite input returns nan cleanly; empty (N, 0) target returns 0.0 cleanly
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    assert np.isnan(ridge_regression_r2(X_nan[:40], Y[:40], X[40:], Y[40:]))
    assert ridge_regression_r2(X[:40], np.zeros((40, 0)), X[40:], np.zeros((40, 0))) == 0.0

    # Zero test-split scale leakage: huge test sample on true hyperplane must preserve R^2 ~ 1.0
    X_te_big = X[40:].copy()
    X_te_big[0] *= 1e10
    Y_te_big = X_te_big @ W
    r2_big_te = ridge_regression_r2(X[:40], X[:40] @ W, X_te_big, Y_te_big, ridge_alpha=1e-2)
    assert r2_big_te > 0.999


def test_step0a_audit_regression_guards():
    rng = np.random.default_rng(77)

    # 1. Paired subsampling exact 0.0 diff on unmodified units + zero test-set leakage
    N, F = 80, 30
    lbl = np.array([i % 2 for i in range(N)], dtype=np.int64)
    tr, te = np.arange(40), np.arange(40, 80)
    pre = np.abs(rng.standard_normal((N, F))) + 1.0
    post = pre.copy()
    # Clip only units 0..9 (10 clipped, 20 surviving -> surviving pool > matched_dim=10!)
    post[:, :10] = 0.0
    res_pair = audit_clipped_population_probes(pre, post, lbl, tr, te, n_subsamples=6, seed=5)
    assert res_pair["all_finite"] is True
    assert res_pair["capacity_matched_probes"]["pre_act"]["surviving"] == res_pair["capacity_matched_probes"]["post_act"]["surviving"]

    # Perturbing post_act[te] must NOT change train-derived unit partition counts
    post_te_pert = post.copy()
    post_te_pert[te, 10:] = 0.0
    res_leak = audit_clipped_population_probes(pre, post_te_pert, lbl, tr, te, n_subsamples=6, seed=5)
    assert res_leak["n_frequently_clipped"] == res_pair["n_frequently_clipped"]
    assert res_leak["n_surviving"] == res_pair["n_surviving"]

    # Non-finite pre_act returns all_finite=False cleanly; negative index raises ValueError
    pre_nan = pre.copy()
    pre_nan[0, 0] = np.nan
    assert audit_clipped_population_probes(pre_nan, post, lbl, tr, te)["all_finite"] is False
    with pytest.raises(ValueError, match="out of bounds"):
        audit_clipped_population_probes(pre, post, lbl, np.array([-1, 0, 1]), np.array([2, 3, 79]))

    # 2. evaluate_operator_null_ensemble: N==0, asymmetric tiny edge, complex rejection, sd==0 z-score=None
    res_n0 = evaluate_operator_null_ensemble(np.zeros((4, 0)), np.zeros((0, 0)), n_realizations=3)
    assert res_n0["all_finite"] is True and res_n0["operator_shape"] == [0, 0]

    G_asym = np.zeros((6, 6), dtype=np.float64)
    G_asym[0, 1] = G_asym[1, 0] = 1.0
    G_asym[2, 3] = 5e-11  # > zero_thresh=1e-12, <= 1e-10 * peak -> must stay directed!
    res_asym = evaluate_operator_null_ensemble(rng.standard_normal((10, 6)), G_asym, n_realizations=4, seed=1)
    assert res_asym["preservation_audit"]["max_density_err"] == 0.0
    assert res_asym["preservation_audit"]["max_degree_l1_err"] == 0

    with pytest.raises(ValueError, match="complex"):
        evaluate_operator_null_ensemble(np.ones((4, 3)), np.eye(3, dtype=np.complex128))

    # 3. analyze_coupling_graph: 1-community modularity_Q == 0.0 even with sub-threshold noise + complex rejection
    W_noisy = np.full((6, 6), 5e-4, dtype=np.float64)
    W_noisy[0, 1] = 2.0
    W_noisy[1, 0] = 2.0
    res_cg = analyze_coupling_graph(W_noisy, zero_thresh=1e-2, group_labels=np.zeros(6, dtype=np.int64))
    assert abs(res_cg["community_structure"]["modularity_Q"]) < 1e-12
    assert res_cg["hub_concentration"]["top10pct_hub_weight_share"] <= 1.0 + 1e-12
    with pytest.raises(ValueError, match="complex"):
        analyze_coupling_graph(np.eye(3, dtype=np.complex128))

    # 4. audit_gating_utilization: uint8 no wraparound + zero pre_gate rel_l2_modulation is None
    res_u8 = audit_gating_utilization(
        pre_gate=np.array([10, 20], dtype=np.uint8),
        post_gate=np.array([5, 10], dtype=np.uint8),
    )
    assert abs(res_u8["causal_modulation"]["max_abs_diff"] - 10.0) < 1e-12
    assert abs(res_u8["causal_modulation"]["rel_l2_modulation"] - 0.5) < 1e-12

    res_zpre = audit_gating_utilization(
        pre_gate=np.zeros((4, 4), dtype=np.float64),
        post_gate=np.ones((4, 4), dtype=np.float64),
    )
    assert res_zpre["all_finite"] is True
    assert res_zpre["causal_modulation"]["rel_l2_modulation"] is None
    assert res_zpre["causal_modulation"]["effective_noop_flag"] is False
    json.dumps(res_zpre, allow_nan=False)


def test_critical2_per_column_peak_scaled_standardization_and_equal_snr():
    """Critical #2: 5x equal-SNR amplitude invariance, mixed 1.0 + 1e-10 features, 1e-16 dust, extreme scales."""
    rng = np.random.default_rng(512)
    N = 120
    tr, te = np.arange(60), np.arange(60, 120)

    # 1. Exact 5x equal-SNR amplitude invariance in ridge_regression_r2 & audit_clipped_population_probes
    base = rng.standard_normal((N, 10))
    W = rng.standard_normal((10, 2))
    Y = base @ W + rng.normal(0.0, 0.05, size=(N, 2))
    r2_1x = ridge_regression_r2(base[tr], Y[tr], base[te], Y[te], ridge_alpha=10.0)
    r2_02x = ridge_regression_r2((0.2 * base)[tr], Y[tr], (0.2 * base)[te], Y[te], ridge_alpha=10.0)
    r2_tiny = ridge_regression_r2((1e-200 * base)[tr], (1e-200 * Y)[tr], (1e-200 * base)[te], (1e-200 * Y)[te], ridge_alpha=10.0)
    r2_huge = ridge_regression_r2((1e200 * base)[tr], (1e200 * Y)[tr], (1e200 * base)[te], (1e200 * Y)[te], ridge_alpha=10.0)
    assert abs(r2_1x - r2_02x) < 1e-10
    assert abs(r2_1x - r2_tiny) < 1e-10
    assert abs(r2_1x - r2_huge) < 1e-10

    # Equal-SNR clipped vs surviving populations differing ONLY by 5x pre-clip std
    lbl = np.array([i % 2 for i in range(N)], dtype=np.int64)
    pre = np.zeros((N, 20), dtype=np.float64)
    pre[:, :10] = 0.04 * base + 1.0   # smaller amplitude (5x smaller std), will be clipped
    pre[:, 10:] = 0.20 * base + 2.0   # larger amplitude (5x larger std), surviving
    post = pre.copy()
    post[:, :10] = 0.0  # clip units 0..9 completely
    res_eq = audit_clipped_population_probes(
        pre, post, lbl, tr, te, cross_modal_targets=Y, n_subsamples=4, ridge_alpha=10.0, seed=7
    )
    assert res_eq["all_finite"] is True
    r2_clip = res_eq["capacity_matched_probes"]["pre_act"]["frequently_clipped"]["metrics"]["cross_modal_r2"]["mean"]
    r2_surv = res_eq["capacity_matched_probes"]["pre_act"]["surviving"]["metrics"]["cross_modal_r2"]["mean"]
    assert abs(r2_clip - r2_surv) < 1e-9

    # 2. Mixed 1.0 + 1e-10 features (both kept) + 1e-16 zero-dust + constant column (both dropped)
    x_sig = rng.standard_normal((N, 2))
    y_from_1e10 = (x_sig[:, 1:2] * 3.0) + rng.normal(0.0, 0.02, size=(N, 1))
    lbl_from_1e10 = (x_sig[:, 1] > 0.0).astype(np.int64)
    X_mix = np.column_stack([
        x_sig[:, 0] * 1.0,                                # col 0: scale 1.0 (kept)
        x_sig[:, 1] * 1e-10,                              # col 1: scale 1e-10 > 1e-12 (kept, carries target!)
        rng.normal(0.0, 1e-16, size=N),                   # col 2: 1e-16 zero-dust <= 1e-12 * 1.0 (dropped!)
        np.full(N, 5.0, dtype=np.float64),                # col 3: constant (dropped!)
        np.zeros(N, dtype=np.float64),                    # col 4: exact zero (dropped!)
    ])
    z_tr, z_te, info = standardize_features_train_only(X_mix[tr], X_mix[te])
    assert info["n_active_features"] == 2
    assert info["n_dropped_features"] == 3
    assert list(info["active_mask"]) == [True, True, False, False, False]

    r2_diag = ridge_regression_r2(X_mix[tr], y_from_1e10[tr], X_mix[te], y_from_1e10[te], ridge_alpha=0.1, return_diagnostics=True)
    assert r2_diag["n_active_features"] == 2
    assert r2_diag["n_dropped_features"] == 3
    assert r2_diag["r2"] > 0.98

    p_mix = probe_linear_and_knn(X_mix[tr], lbl_from_1e10[tr], X_mix[te], lbl_from_1e10[te], ridge_alpha=0.1)
    assert p_mix["n_active_features"] == 2
    assert p_mix["n_dropped_features"] == 3
    assert p_mix["ridge_clf"] >= 0.90

    # Zero warnings under np.errstate(all="warn") at 1e200 and 1e-200
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="warn"):
            p_big = probe_linear_and_knn(base[tr] * 1e200, lbl[tr], base[te] * 1e200, lbl[te], ridge_alpha=1.0)
            p_sml = probe_linear_and_knn(base[tr] * 1e-200, lbl[tr], base[te] * 1e-200, lbl[te], ridge_alpha=1.0)
    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert abs(p_big["ridge_clf"] - p_sml["ridge_clf"]) < 1e-12
    assert abs(p_big["knn1_cos"] - p_sml["knn1_cos"]) < 1e-12


def test_critical3_null_operator_threshold_symmetry_scale_and_propagator():
    """Critical #3: threshold first, relative symmetry, no edge clamping, weight-shape vs abs diff, custom propagator."""
    rng = np.random.default_rng(333)
    N, B = 10, 30
    drive = np.abs(rng.standard_normal((B, N))) + 0.1

    # 1. Small-scale 9:1 asymmetric directed graph must NOT be misclassified as symmetric
    G_tiny_dir = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        for j in range(N):
            if i != j and rng.random() < 0.35:
                G_tiny_dir[i, j] = 1e-11 if i < j else 9e-11
    res_tdir = evaluate_operator_null_ensemble(drive, G_tiny_dir, n_realizations=6, seed=3, zero_thresh=0.0)
    assert res_tdir["all_finite"] is True
    pa = res_tdir["preservation_audit"]
    assert pa["max_density_err"] == 0.0
    assert pa["max_degree_l1_err"] == 0
    assert pa["max_spectral_radius_rel_err"] < 1e-6
    assert pa["max_norm_weight_shape_rel_err"] < 1e-12
    assert pa["max_abs_weight_rel_err"] >= 0.0
    json.dumps(res_tdir, allow_nan=False)

    # 2. Edge just above zero_thresh (1.05e-12 > 1e-12) must remain nonzero (> 0.0) even when scale < 1
    G_edge = np.zeros((8, 8), dtype=np.float64)
    for i in range(8):
        G_edge[i, (i + 1) % 8] = 0.8
        G_edge[i, (i + 2) % 8] = 0.4
    G_edge[0, 3] = 1.05e-12
    # Add sub-threshold noise that must be zeroed BEFORE rho_orig is computed
    G_edge[4, 7] = 5e-13
    res_edge = evaluate_operator_null_ensemble(drive[:, :8], G_edge, n_realizations=8, seed=11, zero_thresh=1e-12)
    pa_e = res_edge["preservation_audit"]
    assert pa_e["max_density_err"] == 0.0
    assert pa_e["max_degree_l1_err"] == 0
    assert pa_e["max_spectral_radius_rel_err"] < 1e-6
    assert pa_e["max_norm_weight_shape_rel_err"] < 1e-12

    # 3. Custom 4-hop contractive clipped propagator (4-hop contractive clipped dynamics)
    def contractive_4hop(d_in: np.ndarray, op: np.ndarray) -> np.ndarray:
        x = d_in.copy()
        for _ in range(4):
            x = np.clip(d_in + 0.35 * (x @ op.T), 0.0, 1.0)
        return np.clip(0.35 * (x @ op.T), 0.0, 1.0)

    G_mod = np.zeros((N, N), dtype=np.float64)
    G_mod[:5, :5] = 0.25
    G_mod[5:, 5:] = 0.25
    np.fill_diagonal(G_mod, 0.0)
    res_prop = evaluate_operator_null_ensemble(
        drive, G_mod, n_realizations=5, seed=4, propagator=contractive_4hop
    )
    assert res_prop["all_finite"] is True
    assert res_prop["custom_propagator"] is True
    json.dumps(res_prop, allow_nan=False)


def test_critical5_complex_correlation_and_remaining_invariants():
    """Critical #5 complex_real_corr & complex_mag_corr + coupling graph 1e200 & validation guards."""
    rng = np.random.default_rng(707)

    # 1. Non-constant complex a, b = 1j * a -> complex_real_corr == 0.0, complex_mag_corr == 1.0
    a_nc = rng.standard_normal((6, 6)) + 1j * rng.standard_normal((6, 6))
    b_rot = 1j * a_nc
    res_rot = audit_gating_utilization(pre_gate=a_nc, post_gate=b_rot)
    assert res_rot["all_finite"] is True
    cm_rot = res_rot["causal_modulation"]
    assert abs(cm_rot["complex_real_corr"] - 0.0) < 1e-12
    assert abs(cm_rot["complex_mag_corr"] - 1.0) < 1e-12
    assert abs(cm_rot["pearson_corr"] - 0.0) < 1e-12
    json.dumps(res_rot, allow_nan=False)

    # 2. Constant a = ones((4, 4)), b = 1j * a -> None, strict RFC 8259 JSON
    a_const = np.ones((4, 4), dtype=np.complex128)
    res_const = audit_gating_utilization(pre_gate=a_const, post_gate=1j * a_const)
    assert res_const["all_finite"] is True
    cm_const = res_const["causal_modulation"]
    assert cm_const["complex_real_corr"] is None
    assert cm_const["complex_mag_corr"] is None
    assert cm_const["pearson_corr"] is None
    json.dumps(res_const, allow_nan=False)

    # 3. Scale safety at 1e200 and 1e-200 with zero warnings & strict JSON
    pre_u = rng.standard_normal((8, 4)) + 1.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="warn"):
            r_g_big = audit_gating_utilization(
                gate_values=np.array([1.0, 2.0]) * 1e200,
                pre_gate=pre_u * 1e200,
                post_gate=pre_u * 0.5e200,
            )
            r_g_sml = audit_gating_utilization(
                pre_gate=pre_u * 1e-200,
                post_gate=pre_u * 0.5e-200,
            )
            W_asym = np.array([[0.0, 1.0, 0.2], [0.4, 0.0, 0.6], [0.1, 0.3, 0.0]])
            r_cg_big = analyze_coupling_graph(W_asym * 1e200, group_labels=np.array([0, 0, 0]))
    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert r_g_big["all_finite"] is True
    assert abs(r_g_big["causal_modulation"]["rel_l2_modulation"] - 0.5) < 1e-12
    assert abs(r_g_sml["causal_modulation"]["rel_l2_modulation"] - 0.5) < 1e-12
    assert r_g_sml["causal_modulation"]["effective_noop_flag"] is False
    assert r_cg_big["all_finite"] is True
    assert abs(r_cg_big["community_structure"]["modularity_Q"]) < 1e-12
    assert r_cg_big["community_structure"]["within_to_bridge_density_ratio"] is None
    json.dumps(r_g_big, allow_nan=False)
    json.dumps(r_g_sml, allow_nan=False)
    json.dumps(r_cg_big, allow_nan=False)

    # 4. analyze_coupling_graph sub-threshold matrix -> num_nonzero_edges==0 and spectral_radius==0.0
    r_sub = analyze_coupling_graph(np.full((6, 6), 5e-4, dtype=np.float64), zero_thresh=1e-2)
    assert r_sub["num_nonzero_edges"] == 0
    assert r_sub["spectral_radius"] == 0.0

    # 5. Strict validation guards across audit_gating_utilization & audit_clipped_population_probes
    with pytest.raises(ValueError, match="branch_sizes"):
        audit_gating_utilization(branch_sizes=[0, 1])
    with pytest.raises(ValueError, match="branch_sizes"):
        audit_gating_utilization(branch_sizes=[-2, 1])
    with pytest.raises(ValueError, match="branch_sizes"):
        audit_gating_utilization(branch_sizes=[True, 2])
    with pytest.raises(ValueError, match="real-valued"):
        audit_gating_utilization(gate_values=np.array([1.0 + 2.0j]))
    with pytest.raises(ValueError, match="sat_low"):
        audit_gating_utilization(gate_values=np.array([0.5]), sat_low=0.8, sat_high=0.2)

    pre_ok = np.ones((20, 4), dtype=np.float64)
    lbl_ok = np.array([i % 2 for i in range(20)], dtype=np.int64)
    with pytest.raises(ValueError, match="n_subsamples"):
        audit_clipped_population_probes(pre_ok, pre_ok, lbl_ok, np.arange(10), np.arange(10, 20), n_subsamples=0)
    with pytest.raises(ValueError, match="clip_freq_thresh"):
        audit_clipped_population_probes(pre_ok, pre_ok, lbl_ok, np.arange(10), np.arange(10, 20), clip_freq_thresh=float("nan"))
    with pytest.raises(ValueError, match="ridge_alpha"):
        audit_clipped_population_probes(pre_ok, pre_ok, lbl_ok, np.arange(10), np.arange(10, 20), ridge_alpha=-1.0)


def test_round2_role2_and_role3_regressions():
    """Verify exact regression fixes from Role 2 & Role 3 Round-2 audit (blowup R^2, underflow alpha, frexp null, strict JSON)."""
    from bugscope import analyze_operator_spectrum, audit_complex_phase_temporal_retention

    rng = np.random.default_rng(909)

    # 1. Role 2 #1: Catastrophic OOD prediction blowup must NOT be masked as R^2 == 0.0
    X_tr = rng.standard_normal((40, 4))
    W = rng.standard_normal((4, 2))
    Y_tr = X_tr @ W
    X_te_ood = 1e15 * rng.standard_normal((40, 4))
    Y_te = rng.standard_normal((40, 2))
    r2_ood = ridge_regression_r2(X_tr, Y_tr, X_te_ood, Y_te, ridge_alpha=1.0)
    assert np.isfinite(r2_ood) and r2_ood < -1e20

    # 2. Role 2 #2: standardize=False alpha_s underflow at 1e200 must clamp to 1e-15 (not jump to 10.0)
    X_u = rng.standard_normal((60, 4))
    Y_u = X_u @ W + rng.normal(0.0, 0.05, size=(60, 2))
    r2_1e150 = ridge_regression_r2(
        X_u[:30] * 1e150, Y_u[:30], X_u[30:] * 1e150, Y_u[30:], ridge_alpha=10.0, standardize=False
    )
    r2_1e200 = ridge_regression_r2(
        X_u[:30] * 1e200, Y_u[:30], X_u[30:] * 1e200, Y_u[30:], ridge_alpha=10.0, standardize=False
    )
    assert abs(r2_1e150 - r2_1e200) < 1e-6 and r2_1e200 > 0.98

    # 3. Role 3 #2: Mixed 1e200 + 1e-200 columns with min_global_rel_std=0.0 -> zero warnings & keeps both
    X_ext = np.column_stack([rng.standard_normal(40) * 1e200, rng.standard_normal(40) * 1e-200])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with np.errstate(all="warn"):
            _, _, info_ext = standardize_features_train_only(X_ext[:20], X_ext[20:], min_global_rel_std=0.0)
    assert len(caught) == 0, f"Unexpected warnings: {[str(w.message) for w in caught]}"
    assert info_ext["n_active_features"] == 2 and info_ext["n_dropped_features"] == 0

    # 4. Role 3 #1: evaluate_operator_null_ensemble at 1e200 x 1e200 AND 1e-200 x 1e-200
    # Preserves exact scale-invariant SVD spectrum, never masks positive underflow as 0.0, strict JSON safe
    G_base = np.array([
        [0.0, 0.8, 0.2, 0.0],
        [0.8, 0.0, 0.5, 0.1],
        [0.2, 0.5, 0.0, 0.9],
        [0.0, 0.1, 0.9, 0.0],
    ], dtype=np.float64)
    D_base = np.abs(rng.standard_normal((24, 4))) + 0.1
    ref_null = evaluate_operator_null_ensemble(D_base, G_base, n_realizations=4, seed=2)
    big_null = evaluate_operator_null_ensemble(D_base * 1e200, G_base * 1e200, n_realizations=4, seed=2)
    sml_null = evaluate_operator_null_ensemble(
        D_base * 1e-200, G_base * 1e-200, n_realizations=4, seed=2, zero_thresh=1e-220
    )
    assert abs(big_null["observed_spectrum"]["centered"]["top1_energy_frac"] - ref_null["observed_spectrum"]["centered"]["top1_energy_frac"]) < 1e-12
    assert abs(sml_null["observed_spectrum"]["centered"]["top1_energy_frac"] - ref_null["observed_spectrum"]["centered"]["top1_energy_frac"]) < 1e-12
    assert sml_null["observed_spectrum"]["centered"]["rank90"] == ref_null["observed_spectrum"]["centered"]["rank90"]
    assert big_null["observed_spectrum"]["centered"]["spectral_norm"] is None
    assert sml_null["observed_spectrum"]["centered"]["spectral_norm"] is None
    assert big_null["all_finite"] is False
    assert sml_null["all_finite"] is False
    json.dumps(big_null, allow_nan=False)
    json.dumps(sml_null, allow_nan=False)

    # 5. Role 3 #3: Extreme mixed train (1e-200) / test (1e200) + NaN spectrum -> strict RFC 8259 JSON safe
    Z_mixed = rng.standard_normal((16, 2, 4)) + 1j * rng.standard_normal((16, 2, 4))
    Z_mixed[:8] *= 1e-200
    Z_mixed[8:] *= 1e200
    lbl_m = np.array([i % 2 for i in range(16)], dtype=np.int64)
    res_mix = audit_complex_phase_temporal_retention(
        Z_mixed, labels=lbl_m, train_idx=np.arange(8), test_idx=np.arange(8, 16), seed=1, mag_floor=0.0
    )
    assert res_mix["all_finite"] is False
    json.dumps(res_mix, allow_nan=False)

    sp_nan = analyze_operator_spectrum(np.array([[1.0, float("nan")], [0.0, 1.0]]))
    assert sp_nan["all_finite"] is False
    json.dumps(sp_nan, allow_nan=False)
