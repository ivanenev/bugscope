"""Comprehensive unit, numerical-edge, workbench, and independence tests for `bugscope.relay_layer`."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bugscope import (
    LAG_SIGN_CONVENTION,
    audit_multihop_wave_relay,
    build_workbench_bundle,
    global_rotate,
    observe,
    probe_complex_lag_alignment,
    render_workbench_html,
    scramble_phase,
)
from bugscope.contracts import array_sha256


def _make_multiharmonic_wave(D: int = 8, T: int = 24, n_active: int = 4, seed: int = 0) -> np.ndarray:
    """Deterministic broadband multi-harmonic complex wavefield with distinct channel frequencies."""
    rng = np.random.default_rng(seed)
    t = np.arange(T, dtype=np.float64)
    w = np.zeros((D, T), dtype=np.complex128)
    freqs = np.linspace(0.09, 0.39, n_active)
    phases = rng.uniform(-math.pi, math.pi, size=n_active)
    for d in range(n_active):
        w[d, :] = np.exp(1j * (2.0 * math.pi * freqs[d] * t + phases[d]))
    return w


def _assert_strict_rfc8259_json(payload: dict) -> str:
    txt = json.dumps(payload, allow_nan=False)
    json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259: {c}")))
    assert "NaN" not in txt and "Infinity" not in txt
    return txt


def test_identity_zero_lag_exact() -> None:
    w = _make_multiharmonic_wave(D=6, T=20, n_active=6, seed=11)
    sha_before = array_sha256(w)
    res = probe_complex_lag_alignment(w, w, source_name="S0", target_name="S0_copy")
    assert array_sha256(w) == sha_before
    assert res["read_only_ok"] is True
    assert res["all_finite"] is True
    assert res["lag_convention"] == LAG_SIGN_CONVENTION

    s = res["summary"]
    assert s["zero_lag"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert s["zero_lag"]["abs_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert s["zero_lag"]["re_full"] == pytest.approx(1.0, abs=1e-12)
    assert s["zero_lag"]["phase_offset_rad"] == pytest.approx(0.0, abs=1e-12)
    assert s["best_inphase_overlap"]["lag"] == 0
    assert s["best_inphase_full"]["lag"] == 0
    assert s["lag_shift_inphase_gain"] == pytest.approx(0.0, abs=1e-12)
    assert s["boundary_truncated_at_best_inphase"] is False
    assert s["target_energy_clipped_at_best_inphase"] == pytest.approx(0.0, abs=1e-12)
    assert s["energy_ratio_target_over_source"] == pytest.approx(1.0, abs=1e-12)
    assert s["energy_ratio_db"] == pytest.approx(0.0, abs=1e-12)
    assert s["primary_alignment_diagnosis"] == "aligned_zero_lag"
    _assert_strict_rfc8259_json(res)


def test_stub_truncation_vs_full_window_multihop_lag_closure() -> None:
    """Reproduces the exact lag=0 vs lag=+3 stub-truncation vs full-window relay scenario."""
    D, T, Lw = 12, 24, 8
    S_in = _make_multiharmonic_wave(D=D, T=T, n_active=4, seed=7703)
    supp = np.array([1, 1, 1, 1] + [0] * (D - 4), dtype=np.float64)

    # Hop 1 stub extracted at u1=4; Hop 2 downstream template learned at u2=7 (+3 frame shift)
    W1_stub = S_in[:, 4 : 4 + Lw].copy()
    K2_tmpl = S_in[:, 7 : 7 + Lw].copy()

    # Case A: truncated stub_lw relay chain
    audit_stub = audit_multihop_wave_relay(
        {"S_in": S_in, "hop1_stub": W1_stub, "hop2_k2": K2_tmpl},
        support_mask=supp,
    )
    assert audit_stub["all_finite"] is True
    assert audit_stub["read_only_ok"] is True
    _assert_strict_rfc8259_json(audit_stub)

    t01 = audit_stub["consecutive_transitions"][0]
    t12 = audit_stub["consecutive_transitions"][1]
    t02 = audit_stub["anchor_transitions"][1]

    assert t01["summary"]["best_inphase_overlap"]["lag"] == 4
    assert t01["summary"]["boundary_truncated_at_best_inphase"] is False
    assert t02["summary"]["best_inphase_overlap"]["lag"] == 7
    assert t02["summary"]["boundary_truncated_at_best_inphase"] is False

    # Stub truncation signature on hop1_stub -> hop2_k2:
    assert t12["summary"]["best_inphase_overlap"]["lag"] == 3
    assert t12["summary"]["best_inphase_overlap"]["overlap_len"] == 5
    assert t12["summary"]["best_inphase_overlap"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert t12["summary"]["best_inphase_overlap"]["re_full"] == pytest.approx(5.0 / 8.0, abs=1e-12)
    assert t12["summary"]["boundary_truncated_at_best_inphase"] is True
    assert t12["summary"]["target_energy_clipped_at_best_inphase"] == pytest.approx(3.0 / 8.0, abs=1e-12)
    assert t12["summary"]["zero_lag"]["re_overlap"] < 0.5
    assert t12["summary"]["primary_alignment_diagnosis"] == "lag_misaligned_and_truncated"

    # Additive lag closure: 4 + 3 == 7
    lc = audit_stub["lag_closure_checks"][0]
    assert lc["lag_anchor_to_via"] == 4
    assert lc["lag_via_to_target"] == 3
    assert lc["observed_anchor_to_target_lag"] == 7
    assert lc["closure_error_frames"] == 0
    assert lc["exact_additive_closure"] is True
    assert audit_stub["overall_summary"]["any_boundary_truncated"] is True
    assert audit_stub["overall_summary"]["max_out_of_support_energy_frac"] == 0.0

    # Case B: full-window filtered relay (same support, full T=24 preserved)
    W1_full = S_in.copy()
    W1_full[4:, :] = 0.0
    audit_full = audit_multihop_wave_relay(
        [("S_in", S_in), ("hop1_full", W1_full), ("hop2_k2", K2_tmpl)],
        support_mask=supp,
    )
    t12_full = audit_full["consecutive_transitions"][1]
    assert t12_full["summary"]["best_inphase_overlap"]["lag"] == 7
    assert t12_full["summary"]["best_inphase_overlap"]["overlap_len"] == 8
    assert t12_full["summary"]["best_inphase_overlap"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert t12_full["summary"]["boundary_truncated_at_best_inphase"] is False
    assert t12_full["summary"]["target_energy_clipped_at_best_inphase"] == pytest.approx(0.0, abs=1e-12)
    assert audit_full["overall_summary"]["any_boundary_truncated"] is False
    assert audit_full["lag_closure_checks"][0]["exact_additive_closure"] is True


def test_negative_lag_and_min_overlap_full_sliding() -> None:
    S = _make_multiharmonic_wave(D=4, T=18, n_active=4, seed=5)
    sub = S[:, 6:12]
    # Swapped direction: source=sub (T=6), target=S (T=18) -> sub[:, t] aligns with S[:, t+6] -> lag = -6
    res = probe_complex_lag_alignment(sub, S, min_overlap=6)
    assert res["summary"]["best_inphase_overlap"]["lag"] == -6
    assert res["summary"]["best_inphase_overlap"]["overlap_len"] == 6
    assert res["summary"]["best_inphase_overlap"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert res["summary"]["boundary_truncated_at_best_inphase"] is False


def test_global_phase_rotation_vs_internal_phase_scrambling() -> None:
    rng = np.random.default_rng(19)
    # Non-periodic broadband random complex wave so lags don't alias phase shifts into time shifts
    S = rng.standard_normal((8, 24)) + 1j * rng.standard_normal((8, 24))

    # 1) Global phase rotation by +pi/2: |z|=1, Re(z)=0, phase_offset=+pi/2
    S_rot = global_rotate(S, math.pi / 2.0)
    res_rot = probe_complex_lag_alignment(S, S_rot, max_lag=6)
    sr = res_rot["summary"]
    assert sr["zero_lag"]["abs_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert sr["zero_lag"]["re_overlap"] == pytest.approx(0.0, abs=1e-12)
    assert sr["zero_lag"]["phase_offset_rad"] == pytest.approx(math.pi / 2.0, abs=1e-12)
    assert sr["best_coherent_overlap"]["lag"] == 0
    assert sr["global_phase_rotation_gap"] > 0.5
    assert sr["primary_alignment_diagnosis"] == "global_phase_rotated"

    # 2) Internal phase scrambling: envelope mag_only=1.0, coherent |z| collapses
    S_scr = scramble_phase(S, seed=42)
    res_scr = probe_complex_lag_alignment(S, S_scr, max_lag=6)
    ss = res_scr["summary"]
    assert ss["zero_lag"]["mag_only_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert ss["best_coherent_overlap"]["abs_overlap"] < 0.35
    assert ss["internal_phase_scramble_gap"] > 0.65
    assert ss["primary_alignment_diagnosis"] == "internal_phase_scrambled"

    # 3) Combined shift (+4) + global phase rotation (+pi/2) -> lag_misaligned_and_phase_rotated
    S_shift_rot = global_rotate(S[:, 4:14], math.pi / 2.0)
    res_sr = probe_complex_lag_alignment(S, S_shift_rot, min_overlap=10)
    assert res_sr["summary"]["best_coherent_full"]["lag"] == 4
    assert res_sr["summary"]["best_coherent_full"]["abs_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert res_sr["summary"]["best_coherent_full"]["phase_offset_rad"] == pytest.approx(math.pi / 2.0, abs=1e-12)
    assert res_sr["summary"]["primary_alignment_diagnosis"] == "lag_misaligned_and_phase_rotated"


def test_one_frame_edge_artifact_immunity_even_with_min_overlap_1() -> None:
    """Even with explicit min_overlap=1, energy-weighted best_inphase_full resists 1-frame edge spikes."""
    rng = np.random.default_rng(7703)
    src = rng.standard_normal((4, 20)) + 1j * rng.standard_normal((4, 20))
    # Filtered/attenuated copy aligned at lag=0 (~0.80 correlation), with engineered 1-frame exact match at lag=-19
    tgt = src.copy() + 0.75 * (rng.standard_normal((4, 20)) + 1j * rng.standard_normal((4, 20)))
    tgt[:, 19] = src[:, 0] * 0.2  # 1-frame exact phase match at lag=-19 -> re_overlap(-19) == 1.0!

    res = probe_complex_lag_alignment(src, tgt, min_overlap=1)
    assert res["summary"]["best_inphase_overlap"]["lag"] == -19
    assert res["summary"]["best_inphase_overlap"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)
    # Primary energy-weighted selector and diagnosis must NOT be hijacked by the 1-frame edge!
    assert res["summary"]["best_inphase_full"]["lag"] == 0
    assert res["summary"]["boundary_truncated_at_best_inphase"] is False
    assert res["summary"]["primary_alignment_diagnosis"] == "aligned_zero_lag"


def test_high_inphase_lagged_wave_not_misclassified_as_phase_scrambled() -> None:
    """A shifted wave with strong in-phase match (re~0.82) and flat unit envelope (mag~1.0) is lag_misaligned."""
    src = _make_multiharmonic_wave(D=4, T=20, n_active=4, seed=99)
    # Perturb phase slightly so re_overlap ~ 0.82 while |z| envelope stays ~ 1.0
    rng = np.random.default_rng(123)
    phase_jitter = rng.uniform(-0.6, 0.6, size=(4, 8))
    tgt = src[:, 7:15] * np.exp(1j * phase_jitter)
    res = probe_complex_lag_alignment(src, tgt, min_overlap=8)
    assert res["summary"]["best_inphase_full"]["lag"] == 7
    assert res["summary"]["best_inphase_full"]["re_overlap"] > 0.75
    assert res["summary"]["primary_alignment_diagnosis"] == "lag_misaligned"


def test_out_of_support_leakage_audit_exact() -> None:
    S_clean = _make_multiharmonic_wave(D=8, T=16, n_active=4, seed=3)
    supp = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64)
    # Inject exact equal-energy distractor into out-of-support channels 4..7 on target
    S_leaky = S_clean.copy()
    S_leaky[4:8, :] = S_clean[0:4, :] * 1j

    res = probe_complex_lag_alignment(S_clean, S_leaky, support_mask=supp, max_lag=4)
    sa = res["support_audit"]
    assert sa is not None
    assert sa["active_channel_count"] == 4
    assert sa["out_of_support_channel_count"] == 4
    assert sa["source_out_of_support_energy_frac"] == 0.0
    assert sa["source_out_of_support_max_abs"] == 0.0
    assert sa["target_out_of_support_energy_frac"] == pytest.approx(0.5, abs=1e-12)
    assert sa["target_out_of_support_max_abs"] == pytest.approx(1.0, abs=1e-12)
    # Active-channel alignment remains exact 1.0 at lag=0
    assert res["summary"]["zero_lag"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)


def test_per_channel_group_delay_dispersion() -> None:
    rng = np.random.default_rng(101)
    src = rng.standard_normal((4, 24)) + 1j * rng.standard_normal((4, 24))
    tgt = np.zeros((4, 12), dtype=np.complex128)
    # Channels 0,1 come from offset +2; channels 2,3 come from offset +6
    tgt[0:2, :] = src[0:2, 2:14]
    tgt[2:4, :] = src[2:4, 6:18]

    res = probe_complex_lag_alignment(src, tgt, min_overlap=12, include_per_channel=True)
    pc = res["per_channel"]
    assert pc is not None
    assert pc["n_active_channels"] == 4
    assert pc["n_non_silent_channels"] == 4
    assert pc["best_inphase_lag_per_channel"] == [2, 2, 6, 6]
    assert pc["channel_lag_span"] == 4
    assert pc["channel_lag_std"] == pytest.approx(2.0, abs=1e-12)
    assert pc["channel_lag_modal_agreement_frac"] == pytest.approx(0.5, abs=1e-12)


def test_batched_and_template_broadcast_modes() -> None:
    rng = np.random.default_rng(202)
    B, D, T, Lw = 5, 4, 20, 8
    base_tmpl = rng.standard_normal((D, Lw)) + 1j * rng.standard_normal((D, Lw))
    batch_src = 0.05 * (rng.standard_normal((B, D, T)) + 1j * rng.standard_normal((B, D, T)))
    # Embed template at offset +5 in every sample (with tiny noise)
    batch_src[:, :, 5 : 5 + Lw] += base_tmpl[None, :, :]

    # Broadcast (B, D, T) source against single (D, Lw) target template
    res = probe_complex_lag_alignment(batch_src, base_tmpl, min_overlap=Lw)
    assert res["batched"] is True
    assert res["n_samples"] == B
    assert res["summary"]["best_inphase_overlap"]["lag"] == 5
    assert res["summary"]["best_inphase_overlap"]["re_overlap"] > 0.95
    assert res["batch_stats"]["best_inphase_lag_mode"] == 5
    assert res["batch_stats"]["boundary_truncated_frac"] == 0.0
    assert len(res["sample_summaries"]) == B
    _assert_strict_rfc8259_json(res)


@pytest.mark.parametrize(
    "scale_src,scale_tgt",
    [(1e-180, 1e-180), (1e180, 1e180), (1e-120, 1e120), (1e-300, 1e-300), (1e300, 1e300), (1e-300, 1e300)],
)
def test_extreme_float64_scales_no_overflow_or_underflow(scale_src: float, scale_tgt: float) -> None:
    rng = np.random.default_rng(303)
    base = rng.standard_normal((4, 16)) + 1j * rng.standard_normal((4, 16))
    src = base * scale_src
    tgt = base[:, 3:11] * scale_tgt
    supp = np.array([1.0, 1.0, 0.0, 0.0])

    res = probe_complex_lag_alignment(src, tgt, min_overlap=8, support_mask=supp)
    assert res["all_finite"] is True
    assert res["summary"]["best_inphase_overlap"]["lag"] == 3
    assert res["summary"]["best_inphase_overlap"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert res["summary"]["best_inphase_overlap"]["abs_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert res["summary"]["best_inphase_overlap"]["target_energy_frac"] == pytest.approx(1.0, abs=1e-12)
    assert res["support_audit"]["source_out_of_support_energy_frac"] is not None
    assert 0.0 < res["support_audit"]["source_out_of_support_energy_frac"] < 1.0
    _assert_strict_rfc8259_json(res)


def test_true_squared_energy_ratio_and_batched_hop_inventory_parity() -> None:
    """energy_ratio_* must equal ||target||^2 / ||source||^2 and match 10*log10(energy_ratio) == energy_ratio_db."""
    w = _make_multiharmonic_wave(D=6, T=16, n_active=6, seed=41)
    res = probe_complex_lag_alignment(w, 2.0 * w)
    s = res["summary"]
    assert s["energy_ratio_target_over_source"] == pytest.approx(4.0, abs=1e-12)
    assert s["energy_ratio_db"] == pytest.approx(10.0 * math.log10(4.0), abs=1e-12)

    # Multi-hop broadcast: hop0 batched (B=4, D, T) vs hop1 unbatched (D, T) with identical per-sample energy
    w_batch = np.stack([w] * 4, axis=0)
    aud = audit_multihop_wave_relay({"batched_h0": w_batch, "single_h1": w, "scaled_h2": 2.0 * w})
    inv = aud["hop_inventory"]
    assert inv[1]["energy_ratio_vs_hop0"] == pytest.approx(1.0, abs=1e-12)
    assert inv[1]["energy_ratio_vs_hop0_db"] == pytest.approx(0.0, abs=1e-12)
    assert inv[2]["energy_ratio_vs_hop0"] == pytest.approx(4.0, abs=1e-12)
    assert inv[2]["energy_ratio_vs_hop0_db"] == pytest.approx(10.0 * math.log10(4.0), abs=1e-12)
    _assert_strict_rfc8259_json(aud)


def test_independent_random_noise_classifies_low_correlation_not_phase_scrambled() -> None:
    """Independent complex and real Gaussian noise must classify as low_correlation even at min_overlap=1."""
    rng = np.random.default_rng(505)
    c_a = rng.standard_normal((8, 24)) + 1j * rng.standard_normal((8, 24))
    c_b = rng.standard_normal((8, 24)) + 1j * rng.standard_normal((8, 24))
    r_c = probe_complex_lag_alignment(c_a, c_b)
    assert r_c["summary"]["primary_alignment_diagnosis"] == "low_correlation"
    r_c1 = probe_complex_lag_alignment(c_a, c_b, min_overlap=1)
    assert r_c1["summary"]["primary_alignment_diagnosis"] == "low_correlation"

    r_a = rng.standard_normal((8, 24))
    r_b = rng.standard_normal((8, 24))
    r_real = probe_complex_lag_alignment(r_a, r_b)
    assert r_real["source_is_complex"] is False
    assert r_real["target_is_complex"] is False
    assert r_real["summary"]["primary_alignment_diagnosis"] == "low_correlation"


def test_antiphase_and_disjoint_silent_no_hijack_or_truncation_inversion() -> None:
    """Anti-phase (-S) must keep lag=0 with boundary_truncated=False; silent lags must never hijack selection."""
    # 1) Constant real polarity flip: -ones vs ones must pick lag=0, not truncated edge lag=+10
    ones = np.ones((4, 20), dtype=np.float64)
    res_flip = probe_complex_lag_alignment(ones, -ones)
    sf = res_flip["summary"]
    assert sf["best_inphase_full"]["lag"] == 0
    assert sf["boundary_truncated_at_best_inphase"] is False
    assert sf["target_energy_clipped_at_best_inphase"] == pytest.approx(0.0, abs=1e-12)
    assert sf["primary_alignment_diagnosis"] == "global_phase_rotated"

    # 2a) Anti-phase non-negative burst with silent tail: silent lag=+8 must NOT hijack best_inphase_full;
    #     coherent complex peak (best_coherent_full) stays locked at lag=0 with full 8/8 overlap.
    burst_pos = np.zeros((4, 16), dtype=np.complex128)
    burst_pos[:, 0:8] = np.linspace(0.5, 1.5, 8)[None, :]
    res_bp = probe_complex_lag_alignment(burst_pos, -burst_pos[:, 0:8], min_overlap=4)
    assert res_bp["summary"]["best_coherent_full"]["lag"] == 0
    assert res_bp["summary"]["best_coherent_full"]["overlap_len"] == 8
    assert res_bp["summary"]["best_coherent_full"]["abs_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert abs(res_bp["summary"]["best_coherent_full"]["phase_offset_rad"]) == pytest.approx(math.pi, abs=1e-12)
    assert res_bp["summary"]["best_inphase_full"]["lag"] != 8
    assert res_bp["summary"]["best_inphase_full"]["re_overlap"] is not None
    assert res_bp["summary"]["primary_alignment_diagnosis"] == "global_phase_rotated"

    # 2b) Anti-phase oscillatory burst with silent tail: coherent peak at lag=0, silent lag=+8 excluded
    burst_osc = np.zeros((4, 16), dtype=np.complex128)
    burst_osc[:, 0:8] = _make_multiharmonic_wave(D=4, T=8, n_active=4, seed=88)
    res_bo = probe_complex_lag_alignment(burst_osc, -burst_osc[:, 0:8], min_overlap=4)
    assert res_bo["summary"]["best_coherent_full"]["lag"] == 0
    assert res_bo["summary"]["best_coherent_full"]["abs_overlap"] == pytest.approx(1.0, abs=1e-12)
    assert abs(res_bo["summary"]["best_coherent_full"]["phase_offset_rad"]) == pytest.approx(math.pi, abs=1e-12)
    assert res_bo["summary"]["best_inphase_full"]["re_overlap"] is not None
    assert res_bo["summary"]["primary_alignment_diagnosis"] == "global_phase_rotated"

    # 3) Zero-energy overlapping slices at every scanned lag -> best_inphase_full is None, no bogus closure
    tail_only = np.zeros((2, 16), dtype=np.complex128)
    tail_only[:, 12:16] = 1.0
    short_burst = np.ones((2, 4), dtype=np.complex128)
    # With max_lag=4, min_overlap=4, scanned lags [0..4] only inspect tail_only[:, 0:8] (strictly silent!)
    aud_disj = audit_multihop_wave_relay(
        {"h0": tail_only, "h1": short_burst, "h2": short_burst},
        max_lag=4,
        min_overlap=4,
    )
    assert aud_disj["consecutive_transitions"][0]["summary"]["best_inphase_full"] is None
    assert aud_disj["lag_closure_checks"][0]["exact_additive_closure"] is None
    assert aud_disj["consecutive_transitions"][0]["summary"]["primary_alignment_diagnosis"] == "energy_silent"


def test_longdouble_1d_and_batched_phase_and_lag_heterogeneity() -> None:
    """Covers longdouble 1e-400/1e400 scale preservation, 1-D inputs, magnitude-weighted phase, and lag heterogeneity."""
    # 1) 1-D real input
    t = np.linspace(0.0, 2.0 * math.pi, 24)
    sig_1d = np.sin(t)
    res_1d = probe_complex_lag_alignment(sig_1d, sig_1d[3:15], min_overlap=12)
    assert res_1d["summary"]["best_inphase_full"]["lag"] == 3
    assert res_1d["summary"]["best_inphase_full"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)

    # 2) longdouble extreme underflow/overflow safe (1e-400 and 1e+400)
    if np.finfo(np.longdouble).maxexp > 1024:
        ld_base = np.array([[1.0, 2.0, -1.0, 0.5, 1.5, -0.5, 0.8, -1.2]], dtype=np.longdouble)
        ld_tiny = ld_base * np.longdouble("1e-400")
        ld_mask = np.array([np.longdouble("1e-400")], dtype=np.longdouble)
        res_ld = probe_complex_lag_alignment(ld_tiny, np.longdouble(2.0) * ld_tiny, support_mask=ld_mask)
        assert res_ld["all_finite"] is True
        assert res_ld["summary"]["zero_lag"]["re_overlap"] == pytest.approx(1.0, abs=1e-12)
        assert res_ld["summary"]["energy_ratio_target_over_source"] == pytest.approx(4.0, abs=1e-12)
        assert res_ld["summary"]["primary_alignment_diagnosis"] == "aligned_zero_lag"
        _assert_strict_rfc8259_json(res_ld)

    # 3) Magnitude-weighted batched phase: strong locked sample (phase=0) vs weak noise outlier (phase=+pi/2)
    rng = np.random.default_rng(606)
    s0 = rng.standard_normal((4, 16)) + 1j * rng.standard_normal((4, 16))
    # Construct orthogonal sample with tiny +1e-5j projection so sample 1 has phase=+pi/2, abs~1e-5
    s1 = rng.standard_normal((4, 16)) + 1j * rng.standard_normal((4, 16))
    t1 = rng.standard_normal((4, 16)) + 1j * rng.standard_normal((4, 16))
    # Orthogonalize t1 against s1 then inject 1e-5j * s1
    t1 = t1 - (np.vdot(s1, t1) / np.vdot(s1, s1)) * s1 + 1e-5j * s1
    src_b = np.stack([s0, s1], axis=0)
    tgt_b = np.stack([s0, t1], axis=0)
    res_ph = probe_complex_lag_alignment(src_b, tgt_b, max_lag=0)
    z0 = res_ph["summary"]["zero_lag"]
    assert abs(z0["phase_offset_rad"]) < 1e-3  # NOT pulled to +pi/4 by the 1e-5 outlier
    assert z0["abs_overlap"] == pytest.approx(math.hypot(z0["re_overlap"], z0["im_overlap"]), abs=1e-12)

    # 4) Opposite-phase equal-energy batch (+S and -S): coherent abs_full == 0.0 <= abs_overlap
    res_opp = probe_complex_lag_alignment(np.stack([s0, s0], axis=0), np.stack([s0, -s0], axis=0), max_lag=0)
    z_opp = res_opp["summary"]["zero_lag"]
    assert z_opp["re_overlap"] == pytest.approx(0.0, abs=1e-12)
    assert z_opp["abs_overlap"] == pytest.approx(0.0, abs=1e-12)
    assert z_opp["abs_full"] == pytest.approx(0.0, abs=1e-12)
    assert z_opp["abs_full"] <= z_opp["abs_overlap"] + 1e-12

    # 5) Lag-heterogeneous batch (each sample aligned at distinct lag {0, 2, 4, 6})
    B, D, T, Lw = 4, 4, 24, 8
    src_het = rng.standard_normal((B, D, T)) + 1j * rng.standard_normal((B, D, T))
    lags_gt = [0, 2, 4, 6]
    tgt_het = np.stack([src_het[i, :, lags_gt[i] : lags_gt[i] + Lw] for i in range(B)], axis=0)
    res_het = probe_complex_lag_alignment(src_het, tgt_het, min_overlap=Lw)
    assert res_het["batch_stats"]["lag_heterogeneous"] is True
    assert res_het["summary"]["primary_alignment_diagnosis"] == "lag_heterogeneous_across_batch"
    assert [s["best_inphase_lag"] for s in res_het["sample_summaries"]] == lags_gt


def test_nonfinite_and_silent_inputs_preserve_full_schema() -> None:
    # 1) Non-finite input returns full schema with all_finite=False and no KeyError
    bad = _make_multiharmonic_wave(D=4, T=12, n_active=4, seed=7)
    bad[0, 3] = np.nan + 0j
    good = _make_multiharmonic_wave(D=4, T=12, n_active=4, seed=7)
    res_nf = probe_complex_lag_alignment(bad, good, max_lag=3)
    assert res_nf["all_finite"] is False
    assert res_nf["non_finite_input"] is True
    assert res_nf["read_only_ok"] is True
    assert res_nf["summary"]["primary_alignment_diagnosis"] == "non_finite"
    assert res_nf["summary"]["best_inphase_overlap"] is None
    _assert_strict_rfc8259_json(res_nf)

    # 2) Zero-norm target returns None for correlations & phase (never fake 0.0)
    z = np.zeros((4, 12), dtype=np.complex128)
    res_z = probe_complex_lag_alignment(good, z, max_lag=3)
    assert res_z["all_finite"] is True
    assert res_z["summary"]["zero_lag"]["re_overlap"] is None
    assert res_z["summary"]["zero_lag"]["phase_offset_rad"] is None
    assert res_z["summary"]["zero_lag"]["re_full"] is None
    assert res_z["summary"]["primary_alignment_diagnosis"] == "energy_silent"
    _assert_strict_rfc8259_json(res_z)

    # 3) Partially silent wave: silent lag has re_overlap=None but re_full=0.0
    burst = np.zeros((2, 16), dtype=np.complex128)
    burst[:, 0:4] = 1.0 + 0.5j
    tmpl = np.ones((2, 4), dtype=np.complex128)
    res_p = probe_complex_lag_alignment(burst, tmpl, min_overlap=4)
    # At lag=+10, burst[:, 10:14] is all zeros -> local re_overlap is None, re_full is 0.0
    idx10 = res_p["curves"]["lags"].index(10)
    assert res_p["curves"]["re_overlap"][idx10] is None
    assert res_p["curves"]["phase_offset_rad"][idx10] is None
    assert res_p["curves"]["re_full"][idx10] == 0.0
    assert res_p["curves"]["source_energy_frac"][idx10] == 0.0


def test_validation_guards() -> None:
    w = _make_multiharmonic_wave(D=4, T=10, n_active=4, seed=1)
    with pytest.raises(ValueError, match="Channel dimension mismatch"):
        probe_complex_lag_alignment(w, _make_multiharmonic_wave(D=5, T=10, n_active=4, seed=1))
    with pytest.raises(ValueError, match="min_overlap"):
        probe_complex_lag_alignment(w, w[:, :4], min_overlap=5)
    with pytest.raises(ValueError, match="min_overlap"):
        probe_complex_lag_alignment(w, w, min_overlap=True)
    with pytest.raises(ValueError, match="max_lag"):
        probe_complex_lag_alignment(w, w, max_lag=False)
    with pytest.raises(ValueError, match="phase_floor"):
        probe_complex_lag_alignment(w, w, phase_floor=False)
    with pytest.raises(ValueError, match="phase_floor"):
        probe_complex_lag_alignment(w, w, phase_floor=None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="zero active channels"):
        probe_complex_lag_alignment(w, w, support_mask=np.zeros(4))
    with pytest.raises(ValueError, match="at least 2 hops"):
        audit_multihop_wave_relay({"only_one": w})
    with pytest.raises(ValueError, match="reserved '_' prefix"):
        audit_multihop_wave_relay({"_private": w, "hop1": w})
    with pytest.raises(ValueError, match="Duplicate hop name"):
        audit_multihop_wave_relay([("h0", w), ("h0", w)])


def test_observe_and_offline_workbench_render_relay_alignment(tmp_path: Path) -> None:
    S = _make_multiharmonic_wave(D=8, T=24, n_active=4, seed=7703)
    supp = np.array([1, 1, 1, 1, 0, 0, 0, 0], dtype=np.float64)
    obs = observe(
        relay_hops={"S_in": S, "hop1_stub": S[:, 4:12], "hop2_k2": S[:, 7:15]},
        relay_support_mask=supp,
        out_dir=tmp_path,
        name="relay_debug",
    )
    assert obs.relay_alignment is not None
    assert obs.relay_alignment["overall_summary"]["any_boundary_truncated"] is True
    assert "relay_alignment" in obs.bundle["active_sections"]
    assert obs.paths["workbench_html"].is_file()
    assert obs.paths["numbers_json"].is_file()

    # Verify strict JSON on disk
    raw_json = obs.paths["numbers_json"].read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["relay_alignment"]["lag_closure_checks"][0]["closure_error_frames"] == 0

    # Verify standalone HTML renders the relay section and has valid JS syntax
    html = obs.paths["workbench_html"].read_text(encoding="utf-8")
    assert "renderRelayAlignment" in html
    assert "Relay Lag Alignment" in html
    assert "lag_misaligned_and_truncated" in html

    # Also verify standalone pairwise payload renders in workbench directly
    pair = probe_complex_lag_alignment(S[:, 4:12], S[:, 7:15], support_mask=supp)
    bundle_pair = build_workbench_bundle(title="Pairwise Relay Test", relay_alignment=pair)
    html_pair = render_workbench_html(bundle_pair)
    assert "renderRelayAlignment" in html_pair

    # Verify one-shot iterable (zip generator) works in observe(relay_hops=...)
    obs_iter = observe(
        relay_hops=zip(["S_in", "hop1_stub"], [S, S[:, 4:12]]),
        out_dir=tmp_path / "iter_check",
        name="relay_iter",
        write_html=False,
    )
    assert obs_iter.relay_alignment is not None
    assert obs_iter.numbers["supplied"]["relay_hops"] == ["S_in", "hop1_stub"]

    if shutil.which("node") is not None:
        scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
        assert len(scripts) == 1
        js_file = tmp_path / "workbench_check.js"
        js_file.write_text(scripts[0], encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Workbench JS syntax error:\n{proc.stderr}"


def test_relay_layer_isolated_subprocess_independence() -> None:
    """Prove relay_layer runs in a clean subprocess without `resonator_lab` on PYTHONPATH."""
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    code = r"""
import sys
import numpy as np
import bugscope

assert "resonator_lab" not in sys.modules
rng = np.random.default_rng(9)
s = rng.standard_normal((4, 20)) + 1j * rng.standard_normal((4, 20))
out = bugscope.audit_multihop_wave_relay({"s0": s, "h1": s[:, 3:11], "h2": s[:, 6:14]})
assert out["all_finite"] is True
assert out["read_only_ok"] is True
assert out["consecutive_transitions"][1]["summary"]["best_inphase_overlap"]["lag"] == 3
assert out["lag_closure_checks"][0]["closure_error_frames"] == 0
assert "resonator_lab" not in sys.modules
print("ISOLATED_RELAY_OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = pkg_src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {pkg_src!r}); " + code],
        cwd="/tmp",
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ISOLATED_RELAY_OK" in proc.stdout
