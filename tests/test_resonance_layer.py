"""Analytic ground-truth tests for `bugscope.resonance_layer` (additive audit instruments).

Every expectation here is derived independently in the test (closed form / numpy), never copied
from the implementation. If an assertion fails, the instrument is wrong.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bugscope.resonance_layer import (
    analyze_compartment_resonance,
    audit_geometry_permutation,
    audit_partial_resonance,
)


# =============================================================================================
# 1. Partial resonance
# =============================================================================================
def test_partial_resonance_exact_band_decomposition():
    """12 samples x 4 units with hand-computable zero/partial/saturated counts."""
    n = 12
    x = np.zeros((n, 4), dtype=np.float64)
    x[:, 0] = 0.0                      # unit 0: always silent  -> excluded from the active set
    x[:, 1] = 1.0                      # unit 1: always saturated -> effectively binary
    x[:, 2] = 0.5                      # unit 2: always partial
    x[0::2, 3] = 0.8                   # unit 3: half silent, half partial

    r = audit_partial_resonance(x, active_thresh=1e-3, sat_thresh=0.95)

    # active units = {1, 2, 3}; cells = 12 * 3 = 36
    assert r["n_units_ever_active"] == 3
    assert r["frac_zero"] == pytest.approx(6 / 36)        # unit 3 even indices
    assert r["frac_partial"] == pytest.approx(18 / 36)    # unit 2 (12) + unit 3 (6)
    assert r["frac_saturated"] == pytest.approx(12 / 36)  # unit 1
    assert r["n_units_ever_partial"] == 2
    assert r["n_units_effectively_binary"] == 1
    assert r["binary_unit_frac"] == pytest.approx(1 / 3)
    assert r["mean_unit_partial_frac"] == pytest.approx((0.0 + 1.0 + 0.5) / 3)

    # independent entropy of the 3-bin count vector [6, 18, 12]
    counts = np.array([6.0, 18.0, 12.0])
    p = counts / counts.sum()
    assert r["partial_entropy_bits"] == pytest.approx(float(-np.sum(p * np.log2(p))))

    # independent Gini over the 30 non-silent magnitudes of the active units
    mags = np.concatenate([np.full(12, 1.0), np.full(12, 0.5), np.full(6, 0.8)])
    s = np.sort(mags)
    k = s.size
    gini_ref = (2.0 * np.sum(np.arange(1, k + 1) * s) / (k * s.sum())) - (k + 1) / k
    assert r["gini_active_magnitude"] == pytest.approx(float(gini_ref), rel=1e-12)

    json.dumps(r, allow_nan=False)


def test_partial_resonance_all_silent_and_all_saturated():
    z = audit_partial_resonance(np.zeros((10, 3)))
    assert z["n_units_ever_active"] == 0 and z["frac_zero"] == 1.0

    s = audit_partial_resonance(np.ones((10, 3)))
    assert s["frac_saturated"] == pytest.approx(1.0)
    assert s["frac_partial"] == pytest.approx(0.0)
    assert s["n_units_effectively_binary"] == 3
    assert s["partial_entropy_bits"] == pytest.approx(0.0)


def test_partial_resonance_complex_uses_magnitude():
    """A unit at 0.6*exp(i*pi/3) has |x| = 0.6 -> partial, not saturated."""
    x = 0.6 * np.exp(1j * math.pi / 3) * np.ones((8, 2), dtype=np.complex128)
    r = audit_partial_resonance(x, sat_thresh=0.95)
    assert r["frac_partial"] == pytest.approx(1.0)
    assert r["frac_saturated"] == pytest.approx(0.0)


def test_partial_resonance_rejects_bad_thresholds_and_nonfinite():
    with pytest.raises(ValueError):
        audit_partial_resonance(np.zeros((4, 2)), sat_thresh=0.0)
    with pytest.raises(ValueError):
        audit_partial_resonance(np.zeros((4, 2)), active_thresh=0.9, sat_thresh=0.5)
    bad = np.zeros((4, 2))
    bad[0, 0] = np.nan
    assert audit_partial_resonance(bad)["all_finite"] is False


def test_partial_resonance_unit_range_false_rescales():
    """Without [0,1] assumption, a global-peak rescale puts the max at 1.0 (saturated)."""
    x = np.array([[5.0], [2.5], [0.0]])
    r = audit_partial_resonance(x, unit_range=False, sat_thresh=0.95)
    # after /5.0 -> [1.0, 0.5, 0.0] -> one saturated, one partial, one silent
    assert r["frac_saturated"] == pytest.approx(1 / 3)
    assert r["frac_partial"] == pytest.approx(1 / 3)
    assert r["frac_zero"] == pytest.approx(1 / 3)


# =============================================================================================
# 2. Kernel / compartment resonance
# =============================================================================================
def test_compartment_resonance_recovers_known_sinusoid_frequency():
    """A pure complex exponential at f0 must peak at f0 (within one FFT bin)."""
    Lw, n_fft = 32, 64
    f0 = 0.25  # cycles/sample -> exactly on a bin of a 64-point FFT
    t = np.arange(Lw)
    k = np.exp(2j * math.pi * f0 * t)[None, None, :]  # (M=1, D=1, Lw)

    r = analyze_compartment_resonance(k, n_fft=n_fft)
    assert r["all_finite"] is True
    assert r["resolution_limited"] is False
    assert r["per_compartment"][0]["peak_freq"] == pytest.approx(f0, abs=1e-9)
    assert r["per_compartment"][0]["spectral_centroid"] == pytest.approx(f0, abs=1e-9)
    assert r["frac_dc_dominated"] == pytest.approx(0.0)

    # and a different frequency must move the peak correspondingly
    f1 = 0.125
    k1 = np.exp(2j * math.pi * f1 * t)[None, None, :]
    r1 = analyze_compartment_resonance(k1, n_fft=n_fft)
    assert r1["per_compartment"][0]["peak_freq"] == pytest.approx(f1, abs=1e-9)


def test_compartment_resonance_dc_kernel_is_lowpass():
    """A constant-time kernel concentrates all power at f=0."""
    k = np.ones((3, 2, 32), dtype=np.complex128)
    r = analyze_compartment_resonance(k)
    assert r["frac_dc_dominated"] == pytest.approx(1.0)
    for c in r["per_compartment"]:
        assert c["peak_freq"] == pytest.approx(0.0)


def test_compartment_resonance_flags_resolution_limit_at_small_Lw():
    k = np.ones((2, 1, 8), dtype=np.complex128)  # compact kernel Lw = 8
    r = analyze_compartment_resonance(k)
    assert r["resolution_limited"] is True
    assert r["freq_resolution"] == pytest.approx(1.0 / 8.0)


def test_compartment_resonance_validation_and_nonfinite():
    with pytest.raises(ValueError):
        analyze_compartment_resonance(np.zeros((2, 3, 4, 5)))
    with pytest.raises(ValueError):
        analyze_compartment_resonance(np.ones((1, 1, 16)), n_fft=8)
    k = np.ones((1, 1, 16), dtype=np.complex128)
    k[0, 0, 0] = np.nan
    assert analyze_compartment_resonance(k)["all_finite"] is False


# =============================================================================================
# 3. Geometry permutation
# =============================================================================================
def _axis_invariant_forward(k: np.ndarray) -> np.ndarray:
    """Total energy over channels and time: invariant to axis permutation."""
    return np.array([float(np.sum(np.abs(k) ** 2))])


def _channel_weighted_forward(k: np.ndarray) -> np.ndarray:
    """Weights channels by index: NOT invariant to a channel permutation."""
    w = np.arange(k.shape[1], dtype=np.float64)[None, :, None]
    return np.array([float(np.sum(np.abs(k) ** 2 * w))])


def test_geometry_identity_is_exact_and_deterministic():
    rng = np.random.default_rng(0)
    k = rng.standard_normal((4, 3, 8)) + 1j * rng.standard_normal((4, 3, 8))
    r = audit_geometry_permutation(k, _axis_invariant_forward)
    assert r["deterministic_baseline"] is True
    assert r["per_mode"]["identity"]["rel_l2"] == pytest.approx(0.0, abs=0.0)
    # an axis-invariant forward must be unmoved by EVERY permutation
    for mode in ("channel", "time", "time_reverse", "channel_and_time"):
        assert r["per_mode"][mode]["rel_l2"] == pytest.approx(0.0, abs=1e-12)


def test_geometry_detects_channel_axis_dependence():
    """Channel-weighted response must change under channel permutation, not under time reversal
    of amplitudes (magnitudes are unchanged by reversal here since |k| is used)."""
    rng = np.random.default_rng(7)
    k = rng.standard_normal((4, 3, 8)) + 1j * rng.standard_normal((4, 3, 8))
    r = audit_geometry_permutation(k, _channel_weighted_forward)
    assert r["per_mode"]["identity"]["rel_l2"] == pytest.approx(0.0, abs=0.0)
    assert r["per_mode"]["channel"]["rel_l2"] > 0.0
    # magnitudes ignore sign/time order for this forward, so time permutation leaves |k|^2 alone
    assert r["per_mode"]["time"]["rel_l2"] == pytest.approx(0.0, abs=1e-12)


def test_geometry_flags_nondeterministic_forward():
    """A forward with hidden state must be reported as non-deterministic, voiding the test."""
    state = {"n": 0}

    def unstable(k: np.ndarray) -> np.ndarray:
        state["n"] += 1
        return np.array([float(state["n"])])

    r = audit_geometry_permutation(np.ones((2, 2, 4)), unstable, modes=("identity",))
    assert r["deterministic_baseline"] is False


def test_geometry_rejects_bad_input_and_shape_instability():
    # A 2-D kernel is auto-expanded to (1, D, Lw) and must be ACCEPTED, not rejected.
    r2d = audit_geometry_permutation(np.ones((2, 4)), _axis_invariant_forward)
    assert r2d["n_compartments"] == 1
    assert r2d["kernel_len"] == 4

    with pytest.raises(ValueError):
        audit_geometry_permutation(np.ones((2, 2, 4)), "not callable")

    # A forward whose output SHAPE depends on the (permuted) content must be rejected, because the
    # per-mode responses would not be comparable to the baseline.
    calls = {"n": 0}

    def unstable_shape(k: np.ndarray) -> np.ndarray:
        calls["n"] += 1
        return np.zeros(3 if calls["n"] == 1 else 4)

    with pytest.raises(ValueError):
        audit_geometry_permutation(np.ones((2, 2, 4)), unstable_shape, modes=("identity", "channel"))

    # Rejection of a genuinely unsupported dimensionality.
    with pytest.raises(ValueError):
        audit_geometry_permutation(np.zeros((2, 3, 4, 5)), _axis_invariant_forward)

    json.dumps(audit_geometry_permutation(np.ones((2, 2, 4)), _axis_invariant_forward), allow_nan=False)


def test_compartment_resonance_negative_freq_and_real_nyquist():
    """Complex negative frequencies and real Nyquist (+0.5) must be preserved accurately."""
    Lw, n_fft = 32, 64
    t = np.arange(Lw)
    # Charter §3.2 convention: exp(-i 2pi f0 t) at f0 = 0.25 -> peak at -0.25
    k_neg = np.exp(-2j * math.pi * 0.25 * t)[None, None, :]
    r_neg = analyze_compartment_resonance(k_neg, n_fft=n_fft)
    assert r_neg["per_compartment"][0]["peak_freq"] == pytest.approx(-0.25, abs=1e-9)
    assert r_neg["per_compartment"][0]["spectral_centroid"] == pytest.approx(-0.25, abs=1e-9)
    assert r_neg["per_compartment"][0]["q"] is not None and r_neg["per_compartment"][0]["q"] > 1.0

    # Real Nyquist (-1)^t on even n_fft=8 -> peak_freq = +0.5, centroid = +0.5, Q = 4.0
    k_nyq = ((-1.0) ** np.arange(8))[None, None, :]
    r_nyq = analyze_compartment_resonance(k_nyq, n_fft=8)
    assert r_nyq["per_compartment"][0]["peak_freq"] == pytest.approx(0.5, abs=1e-12)
    assert r_nyq["per_compartment"][0]["spectral_centroid"] == pytest.approx(0.5, abs=1e-12)
    assert r_nyq["per_compartment"][0]["q"] == pytest.approx(4.0, abs=1e-12)

    # Real flat-spectrum impulse delta[0] on n_fft=8 -> one-sided centroid = 0.25
    k_imp = np.zeros((1, 1, 8), dtype=np.float64)
    k_imp[0, 0, 0] = 1.0
    r_imp = analyze_compartment_resonance(k_imp, n_fft=8)
    assert r_imp["per_compartment"][0]["spectral_centroid"] == pytest.approx(0.25, abs=1e-12)


def test_resonance_and_partial_edge_schema_parity():
    """Zero-energy compartments and unit_range=False all-zero inputs must keep full schemas."""
    r_zero = analyze_compartment_resonance(np.zeros((1, 2, 8), dtype=np.complex128))
    assert "half_power_bandwidth" in r_zero["per_compartment"][0]
    assert r_zero["per_compartment"][0]["half_power_bandwidth"] is None

    r_ur_true = audit_partial_resonance(np.zeros((5, 3)), unit_range=True)
    r_ur_false = audit_partial_resonance(np.zeros((5, 3)), unit_range=False)
    assert set(r_ur_false.keys()) == set(r_ur_true.keys())


def test_geometry_permutation_preserves_2d_shape_to_forward_fn():
    seen_shapes = []

    def check_shape(k: np.ndarray) -> np.ndarray:
        seen_shapes.append(k.shape)
        return np.array([float(np.sum(np.abs(k) ** 2))])

    r = audit_geometry_permutation(np.ones((3, 5)), check_shape, modes=("identity", "channel"))
    assert r["n_compartments"] == 1
    assert r["n_channels"] == 3
    assert r["kernel_len"] == 5
    assert all(s == (3, 5) for s in seen_shapes)
