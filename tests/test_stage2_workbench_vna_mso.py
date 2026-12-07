"""Comprehensive Stage 2 test suite for bugscope VNA/Bode, Welch coherence, THD/SFDR,
spectral waterfall, opt-in precision/refinement probes, MSO digital lanes, 4-panel boundary flow,
and offline interactive HTML workbench.

All tests execute genuine computation (zero mocks, zero canned outputs) and enforce strict
RFC 8259 JSON serialization and zero NumPy runtime warnings.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from pathlib import Path

import numpy as np
import pytest

from bugscope import (
    SCHEMATIC_NON_GEOMETRIC_NOTE,
    TapRecorder,
    analyze_callable_math_and_schematic,
    build_four_panel_boundary_flow,
    build_workbench_bundle,
    compute_spectral_waterfall,
    extract_mso_digital_lanes,
    measure_broadband_coherence,
    measure_thd_sfdr,
    measure_vna_bode,
    probe_precision_diff,
    probe_step_refinement,
    render_workbench_html,
    save_workbench_html,
    tap,
)


def _assert_strict_json(obj: object) -> str:
    s = json.dumps(obj, allow_nan=False)
    assert "NaN" not in s and "Infinity" not in s
    return s


def test_vna_bode_exact_delay_and_first_order_iir_and_masking() -> None:
    fs = 1000.0
    delay_d = 5

    def _pure_delay(x: np.ndarray) -> np.ndarray:
        y = np.zeros_like(x)
        y[delay_d:] = 2.0 * x[:-delay_d] + 123.45  # gain 2.0 + huge DC offset
        return y

    # Test both coherent bins and non-uniform non-coherent frequencies (max df = 75.3 Hz < fs/(2*D) = 100 Hz)!
    freqs_log = [23.7, 41.3, 73.1, 129.4, 191.9, 267.2]
    for coh in (True, False):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always", RuntimeWarning)
            res = measure_vna_bode(
                _pure_delay,
                freqs_log,
                fs,
                n_samples=512,
                n_settle=64,
                coherent_bins=coh,
            )
        assert len(w) == 0
        _assert_strict_json(res)
        assert res["read_only_ok"] is True
        assert res["all_finite"] is True
        for m, mdb, gd, fid, pv in zip(
            res["magnitude"],
            res["magnitude_db"],
            res["group_delay_samples"],
            res["fundamental_fidelity"],
            res["phase_valid"],
        ):
            assert pv is True
            assert abs(m - 2.0) < 1e-10
            assert abs(mdb - 20.0 * math.log10(2.0)) < 1e-9
            assert abs(gd - delay_d) < 1e-8
            assert abs(fid - 1.0) < 1e-10

    # First-order IIR lowpass y[n] = (1 - a) x[n] + a y[n-1] vs exact analytic H(e^{jw})
    alpha = 0.8

    def _iir_lp(x: np.ndarray) -> np.ndarray:
        y = np.empty_like(x, dtype=np.float64)
        acc = 0.0
        b0 = 1.0 - alpha
        for i in range(x.shape[0]):
            acc = b0 * float(x[i]) + alpha * acc
            y[i] = acc
        return y

    freqs_iir = [10.0, 25.0, 50.0, 100.0, 200.0, 350.0]
    res_iir = measure_vna_bode(_iir_lp, freqs_iir, fs, n_samples=512, n_settle=512, coherent_bins=True)
    _assert_strict_json(res_iir)
    for f_hz, m_meas, p_meas in zip(res_iir["frequencies_hz"], res_iir["magnitude"], res_iir["phase_rad"]):
        w_rad = 2.0 * math.pi * f_hz / fs
        h_exact = (1.0 - alpha) / (1.0 - alpha * np.exp(-1j * w_rad))
        assert abs(m_meas - abs(h_exact)) < 1e-4
        # Wrap phase difference to (-pi, pi]
        dphi = math.atan2(math.sin(p_meas - math.atan2(h_exact.imag, h_exact.real)), math.cos(p_meas - math.atan2(h_exact.imag, h_exact.real)))
        assert abs(dphi) < 1e-4

    # Magnitude masking across a dead notch frequency: group delay must NOT bridge the gap,
    # and an isolated valid point between two masked points must yield group_delay = None!
    freqs_notch = [50.0, 100.0, 150.0, 200.0, 250.0]
    call_idx = [0]

    def _notch_fn(x: np.ndarray) -> np.ndarray:
        idx = call_idx[0]
        call_idx[0] += 1
        # Mask indices 1 (100 Hz) and 3 (200 Hz) -> index 2 (150 Hz) is isolated valid!
        if idx in (1, 3):
            return np.zeros_like(x)
        return x.copy()

    res_notch = measure_vna_bode(_notch_fn, freqs_notch, fs, n_samples=256, n_settle=32, coherent_bins=True)
    _assert_strict_json(res_notch)
    assert res_notch["phase_valid"] == [True, False, True, False, True]
    assert res_notch["phase_rad"][1] is None and res_notch["phase_rad"][3] is None
    assert res_notch["unwrapped_phase_rad"][1] is None and res_notch["unwrapped_phase_rad"][3] is None
    # All valid runs have length 1 -> zero group delay estimates fabricated across gaps!
    assert all(g is None for g in res_notch["group_delay_s"])

    # Complex stimulus & extreme subnormal / huge amplitudes with zero warnings
    def _complex_gain(z: np.ndarray) -> np.ndarray:
        return (0.5 + 0.5j) * z

    with warnings.catch_warnings(record=True) as w_ext:
        warnings.simplefilter("always", RuntimeWarning)
        res_c = measure_vna_bode(_complex_gain, [-120.0, 120.0], fs, n_samples=256, n_settle=16, dtype=np.complex128)
        res_sub = measure_vna_bode(lambda x: 2.0 * x, [64.0, 128.0], fs, n_samples=256, n_settle=16, amplitude=1e-310)
        res_big = measure_vna_bode(lambda x: 1e200 * x, [64.0, 128.0], fs, n_samples=256, n_settle=16, amplitude=1.0)
    assert len(w_ext) == 0
    for m in res_c["magnitude"]:
        assert abs(m - math.sqrt(0.5)) < 1e-10
    for m in res_sub["magnitude"]:
        assert abs(m - 2.0) < 1e-6
    for m in res_big["magnitude"]:
        assert abs(m - 1e200) / 1e200 < 1e-10

    # Input mutation detection
    def _mutator(x: np.ndarray) -> np.ndarray:
        x[0] += 1.0
        return x.copy()

    assert measure_vna_bode(_mutator, [100.0], fs, n_samples=128, n_settle=16)["read_only_ok"] is False


def test_broadband_coherence_welch_exact_and_guards() -> None:
    fs = 1000.0
    rng = np.random.default_rng(42)

    # 1. Single-segment input MUST be refused (never return fake coherence == 1.0!)
    x_short = rng.standard_normal(256)
    res_1seg = measure_broadband_coherence(x_short, x_short, fs, nperseg=256)
    _assert_strict_json(res_1seg)
    assert res_1seg["coherence_valid"] is False
    assert all(c is None for c in res_1seg["coherence"])

    # 2. Clean linear system with delay = 2 samples and gain = 3.0 -> coherence ~ 1, |H1| ~ 3.0
    n = 8192
    x = rng.standard_normal(n)
    y_clean = np.zeros(n)
    y_clean[2:] = 3.0 * x[:-2]
    res_clean = measure_broadband_coherence(x, y_clean, fs, nperseg=256)
    _assert_strict_json(res_clean)
    assert res_clean["coherence_valid"] is True and res_clean["n_segments"] > 20
    # Interior bins (avoid DC bin 0 and Nyquist)
    mid_coh = [c for c in res_clean["coherence"][4:-4] if c is not None]
    mid_mag = [m for m in res_clean["h1_magnitude"][4:-4] if m is not None]
    assert float(np.median(mid_coh)) > 0.95
    assert abs(float(np.median(mid_mag)) - 3.0) < 0.15

    # 3. 0 dB additive independent noise: y = x + n_noise -> theoretical gamma^2 = 0.5
    n_noise = rng.standard_normal(n)
    res_snr0 = measure_broadband_coherence(x, x + n_noise, fs, nperseg=256)
    mid_snr0 = [c for c in res_snr0["coherence"][4:-4] if c is not None]
    assert 0.35 <= float(np.median(mid_snr0)) <= 0.65

    # 4. Uncorrelated signals -> low coherence & phase masked where coherence < 0.5
    y_uncorr = rng.standard_normal(n)
    res_unc = measure_broadband_coherence(x, y_uncorr, fs, nperseg=256, coherence_floor=0.5)
    mid_unc = [c for c in res_unc["coherence"][4:-4] if c is not None]
    assert float(np.mean(mid_unc)) < 0.15
    assert sum(res_unc["h1_phase_valid"]) == 0

    # 5. Subnormal and huge scale invariance with zero warnings
    with warnings.catch_warnings(record=True) as w_c:
        warnings.simplefilter("always", RuntimeWarning)
        res_sub = measure_broadband_coherence(x * 1e-310, (2.0 * x) * 1e-310, fs, nperseg=256)
        res_big = measure_broadband_coherence(x * 1e200, (2.0 * x) * 1e200, fs, nperseg=256)
    assert len(w_c) == 0
    assert abs(float(np.median([m for m in res_sub["h1_magnitude"][4:-4] if m is not None])) - 2.0) < 0.1
    assert abs(float(np.median([m for m in res_big["h1_magnitude"][4:-4] if m is not None])) - 2.0) < 0.1


def test_thd_sfdr_ieee1241_and_aliasing_and_complex() -> None:
    fs = 1024.0
    n = 1024
    k1 = 17
    t = np.arange(n, dtype=np.float64) / fs
    f1 = k1 * fs / n

    # 1. Exact harmonic injection + huge DC offset: A1=1.0, A2=0.1 (-20 dBc), A3=0.05 (-26.02 dBc)
    sig = 1e6 + np.cos(2.0 * math.pi * f1 * t) + 0.1 * np.cos(2.0 * math.pi * 2.0 * f1 * t) + 0.05 * np.cos(2.0 * math.pi * 3.0 * f1 * t)
    res = measure_thd_sfdr(signal=sig, sample_rate=fs, fundamental_bin=k1, window="rect", n_harmonics=5)
    _assert_strict_json(res)
    expected_thd = math.sqrt(0.1**2 + 0.05**2)
    assert abs(res["thd_ratio"] - expected_thd) < 1e-6
    assert abs(res["thd_db"] - 20.0 * math.log10(expected_thd)) < 1e-4
    assert abs(res["sfdr_dbc"] - 20.0) < 1e-4
    assert res["sfdr_spur_bin"] == 2 * k1

    # 2. Pure coherent sine wave -> THD ~ 0, SINAD & SFDR > 250 dB (or noiseless_exact)
    pure = np.cos(2.0 * math.pi * f1 * t)
    res_pure = measure_thd_sfdr(signal=pure, sample_rate=fs, fundamental_bin=k1, window="rect")
    assert res_pure["thd_ratio"] < 1e-12
    assert res_pure["noiseless_exact"] or res_pure["sinad_db"] > 240.0

    # 3. Nonlinear odd-symmetric tanh(2*x) callable stimulus: 3rd harmonic >> 2nd harmonic
    res_nl = measure_thd_sfdr(
        fn=lambda x: np.tanh(2.0 * x),
        sample_rate=fs,
        fundamental_bin=11,
        n_samples=1024,
        n_settle=64,
        window="hann",
        n_harmonics=7,
    )
    _assert_strict_json(res_nl)
    assert res_nl["read_only_ok"] is True
    assert res_nl["thd_ratio"] > 0.05
    h_by_ord = {h["order"]: h["rel_power_dbc"] for h in res_nl["harmonics"]}
    assert h_by_ord[3] > -25.0
    assert h_by_ord[2] is None or h_by_ord[2] < h_by_ord[3] - 40.0

    # 4. Nyquist aliasing folding: k1=200 with N=1024 -> 3*k1=600 aliases to 1024-600=424!
    sig_alias = np.cos(2.0 * math.pi * 200.0 * t) + 0.2 * np.cos(2.0 * math.pi * 600.0 * t)
    res_al = measure_thd_sfdr(signal=sig_alias, sample_rate=fs, fundamental_bin=200, window="rect", n_harmonics=4)
    h3 = [h for h in res_al["harmonics"] if h["order"] == 3][0]
    assert h3["aliased"] is True and h3["bin"] == 424
    assert abs(res_al["thd_ratio"] - 0.2) < 1e-6

    # 5. Complex signal with 2nd harmonic + zero / NaN graceful handling
    sig_c = np.exp(1j * 2.0 * math.pi * f1 * t) + 0.1 * np.exp(1j * 2.0 * math.pi * 2.0 * f1 * t)
    res_c = measure_thd_sfdr(signal=sig_c, sample_rate=fs, fundamental_bin=k1, window="rect")
    assert abs(res_c["thd_ratio"] - 0.1) < 1e-6
    assert measure_thd_sfdr(signal=np.zeros(64), sample_rate=fs)["zero_ac_signal"] is True
    bad = np.ones(64)
    bad[5] = np.nan
    assert measure_thd_sfdr(signal=bad, sample_rate=fs)["finite_ok"] is False


def test_spectral_waterfall_chirp_and_phase_masking() -> None:
    fs = 1000.0
    n = 1024
    t = np.arange(n, dtype=np.float64) / fs
    # Linear chirp from 50 Hz to 350 Hz
    f0, f1 = 50.0, 350.0
    phase_t = 2.0 * math.pi * (f0 * t + 0.5 * (f1 - f0) * t * t / (n / fs))
    chirp = np.cos(phase_t)

    wf = compute_spectral_waterfall(chirp, fs, nperseg=128, noverlap=64, window="hann", phase_mask_db=-20.0)
    _assert_strict_json(wf)
    assert wf["finite_ok"] is True
    freqs = wf["frequencies_hz"]
    peak_freqs = []
    masked_count = 0
    valid_phase_count = 0
    for row_db, row_ph in zip(wf["power_db"], wf["phase_masked_rad"]):
        best_k = max(range(len(row_db)), key=lambda k: -1e9 if row_db[k] is None else row_db[k])
        peak_freqs.append(freqs[best_k])
        # Peak bin must have unmasked phase in [-pi, pi]
        assert row_ph[best_k] is not None and -math.pi <= row_ph[best_k] <= math.pi
        for ph in row_ph:
            if ph is None:
                masked_count += 1
            else:
                valid_phase_count += 1
    assert peak_freqs[-1] > peak_freqs[0] + 150.0
    assert masked_count > valid_phase_count  # majority of quiet spectrogram bins are masked!

    # Subnormal, huge, zero, and NaN signals with zero warnings
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always", RuntimeWarning)
        wf_sub = compute_spectral_waterfall(chirp * 1e-310, fs, nperseg=128)
        wf_big = compute_spectral_waterfall(chirp * 1e200, fs, nperseg=128)
        wf_zero = compute_spectral_waterfall(np.zeros(128), fs, nperseg=64)
        bad = np.zeros(128)
        bad[3] = np.inf
        wf_bad = compute_spectral_waterfall(bad, fs, nperseg=64)
    assert len(w) == 0
    assert wf_sub["peak_magnitude"] is not None and wf_sub["peak_magnitude"] > 0.0
    assert wf_big["peak_magnitude"] is not None and wf_big["peak_magnitude"] > 1e198
    assert wf_zero["peak_magnitude"] == 0.0
    assert wf_bad["finite_ok"] is False


def test_opt_in_precision_diff_and_step_refinement_richardson_order() -> None:
    x = np.linspace(0.1, 2.5, 64, dtype=np.float64)
    prec = probe_precision_diff(lambda z: np.sin(z) + 0.5 * z * z, x)
    _assert_strict_json(prec)
    assert prec["opt_in"] is True
    assert prec["read_only_ok"] is True
    assert prec["shape_match"] is True
    assert prec["rel_l2_diff"] is not None and 1e-9 < prec["rel_l2_diff"] < 1e-5

    # Complex auto-mapping (complex64 vs complex128)
    zc = x + 1j * (0.3 * x)
    prec_c = probe_precision_diff(lambda z: np.exp(0.2 * z), zc)
    assert prec_c["low_dtype"] == "complex64" and prec_c["high_dtype"] == "complex128"
    assert prec_c["rel_l2_diff"] is not None and 1e-9 < prec_c["rel_l2_diff"] < 1e-5

    # Step refinement: Forward Euler (order 1) and RK4 (order 4) on y' = -y over T = 1.0
    def _euler_exp_decay(y0: np.ndarray, dt: float) -> np.ndarray:
        n_steps = int(round(1.0 / dt))
        y = y0.astype(np.float64, copy=True)
        for _ in range(n_steps):
            y = y - dt * y
        return y

    def _rk4_exp_decay(y0: np.ndarray, dt: float) -> np.ndarray:
        n_steps = int(round(1.0 / dt))
        y = y0.astype(np.float64, copy=True)
        for _ in range(n_steps):
            k1 = -y
            k2 = -(y + 0.5 * dt * k1)
            k3 = -(y + 0.5 * dt * k2)
            k4 = -(y + dt * k3)
            y = y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return y

    y0 = np.array([1.0, 2.0, -0.5], dtype=np.float64)
    ref_euler = probe_step_refinement(_euler_exp_decay, y0, dt_base=0.05, refinement_factor=2, n_levels=4)
    ref_rk4 = probe_step_refinement(_rk4_exp_decay, y0, dt_base=0.1, refinement_factor=2, n_levels=4)
    ref_const = probe_step_refinement(lambda z, dt: z * 2.0, y0, dt_base=0.1, refinement_factor=2, n_levels=3)
    _assert_strict_json(ref_euler)
    _assert_strict_json(ref_rk4)
    _assert_strict_json(ref_const)

    assert ref_euler["read_only_ok"] is True and ref_euler["is_monotonically_converging"] is True
    assert abs(ref_euler["latest_order_estimate"] - 1.0) < 0.05
    assert ref_rk4["read_only_ok"] is True and ref_rk4["is_monotonically_converging"] is True
    assert abs(ref_rk4["latest_order_estimate"] - 4.0) < 0.05
    assert ref_const["pairwise_abs_l2"] == [0.0, 0.0]
    assert ref_const["latest_order_estimate"] is None


def test_mso_digital_lanes_hysteresis_faults_and_four_panel_flow() -> None:
    # Schmitt trigger must ignore chatter between 0.2 and 0.8!
    noisy_gate = np.array([0.0, 0.1, 0.5, 0.7, 0.85, 0.6, 0.3, 0.15, 0.4, 0.9, np.nan, 0.1])
    mso = extract_mso_digital_lanes(
        {
            "gate": noisy_gate,
            "bool_mask": np.array([False, True, True, False, True]),
            "cplx_env": np.array([0.1 + 0.0j, 0.9 + 0.0j, 0.0 + 0.1j]),
        },
        hysteresis_low=0.2,
        hysteresis_high=0.8,
        sample_rate=100.0,
    )
    _assert_strict_json(mso)
    g = mso["lanes"]["gate"]
    assert g["states"] == [0, 0, 0, 0, 1, 1, 1, 0, 0, 1, None, 0]
    assert g["fault_count"] == 1 and g["finite_ok"] is False
    assert g["rising_edges"] == [4, 9]
    assert g["falling_edges"] == [7]  # transition across None fault (9 -> None -> 11) is NOT fabricated!
    assert g["toggle_count"] == 3
    assert mso["lanes"]["bool_mask"]["duty_cycle"] == pytest.approx(0.6)
    assert mso["lanes"]["cplx_env"]["states"] == [0, 1, 0]

    # 4-panel boundary flow on a multi-stage real TapRecorder trace
    t = np.arange(128, dtype=np.float64) / 128.0
    x0 = np.cos(2.0 * math.pi * 8.0 * t)
    with TapRecorder(store_values=True) as rec:
        tap("input", x0)
        x1 = 0.5 * np.cos(2.0 * math.pi * 8.0 * t - 0.4)
        tap("filtered", x1)
        x2 = np.clip(3.0 * x1, -1.0, 1.0)
        tap("clipped", x2)
        x3 = np.zeros_like(x2)
        tap("muted", x3)

    flow = build_four_panel_boundary_flow(
        rec,
        sample_rate=128.0,
        saturation_abs_limit=0.99,
        extra_digital_lanes={"clip_active": np.abs(x2) >= 0.99},
    )
    _assert_strict_json(flow)
    assert flow["n_stages"] == 4 and flow["n_transitions"] == 3
    assert flow["panel3_spectral_summary"]["stages"][0]["dominant_freq_hz"] == pytest.approx(8.0)
    # Phase delta between input and filtered at dominant bin 8 Hz should be ~ -0.4 rad
    dphi0 = flow["panel3_spectral_summary"]["phase_deltas"][0]["phase_delta_rad"]
    assert dphi0 is not None and abs(dphi0 - (-0.4)) < 0.05
    health = flow["panel4_mso_digital_lanes"]["stage_health_lanes"]["lanes"]
    assert health["saturation_alarm"]["states"] == [1, 0, 1, 0]
    assert health["near_zero"]["states"] == [0, 0, 0, 1]
    assert health["finite_fault"]["states"] == [0, 0, 0, 0]


def test_offline_workbench_html_zero_cdn_and_xss_safe(tmp_path: Path) -> None:
    fs = 512.0
    t = np.arange(256, dtype=np.float64) / fs
    sig = np.cos(2.0 * math.pi * 16.0 * t) + 0.05 * np.cos(2.0 * math.pi * 48.0 * t)

    with TapRecorder(store_values=True) as rec:
        tap("stage_in", sig)
        tap("stage_out", np.tanh(sig))

    flow = build_four_panel_boundary_flow(rec, sample_rate=fs)
    vna = measure_vna_bode(lambda x: 0.8 * x, [16.0, 32.0, 64.0], fs, n_samples=128, n_settle=16)
    thd = measure_thd_sfdr(signal=sig, sample_rate=fs, fundamental_bin=8, window="rect")
    wf = compute_spectral_waterfall(sig, fs, nperseg=64, noverlap=32)
    arch = analyze_callable_math_and_schematic(lambda x: np.tanh(x))
    prec = probe_precision_diff(lambda x: np.tanh(x), sig)

    evil_title = 'Oscilloscope </script><img src=x onerror="alert(1)">'
    bundle = build_workbench_bundle(
        title=evil_title,
        four_panel_flow=flow,
        vna_bode=vna,
        thd_sfdr=thd,
        spectral_waterfall=wf,
        architecture_analysis=arch,
        precision_diff=prec,
        metadata={"evil": "</script><script>evil()</script>"},
    )
    _assert_strict_json(bundle)
    assert "vna_bode" in bundle["active_sections"]
    assert "step_refinement" in bundle["omitted_sections"]
    assert bundle["schematic_disclaimer"] == SCHEMATIC_NON_GEOMETRIC_NOTE

    html_str = render_workbench_html(bundle)
    # 1. Zero external CDN/network URLs (only W3C SVG XML namespace URI allowed!)
    html_no_svg_ns = html_str.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in html_no_svg_ns and "https://" not in html_no_svg_ns
    # 2. XSS script breakout neutralized
    assert "</script><script>evil()" not in html_str
    assert '<img src=x onerror="alert(1)">' not in html_str
    # 3. Embedded JSON payload parses cleanly under strict RFC 8259
    m = re.search(r'<script type="application/json" id="bugscope-bundle">(.*?)</script>', html_str, re.S)
    assert m is not None
    parsed = json.loads(m.group(1))
    assert parsed["title"] == evil_title
    assert parsed["active_sections"] == bundle["active_sections"]
    assert parsed["omitted_sections"] == bundle["omitted_sections"]

    out_file = save_workbench_html(bundle, tmp_path / "bench" / "oscilloscope.html")
    assert out_file.exists() and out_file.read_text(encoding="utf-8") == html_str


def test_stage2_r1_audit_regressions() -> None:
    from bugscope import analyze_architecture

    # 1. Role 2 Defect 1: SFDR & spectrum_dbc unbiased across rect, hann, blackman_harris (no ENBW +1.76/+3.02 dB bias!)
    t = np.arange(1024, dtype=np.float64) / 1024.0
    sig = np.cos(2.0 * math.pi * 7.0 * t) + 0.1 * np.cos(2.0 * math.pi * 23.0 * t)
    for w_name in ("rect", "hann", "blackman_harris"):
        r = measure_thd_sfdr(signal=sig, sample_rate=1024.0, window=w_name)
        assert abs(r["sfdr_dbc"] - 20.0) < 1e-3
        assert abs(r["spectrum_dbc"][7] - 0.0) < 1e-9
        assert abs(r["spectrum_dbc"][23] - (-20.0)) < 1e-3

    # 2. Role 2 Defect 2 + Role 3 Defect 4: DC mainlobe overlap rejected; default k1 clears 2*ml for n_samples=32 bh4
    r_bh32 = measure_thd_sfdr(fn=lambda x: x, sample_rate=1000.0, n_samples=32, n_settle=0, window="blackman_harris")
    assert r_bh32["fundamental_bin"] >= 9 and r_bh32["thd_ratio"] < 1e-10
    with pytest.raises(ValueError, match="DC mainlobe"):
        measure_thd_sfdr(signal=np.cos(2.0 * math.pi * 1.0 * np.arange(256) / 256.0), sample_rate=256.0, fundamental_bin=1, window="hann")

    # 3. Role 2 Defect 3: probe_precision_diff preserves longdouble/clongdouble without erasing bits 54..64
    r_ld = probe_precision_diff(
        lambda x: x + x.dtype.type(2.0) ** (-56),
        np.array([1.0, 2.0]),
        low_dtype=np.float64,
        high_dtype=np.longdouble,
    )
    assert r_ld["abs_l2_diff"] is not None and r_ld["abs_l2_diff"] > 0.0
    assert r_ld["rel_l2_diff"] is not None and r_ld["rel_l2_diff"] > 0.0
    assert r_ld["max_abs_diff"] is not None and abs(r_ld["max_abs_diff"] - 2.0 ** (-56)) < 1e-20

    # 4. Role 3 Defect 2: output buffer aliasing protection in probe_precision_diff & probe_step_refinement
    buf1 = np.zeros(4, dtype=np.float64)
    def _alias_prec(x: np.ndarray) -> np.ndarray:
        buf1[:] = x.astype(np.float64)
        return buf1
    r_ap = probe_precision_diff(_alias_prec, np.array([1.0 + 1e-8, 2.0 + 1e-8, 3.0, 4.0]))
    assert r_ap["rel_l2_diff"] is not None and r_ap["rel_l2_diff"] > 1e-10

    buf2 = np.zeros(2, dtype=np.float64)
    def _alias_dt(x: np.ndarray, dt: float) -> np.ndarray:
        buf2[:] = x + dt
        return buf2
    r_adt = probe_step_refinement(_alias_dt, np.array([1.0, 2.0]), dt_base=0.1)
    assert r_adt["pairwise_abs_l2"][0] > 0.0 and abs(r_adt["latest_order_estimate"] - 1.0) < 1e-6

    # 5. Role 3 Defect 3 + Role 2 Defects 4 & 5: empty trace lane sync, finite huge complex MSO & saturation, sparse subnormal near_zero
    fp_empty = build_four_panel_boundary_flow([])
    hl_e = fp_empty["panel4_mso_digital_lanes"]["stage_health_lanes"]["lanes"]
    assert all(len(ln["states"]) == 0 for ln in hl_e.values())

    r_hc = extract_mso_digital_lanes({"c": np.array([1.5e308 + 1.5e308j], dtype=np.complex128)}, threshold=1.0)
    assert r_hc["lanes"]["c"]["states"] == [1] and r_hc["lanes"]["c"]["fault_count"] == 0 and r_hc["lanes"]["c"]["finite_ok"] is True

    with TapRecorder(store_values=True) as rec_ext:
        tap("sub_sparse", np.array([5e-324, 0.0, 0.0, 0.0], dtype=np.float64))
        tap("huge_c128", np.array([1.5e308 + 1.5e308j], dtype=np.complex128))
    hl_ext = build_four_panel_boundary_flow(rec_ext, saturation_abs_limit=10.0)["panel4_mso_digital_lanes"]["stage_health_lanes"]["lanes"]
    assert hl_ext["near_zero"]["states"] == [1, 0]
    assert hl_ext["saturation_alarm"]["states"] == [0, 1]

    # 6. Role 3 Defect 5: zero RuntimeWarnings under np.errstate(all="warn") on extreme casts
    ld_400 = np.ldexp(np.longdouble(1.0), 1400)
    with warnings.catch_warnings(record=True) as w_all:
        warnings.simplefilter("always", RuntimeWarning)
        with np.errstate(all="warn"):
            measure_thd_sfdr(fn=lambda x: x, sample_rate=1000.0, n_samples=64, n_settle=0, amplitude=1e10, dtype=np.float16)
            measure_broadband_coherence(np.full(32, ld_400), np.full(32, ld_400), 100.0, nperseg=16)
            compute_spectral_waterfall(np.full(32, ld_400), 100.0, nperseg=16)
            with TapRecorder(store_values=True) as rec_ld:
                tap("ld_big", np.full(16, ld_400))
            build_four_panel_boundary_flow(rec_ld, sample_rate=100.0)
    assert len(w_all) == 0

    # 7. Role 3 Defect 1: workbench JS reads runtime_math_profile & op_kind
    arch = analyze_architecture(lambda x: 2.0 * x + 1.0, sample_inputs=np.array([1.0, 2.0]))
    html_arch = render_workbench_html(build_workbench_bundle(architecture_analysis=arch))
    assert "data.runtime_math_profile" in html_arch and "nd.op_kind" in html_arch

