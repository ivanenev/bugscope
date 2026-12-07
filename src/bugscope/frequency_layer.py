"""VNA / Bode transfer-function, broadband Welch coherence, THD/SFDR, spectral waterfall,
and opt-in numerical precision / step-refinement instrumentation.

All measurements are strictly architecture-independent, read-only verified, NumPy-only,
overflow/underflow-safe across IEEE-754 float64/complex128, and RFC 8259 strict-JSON safe.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bugscope.contracts import array_sha256, sanitize_for_strict_json
from bugscope.taps import (
    _component_peak,
    _is_ext_dtype,
    _safe_diff_l2_norm,
    _safe_factored_ratio,
    _safe_l2_and_rms,
    _safe_rel_diff_norm_with_status,
    _scale_array,
    _to_f64_strict,
    compare_boundary_tensors,
)


def _is_finite_arr(arr: np.ndarray) -> bool:
    if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        return False
    if arr.size == 0:
        return True
    if np.iscomplexobj(arr):
        return bool(np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag)))
    return bool(np.all(np.isfinite(arr)))


def _make_window(name: str, n: int) -> Tuple[np.ndarray, int]:
    """Return `(window_weights, mainlobe_half_width_bins)` for supported analysis windows."""
    if n < 1:
        raise ValueError(f"window length n must be >= 1, got {n}")
    key = str(name).strip().lower()
    if key in ("rect", "rectangular", "boxcar"):
        return np.ones(n, dtype=np.float64), 0
    if key in ("hann", "hanning"):
        if n == 1:
            return np.ones(1, dtype=np.float64), 0
        k = np.arange(n, dtype=np.float64)
        # Periodic Hann window matches DFT periodicity identically.
        w = 0.5 - 0.5 * np.cos((2.0 * math.pi / n) * k)
        return w, 2
    if key in ("blackman_harris", "blackman-harris", "bh4"):
        if n == 1:
            return np.ones(1, dtype=np.float64), 0
        k = np.arange(n, dtype=np.float64)
        ang = (2.0 * math.pi / n) * k
        w = (
            0.35875
            - 0.48829 * np.cos(ang)
            + 0.14128 * np.cos(2.0 * ang)
            - 0.01168 * np.cos(3.0 * ang)
        )
        return w, 4
    raise ValueError(f"Unsupported window '{name}'. Choose from 'rect', 'hann', 'blackman_harris'.")


def _safe_db(val: Optional[float], factor: float = 20.0) -> Optional[float]:
    """Return `factor * log10(val)` for strictly positive finite `val`, else `None` (never fake floor)."""
    if val is None or (not math.isfinite(val)) or val <= 0.0:
        return None
    out = factor * math.log10(val)
    return float(out) if math.isfinite(out) else None


def _safe_ratio_db(num: float, den: float, factor: float = 10.0) -> Optional[float]:
    """Overflow/underflow-safe `factor * log10(num / den)` via `math.log10` subtraction."""
    if not (math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0):
        return None
    out = factor * (math.log10(num) - math.log10(den))
    return float(out) if math.isfinite(out) else None


def _factored_diff_l2_f64(va: np.ndarray, vb: np.ndarray) -> Tuple[float, float]:
    """Return `(pk_d, scaled_l2)` such that `||vb - va||_2 == pk_d * scaled_l2` without overflow/underflow."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        is_c = bool(np.iscomplexobj(va) or np.iscomplexobj(vb))
        dt = np.complex128 if is_c else np.float64
        a = np.asarray(va, dtype=dt).ravel()
        b = np.asarray(vb, dtype=dt).ravel()
        if a.size == 0:
            return 0.0, 0.0
        if not (_is_finite_arr(a) and _is_finite_arr(b)):
            return float("nan"), float("nan")
        d = b - a
        if _is_finite_arr(d):
            pk_d = _component_peak(d)
            if pk_d == 0.0:
                return 0.0, 0.0
            if not math.isfinite(pk_d):
                return float("nan"), float("nan")
            l2_s, _, _ = _safe_l2_and_rms(_scale_array(d, pk_d))
            return pk_d, l2_s
        pk = max(_component_peak(a), _component_peak(b))
        if not (math.isfinite(pk) and pk > 0.0):
            return float("nan"), float("nan")
        sa = _scale_array(a, pk)
        sb = _scale_array(b, pk)
        d_s = sb - sa
        l2_s, _, _ = _safe_l2_and_rms(d_s)
        return pk, l2_s


def _unwrap_and_group_delay(
    freqs_hz: Sequence[float],
    phases_rad: Sequence[Optional[float]],
    phase_valid: Sequence[bool],
    sample_rate: float,
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
    """Unwrap phase and compute group delay `-dphi/domega` ONLY within contiguous valid runs.

    Never unwraps or differentiates across masked/invalid frequency gaps.
    Uses exact 3-point non-uniform Lagrange differentiation on interior points of runs >= 3
    (exact for quadratic phase even on log-spaced frequency grids) and one-sided differences
    at run endpoints (length >= 2). Isolated valid points yield `group_delay = None`.
    """
    n = len(freqs_hz)
    unwrapped: List[Optional[float]] = [None] * n
    gd_s: List[Optional[float]] = [None] * n
    gd_samp: List[Optional[float]] = [None] * n

    i = 0
    while i < n:
        if not phase_valid[i] or phases_rad[i] is None:
            i += 1
            continue
        j = i
        while j < n and phase_valid[j] and phases_rad[j] is not None:
            j += 1
        # Contiguous valid run [i, j)
        run_phi = np.array([float(phases_rad[k]) for k in range(i, j)], dtype=np.float64)
        run_unw = np.unwrap(run_phi)
        run_w = 2.0 * math.pi * np.array([float(freqs_hz[k]) for k in range(i, j)], dtype=np.float64)
        m = j - i
        for r_idx in range(m):
            unwrapped[i + r_idx] = float(run_unw[r_idx])
        if m >= 2:
            for r_idx in range(m):
                if r_idx == 0:
                    dw = float(run_w[1] - run_w[0])
                    dphi_dw = float(run_unw[1] - run_unw[0]) / dw if dw > 0.0 else float("nan")
                elif r_idx == m - 1:
                    dw = float(run_w[-1] - run_w[-2])
                    dphi_dw = float(run_unw[-1] - run_unw[-2]) / dw if dw > 0.0 else float("nan")
                else:
                    h0 = float(run_w[r_idx] - run_w[r_idx - 1])
                    h1 = float(run_w[r_idx + 1] - run_w[r_idx])
                    if h0 > 0.0 and h1 > 0.0:
                        denom_sum = h0 + h1
                        dphi_dw = (
                            -(h1 / (h0 * denom_sum)) * float(run_unw[r_idx - 1])
                            + ((h1 - h0) / (h0 * h1)) * float(run_unw[r_idx])
                            + (h0 / (h1 * denom_sum)) * float(run_unw[r_idx + 1])
                        )
                    else:
                        dphi_dw = float("nan")
                if math.isfinite(dphi_dw):
                    tau = -dphi_dw
                    gd_s[i + r_idx] = float(tau)
                    gd_samp[i + r_idx] = float(tau * sample_rate)
        i = j

    return unwrapped, gd_s, gd_samp


def measure_vna_bode(
    fn: Callable[[np.ndarray], Any],
    frequencies_hz: Sequence[float],
    sample_rate: float,
    *,
    n_samples: int = 1024,
    n_settle: int = 256,
    amplitude: float = 1.0,
    dtype: Any = np.float64,
    coherent_bins: bool = True,
    phase_mask_rel_floor: float = 1e-6,
    fidelity_floor: float = 0.5,
) -> Dict[str, Any]:
    """Swept-sine Vector Network Analyzer (VNA) / Bode frequency-response measurement.

    Stimulates `fn(x)` at each frequency `f_k` with `n_settle` settling samples followed by
    `n_samples` steady-state samples, and extracts the complex transfer function `H(f_k)`
    via bias-free steady-state least-squares phasor projection (eliminating DC offset and
    non-integer-cycle leakage).

    Phase is strictly magnitude- and fidelity-masked (`phase_valid=False` -> `None`) so
    stopband/noise phase is never presented as signal, and group delay `-dphi/domega` is
    computed strictly within contiguous `phase_valid` frequency runs.
    """
    fs = float(sample_rate)
    if not (math.isfinite(fs) and fs > 0.0):
        raise ValueError(f"sample_rate must be finite and > 0, got {sample_rate}")
    if int(n_samples) < 16:
        raise ValueError(f"n_samples must be >= 16, got {n_samples}")
    if int(n_settle) < 0:
        raise ValueError(f"n_settle must be >= 0, got {n_settle}")
    amp = float(amplitude)
    if not (math.isfinite(amp) and amp > 0.0):
        raise ValueError(f"amplitude must be finite and > 0, got {amplitude}")
    if not (math.isfinite(phase_mask_rel_floor) and phase_mask_rel_floor >= 0.0):
        raise ValueError(f"phase_mask_rel_floor must be finite and >= 0, got {phase_mask_rel_floor}")
    if not (math.isfinite(fidelity_floor) and 0.0 <= fidelity_floor <= 1.0):
        raise ValueError(f"fidelity_floor must be in [0, 1], got {fidelity_floor}")

    req_freqs = [float(f) for f in frequencies_hz]
    if len(req_freqs) == 0:
        raise ValueError("frequencies_hz must be non-empty")

    dt_in = np.dtype(dtype)
    if not (np.issubdtype(dt_in, np.floating) or np.issubdtype(dt_in, np.complexfloating)):
        raise ValueError(f"dtype must be a real or complex floating dtype, got {dtype}")
    is_complex_in = bool(np.issubdtype(dt_in, np.complexfloating))
    nyq = 0.5 * fs

    n_ss = int(n_samples)
    n_st = int(n_settle)
    n_tot = n_st + n_ss

    resolved_pairs: List[Tuple[float, float]] = []
    seen_actual: set = set()
    for f_req in req_freqs:
        if not math.isfinite(f_req):
            raise ValueError(f"Non-finite frequency in frequencies_hz: {f_req}")
        if is_complex_in:
            if not (0.0 < abs(f_req) < nyq):
                raise ValueError(f"Complex stimulus frequency {f_req} must satisfy 0 < |f| < sample_rate/2 ({nyq})")
        else:
            if not (0.0 < f_req < nyq):
                raise ValueError(f"Real stimulus frequency {f_req} must satisfy 0 < f < sample_rate/2 ({nyq})")
        if coherent_bins:
            k_bin = int(round(f_req * n_ss / fs))
            max_bin = (n_ss - 1) // 2
            if is_complex_in:
                if k_bin == 0:
                    k_bin = 1 if f_req >= 0.0 else -1
                k_bin = max(-max_bin, min(max_bin, k_bin))
            else:
                k_bin = max(1, min(max_bin, k_bin))
            f_act = float(k_bin * fs / n_ss)
        else:
            f_act = float(f_req)
        if f_act in seen_actual:
            continue
        seen_actual.add(f_act)
        resolved_pairs.append((f_act, f_req))

    # Sort strictly ascending by actual frequency so unwrapping and group delay are well-defined.
    resolved_pairs.sort(key=lambda pair: pair[0])
    actual_freqs = [p[0] for p in resolved_pairs]
    requested_sorted = [p[1] for p in resolved_pairs]

    t_all = np.arange(n_tot, dtype=np.float64) / fs
    t_ss = t_all[n_st:]

    mags: List[Optional[float]] = []
    mags_db: List[Optional[float]] = []
    raw_phases_rad: List[Optional[float]] = []
    h_real_list: List[Optional[float]] = []
    h_imag_list: List[Optional[float]] = []
    fidelities: List[Optional[float]] = []
    finite_flags: List[bool] = []
    read_only_ok = True

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for f_hz in actual_freqs:
            omega = 2.0 * math.pi * f_hz
            if is_complex_in:
                x_raw = (amp * np.exp(1j * omega * t_all)).astype(dt_in)
            else:
                x_raw = (amp * np.cos(omega * t_all)).astype(dt_in)
            x_in = np.array(x_raw, copy=True)
            sha_before = array_sha256(x_in)
            y_out = np.asarray(fn(x_in))
            sha_after = array_sha256(x_in)
            read_only_ok = bool(read_only_ok and (sha_before == sha_after))

            if y_out.ndim != 1 or y_out.shape[0] != n_tot:
                raise ValueError(
                    f"VNA target callable must return 1D array of length {n_tot}, got shape {y_out.shape}"
                )
            if not (np.issubdtype(y_out.dtype, np.number) or np.issubdtype(y_out.dtype, np.bool_)):
                raise ValueError(f"VNA target callable must return numeric output, got dtype {y_out.dtype}")

            y_is_c = bool(np.iscomplexobj(y_out))
            y_ss = np.asarray(y_out[n_st:], dtype=(np.complex128 if y_is_c else np.float64))
            if not _is_finite_arr(y_ss):
                finite_flags.append(False)
                mags.append(None)
                mags_db.append(None)
                raw_phases_rad.append(None)
                h_real_list.append(None)
                h_imag_list.append(None)
                fidelities.append(None)
                continue

            finite_flags.append(True)
            pk_y = _component_peak(y_ss)
            if pk_y == 0.0:
                mags.append(0.0)
                mags_db.append(None)
                raw_phases_rad.append(None)
                h_real_list.append(0.0)
                h_imag_list.append(0.0)
                fidelities.append(None)
                continue

            # Peak-scale y_ss before least-squares solve -> overflow- and subnormal-safe!
            y_s = _scale_array(y_ss, pk_y)
            e_pos = np.exp(1j * omega * t_ss)
            ones = np.ones(n_ss, dtype=np.float64)

            if is_complex_in:
                # Complex stimulus A * e^{+j w t}: fit [1, e^{+j w t}]
                basis = np.column_stack([ones.astype(np.complex128), e_pos])
                theta, _, _, _ = np.linalg.lstsq(basis, y_s.astype(np.complex128, copy=False), rcond=None)
                h_s = complex(theta[1])
                y_fund_s = theta[1] * e_pos
                y_fit_s = theta[0] + y_fund_s
            else:
                if y_is_c:
                    # Real stimulus A * cos(w t) = (A/2)(e^{+j w t} + e^{-j w t}), complex output
                    basis = np.column_stack([ones.astype(np.complex128), e_pos, np.conj(e_pos)])
                    theta, _, _, _ = np.linalg.lstsq(basis, y_s, rcond=None)
                    h_s = 2.0 * complex(theta[1])
                    y_fund_s = theta[1] * e_pos + theta[2] * np.conj(e_pos)
                    y_fit_s = theta[0] + y_fund_s
                else:
                    # Real stimulus A * cos(w t), real output: [1, cos(w t), -sin(w t)]
                    c_vec = np.cos(omega * t_ss)
                    s_vec = -np.sin(omega * t_ss)
                    basis = np.column_stack([ones, c_vec, s_vec])
                    theta, _, _, _ = np.linalg.lstsq(basis, y_s, rcond=None)
                    h_s = complex(float(theta[1]), float(theta[2]))
                    y_fund_s = theta[1] * c_vec + theta[2] * s_vec
                    y_fit_s = theta[0] + y_fund_s

            abs_hs = float(abs(h_s))
            if not math.isfinite(abs_hs):
                mags.append(None)
                mags_db.append(None)
                raw_phases_rad.append(None)
                h_real_list.append(None)
                h_imag_list.append(None)
                fidelities.append(None)
                continue

            if abs_hs == 0.0:
                mag_val: Optional[float] = 0.0
                hr_val: Optional[float] = 0.0
                hi_val: Optional[float] = 0.0
                phi_val: Optional[float] = None
            else:
                mag_raw = _safe_factored_ratio(pk_y, abs_hs, amp, 1.0, False)
                mag_val = float(mag_raw) if (math.isfinite(mag_raw) and mag_raw > 0.0) else None
                hr_raw = (
                    0.0
                    if h_s.real == 0.0
                    else math.copysign(_safe_factored_ratio(pk_y, abs(h_s.real), amp, 1.0, False), h_s.real)
                )
                hi_raw = (
                    0.0
                    if h_s.imag == 0.0
                    else math.copysign(_safe_factored_ratio(pk_y, abs(h_s.imag), amp, 1.0, False), h_s.imag)
                )
                hr_val = float(hr_raw) if (h_s.real == 0.0 or (math.isfinite(hr_raw) and hr_raw != 0.0)) else None
                hi_val = float(hi_raw) if (h_s.imag == 0.0 or (math.isfinite(hi_raw) and hi_raw != 0.0)) else None
                phi_val = float(math.atan2(h_s.imag, h_s.real))

            # Single-tone fundamental fidelity: ||y_fund||^2 / (||y_fund||^2 + ||y_ss - y_fit||^2)
            l2_fund, _, _ = _safe_l2_and_rms(y_fund_s)
            l2_err = _safe_diff_l2_norm(y_s, y_fit_s)
            denom_sq = l2_fund * l2_fund + l2_err * l2_err
            if math.isfinite(denom_sq) and denom_sq > 0.0:
                fid = float(min(1.0, max(0.0, (l2_fund * l2_fund) / denom_sq)))
            else:
                fid = None

            mags.append(mag_val)
            mags_db.append(_safe_db(mag_val, 20.0))
            raw_phases_rad.append(phi_val)
            h_real_list.append(hr_val)
            h_imag_list.append(hi_val)
            fidelities.append(fid)

    # Magnitude- and fidelity-masked phase (never expose stopband/noise phase!)
    finite_pos_mags = [m for m in mags if m is not None and math.isfinite(m) and m > 0.0]
    peak_mag = max(finite_pos_mags) if finite_pos_mags else 0.0
    mag_floor = peak_mag * phase_mask_rel_floor if peak_mag > 0.0 else 0.0

    phase_valid: List[bool] = []
    phase_masked_rad: List[Optional[float]] = []
    phase_masked_deg: List[Optional[float]] = []
    for idx in range(len(actual_freqs)):
        m_v = mags[idx]
        p_v = raw_phases_rad[idx]
        f_v = fidelities[idx]
        is_ok = bool(
            finite_flags[idx]
            and m_v is not None and math.isfinite(m_v) and m_v > 0.0 and m_v >= mag_floor
            and p_v is not None and math.isfinite(p_v)
            and f_v is not None and math.isfinite(f_v) and f_v >= fidelity_floor
        )
        phase_valid.append(is_ok)
        if is_ok and p_v is not None:
            phase_masked_rad.append(float(p_v))
            phase_masked_deg.append(float(math.degrees(p_v)))
        else:
            phase_masked_rad.append(None)
            phase_masked_deg.append(None)

    unwrapped_rad, gd_s, gd_samp = _unwrap_and_group_delay(
        actual_freqs, phase_masked_rad, phase_valid, fs
    )

    return sanitize_for_strict_json({
        "kind": "vna_bode",
        "sample_rate": fs,
        "n_samples": n_ss,
        "n_settle": n_st,
        "amplitude": amp,
        "dtype": str(dt_in),
        "coherent_bins": bool(coherent_bins),
        "phase_mask_rel_floor": float(phase_mask_rel_floor),
        "phase_mask_abs_floor": float(mag_floor),
        "fidelity_floor": float(fidelity_floor),
        "read_only_ok": bool(read_only_ok),
        "all_finite": bool(all(finite_flags)),
        "peak_magnitude": float(peak_mag) if finite_pos_mags else None,
        "requested_frequencies_hz": requested_sorted,
        "frequencies_hz": actual_freqs,
        "magnitude": mags,
        "magnitude_db": mags_db,
        "h_real": h_real_list,
        "h_imag": h_imag_list,
        "phase_valid": phase_valid,
        "phase_rad": phase_masked_rad,
        "phase_deg": phase_masked_deg,
        "unwrapped_phase_rad": unwrapped_rad,
        "group_delay_s": gd_s,
        "group_delay_samples": gd_samp,
        "fundamental_fidelity": fidelities,
        "fidelity_note": (
            "fundamental_fidelity is single-tone steady-state harmonic/noise variance explained "
            "(||y_fund||^2 / (||y_fund||^2 + ||e||^2)); use measure_broadband_coherence for "
            "multi-segment Welch magnitude-squared coherence gamma^2(f)."
        ),
    })


def measure_broadband_coherence(
    x: np.ndarray,
    y: np.ndarray,
    sample_rate: float,
    *,
    nperseg: int = 256,
    noverlap: Optional[int] = None,
    window: str = "hann",
    coherence_floor: float = 0.5,
    phase_mask_rel_floor: float = 1e-6,
) -> Dict[str, Any]:
    """Multi-segment Welch magnitude-squared coherence `gamma^2(f)` and H1 transfer estimate.

    Requires at least 2 Welch segments (`n_segments >= 2`); a 1-segment coherence estimate is
    identically 1.0 by algebra and is therefore refused (`coherence_valid=False`, all `None`).
    """
    fs = float(sample_rate)
    if not (math.isfinite(fs) and fs > 0.0):
        raise ValueError(f"sample_rate must be finite and > 0, got {sample_rate}")
    xa = np.asarray(x)
    ya = np.asarray(y)
    if xa.ndim != 1 or ya.ndim != 1 or xa.shape != ya.shape:
        raise ValueError(f"x and y must be 1D arrays of equal length, got {xa.shape} and {ya.shape}")
    n = int(xa.shape[0])
    nseg = int(nperseg)
    if nseg < 8:
        raise ValueError(f"nperseg must be >= 8, got {nperseg}")
    nov = (nseg // 2) if noverlap is None else int(noverlap)
    if not (0 <= nov < nseg):
        raise ValueError(f"noverlap must satisfy 0 <= noverlap < nperseg, got {nov} vs {nseg}")
    if not (math.isfinite(coherence_floor) and 0.0 <= coherence_floor <= 1.0):
        raise ValueError(f"coherence_floor must be in [0, 1], got {coherence_floor}")
    if not (math.isfinite(phase_mask_rel_floor) and phase_mask_rel_floor >= 0.0):
        raise ValueError(f"phase_mask_rel_floor must be finite and >= 0, got {phase_mask_rel_floor}")

    win, _ = _make_window(window, nseg)
    step = nseg - nov
    n_segments = 0 if n < nseg else (1 + (n - nseg) // step)
    is_c = bool(np.iscomplexobj(xa) or np.iscomplexobj(ya))
    freqs = (
        np.fft.fftfreq(nseg, d=1.0 / fs)
        if is_c
        else np.fft.rfftfreq(nseg, d=1.0 / fs)
    )
    n_bins = int(freqs.shape[0])

    if n_segments < 2:
        return sanitize_for_strict_json({
            "kind": "broadband_coherence",
            "sample_rate": fs,
            "n_samples": n,
            "nperseg": nseg,
            "noverlap": nov,
            "window": str(window),
            "n_segments": int(n_segments),
            "coherence_valid": False,
            "reason": "insufficient_segments_for_welch_coherence_need_at_least_2",
            "frequencies_hz": [float(f) for f in freqs],
            "coherence": [None] * n_bins,
            "h1_magnitude": [None] * n_bins,
            "h1_magnitude_db": [None] * n_bins,
            "h1_phase_valid": [False] * n_bins,
            "h1_phase_rad": [None] * n_bins,
            "h1_unwrapped_phase_rad": [None] * n_bins,
            "h1_group_delay_s": [None] * n_bins,
        })

    dt = np.complex128 if is_c else np.float64
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        xf = np.asarray(xa, dtype=dt)
        yf = np.asarray(ya, dtype=dt)
    if not (_is_finite_arr(xf) and _is_finite_arr(yf)):
        return sanitize_for_strict_json({
            "kind": "broadband_coherence",
            "sample_rate": fs,
            "n_samples": n,
            "nperseg": nseg,
            "noverlap": nov,
            "window": str(window),
            "n_segments": int(n_segments),
            "coherence_valid": False,
            "reason": "non_finite_input_or_output",
            "frequencies_hz": [float(f) for f in freqs],
            "coherence": [None] * n_bins,
            "h1_magnitude": [None] * n_bins,
            "h1_magnitude_db": [None] * n_bins,
            "h1_phase_valid": [False] * n_bins,
            "h1_phase_rad": [None] * n_bins,
            "h1_unwrapped_phase_rad": [None] * n_bins,
            "h1_group_delay_s": [None] * n_bins,
        })

    pk_x = _component_peak(xf)
    pk_y = _component_peak(yf)
    if pk_x == 0.0:
        return sanitize_for_strict_json({
            "kind": "broadband_coherence",
            "sample_rate": fs,
            "n_samples": n,
            "nperseg": nseg,
            "noverlap": nov,
            "window": str(window),
            "n_segments": int(n_segments),
            "coherence_valid": False,
            "reason": "zero_input_signal",
            "frequencies_hz": [float(f) for f in freqs],
            "coherence": [None] * n_bins,
            "h1_magnitude": [None] * n_bins,
            "h1_magnitude_db": [None] * n_bins,
            "h1_phase_valid": [False] * n_bins,
            "h1_phase_rad": [None] * n_bins,
            "h1_unwrapped_phase_rad": [None] * n_bins,
            "h1_group_delay_s": [None] * n_bins,
        })

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        xs = _scale_array(xf, pk_x)
        ys = _scale_array(yf, pk_y) if pk_y > 0.0 else np.zeros_like(yf)
        sxx = np.zeros(n_bins, dtype=np.float64)
        syy = np.zeros(n_bins, dtype=np.float64)
        sxy = np.zeros(n_bins, dtype=np.complex128)
        fft_fn = np.fft.fft if is_c else np.fft.rfft

        for seg_idx in range(n_segments):
            start = seg_idx * step
            x_seg = xs[start : start + nseg]
            y_seg = ys[start : start + nseg]
            # Per-segment mean removal prevents DC leakage into adjacent low-frequency bins.
            xw = (x_seg - np.mean(x_seg)) * win
            yw = (y_seg - np.mean(y_seg)) * win
            X = fft_fn(xw)
            Y = fft_fn(yw)
            sxx += (X.real * X.real + X.imag * X.imag)
            syy += (Y.real * Y.real + Y.imag * Y.imag)
            # S_xy = E[Y * conj(X)] so H1 = S_xy / S_xx matches Y = H * X phase convention!
            sxy += Y * np.conj(X)

        sxx /= float(n_segments)
        syy /= float(n_segments)
        sxy /= float(n_segments)

        coh_list: List[Optional[float]] = []
        h1_mag: List[Optional[float]] = []
        h1_db: List[Optional[float]] = []
        h1_raw_phi: List[Optional[float]] = []

        for k in range(n_bins):
            xx = float(sxx[k])
            yy = float(syy[k])
            xy = complex(sxy[k])
            if not (math.isfinite(xx) and xx > 0.0):
                coh_list.append(None)
                h1_mag.append(None)
                h1_db.append(None)
                h1_raw_phi.append(None)
                continue

            if pk_y == 0.0:
                coh_list.append(None)
                h1_mag.append(0.0)
                h1_db.append(None)
                h1_raw_phi.append(None)
                continue

            # Magnitude-squared coherence gamma^2 = |S_xy|^2 / (S_xx * S_yy)
            if math.isfinite(yy) and yy > 0.0:
                abs_xy = float(abs(xy))
                if abs_xy == 0.0:
                    coh_list.append(0.0)
                else:
                    # Factored ratio avoids intermediate |S_xy|^2 or S_xx*S_yy underflow/overflow
                    r_c = abs_xy / math.sqrt(xx * yy) if (xx * yy > 0.0 and math.isfinite(xx * yy)) else (
                        math.exp(math.log(abs_xy) - 0.5 * (math.log(xx) + math.log(yy)))
                    )
                    g2 = r_c * r_c
                    if math.isfinite(g2):
                        coh_list.append(float(min(1.0, max(0.0, g2))))
                    else:
                        coh_list.append(None)
            else:
                coh_list.append(None)

            # H1 transfer function = (pk_y / pk_x) * (S_xy / S_xx)
            h1_s = xy / xx
            abs_h1s = float(abs(h1_s))
            if abs_h1s == 0.0:
                h1_mag.append(0.0)
                h1_db.append(None)
                h1_raw_phi.append(None)
            elif math.isfinite(abs_h1s):
                m_raw = _safe_factored_ratio(pk_y, abs_h1s, pk_x, 1.0, False)
                m_val = float(m_raw) if (math.isfinite(m_raw) and m_raw > 0.0) else None
                h1_mag.append(m_val)
                h1_db.append(_safe_db(m_val, 20.0))
                h1_raw_phi.append(float(math.atan2(h1_s.imag, h1_s.real)))
            else:
                h1_mag.append(None)
                h1_db.append(None)
                h1_raw_phi.append(None)

    pos_mags = [m for m in h1_mag if m is not None and math.isfinite(m) and m > 0.0]
    peak_h1 = max(pos_mags) if pos_mags else 0.0
    mag_floor = peak_h1 * phase_mask_rel_floor if peak_h1 > 0.0 else 0.0

    # For complex FFT ordering (0..+Nyq, -Nyq..0), sort ascending by frequency for clean unwrapping/group delay
    order = np.argsort(freqs)
    freqs_s = [float(freqs[i]) for i in order]
    coh_s = [coh_list[i] for i in order]
    mag_s = [h1_mag[i] for i in order]
    db_s = [h1_db[i] for i in order]
    raw_phi_s = [h1_raw_phi[i] for i in order]

    phase_valid: List[bool] = []
    phase_masked: List[Optional[float]] = []
    for k in range(n_bins):
        m_v = mag_s[k]
        c_v = coh_s[k]
        p_v = raw_phi_s[k]
        ok = bool(
            m_v is not None and math.isfinite(m_v) and m_v > 0.0 and m_v >= mag_floor
            and c_v is not None and math.isfinite(c_v) and c_v >= coherence_floor
            and p_v is not None and math.isfinite(p_v)
        )
        phase_valid.append(ok)
        phase_masked.append(float(p_v) if (ok and p_v is not None) else None)

    unwrapped, gd_s, _ = _unwrap_and_group_delay(freqs_s, phase_masked, phase_valid, fs)

    return sanitize_for_strict_json({
        "kind": "broadband_coherence",
        "sample_rate": fs,
        "n_samples": n,
        "nperseg": nseg,
        "noverlap": nov,
        "window": str(window),
        "n_segments": int(n_segments),
        "coherence_valid": True,
        "coherence_floor": float(coherence_floor),
        "phase_mask_rel_floor": float(phase_mask_rel_floor),
        "frequencies_hz": freqs_s,
        "coherence": coh_s,
        "h1_magnitude": mag_s,
        "h1_magnitude_db": db_s,
        "h1_phase_valid": phase_valid,
        "h1_phase_rad": phase_masked,
        "h1_unwrapped_phase_rad": unwrapped,
        "h1_group_delay_s": gd_s,
    })


def measure_thd_sfdr(
    *,
    signal: Optional[np.ndarray] = None,
    fn: Optional[Callable[[np.ndarray], Any]] = None,
    sample_rate: float = 1.0,
    fundamental_hz: Optional[float] = None,
    fundamental_bin: Optional[int] = None,
    n_samples: int = 1024,
    n_settle: int = 256,
    amplitude: float = 1.0,
    dtype: Any = np.float64,
    n_harmonics: int = 10,
    window: str = "hann",
    include_aliased_harmonics: bool = True,
) -> Dict[str, Any]:
    """Measure THD, THD+N, SINAD, ENOB, and SFDR (IEEE Std 1241) on a 1D signal or callable.

    Provide either `signal` (1D array) OR `fn` (stimulated with a coherent sine wave at
    `fundamental_bin` / `fundamental_hz` after `n_settle` settling samples).
    """
    if (signal is None) == (fn is None):
        raise ValueError("Provide exactly one of `signal` or `fn`")
    fs = float(sample_rate)
    if not (math.isfinite(fs) and fs > 0.0):
        raise ValueError(f"sample_rate must be finite and > 0, got {sample_rate}")
    if int(n_harmonics) < 2:
        raise ValueError(f"n_harmonics must be >= 2, got {n_harmonics}")

    read_only_ok: Optional[bool] = None
    if fn is not None:
        n_ss = int(n_samples)
        n_st = int(n_settle)
        if n_ss < 16:
            raise ValueError(f"n_samples must be >= 16, got {n_samples}")
        if n_st < 0:
            raise ValueError(f"n_settle must be >= 0, got {n_settle}")
        amp = float(amplitude)
        if not (math.isfinite(amp) and amp > 0.0):
            raise ValueError(f"amplitude must be finite and > 0, got {amplitude}")
        dt_in = np.dtype(dtype)
        if not (np.issubdtype(dt_in, np.floating) or np.issubdtype(dt_in, np.complexfloating)):
            raise ValueError(f"dtype must be a floating dtype, got {dtype}")
        is_c_in = bool(np.issubdtype(dt_in, np.complexfloating))
        _, ml_req = _make_window(window, n_ss)
        max_bin = (n_ss - 1) // 2
        if max_bin <= ml_req:
            raise ValueError(
                f"n_samples={n_ss} is too small for window '{window}' (DC mainlobe half-width {ml_req} >= max_bin {max_bin})"
            )
        if fundamental_bin is not None:
            k1_req = int(fundamental_bin)
        elif fundamental_hz is not None:
            f0 = float(fundamental_hz)
            if not (math.isfinite(f0) and (0.0 < abs(f0) < 0.5 * fs if is_c_in else 0.0 < f0 < 0.5 * fs)):
                raise ValueError(f"fundamental_hz {fundamental_hz} out of valid range (0, sample_rate/2)")
            k1_req = int(round(f0 * n_ss / fs))
        else:
            # Default coherent bin clears 2*ml_req so fundamental and DC mainlobes never collide.
            k1_req = min(max_bin, max(2 * ml_req + 1, 7 if n_ss >= 64 else 3))
        if is_c_in:
            if k1_req == 0 or abs(k1_req) > max_bin:
                raise ValueError(f"fundamental_bin {k1_req} out of valid range [-{max_bin}, {max_bin}] \\ {{0}}")
        else:
            if not (1 <= k1_req <= max_bin):
                raise ValueError(f"fundamental_bin {k1_req} out of valid range [1, {max_bin}]")
        if abs(k1_req) <= ml_req:
            raise ValueError(
                f"fundamental_bin {k1_req} overlaps window '{window}' DC mainlobe (half-width {ml_req}); "
                "use a higher fundamental bin/frequency or a narrower window"
            )
        f_stim = float(k1_req * fs / n_ss)
        t_all = np.arange(n_st + n_ss, dtype=np.float64) / fs
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if is_c_in:
                x_in = (amp * np.exp(1j * 2.0 * math.pi * f_stim * t_all)).astype(dt_in)
            else:
                x_in = (amp * np.cos(2.0 * math.pi * f_stim * t_all)).astype(dt_in)
        x_in = np.array(x_in, copy=True)
        sha_b = array_sha256(x_in)
        y_all = np.array(fn(x_in), copy=True)
        sha_a = array_sha256(x_in)
        read_only_ok = bool(sha_b == sha_a)
        if y_all.ndim != 1 or y_all.shape[0] != (n_st + n_ss):
            raise ValueError(f"fn(x) must return 1D array of length {n_st + n_ss}, got {y_all.shape}")
        sig_arr = y_all[n_st:]
        k1_hint: Optional[int] = k1_req
    else:
        sig_arr = np.asarray(signal)
        if sig_arr.ndim != 1 or sig_arr.shape[0] < 16:
            raise ValueError(f"signal must be 1D with length >= 16, got shape {sig_arr.shape}")
        k1_hint = int(fundamental_bin) if fundamental_bin is not None else None

    if not (np.issubdtype(sig_arr.dtype, np.number) or np.issubdtype(sig_arr.dtype, np.bool_)):
        raise ValueError(f"signal must be numeric, got dtype {sig_arr.dtype}")

    n = int(sig_arr.shape[0])
    is_c = bool(np.iscomplexobj(sig_arr))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sig_f = np.asarray(sig_arr, dtype=(np.complex128 if is_c else np.float64))
    win, ml = _make_window(window, n)

    if not _is_finite_arr(sig_f):
        return sanitize_for_strict_json({
            "kind": "thd_sfdr",
            "sample_rate": fs,
            "n_samples": n,
            "window": str(window),
            "finite_ok": False,
            "read_only_ok": read_only_ok,
            "fundamental_bin": None,
            "fundamental_hz": None,
            "thd_ratio": None,
            "thd_db": None,
            "thd_plus_n_ratio": None,
            "thd_plus_n_db": None,
            "sinad_db": None,
            "enob_bits": None,
            "sfdr_dbc": None,
            "sfdr_spur_bin": None,
            "sfdr_spur_hz": None,
            "harmonics": [],
        })

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # Remove DC before peak scaling so huge DC offset does not obscure AC harmonics!
        sig_ac = sig_f - np.mean(sig_f)
        pk = _component_peak(sig_ac)
        if pk == 0.0:
            return sanitize_for_strict_json({
                "kind": "thd_sfdr",
                "sample_rate": fs,
                "n_samples": n,
                "window": str(window),
                "finite_ok": True,
                "read_only_ok": read_only_ok,
                "zero_ac_signal": True,
                "fundamental_bin": None,
                "fundamental_hz": None,
                "thd_ratio": None,
                "thd_db": None,
                "thd_plus_n_ratio": None,
                "thd_plus_n_db": None,
                "sinad_db": None,
                "enob_bits": None,
                "sfdr_dbc": None,
                "sfdr_spur_bin": None,
                "sfdr_spur_hz": None,
                "harmonics": [],
            })

        sig_s = _scale_array(sig_ac, pk) * win
        if is_c:
            spec = np.fft.fft(sig_s)
            freqs = np.fft.fftfreq(n, d=1.0 / fs)
            power = (spec.real * spec.real + spec.imag * spec.imag)
            n_bins = n
        else:
            spec = np.fft.rfft(sig_s)
            freqs = np.fft.rfftfreq(n, d=1.0 / fs)
            power = (spec.real * spec.real + spec.imag * spec.imag)
            # Exact one-sided Parseval weighting: interior bins x2, DC and Nyquist x1.
            if n % 2 == 0:
                power[1:-1] *= 2.0
            else:
                power[1:] *= 2.0
            n_bins = int(power.shape[0])

        def _bin_dist(a_bin: int, b_bin: int) -> int:
            if is_c:
                d = abs(a_bin - b_bin)
                return min(d, n - d)
            return abs(a_bin - b_bin)

        # Determine fundamental bin k1
        if k1_hint is not None:
            k1 = (k1_hint % n) if is_c else int(k1_hint)
        elif fundamental_hz is not None:
            f0 = float(fundamental_hz)
            if not math.isfinite(f0):
                raise ValueError(f"Non-finite fundamental_hz: {fundamental_hz}")
            k1 = int(round(f0 * n / fs))
            if is_c:
                k1 = k1 % n
        else:
            # Auto-detect strongest bin strictly outside DC mainlobe
            p_nodc = power.copy()
            for k in range(n_bins):
                if _bin_dist(k, 0) <= ml:
                    p_nodc[k] = -1.0
            k1 = int(np.argmax(p_nodc))
            if p_nodc[k1] < 0.0:
                raise ValueError(f"Signal length {n} is too small for window '{window}' DC mainlobe (half-width {ml})")

        if (is_c and (k1 == 0 or not (0 <= k1 < n))) or ((not is_c) and not (1 <= k1 < n_bins)):
            raise ValueError(f"Resolved fundamental bin {k1} is invalid for n_bins={n_bins}")
        if _bin_dist(k1, 0) <= ml:
            raise ValueError(
                f"Resolved fundamental bin {k1} overlaps window '{window}' DC mainlobe (half-width {ml}); "
                "use a higher fundamental bin/frequency or a narrower window"
            )

        # Build fundamental mainlobe FIRST (excluding DC bin 0), then DC mask on remaining bins
        # so DC never steals fundamental mainlobe bins when ml < dist(k1, 0) <= 2*ml!
        fund_mask = np.zeros(n_bins, dtype=bool)
        for k in range(n_bins):
            if k != 0 and _bin_dist(k, k1) <= ml:
                fund_mask[k] = True

        dc_mask = np.zeros(n_bins, dtype=bool)
        dc_mask[0] = True
        for k in range(1, n_bins):
            if (not fund_mask[k]) and _bin_dist(k, 0) <= ml:
                dc_mask[k] = True

        p_fund = float(np.sum(power[fund_mask]))
        if not (math.isfinite(p_fund) and p_fund > 0.0):
            return sanitize_for_strict_json({
                "kind": "thd_sfdr",
                "sample_rate": fs,
                "n_samples": n,
                "window": str(window),
                "finite_ok": True,
                "read_only_ok": read_only_ok,
                "fundamental_bin": int(k1),
                "fundamental_hz": float(freqs[k1]),
                "thd_ratio": None,
                "thd_db": None,
                "thd_plus_n_ratio": None,
                "thd_plus_n_db": None,
                "sinad_db": None,
                "enob_bits": None,
                "sfdr_dbc": None,
                "sfdr_spur_bin": None,
                "sfdr_spur_hz": None,
                "harmonics": [],
            })

        # Harmonics h = 2..n_harmonics (with exact aliasing folding and deduplicated bin mask)
        harm_mask = np.zeros(n_bins, dtype=bool)
        harmonics_info: List[Dict[str, Any]] = []
        # Signed bin index for complex harmonic folding
        k1_signed = (k1 - n) if (is_c and k1 > n // 2) else k1
        for h in range(2, int(n_harmonics) + 1):
            raw_kh = h * k1_signed
            if is_c:
                aliased = bool(abs(raw_kh) > n // 2)
                kh = raw_kh % n
            else:
                aliased = bool(raw_kh > n // 2)
                r = raw_kh % n
                kh = (n - r) if (r > n // 2) else r
            if aliased and not include_aliased_harmonics:
                continue
            if dc_mask[kh] or fund_mask[kh]:
                harmonics_info.append({
                    "order": h,
                    "bin": int(kh),
                    "frequency_hz": float(freqs[kh]),
                    "aliased": aliased,
                    "excluded_overlap": True,
                    "rel_power_dbc": None,
                })
                continue
            h_local_mask = np.zeros(n_bins, dtype=bool)
            for k in range(n_bins):
                if (not dc_mask[k]) and (not fund_mask[k]) and _bin_dist(k, kh) <= ml:
                    h_local_mask[k] = True
            p_h_local = float(np.sum(power[h_local_mask]))
            harm_mask |= h_local_mask
            harmonics_info.append({
                "order": h,
                "bin": int(kh),
                "frequency_hz": float(freqs[kh]),
                "aliased": aliased,
                "excluded_overlap": False,
                "rel_power_dbc": _safe_ratio_db(p_h_local, p_fund, 10.0),
            })

        p_harm = float(np.sum(power[harm_mask]))
        nad_mask = (~dc_mask) & (~fund_mask)
        p_nad = float(np.sum(power[nad_mask]))

        if p_harm == 0.0:
            thd_ratio: Optional[float] = 0.0
            thd_db: Optional[float] = None
        else:
            r_h = math.sqrt(p_harm / p_fund) if (p_harm / p_fund > 0.0) else 0.0
            thd_ratio = float(r_h) if (math.isfinite(r_h) and r_h > 0.0) else None
            thd_db = _safe_ratio_db(p_harm, p_fund, 10.0)

        if p_nad == 0.0:
            thdn_ratio: Optional[float] = 0.0
            thdn_db: Optional[float] = None
            sinad_db: Optional[float] = None
            enob_bits: Optional[float] = None
            noiseless_exact = True
        else:
            r_nd = math.sqrt(p_nad / p_fund) if (p_nad / p_fund > 0.0) else 0.0
            thdn_ratio = float(r_nd) if (math.isfinite(r_nd) and r_nd > 0.0) else None
            thdn_db = _safe_ratio_db(p_nad, p_fund, 10.0)
            sinad_db = _safe_ratio_db(p_fund, p_nad, 10.0)
            enob_bits = (
                float((sinad_db - 10.0 * math.log10(1.5)) / (20.0 * math.log10(2.0)))
                if sinad_db is not None
                else None
            )
            noiseless_exact = False

        # SFDR: apples-to-apples mainlobe-integrated spur power vs fundamental mainlobe power
        # (eliminates +10*log10(ENBW) window bias on Hann / Blackman-Harris windows!)
        sfdr_dbc: Optional[float] = None
        spur_bin: Optional[int] = None
        spur_hz: Optional[float] = None
        if bool(np.any(nad_mask)):
            p_spurs = np.where(nad_mask, power, -1.0)
            best_k = int(np.argmax(p_spurs))
            p_spur_peak = float(power[best_k])
            if p_spur_peak > 0.0:
                spur_bin = best_k
                spur_hz = float(freqs[best_k])
                spur_ml_mask = np.zeros(n_bins, dtype=bool)
                for k in range(n_bins):
                    if nad_mask[k] and _bin_dist(k, best_k) <= ml:
                        spur_ml_mask[k] = True
                p_spur_ml = float(np.sum(power[spur_ml_mask]))
                sfdr_dbc = _safe_ratio_db(p_fund, p_spur_ml, 10.0)

        # Compact normalized spectrum in dBc (relative to single-bin fundamental peak so spec_dbc[k1] == 0.0)
        p_fund_peak = float(np.max(power[fund_mask]))
        spec_dbc = [_safe_ratio_db(float(power[k]), p_fund_peak, 10.0) for k in range(n_bins)]

    return sanitize_for_strict_json({
        "kind": "thd_sfdr",
        "sample_rate": fs,
        "n_samples": n,
        "window": str(window),
        "mainlobe_half_width_bins": int(ml),
        "finite_ok": True,
        "read_only_ok": read_only_ok,
        "noiseless_exact": noiseless_exact,
        "fundamental_bin": int(k1),
        "fundamental_hz": float(freqs[k1]),
        "thd_ratio": thd_ratio,
        "thd_db": thd_db,
        "thd_plus_n_ratio": thdn_ratio,
        "thd_plus_n_db": thdn_db,
        "sinad_db": sinad_db,
        "enob_bits": enob_bits,
        "sfdr_dbc": sfdr_dbc,
        "sfdr_spur_bin": spur_bin,
        "sfdr_spur_hz": spur_hz,
        "harmonics": harmonics_info,
        "frequencies_hz": [float(f) for f in freqs],
        "spectrum_dbc": spec_dbc,
    })


def compute_spectral_waterfall(
    signal: np.ndarray,
    sample_rate: float,
    *,
    nperseg: int = 256,
    noverlap: Optional[int] = None,
    window: str = "hann",
    phase_mask_db: float = -40.0,
) -> Dict[str, Any]:
    """Compute STFT spectral waterfall with magnitude-masked instantaneous phase.

    Phase is strictly masked to `None` wherever bin magnitude falls below
    `peak_mag * 10^(phase_mask_db / 20)` (or `mag <= 0`).
    """
    fs = float(sample_rate)
    if not (math.isfinite(fs) and fs > 0.0):
        raise ValueError(f"sample_rate must be finite and > 0, got {sample_rate}")
    arr = np.asarray(signal)
    if arr.ndim != 1:
        raise ValueError(f"signal must be 1D, got shape {arr.shape}")
    if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        raise ValueError(f"signal must be numeric, got dtype {arr.dtype}")
    n = int(arr.shape[0])
    nseg = int(nperseg)
    if nseg < 4 or nseg > n:
        raise ValueError(f"nperseg must satisfy 4 <= nperseg <= len(signal) ({n}), got {nseg}")
    nov = (nseg // 2) if noverlap is None else int(noverlap)
    if not (0 <= nov < nseg):
        raise ValueError(f"noverlap must satisfy 0 <= noverlap < nperseg, got {nov} vs {nseg}")
    if not (math.isfinite(phase_mask_db) and phase_mask_db <= 0.0):
        raise ValueError(f"phase_mask_db must be finite and <= 0.0, got {phase_mask_db}")

    win, _ = _make_window(window, nseg)
    win_sum = float(np.sum(win))
    step = nseg - nov
    n_frames = 1 + (n - nseg) // step
    is_c = bool(np.iscomplexobj(arr))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sig_f = np.asarray(arr, dtype=(np.complex128 if is_c else np.float64))
    freqs = np.fft.fftfreq(nseg, d=1.0 / fs) if is_c else np.fft.rfftfreq(nseg, d=1.0 / fs)
    order = np.argsort(freqs) if is_c else np.arange(freqs.shape[0])
    freqs_out = [float(freqs[i]) for i in order]
    times_s = [float((f_idx * step + 0.5 * nseg) / fs) for f_idx in range(n_frames)]

    if not _is_finite_arr(sig_f):
        return sanitize_for_strict_json({
            "kind": "spectral_waterfall",
            "sample_rate": fs,
            "n_samples": n,
            "nperseg": nseg,
            "noverlap": nov,
            "window": str(window),
            "phase_mask_db": float(phase_mask_db),
            "finite_ok": False,
            "times_s": times_s,
            "frequencies_hz": freqs_out,
            "power_db": [[None] * len(freqs_out) for _ in range(n_frames)],
            "phase_masked_rad": [[None] * len(freqs_out) for _ in range(n_frames)],
            "peak_magnitude": None,
        })

    pk = _component_peak(sig_f)
    if pk == 0.0:
        return sanitize_for_strict_json({
            "kind": "spectral_waterfall",
            "sample_rate": fs,
            "n_samples": n,
            "nperseg": nseg,
            "noverlap": nov,
            "window": str(window),
            "phase_mask_db": float(phase_mask_db),
            "finite_ok": True,
            "times_s": times_s,
            "frequencies_hz": freqs_out,
            "power_db": [[None] * len(freqs_out) for _ in range(n_frames)],
            "phase_masked_rad": [[None] * len(freqs_out) for _ in range(n_frames)],
            "peak_magnitude": 0.0,
        })

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        sig_s = _scale_array(sig_f, pk)
        fft_fn = np.fft.fft if is_c else np.fft.rfft
        # Store scaled FFT magnitudes and raw phases first so threshold uses exact global peak
        mags_s = np.empty((n_frames, len(order)), dtype=np.float64)
        phis = np.empty((n_frames, len(order)), dtype=np.float64)
        for f_idx in range(n_frames):
            start = f_idx * step
            seg = sig_s[start : start + nseg] * win
            spec = fft_fn(seg)[order]
            mags_s[f_idx] = np.abs(spec) / win_sum
            phis[f_idx] = np.angle(spec)

        peak_ms = float(np.max(mags_s))
        thresh_ms = peak_ms * (10.0 ** (phase_mask_db / 20.0)) if peak_ms > 0.0 else 0.0
        peak_mag_abs_raw = _safe_factored_ratio(pk, peak_ms, 1.0, 1.0, False) if peak_ms > 0.0 else 0.0
        peak_mag_abs: Optional[float] = (
            0.0
            if peak_ms == 0.0
            else (float(peak_mag_abs_raw) if (math.isfinite(peak_mag_abs_raw) and peak_mag_abs_raw > 0.0) else None)
        )

        log10_pk = math.log10(pk)
        power_db_grid: List[List[Optional[float]]] = []
        phase_masked_grid: List[List[Optional[float]]] = []
        n_f = len(order)
        for f_idx in range(n_frames):
            row_db: List[Optional[float]] = []
            row_ph: List[Optional[float]] = []
            for k in range(n_f):
                ms = float(mags_s[f_idx, k])
                if math.isfinite(ms) and ms > 0.0:
                    db_val = 20.0 * (log10_pk + math.log10(ms))
                    row_db.append(float(db_val) if math.isfinite(db_val) else None)
                    if ms >= thresh_ms and math.isfinite(float(phis[f_idx, k])):
                        row_ph.append(float(phis[f_idx, k]))
                    else:
                        row_ph.append(None)
                else:
                    row_db.append(None)
                    row_ph.append(None)
            power_db_grid.append(row_db)
            phase_masked_grid.append(row_ph)

    return sanitize_for_strict_json({
        "kind": "spectral_waterfall",
        "sample_rate": fs,
        "n_samples": n,
        "nperseg": nseg,
        "noverlap": nov,
        "window": str(window),
        "phase_mask_db": float(phase_mask_db),
        "finite_ok": True,
        "times_s": times_s,
        "frequencies_hz": freqs_out,
        "power_db": power_db_grid,
        "phase_masked_rad": phase_masked_grid,
        "peak_magnitude": peak_mag_abs,
    })


def probe_precision_diff(
    fn: Callable[[np.ndarray], Any],
    sample_input: np.ndarray,
    *,
    low_dtype: Any = np.float32,
    high_dtype: Any = np.float64,
) -> Dict[str, Any]:
    """Opt-in precision-diff probe: compares `fn(x.astype(low_dtype))` vs `fn(x.astype(high_dtype))`.

    Detects silent precision collapse, dtype casting traps, or subnormal loss without
    modifying `sample_input`.
    """
    x_arr = np.asarray(sample_input)
    is_c = bool(np.iscomplexobj(x_arr))
    dt_lo = np.dtype(low_dtype)
    dt_hi = np.dtype(high_dtype)
    # Preserve complex domain & extended precision when user supplies complex input with real dtype args
    if is_c and np.issubdtype(dt_lo, np.floating):
        if dt_lo.type is np.longdouble:
            dt_lo = np.dtype(np.clongdouble)
        else:
            dt_lo = np.dtype(np.complex64 if dt_lo.itemsize <= 4 else np.complex128)
    if is_c and np.issubdtype(dt_hi, np.floating):
        if dt_hi.type is np.longdouble:
            dt_hi = np.dtype(np.clongdouble)
        else:
            dt_hi = np.dtype(np.complex64 if dt_hi.itemsize <= 4 else np.complex128)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        x_lo = np.array(x_arr.astype(dt_lo), copy=True)
        x_hi = np.array(x_arr.astype(dt_hi), copy=True)
        sha_lo_0 = array_sha256(x_lo)
        sha_hi_0 = array_sha256(x_hi)
        # Copy outputs immediately so callables reusing preallocated buffers cannot alias y_lo and y_hi!
        y_lo = np.array(fn(x_lo), copy=True)
        y_hi = np.array(fn(x_hi), copy=True)
        read_only_ok = bool((sha_lo_0 == array_sha256(x_lo)) and (sha_hi_0 == array_sha256(x_hi)))

        in_ext = _is_ext_dtype(x_lo) or _is_ext_dtype(x_hi)
        in_c = bool(np.iscomplexobj(x_lo) or np.iscomplexobj(x_hi))
        in_dt = (np.clongdouble if in_c else np.longdouble) if in_ext else (np.complex128 if in_c else np.float64)
        in_rel_diff, in_rel_uf = _safe_rel_diff_norm_with_status(
            np.asarray(x_hi, dtype=in_dt),
            np.asarray(x_lo, dtype=in_dt),
            denom_floor=0.0,
        )

        cmp_dict = compare_boundary_tensors(y_hi, y_lo)
        out_fin_lo = _is_finite_arr(y_lo)
        out_fin_hi = _is_finite_arr(y_hi)
        shape_match = bool(y_lo.shape == y_hi.shape)

        rel_diff: Optional[float] = None
        rel_uf_pos = False
        max_abs_diff: Optional[float] = None
        if shape_match and out_fin_lo and out_fin_hi and y_hi.size > 0:
            out_ext = _is_ext_dtype(y_hi) or _is_ext_dtype(y_lo)
            out_c = bool(np.iscomplexobj(y_hi) or np.iscomplexobj(y_lo))
            out_dt = (np.clongdouble if out_c else np.longdouble) if out_ext else (np.complex128 if out_c else np.float64)
            ya = np.asarray(y_hi, dtype=out_dt)
            yb = np.asarray(y_lo, dtype=out_dt)
            r_val, rel_uf_pos = _safe_rel_diff_norm_with_status(ya, yb, denom_floor=0.0)
            rel_diff = float(r_val) if math.isfinite(r_val) else None
            diff = yb - ya
            if _is_finite_arr(diff):
                mad_n = np.max(np.abs(diff))
                mad = _to_f64_strict(mad_n) if out_ext else float(mad_n)
                max_abs_diff = mad if math.isfinite(mad) else None
        elif shape_match and out_fin_lo and out_fin_hi and y_hi.size == 0:
            rel_diff = 0.0
            max_abs_diff = 0.0

    return sanitize_for_strict_json({
        "kind": "precision_diff_probe",
        "opt_in": True,
        "low_dtype": str(dt_lo),
        "high_dtype": str(dt_hi),
        "output_dtype_low": str(y_lo.dtype),
        "output_dtype_high": str(y_hi.dtype),
        "input_quantization_rel_l2": float(in_rel_diff) if math.isfinite(in_rel_diff) else None,
        "input_quantization_underflowed_positive": bool(in_rel_uf),
        "shape_match": shape_match,
        "finite_low": out_fin_lo,
        "finite_high": out_fin_hi,
        "read_only_ok": read_only_ok,
        "rel_l2_diff": rel_diff,
        "rel_l2_underflowed_positive": bool(rel_uf_pos),
        "abs_l2_diff": cmp_dict.get("abs_l2_diff"),
        "max_abs_diff": max_abs_diff,
        "cos_sim": cmp_dict.get("cos_sim"),
        "power_ratio_low_over_high": cmp_dict.get("power_ratio"),
    })


def probe_step_refinement(
    fn_with_dt: Callable[[np.ndarray, float], Any],
    sample_input: np.ndarray,
    dt_base: float,
    *,
    refinement_factor: int = 2,
    n_levels: int = 3,
) -> Dict[str, Any]:
    """Opt-in step-refinement / dt-convergence probe with Richardson order estimation.

    Evaluates `fn_with_dt(x, dt_k)` at `dt_k = dt_base / (refinement_factor ** k)` for
    `k = 0 .. n_levels - 1`, computes pairwise L2 differences in factored log-space, and
    estimates empirical convergence order `p_k = log(e_k / e_{k+1}) / log(r)`.
    """
    dt0 = float(dt_base)
    if not (math.isfinite(dt0) and dt0 > 0.0):
        raise ValueError(f"dt_base must be finite and > 0, got {dt_base}")
    rf = int(refinement_factor)
    if rf < 2:
        raise ValueError(f"refinement_factor must be >= 2, got {refinement_factor}")
    nl = int(n_levels)
    if nl < 3:
        raise ValueError(f"n_levels must be >= 3 to estimate convergence order, got {n_levels}")

    x_arr = np.asarray(sample_input)
    dts: List[float] = [float(dt0 / (rf ** k)) for k in range(nl)]
    outputs: List[np.ndarray] = []
    finite_flags: List[bool] = []
    read_only_ok = True

    for dt_k in dts:
        if not (math.isfinite(dt_k) and dt_k > 0.0):
            raise ValueError(f"Refined step size underflowed to 0 at dt={dt_k}")
        x_in = np.array(x_arr, copy=True)
        sha0 = array_sha256(x_in)
        # Copy immediately so callables reusing a preallocated output buffer never alias across dt levels!
        y_k = np.array(fn_with_dt(x_in, dt_k), copy=True)
        read_only_ok = bool(read_only_ok and (sha0 == array_sha256(x_in)))
        outputs.append(y_k)
        finite_flags.append(_is_finite_arr(y_k))

    shapes_consistent = bool(all(y.shape == outputs[0].shape for y in outputs))
    pairwise_abs_l2: List[Optional[float]] = []
    pairwise_rel_l2: List[Optional[float]] = []
    pairwise_rel_uf: List[bool] = []
    log_errs: List[Optional[float]] = []

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        for k in range(nl - 1):
            if shapes_consistent and finite_flags[k] and finite_flags[k + 1]:
                ya, yb = outputs[k], outputs[k + 1]
                pk_d, l2_s = _factored_diff_l2_f64(ya, yb)
                if pk_d == 0.0:
                    pairwise_abs_l2.append(0.0)
                    log_errs.append(None)
                elif math.isfinite(pk_d) and math.isfinite(l2_s) and pk_d > 0.0 and l2_s > 0.0:
                    log_errs.append(math.log(pk_d) + math.log(l2_s))
                    abs_d = _safe_factored_ratio(pk_d, l2_s, 1.0, 1.0, False)
                    pairwise_abs_l2.append(float(abs_d) if (math.isfinite(abs_d) and abs_d > 0.0) else None)
                else:
                    pairwise_abs_l2.append(None)
                    log_errs.append(None)
                rel_d, rel_uf = _safe_rel_diff_norm_with_status(ya, yb, denom_floor=0.0)
                pairwise_rel_l2.append(float(rel_d) if math.isfinite(rel_d) else None)
                pairwise_rel_uf.append(bool(rel_uf))
            else:
                pairwise_abs_l2.append(None)
                pairwise_rel_l2.append(None)
                pairwise_rel_uf.append(False)
                log_errs.append(None)

    log_rf = math.log(float(rf))
    orders: List[Optional[float]] = []
    for k in range(nl - 2):
        le0 = log_errs[k]
        le1 = log_errs[k + 1]
        if le0 is not None and le1 is not None and math.isfinite(le0) and math.isfinite(le1):
            p_val = (le0 - le1) / log_rf
            orders.append(float(p_val) if math.isfinite(p_val) else None)
        else:
            orders.append(None)

    valid_logs = [le for le in log_errs if le is not None]
    if len(valid_logs) == nl - 1:
        mono: Optional[bool] = bool(all(valid_logs[i + 1] < valid_logs[i] for i in range(len(valid_logs) - 1)))
    else:
        mono = None

    return sanitize_for_strict_json({
        "kind": "step_refinement_probe",
        "opt_in": True,
        "dt_values": dts,
        "refinement_factor": rf,
        "n_levels": nl,
        "read_only_ok": read_only_ok,
        "shapes_consistent": shapes_consistent,
        "all_finite": bool(all(finite_flags)),
        "pairwise_abs_l2": pairwise_abs_l2,
        "pairwise_rel_l2": pairwise_rel_l2,
        "pairwise_rel_underflowed_positive": pairwise_rel_uf,
        "empirical_orders": orders,
        "latest_order_estimate": orders[-1] if orders else None,
        "is_monotonically_converging": mono,
    })
