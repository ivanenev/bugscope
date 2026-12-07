"""Mixed-Signal Oscilloscope (MSO) digital logic lanes and 4-Panel Boundary Flow analysis.

Strictly architecture-independent, NumPy-only, overflow/underflow-safe, and RFC 8259 JSON safe.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from bugscope.contracts import sanitize_for_strict_json
from bugscope.taps import (
    TapRecord,
    TapRecorder,
    _component_peak,
    _scale_array,
    summarize_boundary_flow,
)


def _is_finite_arr(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    if np.iscomplexobj(arr):
        return bool(np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag)))
    return bool(np.all(np.isfinite(arr)))


def _safe_db(val: Optional[float], factor: float = 20.0) -> Optional[float]:
    if val is None or (not math.isfinite(val)) or val <= 0.0:
        return None
    out = factor * math.log10(val)
    return float(out) if math.isfinite(out) else None


def _wrap_to_pi(angle: float) -> float:
    """Wrap finite radian angle strictly into `(-pi, pi]`."""
    wrapped = (angle + math.pi) % (2.0 * math.pi) - math.pi
    if wrapped <= -math.pi:
        wrapped += 2.0 * math.pi
    return float(wrapped)


def extract_mso_digital_lanes(
    signals: Mapping[str, Any],
    *,
    threshold: float = 0.0,
    hysteresis_low: Optional[float] = None,
    hysteresis_high: Optional[float] = None,
    sample_rate: Optional[float] = None,
) -> Dict[str, Any]:
    """Extract synchronized MSO digital logic lanes with optional Schmitt-trigger hysteresis.

    Supports boolean masks (used directly), real/integer 1D arrays (threshold or hysteresis),
    and complex 1D arrays (thresholded on magnitude `|z|`). Non-finite samples are never
    silently coerced to `0`: they are emitted as `None` in `states` and counted in `fault_count`.
    """
    use_hyst = (hysteresis_low is not None) or (hysteresis_high is not None)
    if use_hyst:
        if hysteresis_low is None or hysteresis_high is None:
            raise ValueError("Both hysteresis_low and hysteresis_high must be provided together")
        h_lo = float(hysteresis_low)
        h_hi = float(hysteresis_high)
        if not (math.isfinite(h_lo) and math.isfinite(h_hi) and h_lo < h_hi):
            raise ValueError(
                f"Hysteresis requires finite hysteresis_low < hysteresis_high, got ({h_lo}, {h_hi})"
            )
        th_val = 0.5 * (h_lo + h_hi)
    else:
        th_val = float(threshold)
        if not math.isfinite(th_val):
            raise ValueError(f"threshold must be finite, got {threshold}")
        h_lo = th_val
        h_hi = th_val

    fs: Optional[float] = None
    if sample_rate is not None:
        fs = float(sample_rate)
        if not (math.isfinite(fs) and fs > 0.0):
            raise ValueError(f"sample_rate must be finite and > 0, got {sample_rate}")

    lanes_out: Dict[str, Dict[str, Any]] = {}
    for raw_name, raw_sig in signals.items():
        name = str(raw_name)
        arr = np.asarray(raw_sig)
        if arr.ndim != 1:
            raise ValueError(f"MSO lane '{name}' must be 1D, got shape {arr.shape}")
        n = int(arr.shape[0])

        if np.issubdtype(arr.dtype, np.bool_):
            mode = "boolean"
            states: List[Optional[int]] = [1 if bool(v) else 0 for v in arr]
            fault_count = 0
        elif np.issubdtype(arr.dtype, np.number):
            is_c = bool(np.iscomplexobj(arr))
            mode = "complex_abs" if is_c else ("schmitt_hysteresis" if use_hyst else "threshold")
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                if is_c:
                    ac = np.asarray(arr, dtype=np.complex128)
                    # Finite huge complex values whose hypot overflows to +inf are still finite (> any finite threshold -> state 1)!
                    fin_mask = np.isfinite(ac.real) & np.isfinite(ac.imag)
                    vals = np.hypot(ac.real, ac.imag)
                else:
                    vals = np.asarray(arr, dtype=np.float64)
                    fin_mask = np.isfinite(vals)

            states = []
            fault_count = 0
            cur_state: Optional[int] = None
            for idx in range(n):
                if not bool(fin_mask[idx]):
                    states.append(None)
                    fault_count += 1
                    continue
                v = float(vals[idx])
                if not use_hyst:
                    st = 1 if v > th_val else 0
                else:
                    if cur_state is None:
                        if v >= h_hi:
                            st = 1
                        elif v <= h_lo:
                            st = 0
                        else:
                            st = 1 if v > th_val else 0
                    elif cur_state == 0:
                        st = 1 if v >= h_hi else 0
                    else:
                        st = 0 if v <= h_lo else 1
                cur_state = st
                states.append(st)
        else:
            raise ValueError(f"MSO lane '{name}' must be boolean or numeric, got dtype {arr.dtype}")

        # Edge detection and run-length statistics strictly on adjacent finite states (never across None faults)
        rising: List[int] = []
        falling: List[int] = []
        high_runs: List[int] = []
        low_runs: List[int] = []
        valid_count = 0
        high_count = 0

        run_val: Optional[int] = None
        run_len = 0
        prev_st: Optional[int] = None
        for idx, st in enumerate(states):
            if st is None:
                if run_val is not None and run_len > 0:
                    (high_runs if run_val == 1 else low_runs).append(run_len)
                run_val = None
                run_len = 0
                prev_st = None
                continue
            valid_count += 1
            if st == 1:
                high_count += 1
            if prev_st is not None:
                if prev_st == 0 and st == 1:
                    rising.append(idx)
                elif prev_st == 1 and st == 0:
                    falling.append(idx)
            if run_val == st:
                run_len += 1
            else:
                if run_val is not None and run_len > 0:
                    (high_runs if run_val == 1 else low_runs).append(run_len)
                run_val = st
                run_len = 1
            prev_st = st
        if run_val is not None and run_len > 0:
            (high_runs if run_val == 1 else low_runs).append(run_len)

        toggle_count = len(rising) + len(falling)
        duty = (float(high_count / valid_count)) if valid_count > 0 else None

        lane_entry: Dict[str, Any] = {
            "name": name,
            "mode": mode,
            "n_samples": n,
            "valid_count": valid_count,
            "fault_count": fault_count,
            "finite_ok": bool(fault_count == 0),
            "states": states,
            "duty_cycle": duty,
            "high_count": high_count,
            "low_count": valid_count - high_count,
            "rising_edges": rising,
            "falling_edges": falling,
            "toggle_count": toggle_count,
            "min_high_run": min(high_runs) if high_runs else None,
            "max_high_run": max(high_runs) if high_runs else None,
            "min_low_run": min(low_runs) if low_runs else None,
            "max_low_run": max(low_runs) if low_runs else None,
        }
        if fs is not None:
            lane_entry["rising_edge_times_s"] = [float(i / fs) for i in rising]
            lane_entry["falling_edge_times_s"] = [float(i / fs) for i in falling]
            dur_s = float((n - 1) / fs) if n >= 2 else 0.0
            lane_entry["toggle_rate_hz"] = float(toggle_count / dur_s) if dur_s > 0.0 else None

        lanes_out[name] = lane_entry

    return sanitize_for_strict_json({
        "kind": "mso_digital_lanes",
        "threshold": th_val,
        "hysteresis_enabled": use_hyst,
        "hysteresis_low": h_lo if use_hyst else None,
        "hysteresis_high": h_hi if use_hyst else None,
        "sample_rate": fs,
        "lane_names": list(lanes_out.keys()),
        "lanes": lanes_out,
    })


def _summarize_tap_spectrum(
    arr: np.ndarray,
    sample_rate: float,
    phase_mask_db: float,
) -> Dict[str, Any]:
    """Peak-scaled spectral summary + magnitude-masked dominant phase for a stored tap tensor."""
    if arr.size < 4 or not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        return {
            "available": False,
            "reason": "too_small_or_non_numeric",
            "dominant_freq_hz": None,
            "dominant_phase_rad": None,
            "spectral_centroid_hz": None,
            "spectral_flatness": None,
            "spectrum_axis_mode": None,
        }
    is_c = bool(np.iscomplexobj(arr))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        af = np.asarray(arr, dtype=(np.complex128 if is_c else np.float64))
    if not _is_finite_arr(af):
        return {
            "available": False,
            "reason": "non_finite_values",
            "dominant_freq_hz": None,
            "dominant_phase_rad": None,
            "spectral_centroid_hz": None,
            "spectral_flatness": None,
            "spectrum_axis_mode": None,
        }

    pk = _component_peak(af)
    if pk == 0.0:
        return {
            "available": True,
            "reason": "zero_signal",
            "dominant_freq_hz": None,
            "dominant_phase_rad": None,
            "spectral_centroid_hz": None,
            "spectral_flatness": None,
            "spectrum_axis_mode": "zero",
        }

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        a_s = _scale_array(af, pk)
        if a_s.ndim == 1:
            axis_mode = "1d"
            sig_2d = a_s[None, :]
        elif a_s.shape[-1] >= 4:
            axis_mode = "last_axis_mean_power"
            sig_2d = a_s.reshape(-1, a_s.shape[-1])
        else:
            axis_mode = "flattened_1d"
            sig_2d = a_s.ravel()[None, :]

        n_t = int(sig_2d.shape[-1])
        # Periodic Hann window along analysis axis
        k_idx = np.arange(n_t, dtype=np.float64)
        win = 0.5 - 0.5 * np.cos((2.0 * math.pi / n_t) * k_idx)
        sig_ac = (sig_2d - np.mean(sig_2d, axis=-1, keepdims=True)) * win[None, :]

        if is_c:
            spec = np.fft.fft(sig_ac, axis=-1)
            freqs = np.fft.fftfreq(n_t, d=1.0 / sample_rate)
            # Exclude DC bin 0 for AC dominant frequency / centroid / flatness
            valid_bins = np.arange(1, n_t)
        else:
            spec = np.fft.rfft(sig_ac, axis=-1)
            freqs = np.fft.rfftfreq(n_t, d=1.0 / sample_rate)
            valid_bins = np.arange(1, spec.shape[-1])

        power_rows = spec.real * spec.real + spec.imag * spec.imag
        mean_power = np.mean(power_rows, axis=0)
        p_ac = mean_power[valid_bins]
        f_ac = np.abs(freqs[valid_bins])
        total_p = float(np.sum(p_ac))
        if not (math.isfinite(total_p) and total_p > 0.0):
            return {
                "available": True,
                "reason": "zero_ac_power",
                "dominant_freq_hz": None,
                "dominant_phase_rad": None,
                "spectral_centroid_hz": None,
                "spectral_flatness": None,
                "spectrum_axis_mode": axis_mode,
            }

        best_local = int(np.argmax(p_ac))
        dom_bin = int(valid_bins[best_local])
        dom_freq = float(freqs[dom_bin])
        dom_pow = float(p_ac[best_local])

        centroid = float(np.sum(f_ac * p_ac) / total_p)
        # Wiener entropy (spectral flatness) = geom_mean(P) / arith_mean(P) in [0, 1]
        if bool(np.any(p_ac <= 0.0)):
            flatness = 0.0
        else:
            log_geom = float(np.mean(np.log(p_ac)))
            arith = float(np.mean(p_ac))
            flatness_raw = math.exp(log_geom - math.log(arith)) if (math.isfinite(log_geom) and arith > 0.0) else float("nan")
            flatness = float(min(1.0, max(0.0, flatness_raw))) if math.isfinite(flatness_raw) else None

        # Dominant phase is only well-defined for single-channel (or coherent mean across rows);
        # mask phase if coherent vector sum magnitude falls below phase_mask_db relative to RMS spectrum peak.
        coh_phasor = complex(np.mean(spec[:, dom_bin]))
        coh_mag = float(abs(coh_phasor))
        rms_mag = math.sqrt(dom_pow)
        thresh_ratio = 10.0 ** (phase_mask_db / 20.0)
        dom_phase: Optional[float] = (
            float(math.atan2(coh_phasor.imag, coh_phasor.real))
            if (rms_mag > 0.0 and coh_mag >= rms_mag * thresh_ratio and math.isfinite(coh_mag))
            else None
        )

    return {
        "available": True,
        "reason": "ok",
        "dominant_freq_hz": dom_freq,
        "dominant_phase_rad": dom_phase,
        "spectral_centroid_hz": centroid if math.isfinite(centroid) else None,
        "spectral_flatness": flatness,
        "spectrum_axis_mode": axis_mode,
        "_dom_bin": dom_bin,
    }


def build_four_panel_boundary_flow(
    source: Union[TapRecorder, Sequence[TapRecord]],
    *,
    sample_rate: float = 1.0,
    saturation_abs_limit: Optional[float] = None,
    phase_mask_db: float = -40.0,
    extra_digital_lanes: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a synchronized 4-Panel Boundary Flow bundle from any `TapRecorder` trace.

    Panels:
    1. `panel1_envelope_flow`: per-tap RMS, peak, mean power (linear & dB) + stage power ratios.
    2. `panel2_boundary_transfer`: stage-to-stage `rel_l2_change`, `abs_l2_diff`, `cos_sim`, shape/dtype shifts.
    3. `panel3_spectral_summary`: per-tap peak-scaled spectral centroid, flatness, dominant frequency,
       magnitude-masked dominant phase, and cross-stage phase delta where bins match.
    4. `panel4_mso_digital_lanes`: synchronized digital fault/health lanes (`finite_fault`,
       `near_zero`, `saturation_alarm`, `shape_changed`, `dtype_changed`) + optional custom lanes.
    """
    fs = float(sample_rate)
    if not (math.isfinite(fs) and fs > 0.0):
        raise ValueError(f"sample_rate must be finite and > 0, got {sample_rate}")
    if not (math.isfinite(phase_mask_db) and phase_mask_db <= 0.0):
        raise ValueError(f"phase_mask_db must be finite and <= 0.0, got {phase_mask_db}")
    sat_lim: Optional[float] = None
    if saturation_abs_limit is not None:
        sat_lim = float(saturation_abs_limit)
        if not (math.isfinite(sat_lim) and sat_lim > 0.0):
            raise ValueError(f"saturation_abs_limit must be finite and > 0, got {saturation_abs_limit}")

    if isinstance(source, TapRecorder):
        records: List[TapRecord] = list(source.records)
    else:
        records = list(source)

    transitions = summarize_boundary_flow(records)

    # Panel 1: Envelope & Power Flow
    panel1_stages: List[Dict[str, Any]] = []
    for rec in records:
        panel1_stages.append({
            "seq": int(rec.seq),
            "name": rec.name,
            "shape": list(rec.shape),
            "dtype": rec.dtype,
            "is_complex": bool(rec.is_complex),
            "rms": rec.rms,
            "rms_db": _safe_db(rec.rms, 20.0),
            "peak_abs": rec.peak_abs,
            "peak_db": _safe_db(rec.peak_abs, 20.0),
            "mean_power": rec.mean_power,
            "mean_power_db": _safe_db(rec.mean_power, 10.0),
            "finite_frac": rec.finite_frac,
        })

    panel1_ratios: List[Dict[str, Any]] = []
    for tr in transitions:
        comp = tr.get("comparison", {})
        pr = comp.get("power_ratio")
        panel1_ratios.append({
            "from_seq": tr["from_seq"],
            "from_name": tr["from_name"],
            "to_seq": tr["to_seq"],
            "to_name": tr["to_name"],
            "power_ratio": pr,
            "power_ratio_db": _safe_db(pr, 10.0),
        })

    # Panel 2: Boundary Transfer & Drift
    panel2_transitions: List[Dict[str, Any]] = []
    for tr in transitions:
        comp = tr.get("comparison", {})
        panel2_transitions.append({
            "from_seq": tr["from_seq"],
            "from_name": tr["from_name"],
            "to_seq": tr["to_seq"],
            "to_name": tr["to_name"],
            "rel_l2_change": comp.get("rel_l2_change"),
            "abs_l2_diff": comp.get("abs_l2_diff"),
            "cos_sim": comp.get("cos_sim"),
            "abs_cos_sim": comp.get("abs_cos_sim"),
            "shape_changed": comp.get("shape_changed"),
            "dtype_changed": comp.get("dtype_changed"),
            "near_zero_input": comp.get("near_zero_input"),
            "values_stored": comp.get("values_stored", True),
        })

    # Panel 3: Spectral & Magnitude-Masked Phase Summary
    panel3_stages: List[Dict[str, Any]] = []
    raw_dom_bins: List[Optional[int]] = []
    raw_dom_phases: List[Optional[float]] = []
    for rec in records:
        if rec.value is not None:
            sp = _summarize_tap_spectrum(rec.value, fs, phase_mask_db)
        else:
            sp = {
                "available": False,
                "reason": "values_not_stored",
                "dominant_freq_hz": None,
                "dominant_phase_rad": None,
                "spectral_centroid_hz": None,
                "spectral_flatness": None,
                "spectrum_axis_mode": None,
            }
        raw_dom_bins.append(sp.pop("_dom_bin", None))
        raw_dom_phases.append(sp.get("dominant_phase_rad"))
        panel3_stages.append({
            "seq": int(rec.seq),
            "name": rec.name,
            **sp,
        })

    panel3_phase_deltas: List[Dict[str, Any]] = []
    for idx in range(len(records) - 1):
        p0 = raw_dom_phases[idx]
        p1 = raw_dom_phases[idx + 1]
        b0 = raw_dom_bins[idx]
        b1 = raw_dom_bins[idx + 1]
        if (
            p0 is not None and p1 is not None
            and b0 is not None and b1 is not None
            and b0 == b1
            and records[idx].shape == records[idx + 1].shape
        ):
            dphi: Optional[float] = _wrap_to_pi(p1 - p0)
        else:
            dphi = None
        panel3_phase_deltas.append({
            "from_seq": int(records[idx].seq),
            "to_seq": int(records[idx + 1].seq),
            "same_dominant_bin": bool(b0 is not None and b0 == b1),
            "phase_delta_rad": dphi,
        })

    # Panel 4: Synchronized MSO Digital Health Lanes
    stage_lane_inputs: Dict[str, np.ndarray] = {
        "finite_fault": np.array(
            [bool(r.nan_count > 0 or r.inf_count > 0) for r in records],
            dtype=bool,
        ),
        "near_zero": np.array(
            [
                bool(
                    (r.peak_abs is not None and math.isfinite(r.peak_abs) and r.peak_abs <= 1e-12)
                    or (r.rms is not None and math.isfinite(r.rms) and r.rms <= 1e-12)
                )
                for r in records
            ],
            dtype=bool,
        ),
        "shape_changed": np.array(
            ([False] + [bool(tr.get("comparison", {}).get("shape_changed", False)) for tr in transitions])
            if records
            else [],
            dtype=bool,
        ),
        "dtype_changed": np.array(
            ([False] + [bool(tr.get("comparison", {}).get("dtype_changed", False)) for tr in transitions])
            if records
            else [],
            dtype=bool,
        ),
    }
    if sat_lim is not None:
        stage_lane_inputs["saturation_alarm"] = np.array(
            [
                bool(
                    r.nan_count == 0
                    and r.inf_count == 0
                    and r.peak_abs is not None
                    and (
                        (math.isfinite(r.peak_abs) and r.peak_abs >= sat_lim)
                        or (math.isinf(r.peak_abs) and r.peak_abs > 0.0)
                    )
                )
                for r in records
            ],
            dtype=bool,
        )

    health_mso = extract_mso_digital_lanes(stage_lane_inputs)
    custom_mso = (
        extract_mso_digital_lanes(extra_digital_lanes, sample_rate=fs)
        if extra_digital_lanes is not None and len(extra_digital_lanes) > 0
        else None
    )

    return sanitize_for_strict_json({
        "kind": "four_panel_boundary_flow",
        "n_stages": len(records),
        "n_transitions": len(transitions),
        "sample_rate": fs,
        "phase_mask_db": float(phase_mask_db),
        "saturation_abs_limit": sat_lim,
        "saturation_alarm_configured": bool(sat_lim is not None),
        "stage_names": [r.name for r in records],
        "panel1_envelope_flow": {
            "stages": panel1_stages,
            "power_ratios": panel1_ratios,
        },
        "panel2_boundary_transfer": {
            "transitions": panel2_transitions,
        },
        "panel3_spectral_summary": {
            "stages": panel3_stages,
            "phase_deltas": panel3_phase_deltas,
        },
        "panel4_mso_digital_lanes": {
            "stage_health_lanes": health_mso,
            "custom_signal_lanes": custom_mso,
        },
    })
