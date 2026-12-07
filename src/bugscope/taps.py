"""Strictly passive, read-only `tap()` instrumentation core for `bugscope`.

Contract guarantees:
  1. Zero dependency on PyTorch, or any specific model architecture.
  2. When no `TapRecorder` is active (default), `tap(name, value)` is an O(1) no-op
     that never copies, mutates, or alters control flow — guaranteeing bitwise parity
     when instrumentation is absent.
  3. Strictly PASSIVE observation only: `tap()` returns `None` and NEVER modifies or
     replaces tensors/arrays in-place. Controlled interventions belong exclusively to
     the separate `InterventionSpec` contract.
  4. All captured arrays are detached, contiguous, read-only copies (`writeable == False`)
     with deterministic SHA-256 digests, finiteness & power/RMS telemetry, and strict
     RFC 8259 JSON-compliant summaries & Perfetto trace export (`allow_nan=False`).
"""

from __future__ import annotations

from contextvars import ContextVar, Token
from dataclasses import dataclass, field
import fnmatch
import math
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bugscope.contracts import (
    CaptureProvenance,
    array_sha256,
    make_readonly_copy,
    sanitize_for_strict_json,
)

VALID_OBSERVATION_SOURCES = ("measured", "derived", "simulated")


def _detach_to_readonly_numpy(value: Any) -> np.ndarray:
    """Convert any numpy array, scalar, sequence, or duck-typed Tensor to a read-only numpy copy.

    Supports PyTorch-like tensors (including bfloat16, conjugate views, and negative views)
    via duck typing without importing `torch`.
    """
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        t = value.detach().cpu()
        if hasattr(t, "resolve_conj"):
            t = t.resolve_conj()
        if hasattr(t, "resolve_neg"):
            t = t.resolve_neg()
        if "bfloat16" in str(getattr(t, "dtype", "")):
            t = t.float()
        if hasattr(t, "contiguous"):
            t = t.contiguous()
        return make_readonly_copy(np.asarray(t.numpy()))
    return make_readonly_copy(np.asarray(value))


def _is_ext_dtype(arr: np.ndarray) -> bool:
    return arr.dtype.type in (np.longdouble, np.clongdouble)


def _nan_max(a: float, b: float) -> float:
    """NaN-propagating maximum of two Python floats (never silently drops NaN in either operand)."""
    if math.isnan(a) or math.isnan(b):
        return float("nan")
    return a if a >= b else b


def _nan_max_native(a: Any, b: Any) -> Any:
    if np.isnan(a) or np.isnan(b):
        return type(a)(np.nan) if isinstance(a, np.floating) else float("nan")
    return a if a >= b else b


def _safe_factored_ratio(num1: Any, num2: Any, den1: Any, den2: Any, is_ext: bool) -> Any:
    """Compute `(num1 * num2) / (den1 * den2)` via `frexp`/`ldexp` without intermediate overflow or underflow."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if is_ext:
            a, b, c, d = np.longdouble(num1), np.longdouble(num2), np.longdouble(den1), np.longdouble(den2)
            if not (np.isfinite(a) and np.isfinite(b) and np.isfinite(c) and np.isfinite(d)):
                return np.longdouble(np.nan)
            if c == 0 or d == 0:
                return np.longdouble(np.nan)
            if a == 0 or b == 0:
                return np.longdouble(0.0)
            m1, e1 = np.frexp(a)
            m2, e2 = np.frexp(b)
            m3, e3 = np.frexp(c)
            m4, e4 = np.frexp(d)
            mant = (m1 * m2) / (m3 * m4)
            exp = int(e1) + int(e2) - int(e3) - int(e4)
            if exp > 20000:
                return np.longdouble(np.inf) if mant > 0 else np.longdouble(-np.inf)
            if exp < -20000:
                return np.longdouble(0.0)
            return np.ldexp(np.longdouble(mant), exp)
        a, b, c, d = float(num1), float(num2), float(den1), float(den2)
        if not (math.isfinite(a) and math.isfinite(b) and math.isfinite(c) and math.isfinite(d)):
            return float("nan")
        if c == 0.0 or d == 0.0:
            return float("nan")
        if a == 0.0 or b == 0.0:
            return 0.0
        m1, e1 = math.frexp(a)
        m2, e2 = math.frexp(b)
        m3, e3 = math.frexp(c)
        m4, e4 = math.frexp(d)
        mant = (m1 * m2) / (m3 * m4)
        exp = e1 + e2 - e3 - e4
        try:
            return math.ldexp(mant, exp)
        except OverflowError:
            return float("inf") if mant > 0.0 else float("-inf")


def _to_f64_strict(val: Any) -> float:
    """Convert a real scalar (including longdouble) to float64 without masking non-zero underflow as 0.0."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.isnan(val):
            return float("nan")
        if np.isinf(val):
            return float("inf") if val > 0 else float("-inf")
        if val == 0:
            return 0.0
        f = float(val)
        return f if (math.isfinite(f) and f != 0.0) else float("nan")


def _scale_array(arr: np.ndarray, s: Any) -> np.ndarray:
    """Divide a real or complex array componentwise by a positive real scalar `s` (subnormal-, inf-, & longdouble-safe)."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        is_ext = _is_ext_dtype(arr) or isinstance(s, (np.longdouble, np.clongdouble))
        if np.iscomplexobj(arr):
            a = arr.astype(np.clongdouble if is_ext else np.complex128, copy=False)
            s_r = np.longdouble(s) if is_ext else float(s)
            out = np.empty(a.shape, dtype=a.dtype)
            out.real = a.real / s_r
            out.imag = a.imag / s_r
            return out
        a = arr.astype(np.longdouble if is_ext else np.float64, copy=False)
        s_r = np.longdouble(s) if is_ext else float(s)
        return a / s_r


def _component_peak_native(arr: np.ndarray) -> Any:
    """Return NaN-propagating max absolute real/imag component in native precision (`longdouble` or `float64`)."""
    is_ext = _is_ext_dtype(arr)
    if arr.size == 0:
        return np.longdouble(0.0) if is_ext else 0.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.iscomplexobj(arr):
            a = arr.astype(np.clongdouble if is_ext else np.complex128, copy=False)
            pk = _nan_max_native(np.max(np.abs(a.real)), np.max(np.abs(a.imag)))
            return np.longdouble(pk) if is_ext else float(pk)
        a = arr.astype(np.longdouble if is_ext else np.float64, copy=False)
        pk = np.max(np.abs(a))
        return np.longdouble(pk) if is_ext else float(pk)


def _component_peak(arr: np.ndarray) -> float:
    """Return NaN-propagating max absolute real/imag component in `float64`."""
    pk = _component_peak_native(arr)
    return _to_f64_strict(pk) if _is_ext_dtype(arr) else float(pk)


def _safe_l2_and_rms_native(arr: np.ndarray) -> Tuple[Any, Any, Any]:
    """Overflow-, underflow-, and NaN/Inf-safe `(l2_norm, rms, peak_abs)` preserving `longdouble`/`clongdouble`."""
    is_ext = _is_ext_dtype(arr)
    zero = np.longdouble(0.0) if is_ext else 0.0
    nan_v = np.longdouble(np.nan) if is_ext else float("nan")
    inf_v = np.longdouble(np.inf) if is_ext else float("inf")
    n = int(arr.size)
    if n == 0:
        return zero, zero, zero
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.iscomplexobj(arr):
            a = arr.astype(np.clongdouble if is_ext else np.complex128, copy=False)
            c_peak = _nan_max_native(np.max(np.abs(a.real)), np.max(np.abs(a.imag)))
            if np.isnan(c_peak):
                return nan_v, nan_v, nan_v
            if np.isinf(c_peak):
                return inf_v, inf_v, inf_v
            if c_peak == 0:
                return zero, zero, zero
            sr = a.real / c_peak
            si = a.imag / c_peak
            s_mag2 = sr * sr + si * si
            if is_ext:
                peak_abs = c_peak * np.sqrt(np.max(s_mag2))
                l2 = c_peak * np.sqrt(np.sum(s_mag2))
                rms = c_peak * np.sqrt(np.mean(s_mag2))
                return np.longdouble(l2), np.longdouble(rms), np.longdouble(peak_abs)
            peak_abs = float(c_peak * math.sqrt(float(np.max(s_mag2))))
            l2 = float(c_peak * math.sqrt(float(np.sum(s_mag2))))
            rms = float(c_peak * math.sqrt(float(np.mean(s_mag2))))
            return l2, rms, peak_abs
        a = arr.astype(np.longdouble if is_ext else np.float64, copy=False)
        peak = np.max(np.abs(a))
        if np.isnan(peak):
            return nan_v, nan_v, nan_v
        if np.isinf(peak):
            return inf_v, inf_v, inf_v
        if peak == 0:
            return zero, zero, zero
        s = a / peak
        s_mag2 = s * s
        if is_ext:
            l2 = peak * np.sqrt(np.sum(s_mag2))
            rms = peak * np.sqrt(np.mean(s_mag2))
            return np.longdouble(l2), np.longdouble(rms), np.longdouble(peak)
        l2 = float(peak * math.sqrt(float(np.sum(s_mag2))))
        rms = float(peak * math.sqrt(float(np.mean(s_mag2))))
        return l2, rms, float(peak)


def _safe_l2_and_rms(arr: np.ndarray) -> Tuple[float, float, float]:
    """Overflow-, underflow-, and NaN/Inf-safe `(l2_norm, rms, peak_abs)` in `float64` across `[5e-324, 1e+308]`."""
    l2, rms, peak = _safe_l2_and_rms_native(arr)
    if _is_ext_dtype(arr):
        return _to_f64_strict(l2), _to_f64_strict(rms), _to_f64_strict(peak)
    return float(l2), float(rms), float(peak)


def _safe_diff_l2_norm_native(va: np.ndarray, vb: np.ndarray) -> Any:
    """Overflow-, underflow-, and NaN/Inf-safe L2 norm of `(vb - va)` in native precision (`longdouble` or `float64`)."""
    is_ext = _is_ext_dtype(va) or _is_ext_dtype(vb)
    zero = np.longdouble(0.0) if is_ext else 0.0
    nan_v = np.longdouble(np.nan) if is_ext else float("nan")
    inf_v = np.longdouble(np.inf) if is_ext else float("inf")
    if va.size == 0:
        return zero
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        is_c = bool(np.iscomplexobj(va) or np.iscomplexobj(vb))
        work_dt = (np.clongdouble if is_c else np.longdouble) if is_ext else (np.complex128 if is_c else np.float64)
        a = va.astype(work_dt, copy=False)
        b = vb.astype(work_dt, copy=False)
        diff = b - a
        diff_fin = bool(
            np.all(np.isfinite(diff.real)) and np.all(np.isfinite(diff.imag))
            if is_c
            else np.all(np.isfinite(diff))
        )
        if diff_fin:
            return _safe_l2_and_rms_native(diff)[0]
        has_nan = bool(
            np.any(np.isnan(diff.real)) or np.any(np.isnan(diff.imag))
            if is_c
            else np.any(np.isnan(diff))
        )
        if has_nan:
            return nan_v
        scale = _nan_max_native(_component_peak_native(a), _component_peak_native(b))
        if np.isnan(scale):
            return nan_v
        if np.isinf(scale):
            return inf_v
        if scale == 0:
            return zero
        d = _scale_array(b, scale) - _scale_array(a, scale)
        d_l2, _, _ = _safe_l2_and_rms_native(d)
        res = scale * d_l2
        return np.longdouble(res) if is_ext else float(res)


def _safe_diff_l2_norm(va: np.ndarray, vb: np.ndarray) -> float:
    """Overflow-, underflow-, and NaN/Inf-safe L2 norm of `(vb - va)` preserving wide-dynamic-range differences."""
    val = _safe_diff_l2_norm_native(va, vb)
    if _is_ext_dtype(va) or _is_ext_dtype(vb):
        return _to_f64_strict(val)
    return float(val)


def _safe_rel_diff_norm_with_status(
    va: np.ndarray, vb: np.ndarray, denom_floor: float = 0.0
) -> Tuple[float, bool]:
    """Scale-invariant, overflow/underflow/NaN-safe `||va - vb||_2 / max(||va||_2, ||vb||_2, denom_floor)`.

    Returns `(value, underflowed_positive)`. When `va != vb` strictly (`pk_d > 0`) and the true
    positive ratio underflows to `0.0`, returns `(nan, True)` rather than masking the non-zero
    difference as exact `0.0`.
    """
    fl = float(denom_floor)
    if math.isnan(fl):
        return float("nan"), False
    if va.size == 0:
        return 0.0, False
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        is_ext = _is_ext_dtype(va) or _is_ext_dtype(vb)
        is_c = bool(np.iscomplexobj(va) or np.iscomplexobj(vb))
        work_dt = (np.clongdouble if is_c else np.longdouble) if is_ext else (np.complex128 if is_c else np.float64)
        a = va.astype(work_dt, copy=False)
        b = vb.astype(work_dt, copy=False)
        pk = _nan_max_native(_component_peak_native(a), _component_peak_native(b))
        if not np.isfinite(pk):
            return float("nan"), False
        if pk == 0:
            return 0.0, False
        if math.isinf(fl) and fl > 0.0:
            return 0.0, False
        fl_n = np.longdouble(fl) if is_ext else fl
        scale = _nan_max_native(pk, fl_n) if fl > 0.0 else pk
        sa = _scale_array(a, scale)
        sb = _scale_array(b, scale)
        na_s, _, _ = _safe_l2_and_rms_native(sa)
        nb_s, _, _ = _safe_l2_and_rms_native(sb)
        fl_s = (fl_n / scale) if fl > 0.0 else (np.longdouble(0.0) if is_ext else 0.0)
        denom_s = _nan_max_native(_nan_max_native(na_s, nb_s), fl_s)
        if not (np.isfinite(denom_s) and denom_s > 0):
            return float("nan"), False
        diff = b - a
        diff_fin = bool(
            np.all(np.isfinite(diff.real)) and np.all(np.isfinite(diff.imag))
            if is_c
            else np.all(np.isfinite(diff))
        )
        if diff_fin:
            pk_d = _component_peak_native(diff)
            if pk_d == 0:
                return 0.0, False
            if not np.isfinite(pk_d):
                return float("nan"), False
            n_du, _, _ = _safe_l2_and_rms_native(_scale_array(diff, pk_d))
            rel = _safe_factored_ratio(pk_d, n_du, scale, denom_s, is_ext)
            if is_ext:
                if rel == 0:
                    return float("nan"), True
                f_val = float(rel)
                if f_val == 0.0:
                    return float("nan"), True
                return (f_val if math.isfinite(f_val) else float("nan")), False
            if rel == 0.0:
                return float("nan"), True
            return float(rel), False
        d_l2 = _safe_diff_l2_norm_native(sa, sb)
        rel = d_l2 / denom_s
        if is_ext:
            if d_l2 > 0 and rel == 0:
                return float("nan"), True
            if rel > 0 and float(rel) == 0.0:
                return float("nan"), True
            return _to_f64_strict(rel), False
        if d_l2 > 0.0 and rel == 0.0:
            return float("nan"), True
        return float(rel), False


def _safe_rel_diff_norm(va: np.ndarray, vb: np.ndarray, denom_floor: float = 0.0) -> float:
    """Scale-invariant, overflow/underflow/NaN-safe `||va - vb||_2 / max(||va||_2, ||vb||_2, denom_floor)`."""
    return _safe_rel_diff_norm_with_status(va, vb, denom_floor=denom_floor)[0]


def _compute_signal_level_stats(arr: np.ndarray) -> Dict[str, Any]:
    """Compute finiteness, L2 norm, mean power `mean(|z|^2)`, RMS `sqrt(mean_power)`, and peak `max(|z|)`."""
    n_total = int(arr.size)
    is_c = bool(np.iscomplexobj(arr))
    is_ext = _is_ext_dtype(arr)
    if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        return {
            "l2_norm": None,
            "mean_power": None,
            "rms": None,
            "peak_abs": None,
            "finite_count": 0,
            "finite_frac": 0.0,
            "nan_count": 0,
            "inf_count": 0,
        }
    if n_total == 0:
        return {
            "l2_norm": 0.0,
            "mean_power": 0.0,
            "rms": 0.0,
            "peak_abs": 0.0,
            "finite_count": 0,
            "finite_frac": 1.0,
            "nan_count": 0,
            "inf_count": 0,
        }

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        work_dt = (np.clongdouble if is_c else np.longdouble) if is_ext else (np.complex128 if is_c else np.float64)
        flat = arr.astype(work_dt, copy=False).ravel()
        if is_c:
            fin_mask = np.isfinite(flat.real) & np.isfinite(flat.imag)
            nan_mask = np.isnan(flat.real) | np.isnan(flat.imag)
            inf_mask = (~nan_mask) & (np.isinf(flat.real) | np.isinf(flat.imag))
        else:
            fin_mask = np.isfinite(flat)
            nan_mask = np.isnan(flat)
            inf_mask = np.isinf(flat)

        n_fin = int(np.sum(fin_mask))
        n_nan = int(np.sum(nan_mask))
        n_inf = int(np.sum(inf_mask))
        if n_fin == 0:
            return {
                "l2_norm": None,
                "mean_power": None,
                "rms": None,
                "peak_abs": None,
                "finite_count": 0,
                "finite_frac": 0.0,
                "nan_count": n_nan,
                "inf_count": n_inf,
            }
        fin_vals = flat[fin_mask]
        l2_n, rms_n, peak_n = _safe_l2_and_rms_native(fin_vals)
        mean_pow_n = rms_n * rms_n
        if is_ext:
            def _opt_f64(v: Any) -> Optional[float]:
                f = _to_f64_strict(v)
                return f if math.isfinite(f) else None
            l2: Optional[float] = None if (peak_n > 0 and l2_n == 0) else _opt_f64(l2_n)
            mean_pow: Optional[float] = None if (peak_n > 0 and mean_pow_n == 0) else _opt_f64(mean_pow_n)
            rms: Optional[float] = None if (peak_n > 0 and rms_n == 0) else _opt_f64(rms_n)
            peak: Optional[float] = _opt_f64(peak_n)
        else:
            l2 = None if (peak_n > 0 and l2_n == 0) else float(l2_n)
            mean_pow = None if (peak_n > 0 and mean_pow_n == 0) else float(mean_pow_n)
            rms = None if (peak_n > 0 and rms_n == 0) else float(rms_n)
            peak = float(peak_n)
    return {
        "l2_norm": l2,
        "mean_power": mean_pow,
        "rms": rms,
        "peak_abs": peak,
        "finite_count": n_fin,
        "finite_frac": float(n_fin / n_total),
        "nan_count": n_nan,
        "inf_count": n_inf,
    }


@dataclass(frozen=True)
class TapRecord:
    """Immutable common-trace-format record of one passive `tap()` observation."""

    seq: int
    name: str
    shape: Tuple[int, ...]
    dtype: str
    is_complex: bool
    sha256: str
    l2_norm: Optional[float]
    mean_power: Optional[float] = None
    rms: Optional[float] = None
    peak_abs: Optional[float] = None
    finite_count: int = 0
    finite_frac: float = 1.0
    nan_count: int = 0
    inf_count: int = 0
    value: Optional[np.ndarray] = None
    axis_labels: Optional[Tuple[str, ...]] = None
    component_id: str = ""
    clock_domain: str = "logical_seq"
    timestamp_ns: Optional[int] = None
    duration_ns: Optional[int] = None
    unit: str = ""
    source: str = "measured"
    run_id: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source not in VALID_OBSERVATION_SOURCES:
            raise ValueError(
                f"Invalid TapRecord.source {self.source!r}; expected one of {VALID_OBSERVATION_SOURCES}"
            )

    def to_summary_dict(self) -> Dict[str, Any]:
        return sanitize_for_strict_json({
            "seq": int(self.seq),
            "name": self.name,
            "component_id": self.component_id,
            "clock_domain": self.clock_domain,
            "timestamp_ns": self.timestamp_ns,
            "duration_ns": self.duration_ns,
            "unit": self.unit,
            "source": self.source,
            "run_id": self.run_id,
            "shape": list(self.shape),
            "axis_labels": list(self.axis_labels) if self.axis_labels is not None else None,
            "dtype": self.dtype,
            "is_complex": bool(self.is_complex),
            "sha256": self.sha256,
            "l2_norm": self.l2_norm,
            "mean_power": self.mean_power,
            "rms": self.rms,
            "peak_abs": self.peak_abs,
            "finite_count": int(self.finite_count),
            "finite_frac": float(self.finite_frac),
            "nan_count": int(self.nan_count),
            "inf_count": int(self.inf_count),
            "has_value": self.value is not None,
            "metadata": dict(self.metadata),
        })


def compare_boundary_tensors(
    x_in: np.ndarray,
    y_out: np.ndarray,
    *,
    near_zero_eps: float = 1e-12,
    phase_rel_mag_floor: float = 1e-3,
) -> Dict[str, Any]:
    """Compare block input vs output to separate attenuation from form/phase transformation.

    Reports:
      - `mean_power_in`, `rms_in`, `mean_power_out`, `rms_out`, `power_ratio` (`None` if non-finite, empty, or near-zero input)
      - `near_zero_input`: `True` iff finite numeric input has `rms_in <= near_zero_eps` (or `||x||_2 <= near_zero_eps`),
        `False` for finite signals above threshold (including huge signals whose L2/RMS overflows),
        and `None` for non-numeric or non-finite (`NaN`/`Inf`) inputs.
      - When shapes match and values are finite:
          * `abs_l2_diff = ||y - x||_2`
          * `rel_l2_change = ||y - x||_2 / ||x||_2` (`None` + `near_zero_input=True` if `rms_in <= near_zero_eps` or `||x||_2 <= near_zero_eps`)
          * `cos_sim` (signed real part of normalized inner product) and `abs_cos_sim`
          * For complex tensors: wrap-around-safe circular phase shift from `angle(conj(u_x) * u_y)`
            evaluated strictly on entries where both `|x|` and `|y|` exceed scale-relative thresholds.
    """
    eps = float(near_zero_eps)
    if (not math.isfinite(eps)) or eps < 0.0:
        raise ValueError(f"near_zero_eps must be finite and >= 0.0, got {near_zero_eps!r}")
    ph_floor = float(phase_rel_mag_floor)
    if (not math.isfinite(ph_floor)) or ph_floor < 0.0:
        raise ValueError(f"phase_rel_mag_floor must be finite and >= 0.0, got {phase_rel_mag_floor!r}")

    a = _detach_to_readonly_numpy(x_in)
    b = _detach_to_readonly_numpy(y_out)
    is_num_a = bool(np.issubdtype(a.dtype, np.number) or np.issubdtype(a.dtype, np.bool_))
    is_num_b = bool(np.issubdtype(b.dtype, np.number) or np.issubdtype(b.dtype, np.bool_))
    is_ext_pair = _is_ext_dtype(a) or _is_ext_dtype(b)
    sa = _compute_signal_level_stats(a)
    sb = _compute_signal_level_stats(b)

    p_in = sa["mean_power"]
    p_out = sb["mean_power"]
    rms_in = sa["rms"]
    rms_out = sb["rms"]
    in_fin_ok = bool(is_num_a and sa["nan_count"] == 0 and sa["inf_count"] == 0)
    out_fin_ok = bool(is_num_b and sb["nan_count"] == 0 and sb["inf_count"] == 0)
    finite_ok = bool(in_fin_ok and out_fin_ok)
    # Peak-scaled near-zero predicates in native precision (float64 or longdouble): immune to overflow & subnormal underflow!
    def _is_near_zero_scaled(arr: np.ndarray, fin_ok: bool) -> Tuple[bool, Any, Any, Any]:
        zero_n = np.longdouble(0.0) if _is_ext_dtype(arr) else 0.0
        nan_n = np.longdouble(np.nan) if _is_ext_dtype(arr) else float("nan")
        if not fin_ok:
            return False, nan_n, nan_n, nan_n
        if arr.size == 0:
            return True, zero_n, zero_n, zero_n
        pk = _component_peak_native(arr)
        if pk == 0:
            return True, zero_n, zero_n, zero_n
        l2_s, rms_s, _ = _safe_l2_and_rms_native(_scale_array(arr, pk))
        if eps <= 0.0:
            return False, pk, l2_s, rms_s
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            eps_n = np.longdouble(eps) if _is_ext_dtype(arr) else eps
            eps_s = eps_n / pk
        return bool((rms_s <= eps_s) or (l2_s <= eps_s)), pk, l2_s, rms_s

    nz_in_scaled, pk_a0, l2_sa0, rms_sa0 = _is_near_zero_scaled(a, in_fin_ok)
    nz_out_scaled, pk_b0, _, rms_sb0 = _is_near_zero_scaled(b, out_fin_ok)
    nz_in_report: Optional[bool] = nz_in_scaled if in_fin_ok else None

    power_ratio: Optional[float] = None
    if finite_ok and a.size > 0 and b.size > 0 and (not nz_in_scaled):
        if pk_a0 > 0:
            if pk_b0 == 0:
                power_ratio = 0.0
            else:
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    r_ratio = _safe_factored_ratio(pk_b0, rms_sb0, pk_a0, rms_sa0, is_ext_pair)
                    pr_n = r_ratio * r_ratio
                    if is_ext_pair:
                        pr_val = float("nan") if (r_ratio == 0 or pr_n == 0) else _to_f64_strict(pr_n)
                    else:
                        pr_val = float("nan") if (r_ratio == 0.0 or pr_n == 0.0) else float(pr_n)
                power_ratio = pr_val if math.isfinite(pr_val) else None

    out: Dict[str, Any] = {
        "shape_in": [int(d) for d in a.shape],
        "shape_out": [int(d) for d in b.shape],
        "shape_changed": bool(a.shape != b.shape),
        "dtype_in": str(a.dtype),
        "dtype_out": str(b.dtype),
        "dtype_changed": bool(str(a.dtype) != str(b.dtype)),
        "mean_power_in": p_in,
        "rms_in": rms_in,
        "mean_power_out": p_out,
        "rms_out": rms_out,
        "power_ratio": power_ratio,
        "finite_ok": finite_ok,
        "near_zero_input": nz_in_report,
    }

    if a.shape != b.shape or a.size == 0 or not finite_ok:
        out.update({
            "abs_l2_diff": None,
            "rel_l2_change": None,
            "cos_sim": None,
            "abs_cos_sim": None,
        })
        return sanitize_for_strict_json(out)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        is_c = bool(np.iscomplexobj(a) or np.iscomplexobj(b))
        work_dt = (np.clongdouble if is_c else np.longdouble) if is_ext_pair else (np.complex128 if is_c else np.float64)
        va = a.astype(work_dt, copy=False).ravel()
        vb = b.astype(work_dt, copy=False).ravel()
        pk_a = np.longdouble(pk_a0) if is_ext_pair else float(pk_a0)
        pk_b = np.longdouble(pk_b0) if is_ext_pair else float(pk_b0)
        l2_sa = np.longdouble(l2_sa0) if is_ext_pair else float(l2_sa0)
        abs_diff_n = _safe_diff_l2_norm_native(va, vb)
        abs_diff = _to_f64_strict(abs_diff_n) if is_ext_pair else float(abs_diff_n)

        nz_in = bool(nz_in_scaled or (pk_a == 0))
        nz_out = bool(nz_out_scaled or (pk_b == 0))
        rel_change: Optional[float] = None
        if not nz_in:
            diff_ab = vb - va
            diff_fin = bool(
                np.all(np.isfinite(diff_ab.real)) and np.all(np.isfinite(diff_ab.imag))
                if is_c
                else np.all(np.isfinite(diff_ab))
            )
            if diff_fin:
                pk_d = _component_peak_native(diff_ab)
                if pk_d == 0:
                    rc_val = 0.0
                elif np.isfinite(pk_d) and l2_sa > 0:
                    n_du, _, _ = _safe_l2_and_rms_native(_scale_array(diff_ab, pk_d))
                    rc_n = _safe_factored_ratio(pk_d, n_du, pk_a, l2_sa, is_ext_pair)
                    if is_ext_pair:
                        rc_val = float("nan") if rc_n == 0 else _to_f64_strict(rc_n)
                    else:
                        rc_val = float("nan") if rc_n == 0.0 else float(rc_n)
                else:
                    rc_val = float("nan")
            else:
                scale_j = _nan_max_native(pk_a, pk_b)
                sa_j = _scale_array(va, scale_j)
                sb_j = _scale_array(vb, scale_j)
                na_j, _, _ = _safe_l2_and_rms_native(sa_j)
                d_j = _safe_diff_l2_norm_native(sa_j, sb_j)
                rc_n = (d_j / na_j) if na_j > 0 else float("nan")
                rc_val = _to_f64_strict(rc_n) if is_ext_pair else float(rc_n)
            rel_change = rc_val if math.isfinite(rc_val) else None
        out["near_zero_input"] = nz_in
        out["power_ratio"] = None if nz_in else power_ratio
        out["abs_l2_diff"] = abs_diff if math.isfinite(abs_diff) else None
        out["rel_l2_change"] = rel_change

        if (not nz_in) and (not nz_out):
            # Two-step component-wise peak scaling -> unit-L2 normalization (works across float64 & longdouble ranges!)
            sa_p = _scale_array(va, pk_a)
            na_p, _, _ = _safe_l2_and_rms_native(sa_p)
            ua = _scale_array(sa_p, na_p)
            sb_p = _scale_array(vb, pk_b)
            nb_p, _, _ = _safe_l2_and_rms_native(sb_p)
            ub = _scale_array(sb_p, nb_p)
            if is_c:
                ip = np.vdot(ua, ub)
                cs_val = float(ip.real)
                acs_val = float(abs(ip))
                out["cos_sim"] = float(np.clip(cs_val, -1.0, 1.0)) if math.isfinite(cs_val) else None
                out["abs_cos_sim"] = float(np.clip(acs_val, 0.0, 1.0)) if math.isfinite(acs_val) else None
            else:
                cs_val = float(np.dot(ua, ub))
                out["cos_sim"] = float(np.clip(cs_val, -1.0, 1.0)) if math.isfinite(cs_val) else None
                out["abs_cos_sim"] = float(np.clip(abs(cs_val), 0.0, 1.0)) if math.isfinite(cs_val) else None
        else:
            out["cos_sim"] = None
            out["abs_cos_sim"] = None

        if is_c:
            ma = np.maximum(np.abs(va.real), np.abs(va.imag))
            mb = np.maximum(np.abs(vb.real), np.abs(vb.imag))
            if pk_a > 0 and pk_b > 0:
                sa_p = _scale_array(va, pk_a)
                sb_p = _scale_array(vb, pk_b)
                mag_sa = np.hypot(sa_p.real, sa_p.imag)
                mag_sb = np.hypot(sb_p.real, sb_p.imag)
                _, rms_sa, _ = _safe_l2_and_rms_native(sa_p)
                _, rms_sb, _ = _safe_l2_and_rms_native(sb_p)
                eps_n = np.longdouble(eps) if is_ext_pair else eps
                ph_n = np.longdouble(ph_floor) if is_ext_pair else ph_floor
                fl_sa = _nan_max_native(eps_n / pk_a, ph_n * rms_sa)
                fl_sb = _nan_max_native(eps_n / pk_b, ph_n * rms_sb)
                valid_ph = (ma > 0) & (mb > 0) & (mag_sa > fl_sa) & (mag_sb > fl_sb)
            else:
                valid_ph = np.zeros(va.shape, dtype=bool)
            n_v = int(np.sum(valid_ph))
            if n_v > 0:
                # Component-wise peak-scaled unit phasors: overflow-, subnormal-, & clongdouble-safe!
                va_v = va[valid_ph]
                vb_v = vb[valid_ph]
                ma_v = ma[valid_ph]
                mb_v = mb[valid_ph]
                ura, uia = va_v.real / ma_v, va_v.imag / ma_v
                urb, uib = vb_v.real / mb_v, vb_v.imag / mb_v
                na_v = np.hypot(ura, uia)
                nb_v = np.hypot(urb, uib)
                u_a = np.empty(va_v.shape, dtype=work_dt)
                u_a.real = ura / na_v
                u_a.imag = uia / na_v
                u_b = np.empty(vb_v.shape, dtype=work_dt)
                u_b.real = urb / nb_v
                u_b.imag = uib / nb_v
                unit_ph = np.conj(u_a) * u_b
                mean_ph = np.mean(unit_ph)
                r_coh = float(np.clip(float(abs(mean_ph)), 0.0, 1.0))
                d_ang = np.angle(unit_ph)
                out["complex_phase_change"] = {
                    "valid_entry_count": n_v,
                    "valid_entry_frac": float(n_v / va.size),
                    "circular_mean_shift_rad": float(np.angle(mean_ph)),
                    "phase_shift_coherence_R": r_coh,
                    "mean_abs_phase_shift_rad": float(np.mean(np.abs(d_ang))),
                }
            else:
                out["complex_phase_change"] = {
                    "valid_entry_count": 0,
                    "valid_entry_frac": 0.0,
                    "circular_mean_shift_rad": None,
                    "phase_shift_coherence_R": None,
                    "mean_abs_phase_shift_rad": None,
                }

    return sanitize_for_strict_json(out)


def summarize_boundary_flow(records: Sequence[TapRecord]) -> List[Dict[str, Any]]:
    """Summarize consecutive stage-to-stage boundary transitions across a sequence of `TapRecord`s."""
    transitions: List[Dict[str, Any]] = []
    for i in range(len(records) - 1):
        r0, r1 = records[i], records[i + 1]
        entry: Dict[str, Any] = {
            "from_seq": int(r0.seq),
            "to_seq": int(r1.seq),
            "from_name": r0.name,
            "to_name": r1.name,
        }
        if r0.value is not None and r1.value is not None:
            entry["comparison"] = compare_boundary_tensors(r0.value, r1.value)
        else:
            p0, p1 = r0.mean_power, r1.mean_power
            rms0, rms1 = r0.rms, r1.rms
            r0_nonempty = (0 not in r0.shape)
            r1_nonempty = (0 not in r1.shape)
            r0_fin_ok = bool(
                r0.nan_count == 0 and r0.inf_count == 0
                and rms0 is not None and not math.isnan(rms0)
            )
            r1_fin_ok = bool(
                r1.nan_count == 0 and r1.inf_count == 0
                and rms1 is not None and not math.isnan(rms1)
            )
            nz_out_flag: Optional[bool] = (
                bool(math.isfinite(rms0) and (rms0 <= 1e-12)) if r0_fin_ok else None
            )
            pr_fb: Optional[float] = None
            if (
                r0_fin_ok and r1_fin_ok and r0_nonempty and r1_nonempty
                and (nz_out_flag is False)
                and math.isfinite(rms0) and math.isfinite(rms1)
            ):
                if float(rms1) == 0.0:
                    pr_fb = 0.0
                else:
                    with np.errstate(over="ignore", under="ignore"):
                        rr = float(rms1) / float(rms0)
                        pr_val = float(rr * rr)
                    pr_fb = pr_val if (math.isfinite(pr_val) and pr_val > 0.0) else None
            entry["comparison"] = sanitize_for_strict_json({
                "shape_in": list(r0.shape),
                "shape_out": list(r1.shape),
                "shape_changed": bool(r0.shape != r1.shape),
                "dtype_in": r0.dtype,
                "dtype_out": r1.dtype,
                "dtype_changed": bool(r0.dtype != r1.dtype),
                "mean_power_in": p0,
                "rms_in": rms0,
                "mean_power_out": p1,
                "rms_out": rms1,
                "power_ratio": pr_fb,
                "near_zero_input": nz_out_flag,
                "values_stored": False,
            })
        transitions.append(entry)
    return transitions


class TapRecorder:
    """Scoped, thread/async-safe passive recorder for `tap(name, value)` calls.

    Supports storing summaries for ALL taps while retaining full tensor copies only for
    selected checkpoints via `store_value_patterns` (preventing memory/log blowup).
    """

    def __init__(
        self,
        *,
        allow_patterns: Optional[Sequence[str]] = None,
        deny_patterns: Optional[Sequence[str]] = None,
        store_values: bool = True,
        store_value_patterns: Optional[Sequence[str]] = None,
        max_records: Optional[int] = None,
        run_id: str = "",
        clock_domain: str = "logical_seq",
        record_wall_timestamps: bool = False,
        provenance: Optional[CaptureProvenance] = None,
    ) -> None:
        if max_records is not None and int(max_records) < 0:
            raise ValueError(f"max_records must be >= 0 or None, got {max_records}")
        self.allow_patterns: Optional[Tuple[str, ...]] = (
            tuple(str(p) for p in allow_patterns) if allow_patterns is not None else None
        )
        self.deny_patterns: Tuple[str, ...] = (
            tuple(str(p) for p in deny_patterns) if deny_patterns is not None else ()
        )
        self.store_values = bool(store_values)
        self.store_value_patterns: Optional[Tuple[str, ...]] = (
            tuple(str(p) for p in store_value_patterns) if store_value_patterns is not None else None
        )
        self.max_records = int(max_records) if max_records is not None else None
        self.run_id = str(run_id)
        self.clock_domain = str(clock_domain)
        self.record_wall_timestamps = bool(record_wall_timestamps)
        self.provenance = provenance

        self._records: List[TapRecord] = []
        self._by_name: Dict[str, List[TapRecord]] = {}
        self._dropped_count: int = 0
        self._t0_ns: Optional[int] = None
        self._token: Optional[Token[Optional["TapRecorder"]]] = None

    def _matches(self, name: str) -> bool:
        if self.allow_patterns is not None:
            if not any(fnmatch.fnmatchcase(name, pat) for pat in self.allow_patterns):
                return False
        if self.deny_patterns:
            if any(fnmatch.fnmatchcase(name, pat) for pat in self.deny_patterns):
                return False
        return True

    def _should_keep_value(self, name: str) -> bool:
        if not self.store_values:
            return False
        if self.store_value_patterns is None:
            return True
        return any(fnmatch.fnmatchcase(name, pat) for pat in self.store_value_patterns)

    def record(
        self,
        name: str,
        value: Any,
        *,
        axis_labels: Optional[Sequence[str]] = None,
        component_id: str = "",
        clock_domain: Optional[str] = None,
        timestamp_ns: Optional[int] = None,
        duration_ns: Optional[int] = None,
        unit: str = "",
        source: str = "measured",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Tap name must be a non-empty string, got {name!r}")
        if not self._matches(name):
            return
        if self.max_records is not None and len(self._records) >= self.max_records:
            self._dropped_count += 1
            return

        arr = _detach_to_readonly_numpy(value)
        sha = array_sha256(arr)
        is_c = bool(np.iscomplexobj(arr))
        stats = _compute_signal_level_stats(arr)

        ts_ns = timestamp_ns
        if ts_ns is None and self.record_wall_timestamps:
            now = time.perf_counter_ns()
            if self._t0_ns is None:
                self._t0_ns = now
            ts_ns = int(now - self._t0_ns)

        ax_lbls = tuple(str(x) for x in axis_labels) if axis_labels is not None else None
        keep_val = self._should_keep_value(name)

        rec = TapRecord(
            seq=len(self._records),
            name=name,
            shape=tuple(int(d) for d in arr.shape),
            dtype=str(arr.dtype),
            is_complex=is_c,
            sha256=sha,
            l2_norm=stats["l2_norm"],
            mean_power=stats["mean_power"],
            rms=stats["rms"],
            peak_abs=stats["peak_abs"],
            finite_count=stats["finite_count"],
            finite_frac=stats["finite_frac"],
            nan_count=stats["nan_count"],
            inf_count=stats["inf_count"],
            value=(arr if keep_val else None),
            axis_labels=ax_lbls,
            component_id=str(component_id) if component_id else name,
            clock_domain=str(clock_domain) if clock_domain is not None else self.clock_domain,
            timestamp_ns=ts_ns,
            duration_ns=duration_ns,
            unit=str(unit),
            source=str(source),
            run_id=self.run_id,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._records.append(rec)
        self._by_name.setdefault(name, []).append(rec)

    @property
    def records(self) -> Tuple[TapRecord, ...]:
        return tuple(self._records)

    @property
    def dropped_count(self) -> int:
        return int(self._dropped_count)

    def names(self) -> List[str]:
        return list(self._by_name.keys())

    def get_all(self, name: str) -> Tuple[TapRecord, ...]:
        return tuple(self._by_name.get(name, ()))

    def latest(self, name: str) -> Optional[TapRecord]:
        items = self._by_name.get(name)
        return items[-1] if items else None

    def clear(self) -> None:
        self._records.clear()
        self._by_name.clear()
        self._dropped_count = 0
        self._t0_ns = None

    def boundary_flow(self) -> List[Dict[str, Any]]:
        """Return stage-to-stage boundary transition metrics across recorded taps."""
        return summarize_boundary_flow(self._records)

    def summary(self) -> Dict[str, Any]:
        return sanitize_for_strict_json({
            "run_id": self.run_id,
            "clock_domain": self.clock_domain,
            "num_records": len(self._records),
            "dropped_count": self._dropped_count,
            "tap_names": self.names(),
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
            "records": [r.to_summary_dict() for r in self._records],
        })

    def to_perfetto_events(self) -> Dict[str, Any]:
        """Export recorded taps in strict RFC 8259 Chrome Trace / Perfetto JSON format (`traceEvents`)."""
        events: List[Dict[str, Any]] = []
        for r in self._records:
            ts_us = (float(r.timestamp_ns) / 1000.0) if r.timestamp_ns is not None else float(r.seq)
            ev: Dict[str, Any] = {
                "name": r.name,
                "cat": f"bugscope.{r.source}",
                "ph": "X" if r.duration_ns is not None else "i",
                "ts": ts_us,
                "pid": 1,
                "tid": r.clock_domain,
                "args": {
                    "seq": int(r.seq),
                    "component_id": r.component_id,
                    "clock_domain": r.clock_domain,
                    "shape": list(r.shape),
                    "axis_labels": list(r.axis_labels) if r.axis_labels is not None else None,
                    "dtype": r.dtype,
                    "is_complex": bool(r.is_complex),
                    "l2_norm": r.l2_norm,
                    "mean_power": r.mean_power,
                    "rms": r.rms,
                    "peak_abs": r.peak_abs,
                    "finite_frac": r.finite_frac,
                    "nan_count": r.nan_count,
                    "inf_count": r.inf_count,
                    "sha256": r.sha256,
                    "unit": r.unit,
                    "source": r.source,
                    "run_id": r.run_id,
                },
            }
            if r.duration_ns is not None:
                ev["dur"] = float(r.duration_ns) / 1000.0
            else:
                ev["s"] = "t"
            events.append(ev)
        return sanitize_for_strict_json({"traceEvents": events, "displayTimeUnit": "ms"})

    def __enter__(self) -> "TapRecorder":
        if self._token is not None:
            raise RuntimeError("TapRecorder is already active in this context")
        self._token = _ACTIVE_RECORDER.set(self)
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        if self._token is not None:
            _ACTIVE_RECORDER.reset(self._token)
            self._token = None


_ACTIVE_RECORDER: ContextVar[Optional[TapRecorder]] = ContextVar("bugscope_active_tap_recorder", default=None)


def active_tap_recorder() -> Optional[TapRecorder]:
    """Return the currently active `TapRecorder` in this context, or `None`."""
    return _ACTIVE_RECORDER.get()


def is_tap_active() -> bool:
    """Return True iff a `TapRecorder` is currently active in this execution context."""
    return _ACTIVE_RECORDER.get() is not None


def tap(
    name: str,
    value: Any,
    *,
    axis_labels: Optional[Sequence[str]] = None,
    component_id: str = "",
    clock_domain: Optional[str] = None,
    timestamp_ns: Optional[int] = None,
    duration_ns: Optional[int] = None,
    unit: str = "",
    source: str = "measured",
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Emit a strictly passive, read-only observation at named test point `name`.

    When no `TapRecorder` is active, this is an O(1) no-op that performs zero copies
    and cannot alter computation. Never returns or mutates `value`.
    """
    rec = _ACTIVE_RECORDER.get()
    if rec is None:
        return None
    rec.record(
        name,
        value,
        axis_labels=axis_labels,
        component_id=component_id,
        clock_domain=clock_domain,
        timestamp_ns=timestamp_ns,
        duration_ns=duration_ns,
        unit=unit,
        source=source,
        metadata=metadata,
    )
    return None
