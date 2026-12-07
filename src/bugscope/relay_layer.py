"""Cross-hop complex lag-correlation & temporal-window alignment probe for `bugscope`.

WHY THIS MODULE EXISTS
----------------------
Multi-hop complex wave propagation and relay architectures (e.g., complex STFT/CQT filterbanks,
phasor/oscillator networks, broadband wave relays, complex CNNs/SSMs) frequently fail in subtle
temporal-alignment ways that standard zero-lag or magnitude-only metrics hide:

1. **Temporal lag misalignment:** Hop ``k+1`` matches Hop ``k`` strongly at a non-zero integer lag
   ``tau != 0`` while zero-lag correlation collapses near ``0``.
2. **Temporal-window / stub truncation:** Hop ``k`` truncates a ``(D, T)`` wavefield down to a
   shorter window ``(D, L_w)``; at the downstream receptor's optimal lag ``tau``, part of the
   downstream template falls off the boundary (high local ``re_overlap``, depressed ``re_full``,
   ``overlap_len < min(T_a, T_b)``, positive ``target_energy_clipped``).
3. **Global phase rotation vs. internal phase scrambling:** Comparing ``re_overlap`` (in-phase),
   ``abs_overlap`` (coherent magnitude), and centered envelope correlation ``env_corr_overlap``
   separates lag shifts from global phase rotations (``abs_overlap >> re_overlap``), internal
   relative-phase scrambling (``env_corr_overlap >> abs_overlap``), and uncorrelated noise.
4. **Channel-wise group-delay dispersion & out-of-support leakage:** Per-channel optimal lag
   spread exposes dispersive misalignment across channels, and optional ``support_mask`` auditing
   verifies exact passband isolation (zero out-of-support raw-signal bleed).

DESIGN CONTRACT
---------------
* **Architecture-independent:** ZERO imports of any model, model-specific, or experiment module.
* **Read-only (`dS == 0.0`):** Caller arrays are never mutated; SHA-256 pre/post checks are
  recorded in every payload.
* **Overflow/underflow safe:** All norms, inner products, and energy ratios use peak-factored
  scaling (including native `longdouble`/`clongdouble` peak scaling) across IEEE-754 ranges.
* **Strict-JSON safe (RFC 8259):** Non-finite scalars and undefined ratios are returned as
  ``None``, never ``NaN`` or ``Infinity``; non-finite inputs return the full schema with
  ``all_finite: False`` and ``non_finite_input: True``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from bugscope.contracts import array_sha256, sanitize_for_strict_json
from bugscope.taps import (
    _component_peak,
    _component_peak_native,
    _is_ext_dtype,
    _safe_l2_and_rms,
    _scale_array,
)

__all__ = [
    "LAG_SIGN_CONVENTION",
    "DIAGNOSIS_THRESHOLDS",
    "probe_complex_lag_alignment",
    "audit_multihop_wave_relay",
]

LAG_SIGN_CONVENTION = (
    "target[:, t_b] aligns with source[:, t_b + lag]; "
    "positive lag means target matches a LATER temporal window of source; "
    "inner product is vdot(source_sl, target_sl) = sum(conj(source_sl) * target_sl) "
    "so phase_offset_rad > 0 means target leads source in phase."
)

DIAGNOSIS_THRESHOLDS: Dict[str, float] = {
    "aligned_min_re": 0.50,
    "signal_min_corr": 0.25,
    "min_coverage_weighted_corr": 0.15,
    "lag_gain_thresh": 0.15,
    "phase_gap_thresh": 0.15,
    "scramble_gap_thresh": 0.15,
    "scramble_min_env_corr": 0.50,
}


# ---------------------------------------------------------------------------------------------
# Internal numerical helpers (overflow/underflow-safe, longdouble-safe, strict-JSON safe)
# ---------------------------------------------------------------------------------------------

def _finite_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _is_finite_array(arr: np.ndarray) -> bool:
    if arr.size == 0:
        return True
    if np.iscomplexobj(arr):
        return bool(np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag)))
    return bool(np.all(np.isfinite(arr)))


def _frexp_native(x: Any) -> Tuple[float, int]:
    """Return `(mantissa_f64, exp_int)` for a positive finite float or `np.longdouble`."""
    if isinstance(x, np.longdouble):
        m, e = np.frexp(x)
        return float(m), int(e)
    m, e = math.frexp(float(x))
    return float(m), int(e)


def _safe_factored_energy_ratio(
    scale_num: Any,
    pk_num: float,
    l2_num_s: float,
    scale_den: Any,
    pk_den: float,
    l2_den_s: float,
    *,
    den_batch_div: int = 1,
    num_batch_div: int = 1,
) -> Optional[float]:
    """Compute true squared energy ratio `((||num||_F^2 / num_batch_div) / (||den||_F^2 / den_batch_div))`.

    Uses `frexp`/`ldexp` with doubled exponents so intermediate squares never overflow or underflow.
    Returns `None` on division by zero, overflow, or positive underflow to float64 subnormal zero
    (never masks positive underflow as exact `0.0`).
    """
    if pk_den == 0.0 or l2_den_s == 0.0 or float(scale_den == 0):
        return None
    if pk_num == 0.0 or l2_num_s == 0.0 or float(scale_num == 0):
        return 0.0
    if not (
        np.isfinite(scale_num)
        and np.isfinite(scale_den)
        and math.isfinite(pk_num)
        and math.isfinite(l2_num_s)
        and math.isfinite(pk_den)
        and math.isfinite(l2_den_s)
        and pk_num > 0.0
        and l2_num_s > 0.0
        and pk_den > 0.0
        and l2_den_s > 0.0
    ):
        return None

    ms_n, es_n = _frexp_native(scale_num)
    mp_n, ep_n = _frexp_native(pk_num)
    ml_n, el_n = _frexp_native(l2_num_s)
    ms_d, es_d = _frexp_native(scale_den)
    mp_d, ep_d = _frexp_native(pk_den)
    ml_d, el_d = _frexp_native(l2_den_s)

    # Amplitude ratio = (scale_n * pk_n * l2_n) / (scale_d * pk_d * l2_d)
    amp_mant = (ms_n * mp_n * ml_n) / (ms_d * mp_d * ml_d)
    amp_exp = (es_n + ep_n + el_n) - (es_d + ep_d + el_d)
    # Energy ratio = amp^2 * (den_batch_div / num_batch_div)
    mb, eb = math.frexp(float(den_batch_div) / float(num_batch_div))
    e_mant = (amp_mant * amp_mant) * mb
    e_exp = 2 * amp_exp + eb
    # Normalize mantissa into [0.5, 1.0)
    mn, en = math.frexp(e_mant)
    total_exp = e_exp + en
    if total_exp > 1024:
        return None
    if total_exp < -1021:
        # Positive underflow below normal float64 range -> None (never fake exact 0.0)
        return None
    try:
        val = math.ldexp(mn, total_exp)
    except OverflowError:
        return None
    return _finite_or_none(val)


def _safe_factored_energy_ratio_db(
    scale_num: Any,
    pk_num: float,
    l2_num_s: float,
    scale_den: Any,
    pk_den: float,
    l2_den_s: float,
    *,
    den_batch_div: int = 1,
    num_batch_div: int = 1,
) -> Optional[float]:
    """Compute `10 * log10((||num||_F^2 / num_batch_div) / (||den||_F^2 / den_batch_div))` without overflow."""
    if pk_den == 0.0 or l2_den_s == 0.0 or float(scale_den == 0):
        return None
    if pk_num == 0.0 or l2_num_s == 0.0 or float(scale_num == 0):
        return None
    if not (
        np.isfinite(scale_num)
        and np.isfinite(scale_den)
        and math.isfinite(pk_num)
        and math.isfinite(l2_num_s)
        and math.isfinite(pk_den)
        and math.isfinite(l2_den_s)
        and pk_num > 0.0
        and l2_num_s > 0.0
        and pk_den > 0.0
        and l2_den_s > 0.0
    ):
        return None
    ms_n, es_n = _frexp_native(scale_num)
    mp_n, ep_n = _frexp_native(pk_num)
    ml_n, el_n = _frexp_native(l2_num_s)
    ms_d, es_d = _frexp_native(scale_den)
    mp_d, ep_d = _frexp_native(pk_den)
    ml_d, el_d = _frexp_native(l2_den_s)

    log2_amp = (
        (math.log2(ms_n) + es_n)
        + (math.log2(mp_n) + ep_n)
        + (math.log2(ml_n) + el_n)
        - (math.log2(ms_d) + es_d)
        - (math.log2(mp_d) + ep_d)
        - (math.log2(ml_d) + el_d)
    )
    log2_energy = 2.0 * log2_amp + math.log2(float(den_batch_div) / float(num_batch_div))
    db_val = 10.0 * log2_energy * math.log10(2.0)
    return _finite_or_none(db_val)


def _safe_scaled_norm_f64(scale_ext: Any, pk: float, norm_s: float) -> Optional[float]:
    """Compute `scale_ext * pk * norm_s` in float64 without overflow or positive-underflow masking."""
    if pk == 0.0 or norm_s == 0.0 or float(scale_ext == 0):
        return 0.0
    if not (np.isfinite(scale_ext) and math.isfinite(pk) and math.isfinite(norm_s)):
        return None
    ms, es = _frexp_native(scale_ext)
    mp, ep = _frexp_native(pk)
    mn, en = _frexp_native(norm_s)
    m, e_extra = math.frexp(ms * mp * mn)
    total_exp = es + ep + en + e_extra
    if total_exp > 1024 or total_exp < -1021:
        return None
    try:
        return _finite_or_none(math.ldexp(m, total_exp))
    except OverflowError:
        return None


def _factored_norm(
    arr: np.ndarray,
    scale_ext: Any = 1.0,
) -> Tuple[float, float, Optional[float], Optional[float]]:
    """Return `(pk, l2_scaled, l2_norm_or_none, rms_or_none)` without overflow/underflow.

    True Frobenius norm is `scale_ext * pk * l2_scaled`.
    """
    if arr.size == 0:
        return 0.0, 0.0, 0.0, 0.0
    if not _is_finite_array(arr):
        return float("nan"), float("nan"), None, None
    pk = _component_peak(arr)
    if not math.isfinite(pk):
        return float("nan"), float("nan"), None, None
    if pk == 0.0:
        return 0.0, 0.0, 0.0, 0.0
    scaled = _scale_array(arr, pk)
    l2_s, rms_s, _ = _safe_l2_and_rms(scaled)
    l2_val = _safe_scaled_norm_f64(scale_ext, pk, l2_s)
    rms_val = _safe_scaled_norm_f64(scale_ext, pk, rms_s)
    return pk, l2_s, l2_val, rms_val


def _prepare_wavefield(
    arr: Any,
    label: str,
) -> Tuple[np.ndarray, Dict[str, Any], Optional[np.ndarray], Optional[str], Any]:
    """Validate and copy a 1-D `(T,)`, 2-D `(D, T)`, or 3-D `(B, D, T)` wavefield strictly read-only.

    Extended-precision (`longdouble`/`clongdouble`) finite arrays are pre-scaled by their native
    peak before casting to `complex128` so valid `1e-400` or `1e+400` signals never silently
    underflow to `0` or overflow to `inf`.

    Returns `(arr_3d_c128_readonly, meta, orig_ndarray_ref_or_none, sha_before_or_none, scale_ext)`.
    """
    orig_ref = arr if isinstance(arr, np.ndarray) else None
    sha_before = array_sha256(orig_ref) if orig_ref is not None else None

    raw = np.asarray(arr)
    if not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.bool_):
        raise ValueError(f"{label} must have a numeric (real or complex) dtype, got {raw.dtype!r}")
    if raw.ndim not in (1, 2, 3):
        raise ValueError(
            f"{label} must be 1-D (T,), 2-D (D, T), or 3-D (B, D, T); got shape {raw.shape}"
        )
    if any(int(s) == 0 for s in raw.shape):
        raise ValueError(f"{label} must be non-empty along every axis; got shape {raw.shape}")

    orig_shape = tuple(int(s) for s in raw.shape)
    is_complex = bool(np.iscomplexobj(raw))
    all_finite_raw = _is_finite_array(raw)

    if raw.ndim == 1:
        view = raw[None, None, :]
        was_batched = False
    elif raw.ndim == 2:
        view = raw[None, :, :]
        was_batched = False
    else:
        view = raw
        was_batched = True

    scale_ext: Any = 1.0
    if _is_ext_dtype(view) and all_finite_raw:
        pk_nat = _component_peak_native(view)
        if np.isfinite(pk_nat) and pk_nat > 0:
            scale_ext = pk_nat
            view_work = _scale_array(view, pk_nat)
        else:
            view_work = view
    else:
        view_work = view

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        arr_c = np.array(view_work, dtype=np.complex128, copy=True, order="C")
    all_finite = bool(all_finite_raw and _is_finite_array(arr_c))
    arr_c.setflags(write=False)

    meta = {
        "orig_shape": list(orig_shape),
        "normalized_shape": [int(s) for s in arr_c.shape],
        "was_batched": was_batched,
        "is_complex": is_complex,
        "orig_dtype": str(raw.dtype),
        "all_finite": all_finite,
    }
    return arr_c, meta, orig_ref, sha_before, scale_ext


def _prepare_support_mask(support_mask: Optional[Any], D: int) -> Optional[np.ndarray]:
    if support_mask is None:
        return None
    m_raw = np.asarray(support_mask)
    if m_raw.ndim != 1 or int(m_raw.shape[0]) != int(D):
        raise ValueError(
            f"support_mask must be 1-D with length D={D}; got shape {m_raw.shape}"
        )
    if np.issubdtype(m_raw.dtype, np.bool_):
        m_bool = np.array(m_raw, dtype=np.bool_, copy=True)
    elif np.issubdtype(m_raw.dtype, np.number) and not np.iscomplexobj(m_raw):
        if not bool(np.all(np.isfinite(m_raw))):
            raise ValueError("support_mask must contain only finite values")
        # Compare natively without float64 cast so longdouble 1e-400 / 1e400 never underflow/overflow
        m_bool = np.array(m_raw > 0, dtype=np.bool_, copy=True)
    else:
        raise ValueError(f"support_mask must be boolean or real numeric, got dtype {m_raw.dtype!r}")
    if not bool(np.any(m_bool)):
        raise ValueError("support_mask has zero active channels")
    m_bool.setflags(write=False)
    return m_bool


def _compute_support_leakage(
    arr_2d: np.ndarray,
    mask: np.ndarray,
    scale_ext: Any = 1.0,
) -> Dict[str, Any]:
    """Compute exact overflow-safe out-of-support energy fraction & max |val| on a 2-D `(D, T)` wave."""
    active_count = int(np.sum(mask))
    out_mask = ~mask
    out_count = int(np.sum(out_mask))
    if out_count == 0:
        return {
            "active_channel_count": active_count,
            "out_of_support_channel_count": 0,
            "out_of_support_energy_frac": 0.0,
            "out_of_support_max_abs": 0.0,
        }
    pk_all, l2_all_s, _, _ = _factored_norm(arr_2d, scale_ext=scale_ext)
    out_slice = arr_2d[out_mask, :]
    pk_out, l2_out_s, _, _ = _factored_norm(out_slice, scale_ext=scale_ext)
    if not (math.isfinite(pk_all) and math.isfinite(pk_out)):
        efrac = None
        max_abs_out = None
    else:
        if pk_out == 0.0:
            max_abs_out: Optional[float] = 0.0
        else:
            s_out = _scale_array(out_slice, pk_out)
            pk_mag_s = float(np.max(np.hypot(s_out.real, s_out.imag)))
            max_abs_out = _safe_scaled_norm_f64(scale_ext, pk_out, pk_mag_s)
        if pk_all == 0.0:
            efrac = None
        elif pk_out == 0.0:
            efrac = 0.0
        else:
            ratio = (pk_out / pk_all) * (l2_out_s / l2_all_s)
            efrac = _finite_or_none(_clamp(ratio * ratio, 0.0, 1.0))
    return {
        "active_channel_count": active_count,
        "out_of_support_channel_count": out_count,
        "out_of_support_energy_frac": efrac,
        "out_of_support_max_abs": max_abs_out,
    }


def _lag_tie_key(lag: int) -> Tuple[int, int, int]:
    """Consistent lag tie-break: smaller |lag|, then non-negative (+k over -k)."""
    return (abs(int(lag)), 0 if int(lag) >= 0 else 1, int(lag))


def _select_best_point(
    points: List[Dict[str, Any]],
    metric_key: str,
    *,
    tol: float = 1e-12,
    require_nonzero_overlap: bool = True,
) -> Optional[Dict[str, Any]]:
    """Select the optimal lag point for `metric_key` with deterministic tie-breaking.

    When `require_nonzero_overlap=True` (default), points where `re_overlap is None` (zero
    overlapping slice energy) are excluded so silent lags can never hijack selection.
    Tie-break priority within `tol` of the maximum:
      1. smaller `|lag|` (prefers `lag == 0` on periodic signals),
      2. larger `overlap_len` (prefers full window overlap over truncated edges),
      3. non-negative lag (`+k` over `-k`),
      4. larger `re_full` (when defined).
    """
    valid = [
        p
        for p in points
        if p.get(metric_key) is not None
        and (not require_nonzero_overlap or p.get("re_overlap") is not None)
    ]
    if not valid:
        return None
    best_val = max(float(p[metric_key]) for p in valid)
    cands = [p for p in valid if float(p[metric_key]) >= best_val - tol]
    chosen = min(
        cands,
        key=lambda p: (
            abs(int(p["lag"])),
            -int(p["overlap_len"]),
            0 if int(p["lag"]) >= 0 else 1,
            -(float(p["re_full"]) if p.get("re_full") is not None else -2.0),
            int(p["lag"]),
        ),
    )
    return dict(chosen)


def _select_best_inphase_full(
    points: List[Dict[str, Any]],
    *,
    tol: float = 1e-12,
) -> Optional[Dict[str, Any]]:
    """Select energy-weighted best in-phase lag without silent-lag or anti-phase shrinkage inversion.

    - Excludes silent overlaps (`re_overlap is None`).
    - When any valid lag has strictly positive `re_full > 0.0`, maximizes `re_full`.
    - When ALL valid lags have `re_full <= 0.0` (e.g., global polarity inversion `-S`), avoids
      signed-shrinkage truncation inversion (where smaller overlap makes negative `re_full` closer
      to zero) by maximizing `re_overlap` (tie-breaking toward `lag=0` and larger `overlap_len`).
    """
    valid = [p for p in points if p.get("re_overlap") is not None and p.get("re_full") is not None]
    if not valid:
        return None
    if any(float(p["re_full"]) > 0.0 for p in valid):
        return _select_best_point(valid, "re_full", tol=tol, require_nonzero_overlap=True)
    return _select_best_point(valid, "re_overlap", tol=tol, require_nonzero_overlap=True)


def _coverage_weight(point: Optional[Dict[str, Any]]) -> float:
    """Return `max(source_energy_frac, target_energy_frac)` in `[0, 1]` for 1-frame noise immunity.

    Remains `1.0` for full-template sliding inside an arbitrarily long recording (`T_a >> T_b`),
    equals `5/8 = 0.625` for a 5/8 stub overlap, and collapses to `1/T` at spurious 1-frame edges.
    """
    if point is None:
        return 0.0
    ea = point.get("source_energy_frac")
    eb = point.get("target_energy_frac")
    vals = [float(v) for v in (ea, eb) if v is not None and math.isfinite(float(v))]
    return max(vals) if vals else 0.0


def _classify_alignment(
    *,
    all_finite: bool,
    source_silent: bool,
    target_silent: bool,
    zero_lag: Optional[Dict[str, Any]],
    best_inphase: Optional[Dict[str, Any]],
    best_coherent: Optional[Dict[str, Any]],
    best_env: Optional[Dict[str, Any]],
    boundary_truncated: Optional[bool],
) -> str:
    """Transparent, threshold-documented classification of the primary alignment failure/state.

    Anchored on non-silent energy-weighted (`*_full`) peaks AND gated on coverage-weighted
    correlation (`metric_overlap * max(source_energy_frac, target_energy_frac) >= 0.15`) so
    spurious 1-frame edge noise cannot hijack diagnosis even when `min_overlap=1`.
    Phase scrambling uses centered envelope correlation (`env_corr_overlap`) so independent
    Gaussian noise (`mag_only ~ pi/4`, `env_corr ~ 0`) classifies cleanly as `"low_correlation"`.
    """
    if not all_finite:
        return "non_finite"
    if source_silent or target_silent or best_inphase is None:
        return "energy_silent"

    t_align = DIAGNOSIS_THRESHOLDS["aligned_min_re"]
    t_sig = DIAGNOSIS_THRESHOLDS["signal_min_corr"]
    t_cov = DIAGNOSIS_THRESHOLDS["min_coverage_weighted_corr"]
    t_lag = DIAGNOSIS_THRESHOLDS["lag_gain_thresh"]
    t_phase = DIAGNOSIS_THRESHOLDS["phase_gap_thresh"]
    t_scram = DIAGNOSIS_THRESHOLDS["scramble_gap_thresh"]
    t_env = DIAGNOSIS_THRESHOLDS["scramble_min_env_corr"]

    z_re = zero_lag.get("re_overlap") if zero_lag is not None else None
    z_abs = zero_lag.get("abs_overlap") if zero_lag is not None else None
    b_re = best_inphase.get("re_overlap")
    b_lag = int(best_inphase["lag"])
    b_abs = best_coherent.get("abs_overlap") if best_coherent is not None else None
    c_lag = int(best_coherent["lag"]) if best_coherent is not None else 0
    b_env = best_env.get("env_corr_overlap") if best_env is not None else None

    if b_re is None:
        return "energy_silent"

    re_cov = float(b_re) * _coverage_weight(best_inphase)
    abs_cov = float(b_abs) * _coverage_weight(best_coherent) if b_abs is not None else 0.0
    env_cov = float(b_env) * _coverage_weight(best_env) if b_env is not None else 0.0

    # 1. Global phase rotation (coherent complex match strong, in-phase suppressed)
    if (
        b_abs is not None
        and b_abs >= t_sig
        and abs_cov >= t_cov
        and b_re < t_align
        and (b_abs - b_re) >= t_phase
    ):
        if c_lag != 0 and (z_abs is None or (b_abs - z_abs) >= t_lag):
            return "lag_misaligned_and_phase_rotated"
        return "global_phase_rotated"

    # 2. Internal relative-phase scrambling (centered envelope preserved, coherent complex collapsed)
    if (
        b_env is not None
        and b_abs is not None
        and b_env >= t_env
        and env_cov >= t_cov
        and b_abs < t_align
        and (b_env - b_abs) >= t_scram
    ):
        return "internal_phase_scrambled"

    # 3. Temporal lag misalignment (and optional boundary truncation)
    if (
        b_lag != 0
        and b_re >= t_sig
        and re_cov >= t_cov
        and (z_re is None or (b_re - z_re) >= t_lag)
    ):
        return "lag_misaligned_and_truncated" if boundary_truncated else "lag_misaligned"

    # 4. Aligned at zero lag
    if z_re is not None and z_re >= t_align and (float(z_re) * _coverage_weight(zero_lag)) >= t_cov:
        return "aligned_zero_lag"

    # 5. Aligned at best lag
    if b_re >= t_align and re_cov >= t_cov:
        return "aligned_with_truncation" if boundary_truncated else "aligned"

    return "low_correlation"


def _centered_envelope_corr(ma: np.ndarray, mb: np.ndarray, na: float, nb: float) -> float:
    """Centered Pearson correlation of non-negative envelopes `(ma, mb)` with M2 constant-envelope guard.

    Returns:
      - `1.0` if both envelopes are constant-modulus (e.g. unit-amplitude phasors `|S| == const`).
      - `0.0` if exactly one envelope is constant-modulus and the other varies.
      - Exact Pearson correlation in `[-1.0, 1.0]` when both vary.
    """
    ma_c = ma - float(np.mean(ma))
    mb_c = mb - float(np.mean(mb))
    n_ma_c = float(np.sqrt(np.sum(ma_c * ma_c)))
    n_mb_c = float(np.sqrt(np.sum(mb_c * mb_c)))
    const_a = n_ma_c <= 1e-12 * max(1.0, na)
    const_b = n_mb_c <= 1e-12 * max(1.0, nb)
    if const_a and const_b:
        return 1.0
    if const_a or const_b:
        return 0.0
    return _clamp(float(np.sum(ma_c * mb_c)) / (n_ma_c * n_mb_c), -1.0, 1.0)


def _evaluate_single_pair(
    a_full: np.ndarray,
    b_full: np.ndarray,
    *,
    scale_ext_a: Any,
    scale_ext_b: Any,
    lags: List[int],
    phase_floor: float,
    support_mask: Optional[np.ndarray],
    include_per_channel: bool,
) -> Dict[str, Any]:
    """Compute exact lag curves, summary, and optional per-channel dispersion for one `(D, T)` pair."""
    D_orig, T_a = int(a_full.shape[0]), int(a_full.shape[1])
    T_b = int(b_full.shape[1])
    min_T = min(T_a, T_b)

    support_audit: Optional[Dict[str, Any]] = None
    if support_mask is not None:
        src_leak = _compute_support_leakage(a_full, support_mask, scale_ext=scale_ext_a)
        tgt_leak = _compute_support_leakage(b_full, support_mask, scale_ext=scale_ext_b)
        support_audit = {
            "active_channel_count": src_leak["active_channel_count"],
            "out_of_support_channel_count": src_leak["out_of_support_channel_count"],
            "source_out_of_support_energy_frac": src_leak["out_of_support_energy_frac"],
            "source_out_of_support_max_abs": src_leak["out_of_support_max_abs"],
            "target_out_of_support_energy_frac": tgt_leak["out_of_support_energy_frac"],
            "target_out_of_support_max_abs": tgt_leak["out_of_support_max_abs"],
        }
        a_act = a_full[support_mask, :]
        b_act = b_full[support_mask, :]
    else:
        a_act = a_full
        b_act = b_full

    D_act = int(a_act.shape[0])
    pk_a_all, l2_a_all_s, l2_a_all, rms_a_all = _factored_norm(a_act, scale_ext=scale_ext_a)
    pk_b_all, l2_b_all_s, l2_b_all, rms_b_all = _factored_norm(b_act, scale_ext=scale_ext_b)
    src_silent = bool(pk_a_all == 0.0)
    tgt_silent = bool(pk_b_all == 0.0)
    either_full_silent = src_silent or tgt_silent

    points: List[Dict[str, Any]] = []
    for tau in lags:
        a0 = max(0, tau)
        b0 = max(0, -tau)
        ov_len = min(T_a - a0, T_b - b0)
        ov_frac = float(ov_len) / float(min_T)
        a_sl = a_act[:, a0 : a0 + ov_len]
        b_sl = b_act[:, b0 : b0 + ov_len]

        pk_a_sl, l2_a_sl_s, _, _ = _factored_norm(a_sl)
        pk_b_sl, l2_b_sl_s, _, _ = _factored_norm(b_sl)

        # Energy coverage fractions (overflow/underflow-safe because pk_sl <= pk_all)
        if src_silent:
            r_norm_a = 0.0
            e_frac_a: Optional[float] = None
        elif pk_a_sl == 0.0:
            r_norm_a = 0.0
            e_frac_a = 0.0
        else:
            r_norm_a = (pk_a_sl / pk_a_all) * (l2_a_sl_s / l2_a_all_s)
            e_frac_a = _finite_or_none(_clamp(r_norm_a * r_norm_a, 0.0, 1.0))

        if tgt_silent:
            r_norm_b = 0.0
            e_frac_b: Optional[float] = None
        elif pk_b_sl == 0.0:
            r_norm_b = 0.0
            e_frac_b = 0.0
        else:
            r_norm_b = (pk_b_sl / pk_b_all) * (l2_b_sl_s / l2_b_all_s)
            e_frac_b = _finite_or_none(_clamp(r_norm_b * r_norm_b, 0.0, 1.0))

        if pk_a_sl == 0.0 or pk_b_sl == 0.0:
            re_ov = None
            im_ov = None
            abs_ov = None
            phase_rad = None
            mag_ov = None
            env_ov = None
            re_full = None if either_full_silent else 0.0
            im_full = None if either_full_silent else 0.0
            abs_full = None if either_full_silent else 0.0
            mag_full = None if either_full_silent else 0.0
            env_full = None if either_full_silent else 0.0
        else:
            sa = _scale_array(a_sl, pk_a_sl)
            sb = _scale_array(b_sl, pk_b_sl)
            denom = l2_a_sl_s * l2_b_sl_s
            ip = np.vdot(sa, sb)
            re_raw = float(ip.real) / denom
            im_raw = float(ip.imag) / denom
            abs_raw = math.hypot(re_raw, im_raw)

            re_ov = _finite_or_none(_clamp(re_raw, -1.0, 1.0))
            im_ov = _finite_or_none(_clamp(im_raw, -1.0, 1.0))
            abs_ov = _finite_or_none(_clamp(abs_raw, 0.0, 1.0))
            if abs_ov is not None and abs_ov > phase_floor:
                phase_rad = _finite_or_none(math.atan2(im_raw, re_raw))
            else:
                phase_rad = None

            ma = np.hypot(sa.real, sa.imag)
            mb = np.hypot(sb.real, sb.imag)
            mag_raw = float(np.sum(ma * mb)) / denom
            mag_ov = _finite_or_none(_clamp(mag_raw, 0.0, 1.0))
            env_raw = _centered_envelope_corr(ma, mb, l2_a_sl_s, l2_b_sl_s)
            env_ov = _finite_or_none(env_raw)

            scale_full = r_norm_a * r_norm_b
            re_full = _finite_or_none(_clamp(re_raw * scale_full, -1.0, 1.0))
            im_full = _finite_or_none(_clamp(im_raw * scale_full, -1.0, 1.0))
            abs_full = _finite_or_none(_clamp(abs_raw * scale_full, 0.0, 1.0))
            mag_full = _finite_or_none(_clamp(mag_raw * scale_full, 0.0, 1.0))
            env_full = _finite_or_none(_clamp(env_raw * scale_full, -1.0, 1.0))

        points.append(
            {
                "lag": int(tau),
                "source_start": int(a0),
                "target_start": int(b0),
                "overlap_len": int(ov_len),
                "overlap_frac_min": _finite_or_none(ov_frac),
                "re_overlap": re_ov,
                "im_overlap": im_ov,
                "abs_overlap": abs_ov,
                "phase_offset_rad": phase_rad,
                "mag_only_overlap": mag_ov,
                "env_corr_overlap": env_ov,
                "re_full": re_full,
                "im_full": im_full,
                "abs_full": abs_full,
                "mag_only_full": mag_full,
                "env_corr_full": env_full,
                "source_energy_frac": e_frac_a,
                "target_energy_frac": e_frac_b,
            }
        )

    zero_pt = next((dict(p) for p in points if int(p["lag"]) == 0), None)
    best_re_ov = _select_best_point(points, "re_overlap")
    best_re_full = _select_best_inphase_full(points)
    best_abs_ov = _select_best_point(points, "abs_overlap")
    best_abs_full = _select_best_point(points, "abs_full")
    best_mag_ov = _select_best_point(points, "mag_only_overlap")
    best_mag_full = _select_best_point(points, "mag_only_full")
    best_env_full = _select_best_point(points, "env_corr_full")

    lag_shift_inphase_gain = (
        _finite_or_none(best_re_full["re_overlap"] - zero_pt["re_overlap"])
        if (best_re_full is not None and zero_pt is not None and zero_pt["re_overlap"] is not None)
        else None
    )
    lag_shift_full_gain = (
        _finite_or_none(best_re_full["re_full"] - zero_pt["re_full"])
        if (best_re_full is not None and zero_pt is not None and zero_pt["re_full"] is not None)
        else None
    )
    global_phase_rotation_gap = (
        _finite_or_none(best_abs_full["abs_overlap"] - best_re_full["re_overlap"])
        if (best_abs_full is not None and best_re_full is not None)
        else None
    )
    internal_phase_scramble_gap = (
        _finite_or_none(best_env_full["env_corr_overlap"] - best_abs_full["abs_overlap"])
        if (best_env_full is not None and best_abs_full is not None)
        else None
    )

    boundary_truncated = (
        bool(int(best_re_full["overlap_len"]) < min_T) if best_re_full is not None else None
    )
    target_energy_clipped = (
        _finite_or_none(_clamp(1.0 - float(best_re_full["target_energy_frac"]), 0.0, 1.0))
        if (best_re_full is not None and best_re_full["target_energy_frac"] is not None)
        else None
    )
    source_energy_clipped = (
        _finite_or_none(_clamp(1.0 - float(best_re_full["source_energy_frac"]), 0.0, 1.0))
        if (best_re_full is not None and best_re_full["source_energy_frac"] is not None)
        else None
    )

    e_ratio = _safe_factored_energy_ratio(
        scale_ext_b, pk_b_all, l2_b_all_s, scale_ext_a, pk_a_all, l2_a_all_s
    )
    e_ratio_db = _safe_factored_energy_ratio_db(
        scale_ext_b, pk_b_all, l2_b_all_s, scale_ext_a, pk_a_all, l2_a_all_s
    )

    diagnosis = _classify_alignment(
        all_finite=True,
        source_silent=src_silent,
        target_silent=tgt_silent,
        zero_lag=zero_pt,
        best_inphase=best_re_full,
        best_coherent=best_abs_full,
        best_env=best_env_full,
        boundary_truncated=boundary_truncated,
    )

    # Optional per-channel lag dispersion (exposes dispersive group-delay across channels)
    per_channel: Optional[Dict[str, Any]] = None
    if include_per_channel and D_act <= 256:
        ch_lags: List[Optional[int]] = []
        ch_best_re: List[Optional[float]] = []
        for d in range(D_act):
            ad = a_act[d : d + 1, :]
            bd = b_act[d : d + 1, :]
            pka_d, l2a_d_s, _, _ = _factored_norm(ad)
            pkb_d, l2b_d_s, _, _ = _factored_norm(bd)
            if pka_d == 0.0 or pkb_d == 0.0:
                ch_lags.append(None)
                ch_best_re.append(None)
                continue
            c_pts: List[Dict[str, Any]] = []
            for tau in lags:
                a0 = max(0, tau)
                b0 = max(0, -tau)
                ov_len = min(T_a - a0, T_b - b0)
                asl = ad[:, a0 : a0 + ov_len]
                bsl = bd[:, b0 : b0 + ov_len]
                pa, na_s, _, _ = _factored_norm(asl)
                pb, nb_s, _, _ = _factored_norm(bsl)
                if pa == 0.0 or pb == 0.0:
                    continue
                sa_d = _scale_array(asl, pa)
                sb_d = _scale_array(bsl, pb)
                re_d = _clamp(float(np.vdot(sa_d, sb_d).real) / (na_s * nb_s), -1.0, 1.0)
                rn_a = (pa / pka_d) * (na_s / l2a_d_s)
                rn_b = (pb / pkb_d) * (nb_s / l2b_d_s)
                re_full_d = _clamp(re_d * rn_a * rn_b, -1.0, 1.0)
                c_pts.append(
                    {
                        "lag": int(tau),
                        "overlap_len": int(ov_len),
                        "re_overlap": re_d,
                        "re_full": re_full_d,
                    }
                )
            best_d = _select_best_inphase_full(c_pts)
            if best_d is None:
                ch_lags.append(None)
                ch_best_re.append(None)
            else:
                ch_lags.append(int(best_d["lag"]))
                ch_best_re.append(_finite_or_none(best_d["re_overlap"]))

        valid_lags = [int(x) for x in ch_lags if x is not None]
        if len(valid_lags) >= 2:
            arr_l = np.asarray(valid_lags, dtype=np.float64)
            ch_std = _finite_or_none(float(np.std(arr_l)))
            ch_span = int(max(valid_lags) - min(valid_lags))
        elif len(valid_lags) == 1:
            ch_std = 0.0
            ch_span = 0
        else:
            ch_std = None
            ch_span = None

        if valid_lags:
            counts: Dict[int, int] = {}
            for lv in valid_lags:
                counts[lv] = counts.get(lv, 0) + 1
            max_cnt = max(counts.values())
            modal_lag = min((k for k, v in counts.items() if v == max_cnt), key=_lag_tie_key)
            modal_agree = _finite_or_none(float(max_cnt) / float(len(valid_lags)))
        else:
            modal_lag = None
            modal_agree = None

        per_channel = {
            "n_active_channels": D_act,
            "n_non_silent_channels": len(valid_lags),
            "best_inphase_lag_per_channel": ch_lags,
            "best_inphase_re_per_channel": ch_best_re,
            "channel_lag_modal": modal_lag,
            "channel_lag_modal_agreement_frac": modal_agree,
            "channel_lag_std": ch_std,
            "channel_lag_span": ch_span,
        }

    curves = {
        "lags": [int(p["lag"]) for p in points],
        "overlap_len": [int(p["overlap_len"]) for p in points],
        "overlap_frac_min": [p["overlap_frac_min"] for p in points],
        "re_overlap": [p["re_overlap"] for p in points],
        "im_overlap": [p["im_overlap"] for p in points],
        "abs_overlap": [p["abs_overlap"] for p in points],
        "phase_offset_rad": [p["phase_offset_rad"] for p in points],
        "mag_only_overlap": [p["mag_only_overlap"] for p in points],
        "env_corr_overlap": [p["env_corr_overlap"] for p in points],
        "re_full": [p["re_full"] for p in points],
        "im_full": [p["im_full"] for p in points],
        "abs_full": [p["abs_full"] for p in points],
        "mag_only_full": [p["mag_only_full"] for p in points],
        "env_corr_full": [p["env_corr_full"] for p in points],
        "source_energy_frac": [p["source_energy_frac"] for p in points],
        "target_energy_frac": [p["target_energy_frac"] for p in points],
    }

    summary = {
        "source_l2_norm": l2_a_all,
        "source_rms": rms_a_all,
        "target_l2_norm": l2_b_all,
        "target_rms": rms_b_all,
        "energy_ratio_target_over_source": e_ratio,
        "energy_ratio_db": e_ratio_db,
        "window_length_ratio_target_over_source": _finite_or_none(float(T_b) / float(T_a)),
        "zero_lag": zero_pt,
        "best_inphase_overlap": best_re_ov,
        "best_inphase_full": best_re_full,
        "best_coherent_overlap": best_abs_ov,
        "best_coherent_full": best_abs_full,
        "best_mag_only_overlap": best_mag_ov,
        "best_mag_only_full": best_mag_full,
        "best_env_corr_full": best_env_full,
        "lag_shift_inphase_gain": lag_shift_inphase_gain,
        "lag_shift_full_gain": lag_shift_full_gain,
        "global_phase_rotation_gap": global_phase_rotation_gap,
        "internal_phase_scramble_gap": internal_phase_scramble_gap,
        "boundary_truncated_at_best_inphase": boundary_truncated,
        "target_energy_clipped_at_best_inphase": target_energy_clipped,
        "source_energy_clipped_at_best_inphase": source_energy_clipped,
        "primary_alignment_diagnosis": diagnosis,
    }

    return {
        "n_channels_total": D_orig,
        "n_channels_active": D_act,
        "curves": curves,
        "summary": summary,
        "support_audit": support_audit,
        "per_channel": per_channel,
    }


def _agg_optional_floats(vals: Sequence[Optional[float]]) -> Dict[str, Optional[float]]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    if not clean:
        return {"n_valid": 0, "mean": None, "std": None, "min": None, "median": None, "max": None}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "n_valid": int(arr.size),
        "mean": _finite_or_none(float(np.mean(arr))),
        "std": _finite_or_none(float(np.std(arr))),
        "min": _finite_or_none(float(np.min(arr))),
        "median": _finite_or_none(float(np.median(arr))),
        "max": _finite_or_none(float(np.max(arr))),
    }


def _empty_summary_schema(diagnosis: str) -> Dict[str, Any]:
    return {
        "source_l2_norm": None,
        "source_rms": None,
        "target_l2_norm": None,
        "target_rms": None,
        "energy_ratio_target_over_source": None,
        "energy_ratio_db": None,
        "window_length_ratio_target_over_source": None,
        "zero_lag": None,
        "best_inphase_overlap": None,
        "best_inphase_full": None,
        "best_coherent_overlap": None,
        "best_coherent_full": None,
        "best_mag_only_overlap": None,
        "best_mag_only_full": None,
        "best_env_corr_full": None,
        "lag_shift_inphase_gain": None,
        "lag_shift_full_gain": None,
        "global_phase_rotation_gap": None,
        "internal_phase_scramble_gap": None,
        "boundary_truncated_at_best_inphase": None,
        "target_energy_clipped_at_best_inphase": None,
        "source_energy_clipped_at_best_inphase": None,
        "primary_alignment_diagnosis": diagnosis,
    }


# ---------------------------------------------------------------------------------------------
# Public Instrument 1: Pairwise Complex Lag-Correlation & Window Alignment Probe
# ---------------------------------------------------------------------------------------------

def probe_complex_lag_alignment(
    source: np.ndarray,
    target: np.ndarray,
    *,
    max_lag: Optional[int] = None,
    min_overlap: Optional[int] = None,
    support_mask: Optional[np.ndarray] = None,
    phase_floor: float = 1e-9,
    include_per_channel: bool = True,
    source_name: str = "source",
    target_name: str = "target",
) -> Dict[str, Any]:
    """Measure exact complex cross-correlation & temporal-window alignment between two wavefields.

    Parameters
    ----------
    source, target
        Numeric (complex or real) spatiotemporal wavefields of shape ``(T,)``, ``(D, T)``, or
        ``(B, D, T)`` with time on the LAST axis. Supports paired batches ``(B, D, T_a)`` vs
        ``(B, D, T_b)`` and template broadcasting ``(B, D, T_a)`` vs ``(D, T_b)`` (or vice versa).
    max_lag
        Optional non-negative integer limiting scanned lags to ``[-max_lag, +max_lag]``.
        ``None`` scans every valid lag with ``overlap_len >= min_overlap``.
    min_overlap
        Minimum overlapping frames required at each lag (``1 <= min_overlap <= min(T_a, T_b)``).
        When ``None`` (default), uses ``max(1, ceil(0.5 * min(T_a, T_b)))`` (at least 50% of the
        shorter window) so partial stub-truncation overlaps remain visible while 1-frame edge
        artifacts are excluded. Use ``min_overlap=min(T_a, T_b)`` for strict full-template sliding,
        or ``min_overlap=1`` for full-support edge scanning (primary diagnostics remain immune to
        spurious 1-frame edge noise via coverage-weighted gating).
    support_mask
        Optional 1-D ``(D,)`` boolean/numeric channel mask. Restricts lag-correlation to active
        channels and audits out-of-support energy leakage on both ``source`` and ``target``.
    phase_floor
        Minimum ``abs_overlap`` required before reporting ``phase_offset_rad`` (else ``None``).
    include_per_channel
        When ``True`` and ``D_active <= 256`` (single-pair mode), also computes per-channel
        optimal in-phase lag dispersion.
    source_name, target_name
        Human-readable labels embedded in the returned payload.
    """
    if isinstance(phase_floor, (bool, np.bool_)) or not isinstance(
        phase_floor, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"phase_floor must be a finite real number in [0, 1), got {phase_floor!r}")
    pf = float(phase_floor)
    if not (math.isfinite(pf) and 0.0 <= pf < 1.0):
        raise ValueError(f"phase_floor must be finite in [0, 1), got {phase_floor!r}")
    if min_overlap is not None:
        if (
            isinstance(min_overlap, (bool, np.bool_))
            or not isinstance(min_overlap, (int, np.integer))
            or int(min_overlap) < 1
        ):
            raise ValueError(f"min_overlap must be an integer >= 1 or None, got {min_overlap!r}")
    if max_lag is not None:
        if (
            isinstance(max_lag, (bool, np.bool_))
            or not isinstance(max_lag, (int, np.integer))
            or int(max_lag) < 0
        ):
            raise ValueError(f"max_lag must be a non-negative integer or None, got {max_lag!r}")
        max_lag_i: Optional[int] = int(max_lag)
    else:
        max_lag_i = None

    src_3d, src_meta, src_ref, src_sha_before, scale_ext_a = _prepare_wavefield(source, "source")
    tgt_3d, tgt_meta, tgt_ref, tgt_sha_before, scale_ext_b = _prepare_wavefield(target, "target")

    B_a, D_a, T_a = src_3d.shape
    B_b, D_b, T_b = tgt_3d.shape
    if D_a != D_b:
        raise ValueError(f"Channel dimension mismatch: source D={D_a} vs target D={D_b}")
    if not (B_a == B_b or B_a == 1 or B_b == 1):
        raise ValueError(f"Batch dimension mismatch: source B={B_a} vs target B={B_b}")
    min_T = min(T_a, T_b)
    if min_overlap is None:
        min_ov = max(1, int(math.ceil(0.5 * float(min_T))))
        min_ov_policy = "auto_half_min_window"
    else:
        min_ov = int(min_overlap)
        min_ov_policy = "explicit"
    if min_ov > min_T:
        raise ValueError(
            f"min_overlap ({min_ov}) exceeds min(T_source={T_a}, T_target={T_b})={min_T}"
        )

    mask_bool = _prepare_support_mask(support_mask, D_a)

    lag_lo = -(T_b - min_ov)
    lag_hi = T_a - min_ov
    if max_lag_i is not None:
        lag_lo = max(lag_lo, -max_lag_i)
        lag_hi = min(lag_hi, max_lag_i)
    lags = list(range(lag_lo, lag_hi + 1))

    B_eff = max(B_a, B_b)
    batched = bool(src_meta["was_batched"] or tgt_meta["was_batched"])
    all_finite = bool(src_meta["all_finite"] and tgt_meta["all_finite"])

    def _check_readonly() -> bool:
        ok_s = (src_sha_before == array_sha256(src_ref)) if src_ref is not None else True
        ok_t = (tgt_sha_before == array_sha256(tgt_ref)) if tgt_ref is not None else True
        return bool(ok_s and ok_t)

    if not all_finite:
        empty_curves = {
            "lags": lags,
            "overlap_len": [int(min(T_a - max(0, t), T_b - max(0, -t))) for t in lags],
            "overlap_frac_min": [
                float(min(T_a - max(0, t), T_b - max(0, -t))) / float(min_T) for t in lags
            ],
            "re_overlap": [None for _ in lags],
            "im_overlap": [None for _ in lags],
            "abs_overlap": [None for _ in lags],
            "phase_offset_rad": [None for _ in lags],
            "mag_only_overlap": [None for _ in lags],
            "env_corr_overlap": [None for _ in lags],
            "re_full": [None for _ in lags],
            "im_full": [None for _ in lags],
            "abs_full": [None for _ in lags],
            "mag_only_full": [None for _ in lags],
            "env_corr_full": [None for _ in lags],
            "source_energy_frac": [None for _ in lags],
            "target_energy_frac": [None for _ in lags],
        }
        return sanitize_for_strict_json(
            {
                "kind": "bugscope_complex_lag_alignment",
                "schema_version": "1.0",
                "source_name": str(source_name),
                "target_name": str(target_name),
                "lag_convention": LAG_SIGN_CONVENTION,
                "diagnosis_thresholds": dict(DIAGNOSIS_THRESHOLDS),
                "all_finite": False,
                "non_finite_input": True,
                "read_only_ok": _check_readonly(),
                "batched": batched,
                "n_samples": int(B_eff),
                "n_channels_total": int(D_a),
                "n_channels_active": int(np.sum(mask_bool)) if mask_bool is not None else int(D_a),
                "source_shape": src_meta["orig_shape"],
                "target_shape": tgt_meta["orig_shape"],
                "source_temporal_len": int(T_a),
                "target_temporal_len": int(T_b),
                "source_is_complex": src_meta["is_complex"],
                "target_is_complex": tgt_meta["is_complex"],
                "min_overlap": min_ov,
                "min_overlap_policy": min_ov_policy,
                "max_lag": max_lag_i,
                "n_lags": len(lags),
                "curves": empty_curves,
                "summary": _empty_summary_schema("non_finite"),
                "support_audit": None,
                "per_channel": None,
                "batch_stats": None,
                "sample_summaries": None,
            }
        )

    if B_eff == 1 and not batched:
        single = _evaluate_single_pair(
            src_3d[0],
            tgt_3d[0],
            scale_ext_a=scale_ext_a,
            scale_ext_b=scale_ext_b,
            lags=lags,
            phase_floor=pf,
            support_mask=mask_bool,
            include_per_channel=bool(include_per_channel),
        )
        return sanitize_for_strict_json(
            {
                "kind": "bugscope_complex_lag_alignment",
                "schema_version": "1.0",
                "source_name": str(source_name),
                "target_name": str(target_name),
                "lag_convention": LAG_SIGN_CONVENTION,
                "diagnosis_thresholds": dict(DIAGNOSIS_THRESHOLDS),
                "all_finite": True,
                "non_finite_input": False,
                "read_only_ok": _check_readonly(),
                "batched": False,
                "n_samples": 1,
                "n_channels_total": single["n_channels_total"],
                "n_channels_active": single["n_channels_active"],
                "source_shape": src_meta["orig_shape"],
                "target_shape": tgt_meta["orig_shape"],
                "source_temporal_len": int(T_a),
                "target_temporal_len": int(T_b),
                "source_is_complex": src_meta["is_complex"],
                "target_is_complex": tgt_meta["is_complex"],
                "min_overlap": min_ov,
                "min_overlap_policy": min_ov_policy,
                "max_lag": max_lag_i,
                "n_lags": len(lags),
                "curves": single["curves"],
                "summary": single["summary"],
                "support_audit": single["support_audit"],
                "per_channel": single["per_channel"],
                "batch_stats": None,
                "sample_summaries": None,
            }
        )

    # Batched evaluation
    per_sample_results = [
        _evaluate_single_pair(
            src_3d[i if B_a > 1 else 0],
            tgt_3d[i if B_b > 1 else 0],
            scale_ext_a=scale_ext_a,
            scale_ext_b=scale_ext_b,
            lags=lags,
            phase_floor=pf,
            support_mask=mask_bool,
            include_per_channel=False,
        )
        for i in range(B_eff)
    ]

    # Coherent complex mean curves across batch:
    # `abs_overlap` and `phase_offset_rad` are derived from the magnitude-weighted complex
    # resultant `(mean(re_ov), mean(im_ov))` so `abs_overlap == hypot(re_overlap, im_overlap)`
    # holds identically and near-zero noise samples cannot hijack phase averaging.
    n_lags = len(lags)
    mean_curves: Dict[str, List[Any]] = {
        "lags": list(lags),
        "overlap_len": list(per_sample_results[0]["curves"]["overlap_len"]),
        "overlap_frac_min": list(per_sample_results[0]["curves"]["overlap_frac_min"]),
    }
    for key in (
        "re_overlap",
        "im_overlap",
        "mag_only_overlap",
        "env_corr_overlap",
        "re_full",
        "im_full",
        "mag_only_full",
        "env_corr_full",
        "source_energy_frac",
        "target_energy_frac",
    ):
        col_means: List[Optional[float]] = []
        for li in range(n_lags):
            vals = [r["curves"][key][li] for r in per_sample_results if r["curves"][key][li] is not None]
            col_means.append(_finite_or_none(float(np.mean(vals))) if vals else None)
        mean_curves[key] = col_means

    coh_abs_ov: List[Optional[float]] = []
    coh_abs_full: List[Optional[float]] = []
    mean_phases: List[Optional[float]] = []
    for li in range(n_lags):
        rm = mean_curves["re_overlap"][li]
        im = mean_curves["im_overlap"][li]
        if rm is None or im is None:
            coh_abs_ov.append(None)
            mean_phases.append(None)
        else:
            mag = _clamp(math.hypot(float(rm), float(im)), 0.0, 1.0)
            coh_abs_ov.append(_finite_or_none(mag))
            mean_phases.append(_finite_or_none(math.atan2(float(im), float(rm))) if mag > pf else None)
        rf = mean_curves["re_full"][li]
        imf = mean_curves["im_full"][li]
        if rf is None or imf is None:
            coh_abs_full.append(None)
        else:
            coh_abs_full.append(_finite_or_none(_clamp(math.hypot(float(rf), float(imf)), 0.0, 1.0)))
    mean_curves["abs_overlap"] = coh_abs_ov
    mean_curves["abs_full"] = coh_abs_full
    mean_curves["phase_offset_rad"] = mean_phases

    # Build mean-curve summary points
    mean_points: List[Dict[str, Any]] = []
    for li, tau in enumerate(lags):
        a0 = max(0, tau)
        b0 = max(0, -tau)
        mean_points.append(
            {
                "lag": int(tau),
                "source_start": int(a0),
                "target_start": int(b0),
                "overlap_len": int(mean_curves["overlap_len"][li]),
                "overlap_frac_min": mean_curves["overlap_frac_min"][li],
                "re_overlap": mean_curves["re_overlap"][li],
                "im_overlap": mean_curves["im_overlap"][li],
                "abs_overlap": mean_curves["abs_overlap"][li],
                "phase_offset_rad": mean_curves["phase_offset_rad"][li],
                "mag_only_overlap": mean_curves["mag_only_overlap"][li],
                "env_corr_overlap": mean_curves["env_corr_overlap"][li],
                "re_full": mean_curves["re_full"][li],
                "im_full": mean_curves["im_full"][li],
                "abs_full": mean_curves["abs_full"][li],
                "mag_only_full": mean_curves["mag_only_full"][li],
                "env_corr_full": mean_curves["env_corr_full"][li],
                "source_energy_frac": mean_curves["source_energy_frac"][li],
                "target_energy_frac": mean_curves["target_energy_frac"][li],
            }
        )

    zero_pt = next((dict(p) for p in mean_points if int(p["lag"]) == 0), None)
    best_re_ov = _select_best_point(mean_points, "re_overlap")
    best_re_full = _select_best_inphase_full(mean_points)
    best_abs_ov = _select_best_point(mean_points, "abs_overlap")
    best_abs_full = _select_best_point(mean_points, "abs_full")
    best_mag_ov = _select_best_point(mean_points, "mag_only_overlap")
    best_mag_full = _select_best_point(mean_points, "mag_only_full")
    best_env_full = _select_best_point(mean_points, "env_corr_full")

    src_l2s = [r["summary"]["source_l2_norm"] for r in per_sample_results]
    tgt_l2s = [r["summary"]["target_l2_norm"] for r in per_sample_results]
    src_all_silent = all((v is not None and v == 0.0) for v in src_l2s)
    tgt_all_silent = all((v is not None and v == 0.0) for v in tgt_l2s)

    boundary_trunc = (
        bool(int(best_re_full["overlap_len"]) < min_T) if best_re_full is not None else None
    )
    tgt_clipped = (
        _finite_or_none(_clamp(1.0 - float(best_re_full["target_energy_frac"]), 0.0, 1.0))
        if (best_re_full is not None and best_re_full["target_energy_frac"] is not None)
        else None
    )
    src_clipped = (
        _finite_or_none(_clamp(1.0 - float(best_re_full["source_energy_frac"]), 0.0, 1.0))
        if (best_re_full is not None and best_re_full["source_energy_frac"] is not None)
        else None
    )

    sample_best_lags = [
        int(r["summary"]["best_inphase_full"]["lag"])
        for r in per_sample_results
        if r["summary"]["best_inphase_full"] is not None
    ]
    diag_counts: Dict[str, int] = {}
    for r in per_sample_results:
        dg = str(r["summary"]["primary_alignment_diagnosis"])
        diag_counts[dg] = diag_counts.get(dg, 0) + 1
    trunc_flags = [
        bool(r["summary"]["boundary_truncated_at_best_inphase"])
        for r in per_sample_results
        if r["summary"]["boundary_truncated_at_best_inphase"] is not None
    ]

    lag_hist: Dict[str, int] = {}
    for lv in sample_best_lags:
        k = str(lv)
        lag_hist[k] = lag_hist.get(k, 0) + 1
    if sample_best_lags:
        max_c = max(lag_hist.values())
        modal_sample_lag: Optional[int] = min(
            (int(k) for k, v in lag_hist.items() if v == max_c),
            key=_lag_tie_key,
        )
        modal_lag_frac = float(max_c) / float(len(sample_best_lags))
    else:
        modal_sample_lag = None
        modal_lag_frac = 0.0

    per_sample_best_re_agg = _agg_optional_floats(
        [
            r["summary"]["best_inphase_full"]["re_overlap"]
            if r["summary"]["best_inphase_full"] is not None
            else None
            for r in per_sample_results
        ]
    )
    lag_heterogeneous = bool(
        len(lag_hist) > 1
        and modal_lag_frac < 0.75
        and per_sample_best_re_agg["mean"] is not None
        and float(per_sample_best_re_agg["mean"]) >= DIAGNOSIS_THRESHOLDS["aligned_min_re"]
    )

    batch_diag = _classify_alignment(
        all_finite=True,
        source_silent=src_all_silent,
        target_silent=tgt_all_silent,
        zero_lag=zero_pt,
        best_inphase=best_re_full,
        best_coherent=best_abs_full,
        best_env=best_env_full,
        boundary_truncated=boundary_trunc,
    )
    if lag_heterogeneous and batch_diag in ("internal_phase_scrambled", "low_correlation", "global_phase_rotated"):
        batch_diag = "lag_heterogeneous_across_batch"

    batch_summary = {
        "source_l2_norm": _agg_optional_floats(src_l2s)["mean"],
        "source_rms": _agg_optional_floats([r["summary"]["source_rms"] for r in per_sample_results])["mean"],
        "target_l2_norm": _agg_optional_floats(tgt_l2s)["mean"],
        "target_rms": _agg_optional_floats([r["summary"]["target_rms"] for r in per_sample_results])["mean"],
        "energy_ratio_target_over_source": _agg_optional_floats(
            [r["summary"]["energy_ratio_target_over_source"] for r in per_sample_results]
        )["mean"],
        "energy_ratio_db": _agg_optional_floats(
            [r["summary"]["energy_ratio_db"] for r in per_sample_results]
        )["mean"],
        "window_length_ratio_target_over_source": _finite_or_none(float(T_b) / float(T_a)),
        "zero_lag": zero_pt,
        "best_inphase_overlap": best_re_ov,
        "best_inphase_full": best_re_full,
        "best_coherent_overlap": best_abs_ov,
        "best_coherent_full": best_abs_full,
        "best_mag_only_overlap": best_mag_ov,
        "best_mag_only_full": best_mag_full,
        "best_env_corr_full": best_env_full,
        "lag_shift_inphase_gain": (
            _finite_or_none(best_re_full["re_overlap"] - zero_pt["re_overlap"])
            if (best_re_full is not None and zero_pt is not None and zero_pt["re_overlap"] is not None)
            else None
        ),
        "lag_shift_full_gain": (
            _finite_or_none(best_re_full["re_full"] - zero_pt["re_full"])
            if (best_re_full is not None and zero_pt is not None and zero_pt["re_full"] is not None)
            else None
        ),
        "global_phase_rotation_gap": (
            _finite_or_none(best_abs_full["abs_overlap"] - best_re_full["re_overlap"])
            if (best_abs_full is not None and best_re_full is not None)
            else None
        ),
        "internal_phase_scramble_gap": (
            _finite_or_none(best_env_full["env_corr_overlap"] - best_abs_full["abs_overlap"])
            if (best_env_full is not None and best_abs_full is not None)
            else None
        ),
        "boundary_truncated_at_best_inphase": boundary_trunc,
        "target_energy_clipped_at_best_inphase": tgt_clipped,
        "source_energy_clipped_at_best_inphase": src_clipped,
        "primary_alignment_diagnosis": batch_diag,
    }

    batch_stats = {
        "zero_lag_re_overlap": _agg_optional_floats(
            [
                r["summary"]["zero_lag"]["re_overlap"]
                if r["summary"]["zero_lag"] is not None
                else None
                for r in per_sample_results
            ]
        ),
        "best_inphase_re_overlap": per_sample_best_re_agg,
        "best_inphase_re_full": _agg_optional_floats(
            [
                r["summary"]["best_inphase_full"]["re_full"]
                if r["summary"]["best_inphase_full"] is not None
                else None
                for r in per_sample_results
            ]
        ),
        "best_coherent_abs_overlap": _agg_optional_floats(
            [
                r["summary"]["best_coherent_full"]["abs_overlap"]
                if r["summary"]["best_coherent_full"] is not None
                else None
                for r in per_sample_results
            ]
        ),
        "lag_shift_inphase_gain": _agg_optional_floats(
            [r["summary"]["lag_shift_inphase_gain"] for r in per_sample_results]
        ),
        "best_inphase_lag_mode": modal_sample_lag,
        "best_inphase_lag_histogram": lag_hist,
        "lag_heterogeneous": lag_heterogeneous,
        "boundary_truncated_frac": (
            _finite_or_none(float(sum(1 for f in trunc_flags if f)) / float(len(trunc_flags)))
            if trunc_flags
            else None
        ),
        "diagnosis_counts": diag_counts,
    }

    support_audit_batch: Optional[Dict[str, Any]] = None
    if mask_bool is not None:
        sa_list = [r["support_audit"] for r in per_sample_results if r["support_audit"] is not None]
        src_ef = [x["source_out_of_support_energy_frac"] for x in sa_list if x["source_out_of_support_energy_frac"] is not None]
        tgt_ef = [x["target_out_of_support_energy_frac"] for x in sa_list if x["target_out_of_support_energy_frac"] is not None]
        src_ma = [x["source_out_of_support_max_abs"] for x in sa_list if x["source_out_of_support_max_abs"] is not None]
        tgt_ma = [x["target_out_of_support_max_abs"] for x in sa_list if x["target_out_of_support_max_abs"] is not None]
        support_audit_batch = {
            "active_channel_count": int(np.sum(mask_bool)),
            "out_of_support_channel_count": int(np.sum(~mask_bool)),
            "source_out_of_support_energy_frac": _finite_or_none(max(src_ef)) if src_ef else None,
            "source_out_of_support_energy_frac_mean": _finite_or_none(float(np.mean(src_ef))) if src_ef else None,
            "source_out_of_support_max_abs": _finite_or_none(max(src_ma)) if src_ma else None,
            "target_out_of_support_energy_frac": _finite_or_none(max(tgt_ef)) if tgt_ef else None,
            "target_out_of_support_energy_frac_mean": _finite_or_none(float(np.mean(tgt_ef))) if tgt_ef else None,
            "target_out_of_support_max_abs": _finite_or_none(max(tgt_ma)) if tgt_ma else None,
        }

    sample_summaries = [
        {
            "sample_index": int(i),
            "zero_lag_re_overlap": (
                r["summary"]["zero_lag"]["re_overlap"] if r["summary"]["zero_lag"] is not None else None
            ),
            "best_inphase_lag": (
                r["summary"]["best_inphase_full"]["lag"]
                if r["summary"]["best_inphase_full"] is not None
                else None
            ),
            "best_inphase_re_overlap": (
                r["summary"]["best_inphase_full"]["re_overlap"]
                if r["summary"]["best_inphase_full"] is not None
                else None
            ),
            "best_inphase_re_full": (
                r["summary"]["best_inphase_full"]["re_full"]
                if r["summary"]["best_inphase_full"] is not None
                else None
            ),
            "best_coherent_abs_overlap": (
                r["summary"]["best_coherent_full"]["abs_overlap"]
                if r["summary"]["best_coherent_full"] is not None
                else None
            ),
            "lag_shift_inphase_gain": r["summary"]["lag_shift_inphase_gain"],
            "boundary_truncated_at_best_inphase": r["summary"]["boundary_truncated_at_best_inphase"],
            "primary_alignment_diagnosis": r["summary"]["primary_alignment_diagnosis"],
        }
        for i, r in enumerate(per_sample_results)
    ]

    return sanitize_for_strict_json(
        {
            "kind": "bugscope_complex_lag_alignment",
            "schema_version": "1.0",
            "source_name": str(source_name),
            "target_name": str(target_name),
            "lag_convention": LAG_SIGN_CONVENTION,
            "diagnosis_thresholds": dict(DIAGNOSIS_THRESHOLDS),
            "all_finite": True,
            "non_finite_input": False,
            "read_only_ok": _check_readonly(),
            "batched": True,
            "n_samples": int(B_eff),
            "n_channels_total": int(D_a),
            "n_channels_active": int(np.sum(mask_bool)) if mask_bool is not None else int(D_a),
            "source_shape": src_meta["orig_shape"],
            "target_shape": tgt_meta["orig_shape"],
            "source_temporal_len": int(T_a),
            "target_temporal_len": int(T_b),
            "source_is_complex": src_meta["is_complex"],
            "target_is_complex": tgt_meta["is_complex"],
            "min_overlap": min_ov,
            "min_overlap_policy": min_ov_policy,
            "max_lag": max_lag_i,
            "n_lags": len(lags),
            "curves": mean_curves,
            "summary": batch_summary,
            "support_audit": support_audit_batch,
            "per_channel": None,
            "batch_stats": batch_stats,
            "sample_summaries": sample_summaries,
        }
    )


# ---------------------------------------------------------------------------------------------
# Public Instrument 2: Multi-Hop Wave Relay Alignment & Lag-Closure Audit
# ---------------------------------------------------------------------------------------------

def audit_multihop_wave_relay(
    hops: Union[Mapping[str, np.ndarray], Sequence[Tuple[str, np.ndarray]]],
    *,
    max_lag: Optional[int] = None,
    min_overlap: Optional[int] = None,
    support_mask: Optional[np.ndarray] = None,
    phase_floor: float = 1e-9,
    include_per_channel: bool = True,
) -> Dict[str, Any]:
    """Audit complex lag-correlation, window truncation, and additive lag closure across >= 2 hops.

    Parameters
    ----------
    hops
        Ordered sequence of ``(hop_name, wavefield)`` pairs or an insertion-ordered mapping
        ``{hop_name: wavefield}`` with at least 2 hops sharing channel dimension ``D``.
        Each wavefield may have shape ``(T,)``, ``(D, T)``, or ``(B, D, T)`` with time on the
        last axis (different hops may have different temporal lengths ``T_h``, e.g., full window
        ``T=24`` vs. relayed stub ``L_w=8``).
    max_lag, min_overlap, support_mask, phase_floor, include_per_channel
        Forwarded to ``probe_complex_lag_alignment`` for every consecutive (``hop[k] -> hop[k+1]``)
        and anchor (``hop[0] -> hop[k]``) transition.
    """
    if isinstance(hops, Mapping):
        hop_items: List[Tuple[str, Any]] = [(str(k), v) for k, v in hops.items()]
    else:
        hop_items = []
        for idx, item in enumerate(hops):
            if not isinstance(item, (tuple, list)) or len(item) != 2:
                raise ValueError(
                    f"hops[{idx}] must be a (name, wavefield) pair, got {type(item).__name__}"
                )
            hop_items.append((str(item[0]), item[1]))

    if len(hop_items) < 2:
        raise ValueError(f"audit_multihop_wave_relay requires at least 2 hops, got {len(hop_items)}")

    seen_names: set[str] = set()
    for name, _ in hop_items:
        if not name or name.startswith("_"):
            raise ValueError(
                f"Hop name {name!r} must be non-empty and must not start with reserved '_' prefix"
            )
        if name in seen_names:
            raise ValueError(f"Duplicate hop name {name!r}")
        seen_names.add(name)

    prepared: List[Tuple[str, np.ndarray, Dict[str, Any], Optional[np.ndarray], Optional[str], Any]] = []
    for name, arr in hop_items:
        arr_3d, meta, ref, sha0, sc_ext = _prepare_wavefield(arr, f"hops[{name!r}]")
        prepared.append((name, arr_3d, meta, ref, sha0, sc_ext))

    D_common = int(prepared[0][1].shape[1])
    T_0 = int(prepared[0][1].shape[2])
    B_0 = int(prepared[0][1].shape[0])
    for name, arr_3d, _, _, _, _ in prepared[1:]:
        if int(arr_3d.shape[1]) != D_common:
            raise ValueError(
                f"Channel count mismatch at hop {name!r}: expected D={D_common}, got {arr_3d.shape[1]}"
            )

    mask_bool = _prepare_support_mask(support_mask, D_common)

    # Hop inventory (per-sample normalized energy & L2 norm so batched vs unbatched hops stay comparable)
    hop_inventory: List[Dict[str, Any]] = []
    act0 = prepared[0][1][:, mask_bool, :] if mask_bool is not None else prepared[0][1]
    pk0_act, l20_act_s, _, _ = _factored_norm(act0, scale_ext=prepared[0][5])
    scale0_ext = prepared[0][5]
    for idx, (name, arr_3d, meta, _, _, sc_ext) in enumerate(prepared):
        B_h = int(arr_3d.shape[0])
        T_h = int(arr_3d.shape[2])
        act_view = arr_3d[:, mask_bool, :] if mask_bool is not None else arr_3d
        pk_h, l2_h_s, _, rms_h = _factored_norm(act_view, scale_ext=sc_ext)
        # Per-sample mean L2 norm (matches probe_complex_lag_alignment's per-sample L2 norm)
        sample_l2s = [_factored_norm(act_view[bi], scale_ext=sc_ext)[2] for bi in range(B_h)]
        l2_h_per_sample = _agg_optional_floats(sample_l2s)["mean"] if meta["all_finite"] else None

        if meta["all_finite"] and prepared[0][2]["all_finite"]:
            er_vs_0 = _safe_factored_energy_ratio(
                sc_ext, pk_h, l2_h_s, scale0_ext, pk0_act, l20_act_s,
                num_batch_div=B_h, den_batch_div=B_0,
            )
            er_db_0 = _safe_factored_energy_ratio_db(
                sc_ext, pk_h, l2_h_s, scale0_ext, pk0_act, l20_act_s,
                num_batch_div=B_h, den_batch_div=B_0,
            )
        else:
            er_vs_0 = None
            er_db_0 = None

        out_efrac: Optional[float] = None
        out_max_abs: Optional[float] = None
        if mask_bool is not None and meta["all_finite"]:
            ef_vals = []
            ma_vals = []
            for bi in range(B_h):
                lk = _compute_support_leakage(arr_3d[bi], mask_bool, scale_ext=sc_ext)
                if lk["out_of_support_energy_frac"] is not None:
                    ef_vals.append(lk["out_of_support_energy_frac"])
                if lk["out_of_support_max_abs"] is not None:
                    ma_vals.append(lk["out_of_support_max_abs"])
            out_efrac = _finite_or_none(max(ef_vals)) if ef_vals else None
            out_max_abs = _finite_or_none(max(ma_vals)) if ma_vals else None

        hop_inventory.append(
            {
                "hop_index": int(idx),
                "name": name,
                "shape": meta["orig_shape"],
                "temporal_len": int(T_h),
                "temporal_ratio_vs_hop0": _finite_or_none(float(T_h) / float(T_0)),
                "is_complex": meta["is_complex"],
                "all_finite": meta["all_finite"],
                "l2_norm": l2_h_per_sample,
                "rms": rms_h,
                "energy_ratio_vs_hop0": er_vs_0,
                "energy_ratio_vs_hop0_db": er_db_0,
                "out_of_support_energy_frac": out_efrac,
                "out_of_support_max_abs": out_max_abs,
            }
        )

    # Consecutive transitions: hop[k] -> hop[k+1]
    consecutive: List[Dict[str, Any]] = []
    for k in range(len(prepared) - 1):
        src_name = prepared[k][0]
        tgt_name = prepared[k + 1][0]
        res = probe_complex_lag_alignment(
            hop_items[k][1],
            hop_items[k + 1][1],
            max_lag=max_lag,
            min_overlap=min_overlap,
            support_mask=support_mask,
            phase_floor=phase_floor,
            include_per_channel=include_per_channel,
            source_name=src_name,
            target_name=tgt_name,
        )
        res["transition_label"] = f"{src_name} -> {tgt_name}"
        res["from_hop_index"] = int(k)
        res["to_hop_index"] = int(k + 1)
        consecutive.append(res)

    # Anchor transitions: hop[0] -> hop[k] for k = 1 .. H-1
    anchor: List[Dict[str, Any]] = [consecutive[0]]
    for k in range(2, len(prepared)):
        src_name = prepared[0][0]
        tgt_name = prepared[k][0]
        res = probe_complex_lag_alignment(
            hop_items[0][1],
            hop_items[k][1],
            max_lag=max_lag,
            min_overlap=min_overlap,
            support_mask=support_mask,
            phase_floor=phase_floor,
            include_per_channel=include_per_channel,
            source_name=src_name,
            target_name=tgt_name,
        )
        res["transition_label"] = f"{src_name} -> {tgt_name}"
        res["from_hop_index"] = 0
        res["to_hop_index"] = int(k)
        anchor.append(res)

    # Additive lag closure checks: tau(0 -> k) + tau(k -> k+1) == tau(0 -> k+1)
    # Anchored strictly on non-silent `best_inphase_full`.
    lag_closure_checks: List[Dict[str, Any]] = []
    for k in range(1, len(prepared) - 1):
        a_prev = anchor[k - 1]["summary"]["best_inphase_full"]
        step_k = consecutive[k]["summary"]["best_inphase_full"]
        a_next = anchor[k]["summary"]["best_inphase_full"]
        lag_0_k = int(a_prev["lag"]) if a_prev is not None else None
        lag_k_k1 = int(step_k["lag"]) if step_k is not None else None
        lag_0_k1 = int(a_next["lag"]) if a_next is not None else None
        if lag_0_k is not None and lag_k_k1 is not None and lag_0_k1 is not None:
            pred = lag_0_k + lag_k_k1
            err = lag_0_k1 - pred
        else:
            pred = None
            err = None
        lag_closure_checks.append(
            {
                "anchor_hop": prepared[0][0],
                "via_hop": prepared[k][0],
                "target_hop": prepared[k + 1][0],
                "lag_anchor_to_via": lag_0_k,
                "lag_via_to_target": lag_k_k1,
                "predicted_anchor_to_target_lag": pred,
                "observed_anchor_to_target_lag": lag_0_k1,
                "closure_error_frames": err,
                "exact_additive_closure": (err == 0) if err is not None else None,
            }
        )

    # Verify caller arrays untouched across all hops
    read_only_ok = all(
        (sha0 == array_sha256(ref)) if ref is not None else True
        for (_, _, _, ref, sha0, _) in prepared
    ) and all(bool(t["read_only_ok"]) for t in consecutive) and all(bool(t["read_only_ok"]) for t in anchor)

    all_finite = all(bool(h["all_finite"]) for h in hop_inventory)

    z_res = [
        t["summary"]["zero_lag"]["re_overlap"]
        for t in consecutive
        if t["summary"]["zero_lag"] is not None and t["summary"]["zero_lag"]["re_overlap"] is not None
    ]
    b_res = [
        t["summary"]["best_inphase_full"]["re_overlap"]
        for t in consecutive
        if t["summary"]["best_inphase_full"] is not None
        and t["summary"]["best_inphase_full"]["re_overlap"] is not None
    ]
    lag_gains = [
        t["summary"]["lag_shift_inphase_gain"]
        for t in consecutive
        if t["summary"]["lag_shift_inphase_gain"] is not None
    ]
    abs_lags = [
        abs(int(t["summary"]["best_inphase_full"]["lag"]))
        for t in consecutive
        if t["summary"]["best_inphase_full"] is not None
    ]
    trunc_transitions = [
        str(t["transition_label"])
        for t in consecutive
        if t["summary"]["boundary_truncated_at_best_inphase"] is True
    ]
    oos_vals = [
        float(h["out_of_support_energy_frac"])
        for h in hop_inventory
        if h["out_of_support_energy_frac"] is not None
    ]

    overall_summary = {
        "n_hops": len(prepared),
        "n_consecutive_transitions": len(consecutive),
        "n_anchor_transitions": len(anchor),
        "all_finite": all_finite,
        "read_only_ok": bool(read_only_ok),
        "min_consecutive_zero_lag_re": _finite_or_none(min(z_res)) if z_res else None,
        "min_consecutive_best_inphase_re": _finite_or_none(min(b_res)) if b_res else None,
        "max_consecutive_lag_shift_gain": _finite_or_none(max(lag_gains)) if lag_gains else None,
        "max_abs_consecutive_best_lag": int(max(abs_lags)) if abs_lags else None,
        "any_boundary_truncated": bool(len(trunc_transitions) > 0),
        "truncated_transitions": trunc_transitions,
        "max_out_of_support_energy_frac": _finite_or_none(max(oos_vals)) if oos_vals else None,
        "consecutive_diagnoses": {
            str(t["transition_label"]): str(t["summary"]["primary_alignment_diagnosis"])
            for t in consecutive
        },
        "anchor_diagnoses": {
            str(t["transition_label"]): str(t["summary"]["primary_alignment_diagnosis"])
            for t in anchor
        },
    }

    return sanitize_for_strict_json(
        {
            "kind": "bugscope_multihop_wave_relay_audit",
            "schema_version": "1.0",
            "lag_convention": LAG_SIGN_CONVENTION,
            "diagnosis_thresholds": dict(DIAGNOSIS_THRESHOLDS),
            "all_finite": all_finite,
            "non_finite_input": not all_finite,
            "read_only_ok": bool(read_only_ok),
            "n_channels_total": D_common,
            "n_channels_active": int(np.sum(mask_bool)) if mask_bool is not None else D_common,
            "min_overlap": int(min_overlap) if min_overlap is not None else None,
            "min_overlap_policy": "explicit" if min_overlap is not None else "auto_half_min_window",
            "max_lag": int(max_lag) if max_lag is not None else None,
            "hop_inventory": hop_inventory,
            "consecutive_transitions": consecutive,
            "anchor_transitions": anchor,
            "lag_closure_checks": lag_closure_checks,
            "overall_summary": overall_summary,
        }
    )
