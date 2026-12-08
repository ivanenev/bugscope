"""Encoder <-> Network <-> Decoder boundary audit instrument for `bugscope`.

WHY THIS MODULE EXISTS
----------------------
In continuous-wave, multimodal, or autoencoder-like systems, a single scalar MSE hides *where*
and *why* reconstruction or cross-modal prediction degrades. This module provides a strictly
architecture-independent, read-only boundary codec audit comparing:

1. **Ground-truth sensory wave ``S_real``** vs. **within-modality round-trip ``D(z_self)``**
   and optional **cross-modal / predicted ``D(z_pred)``**:
   - Complex L2 error (absolute & relative), complex SNR (dB), and complex cosine (`Re`, `|z|`).
   - Magnitude / envelope L2 error (absolute & relative), magnitude SNR (dB), and centered
     envelope Pearson correlation.
   - Exact reverse-triangle-inequality decomposition splitting total squared error into
     ``mag_error_energy_share + phase_error_energy_share == 1.0``.
   - Direct ``predicted_vs_roundtrip`` degradation gap (`complex_l2_rel_gap`, `snr_loss_db`,
     `prediction_retention_ratio`).
2. **Per-Band Error Distribution (Low / Mid / High + Top-K Worst Bands):**
   - Per-channel/band complex L2, magnitude L2, signal energy share, and error energy share,
     aggregated into contiguous ``low / mid / high`` regions (or custom ``band_edges``) plus
     the top-K bands dominating total error.
3. **Code Compression Ratio:**
   - Compares raw sensory wave bytes per sample against both dense internal code buffer bytes
     and sparse active-code bytes (`|z| > active_thresh`, including minimal index width).

DESIGN CONTRACT
---------------
* **Architecture-independent:** ZERO imports of any model or experiment repository.
* **Read-only (`dS == 0.0`):** Caller arrays are never mutated; SHA-256 pre/post checks are
  recorded in every payload.
* **Overflow/underflow safe:** Common-peak factored scaling across IEEE-754 ranges (including
  native `longdouble`/`clongdouble`).
* **Strict-JSON safe (RFC 8259):** Non-finite scalars and undefined ratios are returned as
  ``None``, never ``NaN`` or ``Infinity``; non-finite inputs preserve the full output schema.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Tuple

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
    "audit_boundary_codec",
]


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
    if isinstance(x, np.longdouble):
        m, e = np.frexp(x)
        return float(m), int(e)
    m, e = math.frexp(float(x))
    return float(m), int(e)


def _safe_scaled_norm_f64(scale_ext: Any, pk: float, norm_s: float) -> Optional[float]:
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


def _safe_ratio_db(num: float, den: float, factor: float = 20.0) -> Optional[float]:
    if not (math.isfinite(num) and math.isfinite(den) and num > 0.0 and den > 0.0):
        return None
    return _finite_or_none(factor * (math.log10(num) - math.log10(den)))


def _prepare_raw_wave(
    arr: Any,
    label: str,
) -> Tuple[np.ndarray, Dict[str, Any], Optional[np.ndarray], Optional[str]]:
    orig_ref = arr if isinstance(arr, np.ndarray) else None
    sha_before = array_sha256(orig_ref) if orig_ref is not None else None

    raw = np.asarray(arr)
    if np.issubdtype(raw.dtype, np.bool_) or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{label} must have a numeric (real or complex) dtype, got {raw.dtype!r}")
    if raw.ndim not in (1, 2, 3):
        raise ValueError(
            f"{label} must be 1-D (T,), 2-D (D, T), or 3-D (B, D, T); got shape {raw.shape}"
        )
    if any(int(s) == 0 for s in raw.shape):
        raise ValueError(f"{label} must be non-empty along every axis; got shape {raw.shape}")

    orig_shape = tuple(int(s) for s in raw.shape)
    if raw.ndim == 1:
        view = raw[None, None, :]
        was_batched = False
    elif raw.ndim == 2:
        view = raw[None, :, :]
        was_batched = False
    else:
        view = raw
        was_batched = True

    meta = {
        "orig_shape": list(orig_shape),
        "normalized_shape": [int(s) for s in view.shape],
        "was_batched": was_batched,
        "is_complex": bool(np.iscomplexobj(raw)),
        "orig_dtype": str(raw.dtype),
        "itemsize": int(raw.dtype.itemsize),
        "all_finite": _is_finite_array(raw),
    }
    return view, meta, orig_ref, sha_before


def _scale_to_c128(view: np.ndarray, common_scale: Any) -> np.ndarray:
    if float(common_scale == 0):
        out = np.zeros(view.shape, dtype=np.complex128)
        out.setflags(write=False)
        return out
    scaled = _scale_array(view, common_scale)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        out = np.array(scaled, dtype=np.complex128, copy=True, order="C")
    out.setflags(write=False)
    return out


def _centered_pearson_nonneg(ma: np.ndarray, mb: np.ndarray) -> Optional[float]:
    a_raw = ma.ravel()
    b_raw = mb.ravel()
    if a_raw.size == 0 or b_raw.size == 0:
        return None
    pk_a = float(np.max(a_raw))
    pk_b = float(np.max(b_raw))
    if not (math.isfinite(pk_a) and math.isfinite(pk_b)) or pk_a == 0.0 or pk_b == 0.0:
        return None
    a = a_raw / pk_a
    b = b_raw / pk_b
    na = float(np.sqrt(np.sum(a * a)))
    nb = float(np.sqrt(np.sum(b * b)))
    if na == 0.0 or nb == 0.0:
        return None
    ac = a - float(np.mean(a))
    bc = b - float(np.mean(b))
    nac = float(np.sqrt(np.sum(ac * ac)))
    nbc = float(np.sqrt(np.sum(bc * bc)))
    const_a = nac <= 1e-12 * na
    const_b = nbc <= 1e-12 * nb
    if const_a and const_b:
        return 1.0
    if const_a or const_b:
        return 0.0
    return _finite_or_none(_clamp(float(np.sum(ac * bc)) / (nac * nbc), -1.0, 1.0))


def _resolve_band_edges(
    D: int,
    band_edges: Optional[Mapping[str, Tuple[int, int]]],
) -> Dict[str, Tuple[int, int]]:
    if band_edges is None:
        if D >= 3:
            b1 = D // 3
            b2 = (2 * D) // 3
            return {"low": (0, b1), "mid": (b1, b2), "high": (b2, D)}
        if D == 2:
            return {"low": (0, 1), "high": (1, 2)}
        return {"all": (0, 1)}

    if not isinstance(band_edges, Mapping) or len(band_edges) == 0:
        raise ValueError("band_edges must be a non-empty mapping of {name: (start, stop)}")
    resolved: Dict[str, Tuple[int, int]] = {}
    for k, bounds in band_edges.items():
        ks = str(k)
        if not ks or ks.startswith("_"):
            raise ValueError(f"band_edges key {ks!r} must be non-empty and must not start with '_'")
        if not isinstance(bounds, (tuple, list)) or len(bounds) != 2:
            raise ValueError(f"band_edges[{ks!r}] must be a (start, stop) pair")
        lo, hi = bounds
        if (
            isinstance(lo, (bool, np.bool_))
            or isinstance(hi, (bool, np.bool_))
            or not isinstance(lo, (int, np.integer))
            or not isinstance(hi, (int, np.integer))
        ):
            raise ValueError(f"band_edges[{ks!r}] bounds must be integers, got {bounds!r}")
        lo_i, hi_i = int(lo), int(hi)
        if not (0 <= lo_i < hi_i <= D):
            raise ValueError(f"band_edges[{ks!r}]={(lo_i, hi_i)} out of range for D={D}")
        resolved[ks] = (lo_i, hi_i)
    return resolved


def _prepare_support_mask(support_mask: Optional[Any], D: int) -> Optional[np.ndarray]:
    if support_mask is None:
        return None
    m_raw = np.asarray(support_mask)
    if m_raw.ndim != 1 or int(m_raw.shape[0]) != int(D):
        raise ValueError(f"support_mask must be 1-D with length D={D}; got shape {m_raw.shape}")
    if np.issubdtype(m_raw.dtype, np.bool_):
        m_bool = np.array(m_raw, dtype=np.bool_, copy=True)
    elif np.issubdtype(m_raw.dtype, np.number) and not np.iscomplexobj(m_raw):
        if not bool(np.all(np.isfinite(m_raw))):
            raise ValueError("support_mask must contain only finite values")
        m_bool = np.array(m_raw > 0, dtype=np.bool_, copy=True)
    else:
        raise ValueError(f"support_mask must be boolean or real numeric, got dtype {m_raw.dtype!r}")
    if not bool(np.any(m_bool)):
        raise ValueError("support_mask has zero active channels")
    m_bool.setflags(write=False)
    return m_bool


def _compute_reconstruction_block(
    s_real_s: np.ndarray,
    s_hat_s: np.ndarray,
    *,
    common_scale: Any,
    band_groups_spec: Dict[str, Tuple[int, int]],
    top_k_bands: int,
    support_mask: Optional[np.ndarray],
) -> Dict[str, Any]:
    """Compute exact global, magnitude/phase-decomposed, and per-band error metrics on scaled `(B, D, T)` arrays."""
    B, D, T = s_real_s.shape
    if support_mask is not None:
        r_act = s_real_s[:, support_mask, :]
        h_act = s_hat_s[:, support_mask, :]
    else:
        r_act = s_real_s
        h_act = s_hat_s

    diff_act = h_act - r_act
    n_elem = float(r_act.size)

    l2_real_s, _, _ = _safe_l2_and_rms(r_act)
    l2_hat_s, _, _ = _safe_l2_and_rms(h_act)
    l2_diff_s, _, _ = _safe_l2_and_rms(diff_act)

    m_real_act = np.hypot(r_act.real, r_act.imag)
    m_hat_act = np.hypot(h_act.real, h_act.imag)
    m_diff_act = m_hat_act - m_real_act
    l2_mdiff_s, _, _ = _safe_l2_and_rms(m_diff_act)

    complex_l2_abs = _safe_scaled_norm_f64(common_scale, 1.0, l2_diff_s)
    mag_l2_abs = _safe_scaled_norm_f64(common_scale, 1.0, l2_mdiff_s)
    # MSE = (common_scale * l2_diff_s)^2 / n_elem (computed overflow-safely)
    rms_diff_abs = _safe_scaled_norm_f64(common_scale, 1.0, l2_diff_s / math.sqrt(n_elem))
    if rms_diff_abs is not None:
        with np.errstate(over="ignore", under="ignore"):
            c_mse_raw = rms_diff_abs * rms_diff_abs
        complex_mse: Optional[float] = _finite_or_none(c_mse_raw) if (c_mse_raw > 0.0 or l2_diff_s == 0.0) else None
    else:
        complex_mse = None

    complex_l2_rel = _finite_or_none(l2_diff_s / l2_real_s) if l2_real_s > 0.0 else None
    mag_l2_rel = _finite_or_none(l2_mdiff_s / l2_real_s) if l2_real_s > 0.0 else None
    complex_snr_db = _safe_ratio_db(l2_real_s, l2_diff_s, factor=20.0)
    mag_snr_db = _safe_ratio_db(l2_real_s, l2_mdiff_s, factor=20.0)

    if l2_real_s > 0.0 and l2_hat_s > 0.0:
        pk_ra = _component_peak(r_act)
        pk_ha = _component_peak(h_act)
        if pk_ra > 0.0 and pk_ha > 0.0:
            r_u = _scale_array(r_act, pk_ra)
            h_u = _scale_array(h_act, pk_ha)
            nr_u, _, _ = _safe_l2_and_rms(r_u)
            nh_u, _, _ = _safe_l2_and_rms(h_u)
            ip = np.vdot(r_u, h_u)
            denom = nr_u * nh_u
            cos_re = _finite_or_none(_clamp(float(ip.real) / denom, -1.0, 1.0))
            cos_abs = _finite_or_none(_clamp(math.hypot(float(ip.real), float(ip.imag)) / denom, 0.0, 1.0))
        else:
            cos_re = None
            cos_abs = None
    else:
        cos_re = None
        cos_abs = None

    mag_pearson_r = _centered_pearson_nonneg(m_real_act, m_hat_act)

    # Exact reverse-triangle-inequality decomposition: || |a| - |b| ||^2 <= ||a - b||^2
    if l2_diff_s > 0.0:
        ratio_m = _clamp(l2_mdiff_s / l2_diff_s, 0.0, 1.0)
        mag_err_share: Optional[float] = _finite_or_none(ratio_m * ratio_m)
        phase_err_share: Optional[float] = (
            _finite_or_none(_clamp(1.0 - float(mag_err_share), 0.0, 1.0))
            if mag_err_share is not None
            else None
        )
    else:
        mag_err_share = None
        phase_err_share = None

    # Per-band metrics (restricted consistently to support_mask when supplied; overflow/underflow-safe via _safe_l2_and_rms)
    diff_all = s_hat_s - s_real_s
    m_real_all = np.hypot(s_real_s.real, s_real_s.imag)
    m_hat_all = np.hypot(s_hat_s.real, s_hat_s.imag)
    m_diff_all = m_hat_all - m_real_all

    per_band_complex_rel: List[Optional[float]] = []
    per_band_mag_rel: List[Optional[float]] = []
    per_band_real_share: List[Optional[float]] = []
    per_band_err_share: List[Optional[float]] = []

    band_rows: List[Dict[str, Any]] = []
    for d in range(D):
        if support_mask is not None and not bool(support_mask[d]):
            per_band_complex_rel.append(None)
            per_band_mag_rel.append(None)
            per_band_real_share.append(None)
            per_band_err_share.append(None)
            continue
        rb = s_real_s[:, d, :]
        db = diff_all[:, d, :]
        mdb = m_diff_all[:, d, :]
        n_rb, _, _ = _safe_l2_and_rms(rb)
        n_db, _, _ = _safe_l2_and_rms(db)
        n_mdb, _, _ = _safe_l2_and_rms(mdb)

        c_rel = _finite_or_none(n_db / n_rb) if n_rb > 0.0 else None
        m_rel = _finite_or_none(n_mdb / n_rb) if n_rb > 0.0 else None
        r_sh = (
            _finite_or_none(_clamp((n_rb / l2_real_s) ** 2, 0.0, 1.0))
            if l2_real_s > 0.0
            else None
        )
        e_sh = (
            _finite_or_none(_clamp((n_db / l2_diff_s) ** 2, 0.0, 1.0))
            if l2_diff_s > 0.0
            else None
        )

        per_band_complex_rel.append(c_rel)
        per_band_mag_rel.append(m_rel)
        per_band_real_share.append(r_sh)
        per_band_err_share.append(e_sh)
        band_rows.append(
            {
                "band_index": int(d),
                "complex_l2_rel": c_rel,
                "mag_l2_rel": m_rel,
                "real_energy_share": r_sh,
                "error_energy_share": e_sh,
            }
        )

    # Low / Mid / High band groups (respecting support_mask consistently)
    band_groups: Dict[str, Dict[str, Any]] = {}
    for gname, (lo, hi) in band_groups_spec.items():
        if support_mask is not None:
            active_in_group = [d for d in range(lo, hi) if bool(support_mask[d])]
            if not active_in_group:
                band_groups[gname] = {
                    "band_range": [int(lo), int(hi)],
                    "n_bands": 0,
                    "complex_l2_rel": None,
                    "mag_l2_rel": None,
                    "real_energy_share": None,
                    "error_energy_share": None,
                }
                continue
            rg = s_real_s[:, active_in_group, :]
            dg = diff_all[:, active_in_group, :]
            mdg = m_diff_all[:, active_in_group, :]
            n_grp_bands = len(active_in_group)
        else:
            rg = s_real_s[:, lo:hi, :]
            dg = diff_all[:, lo:hi, :]
            mdg = m_diff_all[:, lo:hi, :]
            n_grp_bands = int(hi - lo)

        n_rg, _, _ = _safe_l2_and_rms(rg)
        n_dg, _, _ = _safe_l2_and_rms(dg)
        n_mdg, _, _ = _safe_l2_and_rms(mdg)
        band_groups[gname] = {
            "band_range": [int(lo), int(hi)],
            "n_bands": n_grp_bands,
            "complex_l2_rel": _finite_or_none(n_dg / n_rg) if n_rg > 0.0 else None,
            "mag_l2_rel": _finite_or_none(n_mdg / n_rg) if n_rg > 0.0 else None,
            "real_energy_share": (
                _finite_or_none(_clamp((n_rg / l2_real_s) ** 2, 0.0, 1.0)) if l2_real_s > 0.0 else None
            ),
            "error_energy_share": (
                _finite_or_none(_clamp((n_dg / l2_diff_s) ** 2, 0.0, 1.0)) if l2_diff_s > 0.0 else None
            ),
        }

    # Top-K worst active bands ranked by error_energy_share (tie-break: complex_l2_rel, then band_index)
    k_eff = min(int(top_k_bands), len(band_rows))
    top_k = sorted(
        band_rows,
        key=lambda r: (
            -(float(r["error_energy_share"]) if r["error_energy_share"] is not None else -1.0),
            -(float(r["complex_l2_rel"]) if r["complex_l2_rel"] is not None else -1.0),
            int(r["band_index"]),
        ),
    )[:k_eff]

    return {
        "exact_match": bool(l2_diff_s == 0.0),
        "complex_l2_abs": complex_l2_abs,
        "complex_l2_rel": complex_l2_rel,
        "complex_mse": complex_mse,
        "complex_snr_db": complex_snr_db,
        "complex_cos_re": cos_re,
        "complex_cos_abs": cos_abs,
        "mag_l2_abs": mag_l2_abs,
        "mag_l2_rel": mag_l2_rel,
        "mag_snr_db": mag_snr_db,
        "mag_pearson_r": mag_pearson_r,
        "mag_error_energy_share": mag_err_share,
        "phase_error_energy_share": phase_err_share,
        "band_groups": band_groups,
        "top_k_worst_bands": top_k,
        "per_band": {
            "band_indices": list(range(D)),
            "complex_l2_rel": per_band_complex_rel,
            "mag_l2_rel": per_band_mag_rel,
            "real_energy_share": per_band_real_share,
            "error_energy_share": per_band_err_share,
        },
    }


def _empty_reconstruction_block(D: int, band_groups_spec: Dict[str, Tuple[int, int]]) -> Dict[str, Any]:
    return {
        "exact_match": None,
        "complex_l2_abs": None,
        "complex_l2_rel": None,
        "complex_mse": None,
        "complex_snr_db": None,
        "complex_cos_re": None,
        "complex_cos_abs": None,
        "mag_l2_abs": None,
        "mag_l2_rel": None,
        "mag_snr_db": None,
        "mag_pearson_r": None,
        "mag_error_energy_share": None,
        "phase_error_energy_share": None,
        "band_groups": {
            gname: {
                "band_range": [int(lo), int(hi)],
                "n_bands": int(hi - lo),
                "complex_l2_rel": None,
                "mag_l2_rel": None,
                "real_energy_share": None,
                "error_energy_share": None,
            }
            for gname, (lo, hi) in band_groups_spec.items()
        },
        "top_k_worst_bands": [],
        "per_band": {
            "band_indices": list(range(D)),
            "complex_l2_rel": [None for _ in range(D)],
            "mag_l2_rel": [None for _ in range(D)],
            "real_energy_share": [None for _ in range(D)],
            "error_energy_share": [None for _ in range(D)],
        },
    }


def _audit_code_compression(
    internal_code: Any,
    *,
    was_batched: bool,
    batch_size: int,
    raw_wave_bytes_per_sample: int,
    active_thresh: float,
    code_itemsize_bytes: Optional[int],
) -> Tuple[Dict[str, Any], bool, Optional[np.ndarray], Optional[str]]:
    orig_ref = internal_code if isinstance(internal_code, np.ndarray) else None
    sha_before = array_sha256(orig_ref) if orig_ref is not None else None

    arr = np.asarray(internal_code)
    if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.number):
        raise ValueError(f"internal_code must have a numeric dtype, got {arr.dtype!r}")
    if arr.ndim == 0 or arr.size == 0:
        raise ValueError(f"internal_code must be non-empty with ndim >= 1, got shape {arr.shape}")

    if was_batched:
        if int(arr.shape[0]) != int(batch_size):
            raise ValueError(
                f"internal_code batch size {arr.shape[0]} does not match wave batch size {batch_size}"
            )
        code_2d = arr.reshape(batch_size, -1)
    else:
        code_2d = arr.reshape(1, -1)

    n_dims = int(code_2d.shape[1])
    item_bytes = int(code_itemsize_bytes) if code_itemsize_bytes is not None else int(arr.dtype.itemsize)
    dense_bytes = n_dims * item_bytes
    idx_bytes = 1 if n_dims <= 256 else (2 if n_dims <= 65536 else 4)

    all_fin = _is_finite_array(code_2d)
    if not all_fin:
        return (
            {
                "all_finite": False,
                "code_shape": [int(s) for s in arr.shape],
                "code_dtype": str(arr.dtype),
                "code_dims_per_sample": n_dims,
                "active_thresh": active_thresh,
                "raw_wave_bytes_per_sample": int(raw_wave_bytes_per_sample),
                "dense_code_bytes_per_sample": int(dense_bytes),
                "sparse_index_bytes": int(idx_bytes),
                "active_code_count_mean": None,
                "active_code_frac": None,
                "code_sparsity": None,
                "active_code_bytes_per_sample": None,
                "dense_compression_ratio": (
                    _finite_or_none(float(raw_wave_bytes_per_sample) / float(dense_bytes))
                    if dense_bytes > 0
                    else None
                ),
                "active_compression_ratio": None,
                "is_compressed_dense": bool(dense_bytes > 0 and raw_wave_bytes_per_sample > dense_bytes),
                "is_compressed_active": None,
            },
            False,
            orig_ref,
            sha_before,
        )

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.issubdtype(code_2d.dtype, np.integer):
            mags = np.abs(code_2d.astype(np.float64, copy=False))
        else:
            mags = np.abs(code_2d)
        active_counts = np.sum(mags > active_thresh, axis=1).astype(np.float64)
    active_mean = float(np.mean(active_counts))
    active_frac = _finite_or_none(active_mean / float(n_dims)) if n_dims > 0 else None
    sparsity = _finite_or_none(1.0 - float(active_frac)) if active_frac is not None else None
    active_bytes = active_mean * float(item_bytes + idx_bytes)

    dense_ratio = (
        _finite_or_none(float(raw_wave_bytes_per_sample) / float(dense_bytes))
        if dense_bytes > 0
        else None
    )
    active_ratio = (
        _finite_or_none(float(raw_wave_bytes_per_sample) / active_bytes)
        if active_bytes > 0.0
        else None
    )

    return (
        {
            "all_finite": True,
            "code_shape": [int(s) for s in arr.shape],
            "code_dtype": str(arr.dtype),
            "code_dims_per_sample": n_dims,
            "active_thresh": active_thresh,
            "raw_wave_bytes_per_sample": int(raw_wave_bytes_per_sample),
            "dense_code_bytes_per_sample": int(dense_bytes),
            "sparse_index_bytes": int(idx_bytes),
            "active_code_count_mean": _finite_or_none(active_mean),
            "active_code_frac": active_frac,
            "code_sparsity": sparsity,
            "active_code_bytes_per_sample": _finite_or_none(active_bytes),
            "dense_compression_ratio": dense_ratio,
            "active_compression_ratio": active_ratio,
            "is_compressed_dense": bool(dense_ratio is not None and dense_ratio > 1.0),
            "is_compressed_active": (
                bool(active_ratio > 1.0) if active_ratio is not None else None
            ),
        },
        True,
        orig_ref,
        sha_before,
    )


def audit_boundary_codec(
    s_real: np.ndarray,
    s_roundtrip: np.ndarray,
    s_predicted: Optional[np.ndarray] = None,
    *,
    internal_code: Optional[np.ndarray] = None,
    active_thresh: float = 1e-6,
    band_edges: Optional[Mapping[str, Tuple[int, int]]] = None,
    top_k_bands: int = 5,
    support_mask: Optional[np.ndarray] = None,
    raw_itemsize_bytes: Optional[int] = None,
    code_itemsize_bytes: Optional[int] = None,
    name: str = "boundary_codec",
) -> Dict[str, Any]:
    """Audit Encoder <-> Network <-> Decoder reconstruction, per-band error, and code compression.

    Parameters
    ----------
    s_real
        Ground-truth sensory wavefield ``(T,)``, ``(D, T)``, or ``(B, D, T)`` (time on last axis).
    s_roundtrip
        Within-modality round-trip reconstruction ``D(z_self)`` with the exact same shape as ``s_real``.
    s_predicted
        Optional cross-modal / predicted reconstruction ``D(z_pred)`` with the same shape as ``s_real``.
    internal_code
        Optional internal network code array used to measure dense and sparse active compression
        ratios relative to raw sensory wave bytes per sample.
    active_thresh
        Threshold ``|z| > active_thresh`` defining active internal code dimensions.
    band_edges
        Optional mapping ``{group_name: (start_band, stop_band)}`` overriding the default
        ``low / mid / high`` contiguous 3-way split of ``D`` channels.
    top_k_bands
        Number of highest-error bands to list in ``top_k_worst_bands``.
    support_mask
        Optional 1-D ``(D,)`` channel mask restricting global L2 / SNR metrics to active bands.
    raw_itemsize_bytes, code_itemsize_bytes
        Optional explicit bytes-per-element overrides for compression accounting (defaults to
        each array's NumPy ``dtype.itemsize``).
    name
        Human-readable label embedded in the returned payload.
    """
    if isinstance(active_thresh, (bool, np.bool_)) or not isinstance(
        active_thresh, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"active_thresh must be a finite number >= 0, got {active_thresh!r}")
    at = float(active_thresh)
    if not (math.isfinite(at) and at >= 0.0):
        raise ValueError(f"active_thresh must be finite and >= 0, got {active_thresh!r}")

    if isinstance(top_k_bands, (bool, np.bool_)) or not isinstance(top_k_bands, (int, np.integer)) or int(top_k_bands) < 1:
        raise ValueError(f"top_k_bands must be an integer >= 1, got {top_k_bands!r}")
    top_k = int(top_k_bands)

    for lbl, val in (("raw_itemsize_bytes", raw_itemsize_bytes), ("code_itemsize_bytes", code_itemsize_bytes)):
        if val is not None:
            if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)) or int(val) < 1:
                raise ValueError(f"{lbl} must be an integer >= 1 or None, got {val!r}")

    r_view, r_meta, r_ref, r_sha0 = _prepare_raw_wave(s_real, "s_real")
    rt_view, rt_meta, rt_ref, rt_sha0 = _prepare_raw_wave(s_roundtrip, "s_roundtrip")
    if r_meta["orig_shape"] != rt_meta["orig_shape"]:
        raise ValueError(
            f"Shape mismatch: s_real {r_meta['orig_shape']} vs s_roundtrip {rt_meta['orig_shape']}"
        )

    p_view: Optional[np.ndarray] = None
    p_meta: Optional[Dict[str, Any]] = None
    p_ref: Optional[np.ndarray] = None
    p_sha0: Optional[str] = None
    if s_predicted is not None:
        p_view, p_meta, p_ref, p_sha0 = _prepare_raw_wave(s_predicted, "s_predicted")
        if r_meta["orig_shape"] != p_meta["orig_shape"]:
            raise ValueError(
                f"Shape mismatch: s_real {r_meta['orig_shape']} vs s_predicted {p_meta['orig_shape']}"
            )

    B, D, T = r_view.shape
    mask_bool = _prepare_support_mask(support_mask, D)
    band_groups_spec = _resolve_band_edges(D, band_edges)

    raw_item_b = int(raw_itemsize_bytes) if raw_itemsize_bytes is not None else int(r_meta["itemsize"])
    raw_wave_bytes = int(D * T * raw_item_b)

    code_audit: Optional[Dict[str, Any]] = None
    code_fin = True
    code_ref: Optional[np.ndarray] = None
    code_sha0: Optional[str] = None
    if internal_code is not None:
        code_audit, code_fin, code_ref, code_sha0 = _audit_code_compression(
            internal_code,
            was_batched=bool(r_meta["was_batched"]),
            batch_size=int(B),
            raw_wave_bytes_per_sample=raw_wave_bytes,
            active_thresh=at,
            code_itemsize_bytes=code_itemsize_bytes,
        )

    waves_finite = bool(
        r_meta["all_finite"]
        and rt_meta["all_finite"]
        and (p_meta["all_finite"] if p_meta is not None else True)
    )
    all_finite = bool(waves_finite and code_fin)

    def _check_readonly() -> bool:
        checks = [
            (r_sha0 == array_sha256(r_ref)) if r_ref is not None else True,
            (rt_sha0 == array_sha256(rt_ref)) if rt_ref is not None else True,
            (p_sha0 == array_sha256(p_ref)) if p_ref is not None else True,
            (code_sha0 == array_sha256(code_ref)) if code_ref is not None else True,
        ]
        return all(checks)

    if not waves_finite:
        rt_block = _empty_reconstruction_block(D, band_groups_spec)
        pred_block = _empty_reconstruction_block(D, band_groups_spec) if p_view is not None else None
        gap_block = (
            {
                "complex_l2_rel_gap": None,
                "mag_l2_rel_gap": None,
                "snr_loss_db": None,
                "prediction_retention_ratio": None,
            }
            if p_view is not None
            else None
        )
        return sanitize_for_strict_json(
            {
                "kind": "bugscope_boundary_codec_audit",
                "schema_version": "1.0",
                "name": str(name),
                "all_finite": False,
                "non_finite_input": True,
                "read_only_ok": _check_readonly(),
                "shape": r_meta["orig_shape"],
                "n_samples": int(B),
                "n_bands": int(D),
                "temporal_len": int(T),
                "is_complex": r_meta["is_complex"],
                "roundtrip": rt_block,
                "predicted": pred_block,
                "predicted_vs_roundtrip": gap_block,
                "code_compression": code_audit,
                "summary": {
                    "roundtrip_complex_l2_rel": None,
                    "roundtrip_mag_l2_rel": None,
                    "roundtrip_phase_error_share": None,
                    "predicted_complex_l2_rel": None,
                    "predicted_mag_l2_rel": None,
                    "predicted_phase_error_share": None,
                    "predicted_snr_loss_db": None,
                    "dense_compression_ratio": (
                        code_audit["dense_compression_ratio"] if code_audit is not None else None
                    ),
                    "active_compression_ratio": (
                        code_audit["active_compression_ratio"] if code_audit is not None else None
                    ),
                },
            }
        )

    # Pair-independent native peak scaling restricted to active support_mask channels so
    # s_predicted never perturbs roundtrip and masked-out channels never underflow active bands.
    def _pair_common_scale(va: np.ndarray, vb: np.ndarray) -> Any:
        a_scope = va[:, mask_bool, :] if mask_bool is not None else va
        b_scope = vb[:, mask_bool, :] if mask_bool is not None else vb
        if _is_ext_dtype(a_scope) or _is_ext_dtype(b_scope):
            return max(
                np.longdouble(_component_peak_native(a_scope)),
                np.longdouble(_component_peak_native(b_scope)),
            )
        return max(_component_peak(a_scope), _component_peak(b_scope))

    scale_rt = _pair_common_scale(r_view, rt_view)
    r_rt_s = _scale_to_c128(r_view, scale_rt)
    rt_s = _scale_to_c128(rt_view, scale_rt)

    rt_block = _compute_reconstruction_block(
        r_rt_s,
        rt_s,
        common_scale=scale_rt,
        band_groups_spec=band_groups_spec,
        top_k_bands=top_k,
        support_mask=mask_bool,
    )

    pred_block: Optional[Dict[str, Any]] = None
    gap_block: Optional[Dict[str, Any]] = None
    if p_view is not None:
        scale_pred = _pair_common_scale(r_view, p_view)
        r_p_s = _scale_to_c128(r_view, scale_pred)
        p_s = _scale_to_c128(p_view, scale_pred)
        pred_block = _compute_reconstruction_block(
            r_p_s,
            p_s,
            common_scale=scale_pred,
            band_groups_spec=band_groups_spec,
            top_k_bands=top_k,
            support_mask=mask_bool,
        )
        c_gap = (
            _finite_or_none(float(pred_block["complex_l2_rel"]) - float(rt_block["complex_l2_rel"]))
            if (pred_block["complex_l2_rel"] is not None and rt_block["complex_l2_rel"] is not None)
            else None
        )
        m_gap = (
            _finite_or_none(float(pred_block["mag_l2_rel"]) - float(rt_block["mag_l2_rel"]))
            if (pred_block["mag_l2_rel"] is not None and rt_block["mag_l2_rel"] is not None)
            else None
        )
        snr_loss = (
            _finite_or_none(float(rt_block["complex_snr_db"]) - float(pred_block["complex_snr_db"]))
            if (rt_block["complex_snr_db"] is not None and pred_block["complex_snr_db"] is not None)
            else None
        )
        retention = (
            _finite_or_none(float(rt_block["complex_l2_rel"]) / float(pred_block["complex_l2_rel"]))
            if (
                rt_block["complex_l2_rel"] is not None
                and pred_block["complex_l2_rel"] is not None
                and float(pred_block["complex_l2_rel"]) > 0.0
            )
            else None
        )
        gap_block = {
            "complex_l2_rel_gap": c_gap,
            "mag_l2_rel_gap": m_gap,
            "snr_loss_db": snr_loss,
            "prediction_retention_ratio": retention,
        }

    summary = {
        "roundtrip_complex_l2_rel": rt_block["complex_l2_rel"],
        "roundtrip_mag_l2_rel": rt_block["mag_l2_rel"],
        "roundtrip_phase_error_share": rt_block["phase_error_energy_share"],
        "predicted_complex_l2_rel": pred_block["complex_l2_rel"] if pred_block is not None else None,
        "predicted_mag_l2_rel": pred_block["mag_l2_rel"] if pred_block is not None else None,
        "predicted_phase_error_share": (
            pred_block["phase_error_energy_share"] if pred_block is not None else None
        ),
        "predicted_snr_loss_db": gap_block["snr_loss_db"] if gap_block is not None else None,
        "dense_compression_ratio": (
            code_audit["dense_compression_ratio"] if code_audit is not None else None
        ),
        "active_compression_ratio": (
            code_audit["active_compression_ratio"] if code_audit is not None else None
        ),
    }

    return sanitize_for_strict_json(
        {
            "kind": "bugscope_boundary_codec_audit",
            "schema_version": "1.0",
            "name": str(name),
            "all_finite": all_finite,
            "non_finite_input": not all_finite,
            "read_only_ok": _check_readonly(),
            "shape": r_meta["orig_shape"],
            "n_samples": int(B),
            "n_bands": int(D),
            "temporal_len": int(T),
            "is_complex": r_meta["is_complex"],
            "roundtrip": rt_block,
            "predicted": pred_block,
            "predicted_vs_roundtrip": gap_block,
            "code_compression": code_audit,
            "summary": summary,
        }
    )
