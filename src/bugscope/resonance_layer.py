"""Additive resonance & geometry audit instruments for `bugscope`.

WHY THIS MODULE EXISTS
----------------------
The oscilloscope measures amplitude, phase, temporal order, conjunction, task information and
accessibility. It has **no** instrument for three properties that matter for a resonant substrate:

1. **Partial resonance** — whether units respond *partially* (``0 < r < 1``) or are effectively
   binary (``r == 0`` or ``r >= saturation``). ``audit_threshold_clipping`` reports active-vs-extinct
   and ``always_clipped_unit_frac``; it does not report the shape *between* the ends.
2. **Kernel / compartment resonance** — a per-compartment resonance profile (peak frequency, bandwidth, Q)
   derived from frozen unit kernels ``(M, D, L_w)``. ``capture_packet_atlas`` reports a response distribution
   across packets, not a resonance curve across frequency.
3. **Geometry** — whether the 2-D ``(D x L_w)`` motif structure is causally load-bearing. The
   architecture schematic explicitly declares itself non-geometric (``SCHEMATIC_NON_GEOMETRIC_NOTE``),
   and from ``01_comp_direct`` onward the state is a scalar per compartment, so geometry can only be
   tested causally at the kernel / ``Z^(1)`` boundary.

DESIGN CONTRACT
---------------
* **Additive.** This module does not modify or re-implement any existing instrument. It imports
  nothing from the rest of the package and nothing from any network implementation.
* **Architecture-independent.** Zero dependency on external model code or checkpoints. Geometry is tested by
  supplying a caller-owned ``forward_fn``.
* **Read-only.** All array inputs are copied before use; no caller array is mutated.
* **Strict-JSON safe.** Every non-finite value is returned as ``None``, never ``NaN``/``Inf``.

HONEST LIMITS
-------------
* ``L_w`` is small in the current architecture (8 frames), so frequency resolution is ``1/L_w``.
  ``analyze_compartment_resonance`` reports ``freq_resolution`` and ``resolution_limited`` and must
  not be read as a fine-grained spectrum when ``L_w < 16``.
* ``audit_partial_resonance`` classifies by *magnitude thresholds*. It measures the shape of the
  response distribution; it does not by itself prove that the partial band carries information.
  Pair it with ``probe_linear_and_knn`` on the partial mask to answer that.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

__all__ = [
    "audit_partial_resonance",
    "analyze_compartment_resonance",
    "audit_geometry_permutation",
]


# ---------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------
def _finite_or_none(value: Any) -> Optional[float]:
    """Return a JSON-safe float, or None for non-finite / non-numeric input."""
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _gini(values: np.ndarray) -> Optional[float]:
    """Gini coefficient of a non-negative vector (None if undefined)."""
    a = np.asarray(values, dtype=np.float64).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    total = float(a.sum())
    if total <= 0.0:
        return 0.0
    a = np.sort(a)
    n = a.size
    idx = np.arange(1, n + 1, dtype=np.float64)
    return _finite_or_none((2.0 * float(np.dot(idx, a)) / (n * total)) - (n + 1.0) / n)


def _entropy_bits(counts: np.ndarray) -> Optional[float]:
    """Shannon entropy (bits) of a count vector."""
    c = np.asarray(counts, dtype=np.float64).ravel()
    total = float(c.sum())
    if total <= 0.0:
        return None
    p = c / total
    p = p[p > 0.0]
    return _finite_or_none(-float(np.sum(p * np.log2(p))))


# ---------------------------------------------------------------------------------------------
# 1. Partial resonance
# ---------------------------------------------------------------------------------------------
def audit_partial_resonance(
    activations: np.ndarray,
    *,
    active_thresh: float = 1e-3,
    sat_thresh: float = 0.95,
    unit_range: bool = True,
) -> Dict[str, Any]:
    """Decompose an activation tensor into zero / partial / saturated bands.

    Parameters
    ----------
    activations : array
        Any shape. The **first axis is samples**, every remaining axis is a unit. Complex input is
        accepted; magnitudes are used (``|x|``).
    active_thresh : float
        ``|x| <= active_thresh`` counts as silent.
    sat_thresh : float
        ``|x| >= sat_thresh`` counts as saturated.
    unit_range : bool
        ``True`` (default) assumes values already live on ``[0, 1]`` (default for normalized stages).
        ``False`` rescales by the global peak first.

    Returns
    -------
    dict with aggregate band fractions (over ever-active units), per-unit partialness, entropy,
    Gini of active magnitudes, and the count of effectively-binary units.
    """
    at = float(active_thresh)
    st = float(sat_thresh)
    if not (math.isfinite(at) and at >= 0.0):
        raise ValueError(f"active_thresh must be finite and >= 0, got {active_thresh}")
    if not (math.isfinite(st) and 0.0 < st <= 1.0):
        raise ValueError(f"sat_thresh must be finite in (0, 1], got {sat_thresh}")
    if st <= at:
        raise ValueError(f"sat_thresh ({st}) must exceed active_thresh ({at})")

    arr = np.array(activations, copy=True)
    if arr.ndim == 0:
        raise ValueError("activations must have at least 1 dimension")
    if arr.ndim == 1:
        arr = arr[:, None]
    n_samples = int(arr.shape[0])
    mag = np.abs(arr).astype(np.float64).reshape(n_samples, -1)

    if not bool(np.all(np.isfinite(mag))):
        return {"all_finite": False, "n_samples": n_samples, "n_units": int(mag.shape[1])}

    if not unit_range:
        top = float(np.max(mag)) if mag.size else 0.0
        if top > 0.0:
            mag = mag / top

    zero = mag <= at
    sat = mag >= st
    partial = (~zero) & (~sat)

    ever_active = ~np.all(zero, axis=0)
    n_units = int(mag.shape[1])
    n_active_units = int(np.sum(ever_active))
    if n_active_units == 0:
        return {
            "all_finite": True,
            "n_samples": n_samples,
            "n_units": n_units,
            "n_units_ever_active": 0,
            "frac_zero": 1.0,
            "frac_partial": 0.0,
            "frac_saturated": 0.0,
            "n_units_ever_partial": 0,
            "n_units_effectively_binary": 0,
            "binary_unit_frac": None,
            "mean_unit_partial_frac": None,
            "partial_entropy_bits": None,
            "gini_active_magnitude": None,
        }

    z_c = zero[:, ever_active]
    p_c = partial[:, ever_active]
    s_c = sat[:, ever_active]

    partial_per_unit = np.mean(p_c, axis=0)
    ever_partial = np.any(p_c, axis=0)
    # A unit is "effectively binary" if it is never in the partial band.
    effectively_binary = ~ever_partial

    active_mags = mag[:, ever_active][~zero[:, ever_active]]

    return {
        "all_finite": True,
        "n_samples": n_samples,
        "n_units": n_units,
        "n_units_ever_active": n_active_units,
        "frac_zero": _finite_or_none(np.mean(z_c)),
        "frac_partial": _finite_or_none(np.mean(p_c)),
        "frac_saturated": _finite_or_none(np.mean(s_c)),
        "n_units_ever_partial": int(np.sum(ever_partial)),
        "n_units_effectively_binary": int(np.sum(effectively_binary)),
        "binary_unit_frac": _finite_or_none(np.mean(effectively_binary)),
        "mean_unit_partial_frac": _finite_or_none(np.mean(partial_per_unit)),
        "partial_entropy_bits": _entropy_bits(
            np.array([int(np.sum(z_c)), int(np.sum(p_c)), int(np.sum(s_c))], dtype=np.float64)
        ),
        "gini_active_magnitude": _gini(active_mags),
    }


# ---------------------------------------------------------------------------------------------
# 2. Kernel / compartment resonance
# ---------------------------------------------------------------------------------------------
def analyze_compartment_resonance(
    kernels: np.ndarray,
    *,
    n_fft: Optional[int] = None,
    min_len_warn: int = 16,
) -> Dict[str, Any]:
    """Per-unit resonance profile from frozen receptive-unit kernels ``(M, D, L_w)``.

    Accepts ``(M, D, L_w)`` or ``(D, L_w)`` (single compartment) complex or real kernels. The time
    axis is the LAST axis. For each compartment the channel-summed power spectrum
    ``sum_d |FFT_t K[m, d, :]|^2`` is computed and summarised by peak frequency, spectral centroid,
    half-power bandwidth and Q.

    Complex kernels use the full two-sided shifted spectrum ``[-0.5, 0.5)`` so negative-frequency
    sinusoids ``exp(-i 2pi f t)`` are preserved without aliasing; real kernels use the one-sided
    ``rfft`` spectrum ``[0.0, +0.5]`` so Nyquist is ``+0.5``.

    The reported ``freq_resolution`` is ``1/L_w`` cycles/sample. When ``L_w < min_len_warn`` the
    result is flagged ``resolution_limited=True`` and must not be read as a fine spectrum.
    """
    k = np.array(kernels, copy=True)
    if k.ndim == 2:
        k = k[None, ...]
    if k.ndim != 3:
        raise ValueError(f"kernels must be (M, D, L_w) or (D, L_w); got shape {k.shape}")
    M, D, Lw = int(k.shape[0]), int(k.shape[1]), int(k.shape[2])
    if Lw < 2 or M == 0:
        return {
            "all_finite": True,
            "n_compartments": M,
            "n_channels": D,
            "kernel_len": Lw,
            "freq_resolution": _finite_or_none(1.0 / Lw) if Lw > 0 else None,
            "resolution_limited": True,
            "mean_peak_freq": None,
            "mean_spectral_centroid": None,
            "frac_dc_dominated": None,
            "mean_q": None,
            "per_compartment": [],
        }
    if not bool(np.all(np.isfinite(k.real))) or not bool(np.all(np.isfinite(k.imag))):
        return {"all_finite": False, "n_compartments": M, "n_channels": D, "kernel_len": Lw}

    nf = int(n_fft) if n_fft is not None else max(Lw, 8)
    if nf < Lw:
        raise ValueError(f"n_fft ({nf}) must be >= kernel length ({Lw})")

    is_complex = bool(np.iscomplexobj(k))
    if is_complex:
        spec = np.fft.fft(k, n=nf, axis=-1)  # (M, D, nf)
        power = np.fft.fftshift(np.sum(np.abs(spec) ** 2, axis=1), axes=-1)  # (M, nf)
        freqs = np.fft.fftshift(np.fft.fftfreq(nf, d=1.0))  # [-0.5, 0.5)
    else:
        spec = np.fft.rfft(k, n=nf, axis=-1)  # (M, D, nf//2+1)
        power = np.sum(np.abs(spec) ** 2, axis=1)  # (M, nf//2+1)
        freqs = np.fft.rfftfreq(nf, d=1.0)  # [0.0, +0.5]
    df = 1.0 / float(nf)

    per: list = []
    peak_freqs: list = []
    centroids: list = []
    qs: list = []
    n_dc = 0
    for m in range(M):
        p = power[m]
        total = float(np.sum(p))
        if total <= 0.0:
            per.append(
                {
                    "index": m,
                    "peak_freq": None,
                    "spectral_centroid": None,
                    "half_power_bandwidth": None,
                    "q": None,
                }
            )
            continue
        peak_bin = int(np.argmax(p))
        f_peak = float(freqs[peak_bin])
        if is_complex:
            # Circular spectral centroid on [-0.5, 0.5) avoids branch-cut bias at +/-0.5.
            z_mean = complex(np.dot(p, np.exp(2j * math.pi * freqs)) / total)
            centroid: Optional[float] = (
                float(math.atan2(z_mean.imag, z_mean.real) / (2.0 * math.pi))
                if abs(z_mean) > 1e-12
                else None
            )
        else:
            centroid = float(np.dot(freqs, p) / total)
        half_power = 0.5 * float(p[peak_bin])
        above = p >= half_power
        # contiguous half-power width around the peak (circular wrap for two-sided complex spectrum)
        if is_complex:
            if bool(np.all(above)):
                width_bins = int(p.size)
            else:
                lo = peak_bin
                hi = peak_bin
                width_bins = 1
                while width_bins < p.size and above[(lo - 1) % p.size]:
                    lo = (lo - 1) % p.size
                    width_bins += 1
                while width_bins < p.size and above[(hi + 1) % p.size]:
                    hi = (hi + 1) % p.size
                    width_bins += 1
        else:
            lo = peak_bin
            while lo - 1 >= 0 and above[lo - 1]:
                lo -= 1
            hi = peak_bin
            while hi + 1 < p.size and above[hi + 1]:
                hi += 1
            width_bins = int(hi - lo + 1)
        bandwidth = float(width_bins) * df
        q = float(abs(f_peak) / bandwidth) if bandwidth > 0.0 and abs(f_peak) > 0.0 else None
        if f_peak == 0.0:
            n_dc += 1
        peak_freqs.append(f_peak)
        if centroid is not None:
            centroids.append(centroid)
        if q is not None:
            qs.append(q)
        per.append(
            {
                "index": m,
                "peak_freq": _finite_or_none(f_peak),
                "spectral_centroid": _finite_or_none(centroid),
                "half_power_bandwidth": _finite_or_none(bandwidth),
                "q": _finite_or_none(q),
            }
        )

    return {
        "all_finite": True,
        "n_compartments": M,
        "n_channels": D,
        "kernel_len": Lw,
        "n_fft": nf,
        "freq_resolution": _finite_or_none(1.0 / Lw),
        "resolution_limited": bool(Lw < int(min_len_warn)),
        "mean_peak_freq": _finite_or_none(np.mean(peak_freqs)) if peak_freqs else None,
        "mean_spectral_centroid": _finite_or_none(np.mean(centroids)) if centroids else None,
        "frac_dc_dominated": _finite_or_none(n_dc / M) if M else None,
        "mean_q": _finite_or_none(np.mean(qs)) if qs else None,
        "per_compartment": per,
    }


# ---------------------------------------------------------------------------------------------
# 3. Geometry permutation (causal)
# ---------------------------------------------------------------------------------------------
def _permute_axes(k: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    M, D, Lw = k.shape
    if mode == "identity":
        return k.copy()
    if mode == "channel":
        return k[:, rng.permutation(D), :]
    if mode == "time":
        return k[:, :, rng.permutation(Lw)]
    if mode == "time_reverse":
        return k[:, :, ::-1]
    if mode == "channel_and_time":
        return k[:, rng.permutation(D), :][:, :, rng.permutation(Lw)]
    raise ValueError(f"unsupported geometry permutation mode: {mode!r}")


def audit_geometry_permutation(
    kernels: np.ndarray,
    forward_fn: Callable[[np.ndarray], np.ndarray],
    *,
    modes: Sequence[str] = ("identity", "channel", "time", "time_reverse", "channel_and_time"),
    seed: int = 0,
) -> Dict[str, Any]:
    """Causally test whether the 2-D ``(D x L_w)`` kernel geometry carries information.

    Accepts ``(M, D, L_w)`` or ``(D, L_w)`` (single compartment). ``forward_fn`` receives a kernel
    tensor of the same shape as ``kernels`` and returns a response array. The baseline is
    ``forward_fn(kernels)``; each permutation mode is applied **globally** (the same axis
    permutation to every compartment) and the relative response change is reported.

    A large response change under ``channel`` or ``time`` means the axis identity is load-bearing
    (the motif is genuinely 2-D). Chaotic sensitivity is bounded by including ``identity``, which
    must produce exactly ``rel_l2 == 0`` — if it does not, ``forward_fn`` is not deterministic and
    the whole test is void (reported as ``deterministic_baseline: False``).
    """
    k = np.array(kernels, copy=True)
    was_2d = k.ndim == 2
    if was_2d:
        k = k[None, ...]
    if k.ndim != 3:
        raise ValueError(f"kernels must be (M, D, L_w) or (D, L_w); got shape {k.shape}")
    if not callable(forward_fn):
        raise ValueError("forward_fn must be callable")

    base = np.asarray(forward_fn(k[0] if was_2d else k))
    base_norm = _finite_or_none(np.linalg.norm(base))

    rng = np.random.default_rng(int(seed))
    per_mode: Dict[str, Any] = {}
    deterministic = True
    for mode in modes:
        kp = _permute_axes(k, mode, rng)
        resp = np.asarray(forward_fn(kp[0] if was_2d else kp))
        if resp.shape != base.shape:
            raise ValueError(f"forward_fn returned shape {resp.shape} for mode {mode!r}, expected {base.shape}")
        diff = resp - base
        num = _finite_or_none(np.linalg.norm(diff))
        if base_norm is None or base_norm == 0.0 or num is None:
            rel: Optional[float] = None
        else:
            rel = _finite_or_none(num / base_norm)
        if mode == "identity" and (num is None or num > 0.0):
            deterministic = False
        per_mode[mode] = {
            "abs_change": num,
            "rel_l2": rel,
            "max_abs_change": _finite_or_none(np.max(np.abs(diff))) if diff.size else 0.0,
        }

    return {
        "all_finite": bool(base_norm is not None),
        "n_compartments": int(k.shape[0]),
        "n_channels": int(k.shape[1]),
        "kernel_len": int(k.shape[2]),
        "baseline_norm": base_norm,
        "deterministic_baseline": bool(deterministic),
        "seed": int(seed),
        "per_mode": per_mode,
    }
