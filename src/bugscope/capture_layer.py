"""Long-capture rendering for `bugscope` — a time-strip "video of the signal".

WHY
---
A single `ℂ^(D×T)` packet is one frame. Any structure slower than the packet — a phrase, a
dialect shift, a motor duty cycle, a bus transaction — is invisible inside one frame. This module
renders many consecutive packets as **one wide image**: magnitude over time on top, phase over
time underneath.

DESIGN CONTRACT
---------------
* Input is any iterable of `(D, T)` complex (or real) frames — a list, a generator, a live stream.
  `D` **and** `T` must agree across all frames of one capture; both are validated.
* Downsampling is **coherent**: complex values are block-averaged, so a slowly rotating phasor
  keeps its phase and a cancelling pair correctly averages toward zero magnitude. Magnitude-only
  averaging would fabricate energy that is not there.
* Masking is **one rule, applied to every output**: a cell is valid iff
  `|S| > max(phase_floor_rel · rms(|S|) , phase_floor)`. Invalid cells are rendered **black** in the
  static strip, in every per-frame PNG, and in the video. A silent region must never show random
  phase, because that is exactly the artefact that made audio look like it had `{0, π}` phase.
* Statistics are computed on the **pre-decimation** field, so they describe the packets and not
  the renderer.
* No global matplotlib backend switch: figures are built with `Figure` + `FigureCanvasAgg`, so
  importing this module cannot hijack a caller's plotting state.
* Read-only: frames are copied, never mutated.

HONEST LIMITS
-------------
* Coherent averaging is the right operation for aligned/narrowband structure and the wrong one for
  two independent components in the same cell — those cancel.
* **Boxcar decimation has nulls.** Averaging `M` consecutive columns with a common phase increment
  `θ` multiplies the column by the Dirichlet factor `sin(Mθ/2)/(M·sin(θ/2))`, which is zero at
  `θ = 2πk/M`. A full-strength component sitting exactly on a null renders as `|S| ≈ 0`, is masked,
  and is counted as masked. The nulls are recorded in the sidecar
  (`decimation_null_cycles_per_column`) so the image cannot be misread. The attenuation is a
  property of the render, not of the packets.
* Phase is relative to each frame's own analysis reference. Across frames of the *same* encoder
  this is consistent; do not mix captures from different encoders on one strip.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union

import matplotlib
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

__all__ = ["render_long_capture", "coherent_downsample"]

_STRIP_MODES = ("mag+phase", "mag", "phase")
_BAD_COLOUR = "black"


def _cmap(name: str):
    """Colormap that renders masked cells black (never transparent, never white)."""
    return matplotlib.colormaps[name].with_extremes(bad=_BAD_COLOUR)


def _rms_scale(field: np.ndarray) -> float:
    """Per-cell RMS of |S|. Column-count invariant, unlike the Frobenius norm.

    `‖S‖_F` grows as `sqrt(N_cells)`, so masking with a fixed fraction of it would mask a longer
    capture more aggressively for the same signal. The charter's threshold is a per-packet
    quantity; RMS is its per-cell equivalent.
    """
    mag = np.abs(field)
    return float(np.sqrt(np.mean(mag * mag))) if mag.size else 0.0


def mask_threshold(field: np.ndarray, eps_abs: float, eps_rel: float) -> float:
    """One threshold for a whole capture: `max(eps_rel·rms(|S|), eps_abs)`."""
    return max(float(eps_rel) * _rms_scale(field), float(eps_abs))


def _valid_mask(field: np.ndarray, eps_abs: float = 0.0, eps_rel: float = 0.0,
                *, threshold: Optional[float] = None) -> np.ndarray:
    """Charter §3.3 mask: valid iff `|S| > threshold`, strict.

    `threshold` must be supplied by the caller when several arrays (the decimated strip, each
    per-frame image) belong to one capture. Deriving it per array gives each array a different
    floor: decimation attenuates, so a post-decimation RMS is both smaller than the capture's and
    derived from the very values it has to judge.
    """
    thr = mask_threshold(field, eps_abs, eps_rel) if threshold is None else float(threshold)
    return np.abs(field) > thr


def _decimation_plan(n_cols: int, max_cols: int) -> Tuple[int, int, int]:
    """Return `(block_len, n_full_columns, tail_len)` for `coherent_downsample`."""
    if n_cols <= max_cols:
        return 1, int(n_cols), 0
    block = int(math.ceil(n_cols / float(max_cols)))
    keep = (n_cols // block) * block
    return block, int(keep // block), int(n_cols - keep)


def _circular_std(angles: np.ndarray) -> float:
    """Circular standard deviation `sqrt(-2 ln R)`, capped at pi.

    A linear std over wrapped angles is wrong: a tight cluster around `±π` reports ~π instead of
    ~0. The resultant length `R` is rotation-invariant, so this statistic is too.
    """
    if angles.size == 0:
        return 0.0
    r = float(np.abs(np.mean(np.exp(1j * angles))))
    if r <= 1e-12:
        return float(np.pi)
    if r >= 1.0:
        return 0.0
    return float(min(math.sqrt(-2.0 * math.log(r)), math.pi))


def _video_tile(mag: np.ndarray, phase: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Two-half tile in [0, 1]: magnitude (own scale) on top, phase (absolute scale) below.

    The halves are scaled **independently**. A shared global min/max quantises the phase half to a
    single value whenever `|S|` is much larger than 1, destroying the one thing the video exists to
    show.
    """
    m = np.where(valid, mag, 0.0)
    lo, hi = float(m.min()), float(m.max())
    if hi > lo:
        m01 = (m - lo) / (hi - lo)
    else:
        # a constant field has no dynamic range: show it at full scale when it is non-zero,
        # never at 0, which would be indistinguishable from silence
        m01 = np.where(m > 0.0, 1.0, 0.0)
    p01 = np.where(valid, (np.mod(phase, 2.0 * np.pi)) / (2.0 * np.pi), 0.0)
    return np.concatenate([m01, p01], axis=0)


def coherent_downsample(field: np.ndarray, max_cols: int) -> np.ndarray:
    """Block-average a complex `(D, N)` field along the time axis without losing phase.

    `max_cols` is the maximum number of output columns. Blocks of complex values are summed and
    divided by the count (a coherent mean), so:
      - identical frames reproduce themselves exactly;
      - a phasor rotating by a constant increment per column keeps a well-defined mean phase,
        **attenuated** by the Dirichlet factor `sin(Mθ/2)/(M·sin(θ/2))`, which is zero at
        `θ = 2πk/M` (see HONEST LIMITS);
      - two exactly anti-phase contributions average toward zero magnitude, correctly.
    """
    if max_cols < 1:
        raise ValueError(f"max_cols must be >= 1, got {max_cols}")
    f = np.asarray(field)
    if f.ndim != 2:
        raise ValueError(f"field must be 2-D (D, N), got shape {f.shape}")
    n = int(f.shape[1])
    if n <= max_cols:
        return np.array(f, copy=True)
    block = int(math.ceil(n / float(max_cols)))
    keep = (n // block) * block
    head = f[:, :keep].reshape(f.shape[0], keep // block, block)
    mean = head.sum(axis=2) / float(block)
    tail = f[:, keep:]
    if tail.shape[1] > 0:
        mean = np.concatenate([mean, tail.sum(axis=1, keepdims=True) / float(tail.shape[1])], axis=1)
    return mean


def _event_stats(
    active: np.ndarray,
    frame_period_s: Optional[float],
    *,
    cols_per_frame: int = 1,
) -> Dict[str, Any]:
    """Density, runs and interval statistics of a per-column activity mask.

    For a continuous source this describes loudness structure; for a digital bus it is the closest
    honest analogue of "events in the window". It deliberately reports what a window *cannot* see:
    each packet contributes ``cols_per_frame`` (``T``) columns, so events closer together than one
    column are merged, and an event that straddles the window edge is truncated. Both are counted,
    not hidden.
    """
    active = np.asarray(active, dtype=bool)
    n = int(active.size)
    if n == 0:
        return {"n_columns": 0}
    if cols_per_frame < 1:
        raise ValueError(f"cols_per_frame must be >= 1, got {cols_per_frame}")

    col_period_s: Optional[float] = None
    if frame_period_s is not None:
        fp = float(frame_period_s)
        if not (math.isfinite(fp) and fp > 0.0):
            raise ValueError(f"frame_period_s must be finite and > 0, got {frame_period_s}")
        col_period_s = fp / float(cols_per_frame)

    pad = np.concatenate([[False], active, [False]])
    edges = np.flatnonzero(pad[1:] != pad[:-1])
    starts, ends = edges[0::2], edges[1::2] - 1
    durations = (ends - starts + 1).astype(np.int64)
    gaps = np.diff(starts).astype(np.int64) if starts.size > 1 else np.zeros(0, dtype=np.int64)

    def scaled(x: np.ndarray) -> Optional[list]:
        if col_period_s is None:
            return None
        return [float(v) * col_period_s for v in np.atleast_1d(x)]

    out: Dict[str, Any] = {
        "n_columns": n,
        "cols_per_frame": int(cols_per_frame),
        "active_frac": float(np.mean(active)),
        "n_events": int(starts.size),
        "event_duration_columns": {
            "min": int(durations.min()) if durations.size else 0,
            "max": int(durations.max()) if durations.size else 0,
            "mean": float(durations.mean()) if durations.size else 0.0,
        },
        "inter_event_columns": {
            "min": int(gaps.min()) if gaps.size else None,
            "max": int(gaps.max()) if gaps.size else None,
            "mean": float(gaps.mean()) if gaps.size else None,
        },
        "truncated_at_start": bool(active[0]),
        "truncated_at_end": bool(active[-1]),
        "merge_warning": (
            "one column is one time-step (1/T of a packet): events closer than one column are "
            "merged and cannot be recovered from this capture"
        ),
    }
    if col_period_s is not None and frame_period_s is not None:
        out["frame_period_s"] = float(frame_period_s)
        out["column_period_s"] = float(col_period_s)
        out["event_duration_s"] = scaled(durations)
        out["inter_event_s"] = scaled(gaps) if gaps.size else []
        out["window_duration_s"] = float(n) * col_period_s
        out["timing_resolution_s"] = float(col_period_s)
    return out


def _block_len(n_cols: int, max_cols: int) -> int:
    if n_cols <= max_cols:
        return 1
    return int(math.ceil(n_cols / float(max_cols)))


def render_long_capture(
    frames: Iterable[np.ndarray],
    out_path: Union[str, Path],
    *,
    strip: str = "mag+phase",
    max_frames: int = 720,
    max_cols: int = 4096,
    phase_floor: float = 1e-6,
    phase_floor_rel: float = 0.0,
    frame_period_s: Optional[float] = None,
    title: Optional[str] = None,
    frames_dir: Optional[Union[str, Path]] = None,
    video_path: Optional[Union[str, Path]] = None,
    fps: float = 12.0,
    dpi: int = 120,
    cmap_mag: str = "viridis",
    cmap_phase: str = "twilight",
    sidecar_json: bool = True,
) -> Path:
    """Render a long capture of consecutive `ℂ^(D×T)` frames as a wide time strip.

    Parameters
    ----------
    frames
        Iterable of `(D, T)` arrays. Complex or real. At most `max_frames` are consumed.
    out_path
        PNG to write.
    strip
        `"mag+phase"` (default), `"mag"`, or `"phase"`.
    max_frames
        Maximum frames consumed from the iterable.
    max_cols
        Maximum rendered time columns. Above this, `coherent_downsample` is applied and the
        Dirichlet attenuation/null positions are recorded in the sidecar.
    phase_floor
        Absolute mask floor, strictly positive: cells with
        `|S| <= max(phase_floor_rel·rms(|S|), phase_floor)` are masked.
    phase_floor_rel
        Relative mask floor, in units of the per-cell RMS of `|S|`. One threshold is computed
        from the whole capture and applied identically to the strip, the per-frame PNGs and the
        video.
    frames_dir
        Optional directory; each consumed frame is written as its own PNG.
    video_path
        Optional `.mp4` or `.gif` of the per-frame magnitude+phase panel.
    fps
        Frame rate for `video_path`.

    Returns
    -------
    Path
        The written PNG. If `sidecar_json`, a `*.json` with capture statistics is written beside it.
    """
    if strip not in _STRIP_MODES:
        raise ValueError(f"strip must be one of {_STRIP_MODES}, got {strip!r}")
    if max_frames < 1:
        raise ValueError(f"max_frames must be >= 1, got {max_frames}")
    if max_cols < 1:
        raise ValueError(f"max_cols must be >= 1, got {max_cols}")
    if not (math.isfinite(float(phase_floor)) and phase_floor > 0.0):
        raise ValueError(f"phase_floor must be finite and > 0, got {phase_floor}")
    if not (math.isfinite(float(phase_floor_rel)) and phase_floor_rel >= 0.0):
        raise ValueError(f"phase_floor_rel must be finite and >= 0, got {phase_floor_rel}")
    fps_f = float(fps)
    if not (math.isfinite(fps_f) and fps_f > 0.0):
        raise ValueError(f"fps must be finite and > 0, got {fps}")
    if frame_period_s is not None:
        fp_f = float(frame_period_s)
        if not (math.isfinite(fp_f) and fp_f > 0.0):
            raise ValueError(f"frame_period_s must be finite and > 0, got {frame_period_s}")

    # ---------------- collect + validate BEFORE touching the filesystem ----------------
    collected: List[np.ndarray] = []
    d_shape: Optional[int] = None
    t_shape: Optional[int] = None
    n_skipped_empty = 0
    for frame in itertools.islice(frames, int(max_frames)):
        f = np.asarray(frame)
        if f.size == 0:
            n_skipped_empty += 1
            continue
        if f.ndim != 2:
            raise ValueError(f"each frame must be 2-D (D, T), got shape {f.shape}")
        if not (bool(np.all(np.isfinite(f.real))) and bool(np.all(np.isfinite(f.imag)))):
            raise ValueError("frames must be finite (no NaN/Inf)")
        if d_shape is None:
            d_shape = int(f.shape[0])
            t_shape = int(f.shape[1])
        else:
            if int(f.shape[0]) != d_shape:
                raise ValueError(f"inconsistent D across frames: {f.shape[0]} != {d_shape}")
            if int(f.shape[1]) != t_shape:
                raise ValueError(f"inconsistent T across frames: {f.shape[1]} != {t_shape}")
        collected.append(np.array(f, copy=True))

    if not collected:
        raise ValueError("no non-empty frames were supplied")

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fdir = Path(frames_dir) if frames_dir is not None else None
    if fdir is not None:
        fdir.mkdir(parents=True, exist_ok=True)

    n_frames = len(collected)
    t_each = int(t_shape or 0)
    stacked = np.concatenate(collected, axis=1)  # (D, n_frames*T)
    n_cols_raw = int(stacked.shape[1])

    # ---------------- statistics on the RAW field (pre-decimation) ----------------
    thr = mask_threshold(stacked, float(phase_floor), float(phase_floor_rel))
    raw_valid = _valid_mask(stacked, threshold=thr)
    raw_mag = np.abs(stacked).astype(np.float64)
    raw_phase = np.angle(stacked).astype(np.float64)
    masked_phase_frac = float(np.mean(~raw_valid))
    phase_valid_cells = int(np.count_nonzero(raw_valid))
    phase_std = _circular_std(raw_phase[raw_valid]) if phase_valid_cells > 0 else None

    # ---------------- render field ----------------
    field = coherent_downsample(stacked, int(max_cols))
    valid = _valid_mask(field, threshold=thr)
    mag = np.abs(field).astype(np.float64)
    phase = np.angle(field).astype(np.float64)
    mag_plot = np.ma.masked_where(~valid, mag)
    phase_plot = np.ma.masked_where(~valid, phase)
    phase_floor_eff = thr

    block, n_full_cols, tail_len = _decimation_plan(n_cols_raw, int(max_cols))
    cmap_m = _cmap(cmap_mag)
    cmap_p = _cmap(cmap_phase)

    # ---------------- static strip ----------------
    rows = 2 if strip == "mag+phase" else 1
    fig_h = 5.2 if rows == 2 else 3.2
    fig = Figure(figsize=(19, fig_h))
    FigureCanvasAgg(fig)
    axes = fig.subplots(rows, 1, squeeze=False)[:, 0]
    default_title = f"Long capture — {n_frames} frames × {t_each} = {n_cols_raw} cols"
    fig.suptitle(title or default_title, fontsize=12)

    row_i = 0
    if strip in ("mag+phase", "mag"):
        ax = axes[row_i]
        mag_vmax = float(np.max(mag)) if mag.size else 0.0
        im = ax.imshow(mag_plot, aspect="auto", origin="lower", cmap=cmap_m,
                       vmin=0.0, vmax=(mag_vmax if mag_vmax > 0.0 else 1.0))
        ax.set_title("|S|  magnitude over time", fontsize=10)
        ax.set_ylabel("D")
        fig.colorbar(im, ax=ax, fraction=0.020, pad=0.01)
        row_i += 1
    if strip in ("mag+phase", "phase"):
        ax = axes[row_i]
        im = ax.imshow(phase_plot, aspect="auto", origin="lower", cmap=cmap_p,
                       vmin=-np.pi, vmax=np.pi)
        ax.set_title(f"arg S  phase over time   (masked where |S| <= {phase_floor_eff:.3g})",
                     fontsize=10)
        ax.set_ylabel("D")
        ax.set_xlabel("time column")
        fig.colorbar(im, ax=ax, fraction=0.020, pad=0.01)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(out_path, dpi=int(dpi))

    # ---------------- optional per-frame PNGs / video ----------------
    frames_written = 0
    video_written = None
    if fdir is not None or video_path is not None:
        video_frames: List[np.ndarray] = []
        for i, f in enumerate(collected):
            fm = np.abs(f).astype(np.float64)
            fph = np.angle(f).astype(np.float64)
            fvalid = _valid_mask(f, threshold=thr)
            if fdir is not None:
                fp = fdir / f"frame_{i:06d}.png"
                nrows = 2 if strip == "mag+phase" else 1
                fig2 = Figure(figsize=(6.0, 3.2 if nrows == 2 else 1.9))
                FigureCanvasAgg(fig2)
                ax2 = fig2.subplots(nrows, 1, squeeze=False)[:, 0]
                k = 0
                if strip in ("mag+phase", "mag"):
                    ax2[k].imshow(np.ma.masked_where(~fvalid, fm), aspect="auto",
                                  origin="lower", cmap=cmap_m)
                    ax2[k].set_title(f"|S| frame {i}", fontsize=8)
                    k += 1
                if strip in ("mag+phase", "phase"):
                    ax2[k].imshow(np.ma.masked_where(~fvalid, fph), aspect="auto",
                                  origin="lower", cmap=cmap_p, vmin=-np.pi, vmax=np.pi)
                    ax2[k].set_title(f"phase frame {i}", fontsize=8)
                fig2.tight_layout()
                fig2.savefig(fp, dpi=90)
                frames_written += 1
            if video_path is not None:
                video_frames.append(_video_tile(fm, fph, fvalid))

        if video_path is not None:
            import imageio.v2 as imageio

            vp = Path(video_path)
            vp.parent.mkdir(parents=True, exist_ok=True)
            arr = np.stack(video_frames, axis=0).astype(np.float32)
            arr8 = (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
            arr8 = np.repeat(arr8[:, :, :, None], 3, axis=3)
            if vp.suffix.lower() == ".gif":
                imageio.mimsave(str(vp), arr8, duration=1.0 / fps_f, loop=0)
            else:
                imageio.mimwrite(str(vp), arr8, fps=fps_f, macro_block_size=1)
            video_written = str(vp)

    if sidecar_json:
        side = out_path.with_suffix(out_path.suffix + ".json")
        payload: Dict[str, Any] = {
            "out_path": str(out_path),
            "strip": strip,
            "n_frames": int(n_frames),
            "t_per_frame": int(t_each),
            "D": int(d_shape or 0),
            "cols_raw": int(n_cols_raw),
            "cols_rendered": int(field.shape[1]),
            "max_cols": int(max_cols),
            "block_len": int(block),
            "tail_len": int(tail_len),
            "coherent_downsample_applied": bool(field.shape[1] != n_cols_raw),
            "decimation_null_cycles_per_column": (
                [k / float(block) for k in range(1, block)] if block > 1 else []
            ),
            "tail_null_cycles_per_column": (
                [k / float(tail_len) for k in range(1, tail_len)] if tail_len > 1 else []
            ),
            "decimation_note": (
                "boxcar multiplies a column with increment theta by sin(M*theta/2)/(M*sin(theta/2)); "
                "full blocks use M=block_len, the final column uses M=tail_len (0 means none)"
            ),
            "mask_rule": "|S| > max(phase_floor_rel * rms(|S|), phase_floor)",
            "phase_floor": float(phase_floor),
            "phase_floor_rel": float(phase_floor_rel),
            "phase_floor_effective": float(phase_floor_eff),
            "stats_domain": "pre_decimation",
            "events": _event_stats(raw_valid.any(axis=0), frame_period_s, cols_per_frame=t_each),
            "masked_phase_frac": masked_phase_frac,
            "masked_frac_rendered": float(np.mean(~valid)),
            "rendered_valid_cells": int(np.count_nonzero(valid)),
            "mag_mean": float(np.mean(raw_mag)),
            "mag_p95": float(np.percentile(raw_mag, 95)),
            "mag_max": float(np.max(raw_mag)),
            "phase_std": phase_std,
            "phase_std_definition": (
                "circular: sqrt(-2*ln|mean(exp(i*phase))|), capped at pi; null when no cell "
                "passes the mask (zero spread and no samples are different facts)"
            ),
            "phase_valid_cells": phase_valid_cells,
            "max_frames": int(max_frames),
            "skipped_empty_frames": int(n_skipped_empty),
            "frames_dir": str(fdir) if fdir is not None else None,
            "frames_written": int(frames_written),
            "video_path": video_written,
            "fps": fps_f,
        }
        side.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    return out_path
