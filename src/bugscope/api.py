"""One call that runs the whole oscilloscope and writes a bundle you can open.

WHY
---
Every instrument in `bugscope` was individually correct and individually unreachable: nothing
composed them, so in practice they were not used. This module is the composition layer. It answers
one question — *"show me what the signal is doing, everywhere, and leave the numbers on disk"* —
with one call:

    from bugscope import observe
    obs = observe(packets={"audio": packets}, out_dir="runs/e1", name="audio_cqt")
    print(obs.paths["workbench_html"])

WHAT IT COMPOSES
----------------
* **signal** → `render_long_capture` per modality (magnitude + phase over time, optional video)
* **encoder / decoder / network / training** → `run_oscilloscope` when a `network` adapter and
  `SignalBatch`es are supplied; every scalar it returns is flattened into the metrics panel
* **receptive units / templates** → `analyze_compartment_resonance` over frozen unit kernels `(M, D, L_w)`
* **partial resonance** → `audit_partial_resonance` over any activation tensor
* **path / kernel geometry** → `audit_geometry_permutation`, when a `forward_fn` is given
* **bundle** → one offline HTML workbench plus one strict-JSON numbers file

Nothing here mutates the network: every tap is read-only, and the adapters decide what is exposed.
Anything not supplied is *declared omitted* in the bundle rather than silently skipped.
"""

from __future__ import annotations

import copy
import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Union

import numpy as np

from .boundary_codec_layer import audit_boundary_codec
from .capture_layer import render_long_capture
from .relay_layer import audit_multihop_wave_relay
from .resonance_layer import (
    analyze_compartment_resonance,
    audit_geometry_permutation,
    audit_partial_resonance,
)
from .selection_layer import audit_selection_funnel
from .suite import run_oscilloscope
from .workbench import build_workbench_bundle, save_workbench_html


@dataclass
class Observation:
    """Everything one `observe()` call produced, already on disk."""

    numbers: Dict[str, Any]
    bundle: Dict[str, Any]
    paths: Dict[str, Path] = field(default_factory=dict)
    captures: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    resonance: Dict[str, Any] = field(default_factory=dict)
    oscilloscope: Optional[Dict[str, Any]] = None
    relay_alignment: Optional[Dict[str, Any]] = None
    selection_funnel: Optional[Dict[str, Any]] = None
    boundary_codec: Optional[Dict[str, Any]] = None

    def __getitem__(self, key: str) -> Any:
        return self.paths[key]


def _flatten_scalars(obj: Any, prefix: str = "", depth: int = 0, max_rows: int = 400) -> list:
    """Flatten nested dicts/lists into `[[path, value], ...]`, scalars only, bounded."""
    rows: list = []
    if len(rows) >= max_rows:
        return rows
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if len(rows) >= max_rows:
                break
            rows.extend(_flatten_scalars(v, f"{prefix}.{k}" if prefix else str(k), depth + 1, max_rows))
    elif isinstance(obj, (list, tuple)):
        if depth >= 2:
            if len(obj) <= 8:
                rows.append([prefix or "list", [float(x) if isinstance(x, (int, float)) else str(x) for x in obj]])
            return rows
        for i, v in enumerate(obj[:32]):
            rows.extend(_flatten_scalars(v, f"{prefix}[{i}]", depth + 1, max_rows))
    elif isinstance(obj, (np.generic,)):
        rows.append([prefix, obj.item()])
    elif isinstance(obj, (int, float, bool, str)) or obj is None:
        rows.append([prefix, obj])
    return rows[:max_rows]


def _reject_private_labels(obj: Any, path: str = "metrics", _seen: Optional[set] = None) -> None:
    """Refuse underscore-prefixed keys anywhere the strict-JSON sanitiser would drop them.

    `sanitize_for_strict_json` -> `strip_private_keys` descends into dicts, lists/tuples, sets,
    object/structured arrays, `np.void` records and dataclasses, dropping any `_`-prefixed key on
    the way. A caller metric named `_x` would therefore vanish with no warning, so this walker
    mirrors that dispatch exactly and raises instead. Leaves (`str`, `bytes`, complex, scalars) are
    not descended into by the sanitiser and are not checked here.
    """
    seen = _seen if _seen is not None else set()
    oid = id(obj)
    if isinstance(obj, (Mapping, list, tuple, set, frozenset, np.ndarray)) or (
        dataclasses.is_dataclass(obj) and not isinstance(obj, type)
    ):
        if oid in seen:
            return
        seen.add(oid)

    def bad(key: Any, where: str) -> None:
        raise ValueError(
            f"{where} uses a reserved '_' prefix; the strict-JSON sanitiser drops such keys. "
            f"Rename it."
        )

    try:
        if isinstance(obj, Mapping):
            for k, v in obj.items():
                if isinstance(k, str) and k.startswith("_"):
                    bad(k, f"{path}[{k!r}]")
                _reject_private_labels(v, f"{path}[{k!r}]", seen)
        elif isinstance(obj, (list, tuple)):
            for i, v in enumerate(obj):
                _reject_private_labels(v, f"{path}[{i}]", seen)
        elif isinstance(obj, (set, frozenset)):
            for i, v in enumerate(obj):
                _reject_private_labels(v, f"{path}{{set[{i}]}}", seen)
        elif isinstance(obj, np.ndarray):
            if obj.dtype.names is not None:
                for name in obj.dtype.names:
                    if str(name).startswith("_"):
                        bad(name, f"{path}.{name}")
            elif obj.dtype.hasobject or obj.dtype.kind in ("S", "V"):
                # the sanitiser calls .tolist() on these and then recurses
                _reject_private_labels(obj.tolist(), path, seen)
        elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            for f in dataclasses.fields(obj):
                if str(f.name).startswith("_"):
                    bad(f.name, f"{path}.{f.name}")
                _reject_private_labels(getattr(obj, f.name, None), f"{path}.{f.name}", seen)
        elif isinstance(obj, np.void) and getattr(obj.dtype, "names", None):
            for name in obj.dtype.names:
                if str(name).startswith("_"):
                    bad(name, f"{path}.{name}")
                _reject_private_labels(obj[name], f"{path}.{name}", seen)
    finally:
        seen.discard(oid)


def _capture_items(packets: Mapping[str, Any], out_dir: Path, name: str,
                   *, max_frames: int, max_cols: int, phase_floor: float,
                   phase_floor_rel: float, video: bool, fps: float,
                   frame_period_s: Optional[float]) -> tuple:
    """Render one long-capture strip per modality. Returns (items, sidecars, paths)."""
    items: list = []
    sidecars: Dict[str, Any] = {}
    paths: Dict[str, Path] = {}
    for modality, frames in packets.items():
        arr = np.asarray(frames)
        if arr.ndim < 3:
            raise ValueError(f"packets[{modality!r}] must be (B, D, T) or (N, ...), got {arr.shape}")
        png = out_dir / f"{name}_{modality}_strip.png"
        render_long_capture(
            list(arr), png,
            max_frames=int(max_frames), max_cols=int(max_cols),
            phase_floor=float(phase_floor), phase_floor_rel=float(phase_floor_rel),
            frame_period_s=frame_period_s,
            title=f"{name} — {modality}",
            video_path=(out_dir / f"{name}_{modality}.mp4") if video else None,
            fps=float(fps),
        )
        import json as _json
        side = _json.loads(png.with_suffix(png.suffix + ".json").read_text())
        sidecars[modality] = side
        paths[f"capture_{modality}"] = png
        items.append({
            "label": f"{modality} — {side['n_frames']} frames x {side['t_per_frame']} = {side['cols_raw']} columns",
            "path": png.name,
            "n_frames": side["n_frames"],
            "cols_raw": side["cols_raw"],
            "cols_rendered": side["cols_rendered"],
            "D": side["D"],
            "masked_phase_frac": side["masked_phase_frac"],
            "phase_valid_cells": side["phase_valid_cells"],
            "phase_std": side["phase_std"],
            "mag_max": side["mag_max"],
            "mag_p95": side["mag_p95"],
            "events": side.get("events"),
            "note": (f"mask rule {side['mask_rule']}; stats {side['stats_domain']}; "
                     f"decimation block {side['block_len']} + tail {side['tail_len']}"),
        })
    return items, sidecars, paths


def observe(
    *,
    packets: Optional[Mapping[str, Any]] = None,
    batches: Optional[Mapping[str, Any]] = None,
    network: Any = None,
    encoders: Optional[Mapping[str, Any]] = None,
    learning_snapshots: Optional[Sequence[Any]] = None,
    cross_modal_pairs: Optional[Sequence[Any]] = None,
    kernels: Optional[np.ndarray] = None,
    activations: Optional[np.ndarray] = None,
    forward_fn: Optional[Callable[[np.ndarray], Any]] = None,
    relay_hops: Optional[Union[Mapping[str, Any], Sequence[Any]]] = None,
    relay_max_lag: Optional[int] = None,
    relay_min_overlap: Optional[int] = None,
    relay_support_mask: Optional[np.ndarray] = None,
    selection_funnel: Optional[Mapping[str, Any]] = None,
    boundary_codec: Optional[Mapping[str, Any]] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    out_dir: Union[str, Path] = "bugscope_out",
    name: str = "oscilloscope",
    title: Optional[str] = None,
    max_frames: int = 240,
    max_cols: int = 4096,
    phase_floor: float = 1e-6,
    phase_floor_rel: float = 0.0,
    frame_period_s: Optional[float] = None,
    video: bool = False,
    fps: float = 12.0,
    seed: int = 0,
    write_html: bool = True,
) -> Observation:
    """Run every available instrument and write one openable bundle.

    Parameters
    ----------
    packets
        `{modality: (B, D, T)}` complex packets. Encoder-side use: no network required.
    batches
        `{modality: SignalBatch}`. Required for the full three-layer oscilloscope.
    network
        A read-only `NetworkAdapter`. With `batches`, enables the network and learning layers.
    encoders
        Optional `{modality: EncoderAdapter}` for the encoder trace layer.
    learning_snapshots, cross_modal_pairs
        Forwarded to `run_oscilloscope` when supplied.
    kernels
        Frozen receptive-unit kernels, shape `(M, D, L_w)` or `(D, L_w)` → resonance profile.
    activations
        Any activation tensor with samples on the first axis → partial-resonance audit.
    forward_fn
        Optional `kernels -> response` callable → causal geometry-permutation audit.
    relay_hops
        Optional ordered mapping `{hop_name: wavefield}` or sequence `[(hop_name, wavefield), ...]`
        with `>= 2` complex/real wavefields → cross-hop complex lag-correlation, temporal-window
        truncation, and additive lag-closure audit (`audit_multihop_wave_relay`).
    relay_max_lag, relay_min_overlap, relay_support_mask
        Optional lag-window and support-mask settings forwarded to `audit_multihop_wave_relay`.
    selection_funnel
        Optional precomputed `audit_selection_funnel(...)` result OR kwargs mapping
        (`{"funnel_counts": ..., "memory_snapshots": ..., "scores": ..., "null_funnel_counts": ..., "null_scores": ...}`)
        for working-memory & hypothesis-selection funnel inspection.
    boundary_codec
        Optional precomputed `audit_boundary_codec(...)` result OR kwargs mapping
        (`{"s_real": ..., "s_roundtrip": ..., "s_predicted": ..., "internal_code": ...}`)
        for Encoder <-> Network <-> Decoder boundary reconstruction and code-compression inspection.
    metrics
        Extra `{label: value}` numbers to display (encoder/decoder losses, accuracies, timings).
    out_dir, name
        Output directory and file stem.
    max_frames
        Recording length, in packets, for each long capture.
    frame_period_s
        Wall-clock duration of one packet (hop). When given, the sidecar reports event counts,
        inter-event intervals and timing resolution in seconds instead of columns only. This is
        the only place the capture layer can learn real time: it never guesses a sample rate.
    """
    if metrics:
        _reject_private_labels(metrics)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    relay_hop_names: list = []
    if relay_hops is not None:
        if isinstance(relay_hops, Mapping):
            relay_hop_names = [str(k) for k in relay_hops.keys()]
        else:
            relay_hops = list(relay_hops)
            relay_hop_names = [
                str(item[0]) if isinstance(item, (tuple, list)) and len(item) == 2 else f"hop_{i}"
                for i, item in enumerate(relay_hops)
            ]

    numbers: Dict[str, Any] = {
        "kind": "bugscope_observation",
        "schema_version": "1.0",
        "name": name,
        "supplied": {
            "packets": sorted(packets.keys()) if packets else [],
            "batches": sorted(batches.keys()) if batches else [],
            "network": network is not None,
            "encoders": sorted(encoders.keys()) if encoders else [],
            "kernels": (list(np.shape(kernels)) if kernels is not None else None),
            "activations": (list(np.shape(activations)) if activations is not None else None),
            "forward_fn": forward_fn is not None,
            "relay_hops": relay_hop_names,
            "selection_funnel": selection_funnel is not None,
            "boundary_codec": boundary_codec is not None,
        },
        "resonance": {},
        "captures": {},
        "relay_alignment": None,
        "selection_funnel": None,
        "boundary_codec": None,
        "metrics": dict(metrics) if metrics else {},
    }

    # ---------------- 1. signal: long captures ----------------
    capture_items: list = []
    if packets:
        capture_items, sidecars, cap_paths = _capture_items(
            packets, out, name,
            max_frames=max_frames, max_cols=max_cols, phase_floor=phase_floor,
            phase_floor_rel=phase_floor_rel, video=video, fps=fps,
            frame_period_s=frame_period_s,
        )
        numbers["captures"] = sidecars
        paths.update(cap_paths)

    # ---------------- 2. compartment surfaces & partial resonance ----------------
    if kernels is not None:
        numbers["resonance"]["compartment_profile"] = analyze_compartment_resonance(kernels)
    if activations is not None:
        numbers["resonance"]["partial_resonance"] = audit_partial_resonance(activations)
    if kernels is not None and forward_fn is not None:
        numbers["resonance"]["geometry_permutation"] = audit_geometry_permutation(
            kernels, forward_fn, seed=int(seed))

    # ---------------- 2b. multi-hop complex lag-correlation & window alignment ----------------
    relay_alignment: Optional[Dict[str, Any]] = None
    if relay_hops is not None:
        relay_alignment = audit_multihop_wave_relay(
            relay_hops,
            max_lag=relay_max_lag,
            min_overlap=relay_min_overlap,
            support_mask=relay_support_mask,
        )
        numbers["relay_alignment"] = relay_alignment

    # ---------------- 2c. working-memory & selection funnel ----------------
    selection_funnel_out: Optional[Dict[str, Any]] = None
    if selection_funnel is not None:
        if selection_funnel.get("kind") == "bugscope_selection_funnel_audit":
            selection_funnel_out = copy.deepcopy(dict(selection_funnel))
        else:
            selection_funnel_out = audit_selection_funnel(**dict(selection_funnel))
        numbers["selection_funnel"] = selection_funnel_out

    # ---------------- 2d. encoder <-> network <-> decoder boundary codec ----------------
    boundary_codec_out: Optional[Dict[str, Any]] = None
    if boundary_codec is not None:
        if boundary_codec.get("kind") == "bugscope_boundary_codec_audit":
            boundary_codec_out = copy.deepcopy(dict(boundary_codec))
        else:
            boundary_codec_out = audit_boundary_codec(**dict(boundary_codec))
        numbers["boundary_codec"] = boundary_codec_out

    # ---------------- 3. network / encoder / learning layers ----------------
    oscilloscope: Optional[Dict[str, Any]] = None
    if batches and network is not None:
        oscilloscope = run_oscilloscope(
            signal_batches=batches,
            encoders=encoders,
            network=network,
            learning_snapshots=learning_snapshots,
            cross_modal_pairs=cross_modal_pairs,
            seed=int(seed),
            figure_dir=out / "figures",
            enable_packet_stats=True,
            enable_encoder_trace=bool(encoders),
            enable_learning=bool(learning_snapshots),
        )
        numbers["oscilloscope_supplied"] = True
    else:
        numbers["oscilloscope_supplied"] = False
        numbers["oscilloscope_omitted_because"] = (
            "provide both `batches` and `network` to enable the network/learning layers"
        )

    # ---------------- 4. bundle ----------------
    metric_groups: list = []
    if metrics:
        metric_groups.append({"title": "supplied metrics",
                              "rows": _flatten_scalars(dict(metrics))})
    if capture_items:
        metric_groups.append({"title": "captures", "rows": [
            [f"{it['label']}", f"masked={it['masked_phase_frac']:.4g} mag_max={it['mag_max']:.4g}"]
            for it in capture_items]})
    if numbers["resonance"]:
        metric_groups.append({"title": "resonance", "rows": _flatten_scalars(numbers["resonance"])})
    if relay_alignment is not None:
        metric_groups.append(
            {
                "title": "relay alignment",
                "rows": _flatten_scalars(relay_alignment.get("overall_summary", {})),
            }
        )
    if selection_funnel_out is not None:
        metric_groups.append(
            {
                "title": "selection funnel",
                "rows": _flatten_scalars(selection_funnel_out.get("summary", {})),
            }
        )
    if boundary_codec_out is not None:
        metric_groups.append(
            {
                "title": "boundary codec",
                "rows": _flatten_scalars(boundary_codec_out.get("summary", {})),
            }
        )
    if oscilloscope is None:
        metric_groups.append({"title": "omitted layers", "rows": [[
            "oscilloscope", numbers["oscilloscope_omitted_because"]]]})
    if oscilloscope is not None:
        metric_groups.append({"title": "oscilloscope (all layers)",
                              "rows": _flatten_scalars(oscilloscope)})

    bundle = build_workbench_bundle(
        title=title or f"{name} — bugscope",
        relay_alignment=relay_alignment,
        selection_funnel=selection_funnel_out,
        boundary_codec=boundary_codec_out,
        captures={"items": capture_items} if capture_items else None,
        metrics={"groups": metric_groups} if metric_groups else None,
        metadata={
            "name": name,
            "supplied": numbers["supplied"],
            "instrument": "bugscope.observe",
        },
    )

    if write_html:
        html = out / f"{name}_workbench.html"
        save_workbench_html(bundle, html, title=title)
        paths["workbench_html"] = html

    import json as _json

    from .workbench import sanitize_for_strict_json

    numbers_path = out / f"{name}_numbers.json"
    payload = sanitize_for_strict_json(numbers)
    numbers_path.write_text(_json.dumps(payload, indent=2, allow_nan=False) + "\n",
                            encoding="utf-8")
    paths["numbers_json"] = numbers_path

    return Observation(
        numbers=numbers,
        bundle=bundle,
        paths=paths,
        captures=numbers.get("captures", {}),
        resonance=numbers.get("resonance", {}),
        oscilloscope=oscilloscope,
        relay_alignment=relay_alignment,
        selection_funnel=selection_funnel_out,
        boundary_codec=boundary_codec_out,
    )


__all__ = ["observe", "Observation"]
