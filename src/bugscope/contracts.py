"""Architecture-independent data contracts and adapter protocols for `bugscope`.

`bugscope` has ZERO dependency on any specific network implementation (RNN, CNN,
Transformer, MLP, etc.). Any model is inspected through lightweight read-only adapters
implementing `EncoderAdapter`, `NetworkAdapter`, and/or producing `LearningSnapshot`s.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple, runtime_checkable

import numpy as np


VALID_GRAPH_COMPLETENESS = (
    "exact_adapter_topology",
    "fx_symbolic_graph",
    "ast_static_graph",
    "partial_module_hooks",
    "explicit_taps",
    "hybrid",
    "black_box_boundary",
)

VALID_INTERVENTION_SIGNAL_KINDS = (
    "impulse",
    "tone",
    "harmonic_stack",
    "noise",
    "perturbation",
    "custom",
)

VALID_STATE_RESET_POLICIES = (
    "preserve_restored",
    "reset_transient",
    "stateless",
)

SCHEMATIC_NON_GEOMETRIC_NOTE = (
    "Schematic depicts computational dataflow and tensor boundaries only; "
    "no spatial or geometric interpretation is assumed for kernels, channels, or units."
)


def array_sha256(arr: np.ndarray) -> str:
    """Compute collision-free, deterministic SHA-256 hex digest of a numpy array's true shape, dtype, and contents.

    Preserves 0-D `shape=()`, handles non-contiguous/strided views, and encodes `object`-dtype arrays
    recursively via `_canonical_encode` (cycle-safe, length/type-tagged, no `repr()` truncation).
    """
    a = np.asarray(arr, order="C")
    h = hashlib.sha256()
    if a.dtype.hasobject:
        seen: set[int] = {id(arr), id(a)}
        items = [_canonical_encode(item, seen) for item in a.ravel()]
        encoded = ["ndarray_obj", [int(d) for d in a.shape], str(a.dtype), items]
        payload = json.dumps(encoded, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        h.update(payload)
    else:
        h.update(f"ndarray:{a.shape}:{a.dtype}:".encode("utf-8"))
        h.update(a.tobytes())
    return h.hexdigest()


def make_readonly_copy(arr: np.ndarray) -> np.ndarray:
    """Return a contiguous read-only copy of an array to guarantee dS == 0.0."""
    out = np.array(arr, copy=True, order="C")
    out.setflags(write=False)
    return out


def strip_private_keys(obj: Any, _seen: Optional[set[int]] = None) -> Any:
    """Recursively remove underscore-prefixed working keys and normalize numpy/complex types for JSON (cycle-safe)."""
    seen = _seen if _seen is not None else set()
    if isinstance(obj, dict):
        oid = id(obj)
        if oid in seen:
            return "<cycle>"
        seen.add(oid)
        try:
            return {
                (k if isinstance(k, str) else str(k)): strip_private_keys(v, seen)
                for k, v in obj.items()
                if not (isinstance(k, str) and k.startswith("_"))
            }
        finally:
            seen.discard(oid)
    if isinstance(obj, (list, tuple)):
        oid = id(obj)
        if oid in seen:
            return "<cycle>"
        seen.add(oid)
        try:
            return [strip_private_keys(v, seen) for v in obj]
        finally:
            seen.discard(oid)
    if isinstance(obj, np.ndarray):
        oid = id(obj)
        if oid in seen:
            return "<cycle>"
        if obj.dtype.hasobject or obj.dtype.names is not None or obj.dtype.kind in ("S", "V"):
            seen.add(oid)
            try:
                return strip_private_keys(obj.tolist(), seen)
            finally:
                seen.discard(oid)
        if np.iscomplexobj(obj):
            return {"real": obj.real.tolist(), "imag": obj.imag.tolist()}
        return obj.tolist()
    if isinstance(obj, np.void):
        oid = id(obj)
        if oid in seen:
            return "<cycle>"
        seen.add(oid)
        try:
            if obj.dtype.names:
                return {fname: strip_private_keys(obj[fname], seen) for fname in obj.dtype.names}
            return obj.tobytes().hex()
        finally:
            seen.discard(oid)
    if isinstance(obj, (set, frozenset)):
        oid = id(obj)
        if oid in seen:
            return "<cycle>"
        seen.add(oid)
        try:
            items = [strip_private_keys(v, seen) for v in obj]
            items.sort(key=lambda x: json.dumps(_replace_nonfinite(x), sort_keys=True, separators=(",", ":"), default=str))
            return items
        finally:
            seen.discard(oid)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        oid = id(obj)
        if oid in seen:
            return "<cycle>"
        seen.add(oid)
        try:
            return {
                f.name: strip_private_keys(getattr(obj, f.name), seen)
                for f in dataclasses.fields(obj)
                if not f.name.startswith("_")
            }
        finally:
            seen.discard(oid)
    if isinstance(obj, (bytes, bytearray, np.bytes_)):
        raw_b = bytes(obj)
        try:
            return raw_b.decode("utf-8")
        except UnicodeDecodeError:
            return raw_b.hex()
    if isinstance(obj, (complex, np.complexfloating)):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj


def _replace_nonfinite(clean: Any) -> Any:
    """Replace NaN/Inf floats with `None` in an already-normalized container (single-pass O(N))."""
    if isinstance(clean, dict):
        return {str(k): _replace_nonfinite(v) for k, v in clean.items()}
    if isinstance(clean, (list, tuple)):
        return [_replace_nonfinite(v) for v in clean]
    if isinstance(clean, float):
        return clean if math.isfinite(clean) else None
    return clean


def sanitize_for_strict_json(obj: Any) -> Any:
    """Normalize an object for RFC 8259 strict JSON (`json.dumps(..., allow_nan=False)`).

    Strips private keys, converts numpy/complex/bytes/set/dataclass values, and replaces non-finite
    floats (`NaN`, `Inf`, `-Inf`) with `None` so strict JSON parsers (e.g. Perfetto) always accept output.
    """
    return _replace_nonfinite(strip_private_keys(obj))


def _canonical_encode(obj: Any, seen: set[int]) -> Any:
    """Type-tagged, cycle-safe canonical encoder for collision-free `canonical_config_digest`.

    Preserves `_`-prefixed config keys, distinguishes all scalar/container/key types
    (e.g. `NaN` vs `"__NaN__"`, `complex` vs `dict`, `bytes` vs `str`, `list` vs `tuple`,
    `int` key vs `str` key), expands dataclasses recursively, and hashes `np.ndarray`
    without `repr()` truncation.
    """
    if obj is None:
        return ["null"]
    if isinstance(obj, (bool, np.bool_)):
        return ["bool", bool(obj)]
    if isinstance(obj, (int, np.integer)):
        return ["int", int(obj)]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        if math.isnan(v):
            return ["float_special", "NaN"]
        if math.isinf(v):
            return ["float_special", "+Inf" if v > 0 else "-Inf"]
        return ["float", v]
    if isinstance(obj, (complex, np.complexfloating)):
        return [
            "complex",
            _canonical_encode(float(obj.real), seen),
            _canonical_encode(float(obj.imag), seen),
        ]
    if isinstance(obj, str):
        return ["str", obj]
    if isinstance(obj, (bytes, bytearray, np.bytes_)):
        return ["bytes", bytes(obj).hex()]
    if isinstance(obj, np.ndarray):
        oid = id(obj)
        if oid in seen:
            return ["cycle", "ndarray"]
        seen.add(oid)
        try:
            a = np.asarray(obj, order="C")
            if a.dtype.hasobject:
                aid = id(a)
                added_a = aid not in seen
                if added_a:
                    seen.add(aid)
                try:
                    return [
                        "ndarray_obj",
                        [int(d) for d in a.shape],
                        str(a.dtype),
                        [_canonical_encode(item, seen) for item in a.ravel()],
                    ]
                finally:
                    if added_a:
                        seen.discard(aid)
            return ["ndarray", [int(d) for d in a.shape], str(a.dtype), array_sha256(a)]
        finally:
            seen.discard(oid)
    if isinstance(obj, np.void):
        oid = id(obj)
        if oid in seen:
            return ["cycle", "void"]
        seen.add(oid)
        try:
            if obj.dtype.names:
                return [
                    "void",
                    str(obj.dtype),
                    [[fname, _canonical_encode(obj[fname], seen)] for fname in obj.dtype.names],
                ]
            return ["void_raw", str(obj.dtype), obj.tobytes().hex()]
        finally:
            seen.discard(oid)
    if isinstance(obj, list):
        oid = id(obj)
        if oid in seen:
            return ["cycle", "list"]
        seen.add(oid)
        try:
            return ["list", [_canonical_encode(v, seen) for v in obj]]
        finally:
            seen.discard(oid)
    if isinstance(obj, tuple):
        oid = id(obj)
        if oid in seen:
            return ["cycle", "tuple"]
        seen.add(oid)
        try:
            return ["tuple", [_canonical_encode(v, seen) for v in obj]]
        finally:
            seen.discard(oid)
    if isinstance(obj, (set, frozenset)):
        oid = id(obj)
        tag = "set" if isinstance(obj, set) else "frozenset"
        if oid in seen:
            return ["cycle", tag]
        seen.add(oid)
        try:
            enc_items = [_canonical_encode(v, seen) for v in obj]
            enc_items.sort(key=lambda e: json.dumps(e, sort_keys=True, separators=(",", ":"), allow_nan=False))
            return [tag, enc_items]
        finally:
            seen.discard(oid)
    if isinstance(obj, dict):
        oid = id(obj)
        if oid in seen:
            return ["cycle", "dict"]
        seen.add(oid)
        try:
            pairs = [
                [_canonical_encode(k, seen), _canonical_encode(v, seen)]
                for k, v in obj.items()
            ]
            pairs.sort(key=lambda kv: json.dumps(kv, sort_keys=True, separators=(",", ":"), allow_nan=False))
            return ["dict", pairs]
        finally:
            seen.discard(oid)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        oid = id(obj)
        if oid in seen:
            return ["cycle", "dataclass"]
        seen.add(oid)
        try:
            cls_name = f"{type(obj).__module__}.{type(obj).__qualname__}"
            fields_enc = [
                [f.name, _canonical_encode(getattr(obj, f.name), seen)]
                for f in dataclasses.fields(obj)
            ]
            return ["dataclass", cls_name, fields_enc]
        finally:
            seen.discard(oid)
    return ["object", f"{type(obj).__module__}.{type(obj).__qualname__}", repr(obj)]


def canonical_config_digest(config: Any) -> str:
    """Compute collision-free, deterministic SHA-256 hex digest of an arbitrary config dict/dataclass/object."""
    encoded = _canonical_encode(config, set())
    payload = json.dumps(encoded, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class CaptureProvenance:
    """Reproducibility record associating a capture with its input, config, seed, model version, and stage."""

    input_sha256: str = ""
    config_digest: str = ""
    seed: Optional[int] = None
    model_version: str = ""
    state_checksum: str = ""
    execution_stage: str = ""
    config_summary: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return strip_private_keys({
            "input_sha256": self.input_sha256,
            "config_digest": self.config_digest,
            "seed": self.seed,
            "model_version": self.model_version,
            "state_checksum": self.state_checksum,
            "execution_stage": self.execution_stage,
            "config_summary": dict(self.config_summary),
            "metadata": dict(self.metadata),
        })


@dataclass(frozen=True)
class SchematicNode:
    """One computational stage or tensor boundary in a `ComputationalSchematic`."""

    node_id: str
    op_kind: str
    label: str
    tap_name: Optional[str] = None
    output_shape: Optional[Tuple[int, ...]] = None
    dtype: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.node_id, str) or not self.node_id.strip():
            raise ValueError("SchematicNode.node_id must be a non-empty string")
        if not isinstance(self.op_kind, str) or not self.op_kind.strip():
            raise ValueError("SchematicNode.op_kind must be a non-empty string")

    def to_dict(self) -> Dict[str, Any]:
        return strip_private_keys({
            "node_id": self.node_id,
            "op_kind": self.op_kind,
            "label": self.label,
            "tap_name": self.tap_name,
            "output_shape": list(self.output_shape) if self.output_shape is not None else None,
            "dtype": self.dtype,
            "metadata": dict(self.metadata),
        })


@dataclass(frozen=True)
class SchematicEdge:
    """Directed computational dependency between two nodes in a `ComputationalSchematic`."""

    source: str
    target: str
    relation: str = "dataflow"
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return strip_private_keys({
            "source": self.source,
            "target": self.target,
            "relation": self.relation,
            "metadata": dict(self.metadata),
        })


@dataclass(frozen=True)
class ComputationalSchematic:
    """Computational dataflow schematic with explicit graph-completeness disclosure.

    Explicitly distinguishes exact adapter topologies from partial module-hook graphs
    (where functional ops, tensor transforms, or fused kernels remain unobserved).
    """

    name: str
    graph_completeness: str
    nodes: Tuple[SchematicNode, ...]
    edges: Tuple[SchematicEdge, ...]
    unobserved_boundaries: Tuple[str, ...] = ()
    semantic_notes: Tuple[str, ...] = (SCHEMATIC_NON_GEOMETRIC_NOTE,)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.graph_completeness not in VALID_GRAPH_COMPLETENESS:
            raise ValueError(
                f"Invalid graph_completeness {self.graph_completeness!r}; "
                f"expected one of {VALID_GRAPH_COMPLETENESS}"
            )
        node_ids = [n.node_id for n in self.nodes]
        if len(node_ids) != len(set(node_ids)):
            raise ValueError("ComputationalSchematic contains duplicate node_id entries")
        valid_ids = set(node_ids)
        for e in self.edges:
            if e.source not in valid_ids or e.target not in valid_ids:
                raise ValueError(
                    f"SchematicEdge ({e.source!r} -> {e.target!r}) references unknown node_id"
                )

    def to_dict(self) -> Dict[str, Any]:
        return strip_private_keys({
            "name": self.name,
            "graph_completeness": self.graph_completeness,
            "nodes": [n.to_dict() for n in self.nodes],
            "edges": [e.to_dict() for e in self.edges],
            "unobserved_boundaries": list(self.unobserved_boundaries),
            "semantic_notes": list(self.semantic_notes),
            "metadata": dict(self.metadata),
        })

    def to_networkx(self) -> Any:
        """Export this schematic as a `networkx.DiGraph` with stable node & edge IDs."""
        import networkx as nx  # optional dependency, imported lazily

        G = nx.DiGraph(
            name=self.name,
            graph_completeness=self.graph_completeness,
            unobserved_boundaries=list(self.unobserved_boundaries),
            semantic_notes=list(self.semantic_notes),
        )
        for n in self.nodes:
            G.add_node(
                n.node_id,
                op_kind=n.op_kind,
                label=n.label,
                tap_name=n.tap_name,
                output_shape=n.output_shape,
                dtype=n.dtype,
                metadata=dict(n.metadata),
            )
        for e in self.edges:
            G.add_edge(e.source, e.target, relation=e.relation, metadata=dict(e.metadata))
        return G


@dataclass(frozen=True)
class InterventionSpec:
    """Explicit semantics for controlled signal injection (strictly separate from passive `tap()`)."""

    target_point: str
    signal_kind: str
    bypassed_stages: Tuple[str, ...] = ()
    state_reset_policy: str = "preserve_restored"
    is_temporary: bool = True
    seed: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.target_point, str) or not self.target_point.strip():
            raise ValueError("InterventionSpec.target_point must be a non-empty string")
        if self.signal_kind not in VALID_INTERVENTION_SIGNAL_KINDS:
            raise ValueError(
                f"Invalid signal_kind {self.signal_kind!r}; expected one of {VALID_INTERVENTION_SIGNAL_KINDS}"
            )
        if self.state_reset_policy not in VALID_STATE_RESET_POLICIES:
            raise ValueError(
                f"Invalid state_reset_policy {self.state_reset_policy!r}; "
                f"expected one of {VALID_STATE_RESET_POLICIES}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return strip_private_keys({
            "target_point": self.target_point,
            "signal_kind": self.signal_kind,
            "bypassed_stages": list(self.bypassed_stages),
            "state_reset_policy": self.state_reset_policy,
            "is_temporary": bool(self.is_temporary),
            "seed": self.seed,
            "metadata": dict(self.metadata),
        })


@dataclass(frozen=True)
class InterventionResult:
    """Audited outcome of a controlled intervention with explicit state-restoration verification."""

    spec: InterventionSpec
    injected_sha256: str
    state_checksum_before: str
    state_checksum_after: str
    state_restored_ok: bool
    outputs: Dict[str, Any] = field(default_factory=dict)
    baseline_outputs: Optional[Dict[str, Any]] = None
    provenance: Optional[CaptureProvenance] = None

    def __post_init__(self) -> None:
        if self.spec.is_temporary and self.state_restored_ok and (self.state_checksum_before != self.state_checksum_after):
            raise ValueError(
                "InterventionResult cannot report state_restored_ok=True when "
                "state_checksum_before != state_checksum_after for a temporary intervention"
            )

    def to_dict(self) -> Dict[str, Any]:
        return strip_private_keys({
            "spec": self.spec.to_dict(),
            "injected_sha256": self.injected_sha256,
            "state_checksum_before": self.state_checksum_before,
            "state_checksum_after": self.state_checksum_after,
            "state_restored_ok": bool(self.state_restored_ok),
            "outputs": dict(self.outputs),
            "baseline_outputs": dict(self.baseline_outputs) if self.baseline_outputs is not None else None,
            "provenance": self.provenance.to_dict() if self.provenance is not None else None,
        })


@dataclass(frozen=True)
class SignalBatch:
    """A labeled batch of signals for one modality (raw inputs and/or encoded packets)."""

    modality: str
    encoded: np.ndarray  # (B, D, T) complex or real, or (B, ...) feature tensor
    raw_inputs: Optional[np.ndarray] = None  # (B, ...) pre-encoder input
    labels: Optional[np.ndarray] = None  # (B,) int class IDs
    groups: Optional[np.ndarray] = None  # (B,) group/speaker IDs (str or int)
    axis_labels: Optional[Tuple[str, ...]] = None  # explicit axis semantics e.g. ("batch", "channel", "time")
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EncoderTrace:
    """Read-only trace through an encoder: raw input -> intermediate layers -> output."""

    raw_input: np.ndarray
    intermediates: Dict[str, np.ndarray]  # ordered layer_name -> (B, ...)
    output: np.ndarray  # (B, D, T) complex or real (or (B, ...))
    input_sha256_before: str = ""
    input_sha256_after: str = ""
    read_only_ok: bool = True
    provenance: Optional[CaptureProvenance] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ReceptiveUnit:
    """Generic view of one receptive unit (compartment, filter, head, channel).

    Works identically for multi-channel receptive compartments (complex `(D, Lw)` kernel `K_m` + support mask)
    and conventional neural filters (Conv/Linear weights).
    """

    unit_id: int
    parent_id: int
    name: str
    template: Optional[np.ndarray] = None  # e.g. (D, Lw) complex/real kernel or filter
    support_mask: Optional[np.ndarray] = None  # e.g. (D,) float/bool channel mask
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class NetworkPacketTrace:
    """Full per-packet oscilloscope trace through a network (strictly read-only)."""

    input_signal: np.ndarray  # (D, T) complex or real
    stage_arrays: Dict[str, np.ndarray]  # ordered stage_name -> 1D/2D array
    unit_activations: np.ndarray  # (M,) per-compartment / per-unit activation
    neuron_activations: np.ndarray  # (N,) per-neuron / parent activation
    unit_scan_traces: Optional[np.ndarray] = None  # (M, U) complex/real response vs window pos u
    unit_peak_positions: Optional[np.ndarray] = None  # (M,) int winning window position u*
    propagation_hops: Optional[List[np.ndarray]] = None  # [hop_0 (N,), hop_1 (N,), ...]
    edge_weights: Optional[np.ndarray] = None  # (E,) active edge/path weights
    input_sha256_before: str = ""
    input_sha256_after: str = ""
    state_checksum_before: str = ""
    state_checksum_after: str = ""
    read_only_ok: bool = True
    provenance: Optional[CaptureProvenance] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LearningSnapshot:
    """Point-in-time snapshot of parameters, active masks, unit IDs, and eval representations."""

    step: int
    label: str
    parameter_groups: Dict[str, np.ndarray]  # name -> ndarray (e.g. (M, D, Lw), (E,), etc.)
    active_masks: Dict[str, np.ndarray] = field(default_factory=dict)  # name -> bool mask
    saturation_bounds: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    eval_representations: Dict[str, Dict[str, np.ndarray]] = field(default_factory=dict)
    # eval_representations[modality] = {"X": (B, F), "y": (B,), "groups": Optional[(B,)]}
    metrics: Dict[str, float] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)
    unit_ids: Dict[str, Sequence[Any]] = field(default_factory=dict)
    # Optional per-group axis-0 unique unit identifiers for exact alignment across
    # mid-array growth, pruning, or reordering (e.g. {"W": ["N0.C0", "N0.C1", "N1.C0"]}).


@runtime_checkable
class EncoderAdapter(Protocol):
    """Generic read-only adapter for any signal encoder (audio, visual, sensor, etc.)."""

    name: str

    def input_spec(self) -> Dict[str, Any]:
        """Describe expected raw input format.

        Required keys:
          - `domain`: one of `"spectrogram"`, `"waveform"`, `"image"`, `"vector"`
          - `shape`: tuple of per-sample shape (excluding batch dim), e.g. `(65, 24)` or `(28, 28)`
        Optional keys:
          - `sample_rate`: float (for waveform/spectrogram)
          - `freq_axis`: int (default 0 for 2D spectrogram `(F, T)`)
          - `time_axis`: int (default 1 for 2D spectrogram `(F, T)`)
        """
        ...

    def trace_batch(self, raw_inputs: np.ndarray) -> EncoderTrace:
        """Run encoder strictly read-only and return input, intermediate layers, and output."""
        ...


@runtime_checkable
class NetworkAdapter(Protocol):
    """Generic read-only adapter for any network (RNN, CNN, MLP, Transformer, etc.)."""

    name: str

    def get_units(self) -> List[ReceptiveUnit]:
        """Return list of receptive units (compartments, filters, etc.)."""
        ...

    def state_checksum(self) -> str:
        """Return SHA-256 digest of mutable network state to verify zero side-effects."""
        ...

    def trace_packet(
        self,
        signal: np.ndarray,
        *,
        include_full_scan: bool = True,
    ) -> NetworkPacketTrace:
        """Trace a single input signal through all network stages (strictly read-only)."""
        ...

    def scan_batch(
        self,
        signals: np.ndarray,
        *,
        include_stages: bool = False,
    ) -> Dict[str, np.ndarray]:
        """Batch read-only scan returning at minimum `unit_activations (B, M)` and `neuron_activations (B, N)`."""
        ...
