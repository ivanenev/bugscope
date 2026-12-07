"""Generic PyTorch `nn.Module` adapters for `bugscope` (architecture-independent).

Read-only guarantees:
  - Snapshots & restores EVERY submodule's individual `.training` flag (never flattens
    intentionally `.eval()` submodules like frozen BatchNorm inside a `.train()` model).
  - Registers hooks inside `try ... finally` so exceptions never leak hooks.
  - Verifies full `state_dict()` checksum (parameters + buffers like BatchNorm running stats)
    before == after.
  - Returns defensive `.copy()` arrays in `get_units()` so unit templates never alias live weights.
"""

from __future__ import annotations

from collections import OrderedDict
import hashlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from bugscope.contracts import (
    SCHEMATIC_NON_GEOMETRIC_NOTE,
    ComputationalSchematic,
    EncoderTrace,
    NetworkPacketTrace,
    ReceptiveUnit,
    SchematicEdge,
    SchematicNode,
    array_sha256,
    make_readonly_copy,
    sanitize_for_strict_json,
)
from bugscope.taps import _compute_signal_level_stats, is_tap_active, tap


def _to_numpy_copy(t: torch.Tensor) -> np.ndarray:
    """Detach Tensor to CPU numpy copy, resolving conjugate/negative views and bfloat16 safely."""
    tc = t.detach().cpu()
    if hasattr(tc, "resolve_conj"):
        tc = tc.resolve_conj()
    if hasattr(tc, "resolve_neg"):
        tc = tc.resolve_neg()
    if tc.dtype == torch.bfloat16:
        tc = tc.to(torch.float32)
    return np.array(tc.contiguous().numpy(), copy=True)


def _infer_module_device(module: nn.Module) -> torch.device:
    first_p = next(module.parameters(), None)
    if first_p is not None:
        return first_p.device
    first_b = next(module.buffers(), None)
    if first_b is not None:
        return first_b.device
    return torch.device("cpu")


def _extract_primary_tensor(out: Any, *, allow_complex_pair: bool = False) -> np.ndarray:
    """Convert Tensor, dict, or tuple output to a detached numpy array copy.

    `allow_complex_pair=True` is strictly opt-in (used ONLY at final encoder output when the
    caller explicitly declares a `(real, imag)` complex-pair encoder). Intermediate hooks NEVER
    reinterpret arbitrary 2-tuples like RNN `(out, h_n)` as complex numbers.
    """
    if isinstance(out, torch.Tensor):
        return _to_numpy_copy(out)
    if isinstance(out, dict):
        for v in out.values():
            if isinstance(v, torch.Tensor):
                return _to_numpy_copy(v)
        raise TypeError("Dict output contains no Tensor values")
    if isinstance(out, (tuple, list)) and len(out) > 0:
        if (
            allow_complex_pair
            and len(out) == 2
            and all(isinstance(t, torch.Tensor) and not t.is_complex() for t in out)
            and out[0].shape == out[1].shape
        ):
            re = _to_numpy_copy(out[0]).astype(np.float64, copy=False)
            im = _to_numpy_copy(out[1]).astype(np.float64, copy=False)
            z = np.empty(re.shape, dtype=np.complex128)
            z.real = re
            z.imag = im
            return z
        for item in out:
            if isinstance(item, torch.Tensor):
                return _to_numpy_copy(item)
    raise TypeError(f"Unsupported module output type: {type(out)}")


def _module_state_checksum(module: nn.Module) -> str:
    """SHA-256 of ALL parameters and buffers (including non-persistent buffers & bfloat16 tensors)."""
    h = hashlib.sha256()
    with torch.no_grad():
        for kind, items in (("param", module.named_parameters()), ("buf", module.named_buffers())):
            for name, t in items:
                if not isinstance(t, torch.Tensor):
                    continue
                h.update(f"{kind}:{name}:{tuple(t.shape)}:{t.dtype}".encode("utf-8"))
                tc = t.detach().cpu()
                if hasattr(tc, "resolve_conj"):
                    tc = tc.resolve_conj()
                if hasattr(tc, "resolve_neg"):
                    tc = tc.resolve_neg()
                tc = tc.contiguous()
                if tc.numel() > 0:
                    raw_bytes = tc.reshape(-1).view(torch.uint8).numpy().tobytes()
                    h.update(raw_bytes)
    return h.hexdigest()


def _snapshot_training_modes(module: nn.Module) -> List[Tuple[nn.Module, bool]]:
    return [(sub, bool(sub.training)) for sub in module.modules()]


def _restore_training_modes(saved: Sequence[Tuple[nn.Module, bool]]) -> None:
    for sub, mode in saved:
        sub.train(mode)


def _fx_node_inputs(node: Any) -> List[str]:
    """Recursively extract upstream `torch.fx.Node` names (including `all_input_nodes` and `slice` objects)."""
    found: List[str] = []
    seen: set[str] = set()

    def _add(obj: Any) -> None:
        if hasattr(obj, "op") and hasattr(obj, "name") and hasattr(obj, "target"):
            nm = str(obj.name)
            if nm not in seen:
                seen.add(nm)
                found.append(nm)

    def _walk(obj: Any) -> None:
        if hasattr(obj, "op") and hasattr(obj, "name") and hasattr(obj, "target"):
            _add(obj)
        elif isinstance(obj, slice):
            _walk(obj.start)
            _walk(obj.stop)
            _walk(obj.step)
        elif isinstance(obj, (tuple, list)):
            for x in obj:
                _walk(x)
        elif isinstance(obj, dict):
            for x in obj.values():
                _walk(x)

    all_in = getattr(node, "all_input_nodes", None)
    if all_in is not None:
        for n in all_in:
            _add(n)
    _walk(getattr(node, "args", ()))
    _walk(getattr(node, "kwargs", {}))
    return found


def analyze_pytorch_schematic(
    module: nn.Module,
    *,
    name: Optional[str] = None,
    tap_prefix: Optional[str] = None,
) -> ComputationalSchematic:
    """Build an honest `ComputationalSchematic` for ANY `torch.nn.Module`.

    Uses battle-tested `torch.fx.symbolic_trace` first so functional ops (`F.relu`, `torch.matmul`,
    residual `+`, `view`, `fft`, etc.) are captured explicitly (`graph_completeness="fx_symbolic_graph"`).
    If dynamic Python control flow prevents symbolic tracing, falls back transparently to
    registered submodule boundaries (`graph_completeness="partial_module_hooks"`) and explicitly
    lists the unobserved functional/dynamic boundaries.
    """
    mod_name = name or type(module).__name__
    saved_modes = _snapshot_training_modes(module)
    st0 = _module_state_checksum(module)
    named_mods = dict(module.named_modules())

    try:
        module.eval()
        gm = torch.fx.symbolic_trace(module)
        nodes: List[SchematicNode] = []
        edges: List[SchematicEdge] = []
        edge_seen: set[Tuple[str, str]] = set()
        for fx_n in gm.graph.nodes:
            op = str(fx_n.op)
            nid = str(fx_n.name)
            tap_nm: Optional[str] = None
            if op == "placeholder":
                op_kind = "input"
                lbl = f"input {nid}"
                tap_nm = f"{tap_prefix}.input" if tap_prefix else None
            elif op == "call_module":
                target_str = str(fx_n.target)
                sub_m = named_mods.get(target_str)
                op_kind = type(sub_m).__name__ if sub_m is not None else "call_module"
                lbl = f"{target_str} ({op_kind})"
                tap_nm = f"{tap_prefix}.{target_str}" if tap_prefix else None
            elif op == "call_function":
                fn_nm = getattr(fx_n.target, "__name__", str(fx_n.target))
                op_kind = f"fn:{fn_nm}"
                lbl = f"fn {fn_nm}"
            elif op == "call_method":
                op_kind = f"method:{fx_n.target}"
                lbl = f".{fx_n.target}()"
            elif op == "get_attr":
                op_kind = "get_attr"
                lbl = f"attr {fx_n.target}"
            elif op == "output":
                op_kind = "output"
                lbl = "output"
                tap_nm = f"{tap_prefix}.output" if tap_prefix else None
            else:
                op_kind = op
                lbl = f"{op}:{fx_n.target}"

            nodes.append(SchematicNode(
                node_id=nid,
                op_kind=op_kind,
                label=lbl,
                tap_name=tap_nm,
                metadata={"fx_op": op, "fx_target": str(fx_n.target)},
            ))
            for src_id in _fx_node_inputs(fx_n):
                if (src_id, nid) not in edge_seen:
                    edge_seen.add((src_id, nid))
                    edges.append(SchematicEdge(source=src_id, target=nid, relation="dataflow"))

        return ComputationalSchematic(
            name=mod_name,
            graph_completeness="fx_symbolic_graph",
            nodes=tuple(nodes),
            edges=tuple(edges),
            unobserved_boundaries=(),
            semantic_notes=(
                SCHEMATIC_NON_GEOMETRIC_NOTE,
                "Extracted via torch.fx.symbolic_trace (includes modules, functional ops, methods, and tensor dataflow).",
            ),
            metadata={"tracer": "torch.fx.symbolic_trace"},
        )
    except Exception as exc:
        # Honest fallback: leaf module boundaries only — explicitly disclose partial coverage!
        leaf_nodes: List[SchematicNode] = [
            SchematicNode(
                node_id="input",
                op_kind="input",
                label="Input",
                tap_name=(f"{tap_prefix}.input" if tap_prefix else None),
            )
        ]
        leaf_edges: List[SchematicEdge] = []
        prev_id = "input"
        for lname, sub in module.named_modules():
            if not lname or len(list(sub.children())) > 0:
                continue
            nid = f"mod:{lname}"
            leaf_nodes.append(SchematicNode(
                node_id=nid,
                op_kind=type(sub).__name__,
                label=f"{lname} ({type(sub).__name__})",
                tap_name=(f"{tap_prefix}.{lname}" if tap_prefix else None),
                metadata={"module_path": lname},
            ))
            leaf_edges.append(SchematicEdge(source=prev_id, target=nid, relation="hook_order"))
            prev_id = nid
        leaf_nodes.append(SchematicNode(
            node_id="output",
            op_kind="output",
            label="Output",
            tap_name=(f"{tap_prefix}.output" if tap_prefix else None),
        ))
        leaf_edges.append(SchematicEdge(source=prev_id, target="output", relation="hook_order"))
        return ComputationalSchematic(
            name=mod_name,
            graph_completeness="partial_module_hooks",
            nodes=tuple(leaf_nodes),
            edges=tuple(leaf_edges),
            unobserved_boundaries=(
                "functional_ops_and_tensor_transforms_between_modules",
                "dynamic_control_flow_in_forward",
            ),
            semantic_notes=(
                SCHEMATIC_NON_GEOMETRIC_NOTE,
                f"torch.fx.symbolic_trace unavailable ({type(exc).__name__}); schematic reflects leaf module hook boundaries ONLY and is a partial execution graph.",
            ),
            metadata={"tracer": "module_hooks_fallback", "fx_fallback_reason": f"{type(exc).__name__}: {exc}"},
        )
    finally:
        _restore_training_modes(saved_modes)
        st1 = _module_state_checksum(module)
        if st0 != st1:
            raise RuntimeError(f"PyTorch schematic analysis violated read-only state invariant on `{mod_name}`!")


class PyTorchEncoderAdapter:
    """Read-only `EncoderAdapter` wrapping ANY `torch.nn.Module` via forward hooks."""

    def __init__(
        self,
        module: nn.Module,
        *,
        name: str,
        input_spec: Dict[str, Any],
        layer_names: Optional[Sequence[str]] = None,
        complex_pair_output: bool = False,
        output_converter: Optional[Callable[[Any], np.ndarray]] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = torch.float32,
    ) -> None:
        self.module = module
        self.name = name
        self._spec = dict(input_spec)
        self._layer_names = list(layer_names) if layer_names is not None else None
        self._complex_pair_output = bool(complex_pair_output)
        self._output_converter = output_converter or (
            lambda o: _extract_primary_tensor(o, allow_complex_pair=self._complex_pair_output)
        )
        self._dtype = dtype
        self._device = device if device is not None else _infer_module_device(module)

    def input_spec(self) -> Dict[str, Any]:
        return dict(self._spec)

    def describe_schematic(self) -> ComputationalSchematic:
        return analyze_pytorch_schematic(self.module, name=self.name, tap_prefix=f"encoder.{self.name}")

    def trace_batch(self, raw_inputs: np.ndarray) -> EncoderTrace:
        # Preserve native input dtype (float, complex, or integer token IDs)
        raw_ro = make_readonly_copy(np.asarray(raw_inputs))
        sha0 = array_sha256(raw_ro)
        st0 = _module_state_checksum(self.module)
        saved_modes = _snapshot_training_modes(self.module)
        emit_taps = is_tap_active()
        if emit_taps:
            tap(f"encoder.{self.name}.input", raw_ro)

        intermediates: "OrderedDict[str, np.ndarray]" = OrderedDict()
        hooks: List[Any] = []

        def _make_hook(lname: str) -> Callable[[nn.Module, Any, Any], None]:
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                try:
                    arr = _extract_primary_tensor(out, allow_complex_pair=False)
                    intermediates[lname] = arr
                    if emit_taps:
                        tap(f"encoder.{self.name}.{lname}", arr)
                except TypeError:
                    pass
            return _hook

        try:
            for lname, sub in self.module.named_modules():
                if not lname:
                    continue
                if self._layer_names is not None:
                    if lname not in self._layer_names:
                        continue
                elif len(list(sub.children())) > 0:
                    continue
                hooks.append(sub.register_forward_hook(_make_hook(lname)))

            self.module.eval()
            with torch.no_grad():
                x_np = np.array(raw_ro, copy=True)
                if (
                    self._dtype is not None
                    and not (np.issubdtype(x_np.dtype, np.integer) or np.issubdtype(x_np.dtype, np.bool_))
                    and (not np.iscomplexobj(x_np) or self._dtype.is_complex)
                ):
                    x_t = torch.as_tensor(x_np, dtype=self._dtype, device=self._device)
                else:
                    x_t = torch.as_tensor(x_np, device=self._device)
                raw_out = self.module(x_t)
                out_np = self._output_converter(raw_out)
                if emit_taps:
                    tap(f"encoder.{self.name}.output", out_np)
        finally:
            for h in hooks:
                h.remove()
            _restore_training_modes(saved_modes)

        sha1 = array_sha256(raw_ro)
        st1 = _module_state_checksum(self.module)
        return EncoderTrace(
            raw_input=raw_ro,
            intermediates=dict(intermediates),
            output=out_np,
            input_sha256_before=sha0,
            input_sha256_after=sha1,
            read_only_ok=(sha0 == sha1 and st0 == st1),
            metadata={"device": str(self._device)},
        )


class PyTorchNetworkAdapter:
    """Read-only `NetworkAdapter` wrapping ANY `torch.nn.Module` (e.g., Conv1D/2D + MLP).

    `complex_input_mode`:
      - `"real_imag_concat"`: for complex `(B, D, ...)`, concatenates `[Re, Im]` along axis 1 (`2*D` channels).
      - `"abs"`: passes `|x|` magnitude (useful when a real network has `D` input channels).
      - `"complex"`: passes complex tensor directly (when `dtype` is complex, e.g. `torch.complex64`).
    """

    def __init__(
        self,
        module: nn.Module,
        *,
        name: str,
        unit_layer: str,
        neuron_layer: str,
        stage_layers: Optional[Sequence[str]] = None,
        complex_input_mode: str = "real_imag_concat",
        input_prep: Optional[Callable[[np.ndarray], torch.Tensor]] = None,
        device: Optional[torch.device] = None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        if complex_input_mode not in ("real_imag_concat", "abs", "complex"):
            raise ValueError(f"Unsupported complex_input_mode: {complex_input_mode!r}")
        self.module = module
        self.name = name
        self.unit_layer = unit_layer
        self.neuron_layer = neuron_layer
        self.complex_input_mode = complex_input_mode
        self._named_modules = dict(module.named_modules())
        if unit_layer not in self._named_modules:
            raise KeyError(f"unit_layer `{unit_layer}` not found in module")
        if neuron_layer not in self._named_modules:
            raise KeyError(f"neuron_layer `{neuron_layer}` not found in module")
        self.stage_layers = list(stage_layers) if stage_layers is not None else [
            lname for lname, sub in module.named_modules() if lname and len(list(sub.children())) == 0
        ]
        self._input_prep = input_prep
        self._dtype = dtype
        self._device = device if device is not None else _infer_module_device(module)

    def state_checksum(self) -> str:
        return _module_state_checksum(self.module)

    def describe_schematic(self) -> ComputationalSchematic:
        return analyze_pytorch_schematic(self.module, name=self.name, tap_prefix=f"network.{self.name}")

    def get_units(self) -> List[ReceptiveUnit]:
        sub = self._named_modules[self.unit_layer]
        units: List[ReceptiveUnit] = []
        w = getattr(sub, "weight", None)
        if isinstance(w, torch.Tensor):
            w_np = _to_numpy_copy(w)
            if w_np.ndim == 0:
                return [
                    ReceptiveUnit(
                        unit_id=0,
                        parent_id=0,
                        name=f"{self.unit_layer}[0]",
                        template=np.array(w_np, copy=True),
                        support_mask=None,
                        metadata={"layer": self.unit_layer, "weight_shape": []},
                    )
                ]
            M = w_np.shape[0]
            for i in range(M):
                tpl = np.array(w_np[i], copy=True)
                if tpl.ndim == 3 and tpl.shape[0] == 1:
                    tpl = np.array(tpl[0], copy=True)
                units.append(ReceptiveUnit(
                    unit_id=i,
                    parent_id=i,
                    name=f"{self.unit_layer}[{i}]",
                    template=tpl,
                    support_mask=None,
                    metadata={"layer": self.unit_layer, "weight_shape": list(tpl.shape)},
                ))
        return units

    def _prepare_batch(self, arr: np.ndarray) -> torch.Tensor:
        if self._input_prep is not None:
            # Preserve caller's custom dtype (e.g., torch.long token IDs or complex tensors)
            return self._input_prep(np.array(arr, copy=True)).to(device=self._device)
        a = np.asarray(arr)
        if np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.bool_):
            return torch.as_tensor(np.array(a, copy=True), device=self._device)
        if np.iscomplexobj(a):
            if self.complex_input_mode == "complex" or self._dtype.is_complex:
                c_dtype = self._dtype if self._dtype.is_complex else torch.complex64
                return torch.as_tensor(np.array(a, copy=True), dtype=c_dtype, device=self._device)
            if self.complex_input_mode == "real_imag_concat":
                axis = 1 if a.ndim >= 2 else -1
                a = np.concatenate([a.real, a.imag], axis=axis)
            else:
                a = np.abs(a)
        return torch.as_tensor(np.array(a, copy=True), dtype=self._dtype, device=self._device)

    def _run_hooked(self, batch_arr: np.ndarray) -> Dict[str, np.ndarray]:
        saved_modes = _snapshot_training_modes(self.module)
        captured: "OrderedDict[str, np.ndarray]" = OrderedDict()
        want = set(self.stage_layers) | {self.unit_layer, self.neuron_layer}
        hooks: List[Any] = []

        def _make_hook(lname: str) -> Callable[[nn.Module, Any, Any], None]:
            def _hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
                try:
                    captured[lname] = _extract_primary_tensor(out, allow_complex_pair=False)
                except TypeError:
                    pass
            return _hook

        try:
            for lname in self.stage_layers + [self.unit_layer, self.neuron_layer]:
                if lname in want and lname in self._named_modules:
                    want.discard(lname)
                    hooks.append(self._named_modules[lname].register_forward_hook(_make_hook(lname)))

            self.module.eval()
            with torch.no_grad():
                x_t = self._prepare_batch(batch_arr)
                _ = self.module(x_t)
        finally:
            for h in hooks:
                h.remove()
            _restore_training_modes(saved_modes)
        return dict(captured)

    @staticmethod
    def _reduce_unit_activation(u_raw: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Reduce `(B, M, ...)` unit tensor into real peak activations `(B, M)`, full scan traces (complex-safe), and peak pos."""
        a = np.asarray(u_raw)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a.reshape(a.shape[0], 1)
        B, M = int(a.shape[0]), int(a.shape[1])
        is_c = bool(np.iscomplexobj(a))
        a_up = a.astype(np.complex128 if is_c else np.float64, copy=False)
        if a_up.ndim == 2:
            act = np.abs(a_up) if is_c else a_up
            return act, None, None
        tail = int(np.prod(a_up.shape[2:]))
        flat = a.reshape(B, M, tail)
        flat_up = a_up.reshape(B, M, tail)
        if B == 0 or M == 0 or tail == 0:
            return (
                np.zeros((B, M), dtype=np.float64),
                np.array(flat, copy=True),
                np.full((B, M), -1, dtype=np.int32),
            )
        if is_c:
            c_pk = np.maximum(
                np.max(np.abs(flat_up.real), axis=2, keepdims=True),
                np.max(np.abs(flat_up.imag), axis=2, keepdims=True),
            )
            use_scaled = np.isfinite(c_pk) & (c_pk > 0.0)
            safe_cpk = np.where(use_scaled, c_pk, 1.0)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                s_mag = np.hypot(flat_up.real / safe_cpk, flat_up.imag / safe_cpk)
                raw_mag = np.abs(flat_up)
                peak_u = np.where(use_scaled[..., 0], np.argmax(s_mag, axis=2), np.argmax(raw_mag, axis=2)).astype(np.int32)
                peak_val = np.where(use_scaled[..., 0], c_pk[..., 0] * np.max(s_mag, axis=2), np.max(raw_mag, axis=2))
        else:
            mag = np.abs(flat_up)
            peak_u = np.argmax(mag, axis=2).astype(np.int32)
            peak_val = np.max(mag, axis=2)
        return peak_val, np.array(flat, copy=True), peak_u

    @staticmethod
    def _reduce_neuron_activation(n_raw: np.ndarray) -> np.ndarray:
        a = np.asarray(n_raw)
        if a.ndim == 0:
            a = a.reshape(1, 1)
        elif a.ndim == 1:
            a = a.reshape(a.shape[0], 1)
        is_c = bool(np.iscomplexobj(a))
        a_up = a.astype(np.complex128 if is_c else np.float64, copy=False)
        if a_up.ndim == 2:
            return np.abs(a_up) if is_c else a_up
        B, N = int(a_up.shape[0]), int(a_up.shape[1])
        tail = int(np.prod(a_up.shape[2:]))
        if B == 0 or N == 0 or tail == 0:
            return np.zeros((B, N), dtype=np.float64)
        if is_c:
            z = a_up.reshape(B, N, tail)
            c_pk = np.maximum(
                np.max(np.abs(z.real), axis=2, keepdims=True),
                np.max(np.abs(z.imag), axis=2, keepdims=True),
            )
            use_scaled = np.isfinite(c_pk) & (c_pk > 0.0)
            safe_cpk = np.where(use_scaled, c_pk, 1.0)
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                s_mag = np.hypot(z.real / safe_cpk, z.imag / safe_cpk)
                scaled_mean = c_pk[..., 0] * np.mean(s_mag, axis=2)
                raw_mean = np.mean(np.abs(z), axis=2)
            return np.where(use_scaled[..., 0], scaled_mean, raw_mean)
        x = a_up.reshape(B, N, tail)
        pk = np.max(np.abs(x), axis=2, keepdims=True)
        use_scaled = np.isfinite(pk) & (pk > 0.0)
        safe_pk = np.where(use_scaled, pk, 1.0)
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            scaled_mean = pk[..., 0] * np.mean(x / safe_pk, axis=2)
            raw_mean = np.mean(x, axis=2)
        return np.where(use_scaled[..., 0], scaled_mean, raw_mean)

    def trace_packet(
        self,
        signal: np.ndarray,
        *,
        include_full_scan: bool = True,
    ) -> NetworkPacketTrace:
        sig_ro = make_readonly_copy(np.asarray(signal))
        sha0 = array_sha256(sig_ro)
        st0 = self.state_checksum()
        emit_taps = is_tap_active()
        if emit_taps:
            tap(f"network.{self.name}.input", sig_ro)

        captured = self._run_hooked(sig_ro[None, ...])
        u_act, u_scan, u_peak = self._reduce_unit_activation(captured[self.unit_layer])
        n_act = self._reduce_neuron_activation(captured[self.neuron_layer])

        stage_arrays = {
            k: (np.array(v[0], copy=True) if (v.ndim >= 1 and v.shape[0] >= 1) else np.array(v, copy=True))
            for k, v in captured.items()
            if k in self.stage_layers
        }
        if emit_taps:
            for k, v in stage_arrays.items():
                tap(f"network.{self.name}.{k}", v)
            tap(f"network.{self.name}.units", u_act[0])
            tap(f"network.{self.name}.neurons", n_act[0])
        sha1 = array_sha256(sig_ro)
        st1 = self.state_checksum()

        return NetworkPacketTrace(
            input_signal=sig_ro,
            stage_arrays=stage_arrays,
            unit_activations=u_act[0],
            neuron_activations=n_act[0],
            unit_scan_traces=(u_scan[0] if (include_full_scan and u_scan is not None) else None),
            unit_peak_positions=(u_peak[0] if u_peak is not None else None),
            propagation_hops=None,
            edge_weights=None,
            input_sha256_before=sha0,
            input_sha256_after=sha1,
            state_checksum_before=st0,
            state_checksum_after=st1,
            read_only_ok=(sha0 == sha1 and st0 == st1),
            metadata={"unit_layer": self.unit_layer, "neuron_layer": self.neuron_layer},
        )

    def scan_batch(
        self,
        signals: np.ndarray,
        *,
        include_stages: bool = False,
    ) -> Dict[str, np.ndarray]:
        sigs_ro = make_readonly_copy(np.asarray(signals))
        sha0 = array_sha256(sigs_ro)
        st0 = self.state_checksum()
        captured = self._run_hooked(sigs_ro)
        sha1 = array_sha256(sigs_ro)
        st1 = self.state_checksum()
        if sha0 != sha1 or st0 != st1:
            raise RuntimeError(
                f"PyTorchNetworkAdapter `{self.name}` violated read-only invariant during scan_batch! "
                f"(dS_ok={sha0 == sha1}, state_ok={st0 == st1})"
            )
        u_act, _, _ = self._reduce_unit_activation(captured[self.unit_layer])
        n_act = self._reduce_neuron_activation(captured[self.neuron_layer])
        out: Dict[str, np.ndarray] = {
            "unit_activations": u_act,
            "neuron_activations": n_act,
        }
        if include_stages:
            for k in self.stage_layers:
                if k in captured:
                    out[f"stage:{k}"] = captured[k]
        return out


def capture_pytorch_gradients(
    module: nn.Module,
    sample_input: np.ndarray,
    *,
    name: Optional[str] = None,
    loss_fn: Optional[Callable[[Any], torch.Tensor]] = None,
    layer_names: Optional[Sequence[str]] = None,
    device: Optional[torch.device] = None,
    dtype: Optional[torch.dtype] = torch.float32,
) -> Dict[str, Any]:
    """Explicitly opt-in backward/gradient boundary probe for PyTorch modules.

    Strictly separate from passive read-only forward taps. Preserves & restores all submodule
    `.training` modes, existing parameter `.grad` buffers, and verifies parameter/buffer
    `state_checksum` invariance (`read_only_ok`).
    """
    mod_name = name or type(module).__name__
    dev = device if device is not None else _infer_module_device(module)
    raw_ro = make_readonly_copy(np.asarray(sample_input))
    sha0 = array_sha256(raw_ro)
    st0 = _module_state_checksum(module)
    saved_modes = _snapshot_training_modes(module)
    saved_grads: List[Tuple[nn.Parameter, Optional[torch.Tensor]]] = [
        (p, p.grad.detach().clone() if p.grad is not None else None)
        for p in module.parameters()
    ]

    layer_grads: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    param_grads: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
    hooks: List[Any] = []
    emit_taps = is_tap_active()

    def _summarize_grad(g_np: np.ndarray) -> Dict[str, Any]:
        st = _compute_signal_level_stats(g_np)
        st["shape"] = [int(d) for d in g_np.shape]
        st["dtype"] = str(g_np.dtype)
        st["is_complex"] = bool(np.iscomplexobj(g_np))
        if g_np.size > 0:
            if np.iscomplexobj(g_np):
                gc = g_np.astype(np.complex128, copy=False)
                with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                    mag = np.hypot(gc.real, gc.imag)
            else:
                mag = np.abs(g_np.astype(np.float64, copy=False))
            st["zero_frac"] = float(np.mean(mag < 1e-12))
        else:
            st["zero_frac"] = 0.0
        return st

    def _iter_tensors(obj: Any) -> List[torch.Tensor]:
        found: List[torch.Tensor] = []
        seen_c: set[int] = set()
        seen_t: set[int] = set()

        def _walk(cur: Any) -> None:
            if isinstance(cur, torch.Tensor):
                tid = id(cur)
                if tid not in seen_t:
                    seen_t.add(tid)
                    found.append(cur)
                return
            if isinstance(cur, (tuple, list)):
                cid = id(cur)
                if cid in seen_c:
                    return
                seen_c.add(cid)
                try:
                    for item in cur:
                        _walk(item)
                finally:
                    seen_c.discard(cid)
            elif isinstance(cur, dict):
                cid = id(cur)
                if cid in seen_c:
                    return
                seen_c.add(cid)
                try:
                    for item in cur.values():
                        _walk(item)
                finally:
                    seen_c.discard(cid)

        _walk(obj)
        return found

    def _make_fwd_grad_hook(lname: str) -> Callable[[nn.Module, Any, Any], None]:
        def _fhook(_mod: nn.Module, _inp: Any, out: Any) -> None:
            t_out = None
            for cand in _iter_tensors(out):
                if cand.requires_grad:
                    t_out = cand
                    break
            if t_out is not None:
                def _tensor_grad_hook(g: torch.Tensor) -> None:
                    g_np = _to_numpy_copy(g)
                    layer_grads[lname] = _summarize_grad(g_np)
                    if emit_taps:
                        tap(f"grad.{mod_name}.{lname}", g_np, component_id=lname, unit="grad", source="measured")
                hooks.append(t_out.register_hook(_tensor_grad_hook))
        return _fhook

    def _default_loss(out: Any) -> torch.Tensor:
        all_t = _iter_tensors(out)
        if not all_t:
            raise TypeError(f"Unsupported output type for default gradient loss: {type(out)}")
        diff_t = [t for t in all_t if t.is_floating_point() or t.is_complex()]
        if not diff_t:
            return torch.tensor(0.0, device=all_t[0].device)
        active_t = [t for t in diff_t if t.requires_grad] or diff_t
        total: Optional[torch.Tensor] = None
        for t in active_t:
            if t.is_complex():
                tr, ti = t.real, t.imag
                if tr.dtype in (torch.float16, torch.bfloat16):
                    tr, ti = tr.float(), ti.float()
                term = (tr * tr + ti * ti).sum()
            else:
                tf = t.float() if t.dtype in (torch.float16, torch.bfloat16) else t
                term = (tf * tf).sum()
            total = term if total is None else (total + term)
        assert total is not None
        return total

    try:
        for p in module.parameters():
            p.grad = None
        for lname, sub in module.named_modules():
            if not lname:
                continue
            if layer_names is not None:
                if lname not in layer_names:
                    continue
            elif len(list(sub.children())) > 0:
                continue
            hooks.append(sub.register_forward_hook(_make_fwd_grad_hook(lname)))

        module.eval()
        with torch.enable_grad():
            x_np = np.array(raw_ro, copy=True)
            if (
                dtype is not None
                and not (np.issubdtype(x_np.dtype, np.integer) or np.issubdtype(x_np.dtype, np.bool_))
                and (not np.iscomplexobj(x_np) or dtype.is_complex)
            ):
                x_t = torch.as_tensor(x_np, dtype=dtype, device=dev)
            else:
                x_t = torch.as_tensor(x_np, device=dev)
            if x_t.is_floating_point() or x_t.is_complex():
                x_t = x_t.detach().requires_grad_(True)
            # Non-leaf clone lets in-place first layers (e.g., nn.ReLU(inplace=True)) run while preserving x_t.grad!
            x_in = x_t.clone() if x_t.requires_grad else x_t

            raw_out = module(x_in)
            loss = loss_fn(raw_out) if loss_fn is not None else _default_loss(raw_out)
            has_grad = bool(
                isinstance(loss, torch.Tensor)
                and loss.requires_grad
                and loss.numel() == 1
                and not loss.is_complex()
            )
            if has_grad:
                loss.backward()

        for pname, p in module.named_parameters():
            if p.grad is not None:
                param_grads[pname] = _summarize_grad(_to_numpy_copy(p.grad))
        input_grad_summary = _summarize_grad(_to_numpy_copy(x_t.grad)) if x_t.grad is not None else None
        loss_val: Any = None
        if isinstance(loss, torch.Tensor):
            l_det = loss.detach().cpu()
            if l_det.numel() == 1:
                if l_det.is_complex():
                    loss_val = {"real": float(l_det.real.item()), "imag": float(l_det.imag.item())}
                else:
                    loss_val = float(l_det.float().item() if l_det.dtype == torch.bfloat16 else l_det.item())
        elif isinstance(loss, (complex, np.complexfloating)):
            loss_val = {"real": float(loss.real), "imag": float(loss.imag)}
        elif isinstance(loss, (int, float, np.number)):
            loss_val = float(loss)
    finally:
        for h in hooks:
            h.remove()
        for p, old_g in saved_grads:
            p.grad = old_g
        _restore_training_modes(saved_modes)

    sha1 = array_sha256(raw_ro)
    st1 = _module_state_checksum(module)
    return sanitize_for_strict_json({
        "module_name": mod_name,
        "read_only_ok": bool(sha0 == sha1 and st0 == st1),
        "has_grad": has_grad,
        "loss_value": loss_val,
        "input_grad": input_grad_summary,
        "layer_grads": dict(layer_grads),
        "param_grads": dict(param_grads),
    })
