"""Universal, Architecture-Independent Network & Math Analyzer for `bugscope`.

Works on ANY callable, Python/NumPy/Numba class, or wrapped model WITHOUT importing
PyTorch, or any model-specific code. Combines:
  1. Static Python AST mathematical & variable-dataflow analysis (extracts real math
     primitives, iterative loops, conditional branches, explicit `tap()` points,
     internal state mutations, and opaque external call boundaries).
  2. Empirical read-only runtime mathematical probing (determinism, input immutability,
     affine-midpoint nonlinearity residual, scale homogeneity, scale invariance,
     local perturbation gain, and output finiteness).
  3. Honest `ComputationalSchematic` construction with explicit `graph_completeness`
     and `unobserved_boundaries` — never inventing geometry for kernels or units.
"""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from bugscope.contracts import (
    SCHEMATIC_NON_GEOMETRIC_NOTE,
    ComputationalSchematic,
    SchematicEdge,
    SchematicNode,
    array_sha256,
    strip_private_keys,
)
from bugscope.taps import (
    TapRecorder,
    _component_peak,
    _safe_diff_l2_norm,
    _safe_factored_ratio,
    _safe_l2_and_rms,
    _safe_rel_diff_norm,
    _safe_rel_diff_norm_with_status,
    _scale_array,
)


_LINEAR_OPS = frozenset({
    "matmul", "dot", "vdot", "inner", "outer", "tensordot", "einsum",
    "mm", "bmm", "addmm", "linear", "conv1d", "conv2d", "conv3d",
    "Linear", "Conv1d", "Conv2d", "Conv3d",
})
_SPECTRAL_COMPLEX_OPS = frozenset({
    "fft", "ifft", "rfft", "irfft", "fft2", "ifft2", "rfft2", "stft", "istft",
    "conj", "conjugate", "angle", "real", "imag", "abs", "polar",
})
_NONLINEAR_GATING_OPS = frozenset({
    "relu", "gelu", "silu", "elu", "leaky_relu", "tanh", "sigmoid", "softmax",
    "log_softmax", "exp", "expm1", "log", "log1p", "log2", "log10", "sqrt",
    "sin", "cos", "atan2", "clip", "clamp", "maximum", "minimum", "where",
    "sign", "softplus", "erf", "ReLU", "GELU", "Tanh", "Sigmoid", "Softmax",
})
_REDUCTION_NORM_OPS = frozenset({
    "sum", "mean", "std", "var", "norm", "max", "min", "argmax", "argmin",
    "prod", "cumsum", "cumprod", "partition", "sort", "argsort", "ptp",
    "quantile", "median", "normalize", "layer_norm", "batch_norm", "rms_norm",
    "LayerNorm", "BatchNorm1d", "BatchNorm2d", "GroupNorm",
})
_INDEX_RESHAPE_OPS = frozenset({
    "reshape", "view", "transpose", "permute", "swapaxes", "moveaxis",
    "concatenate", "concat", "cat", "stack", "vstack", "hstack",
    "split", "chunk", "squeeze", "unsqueeze", "expand_dims", "ravel", "flatten",
    "pad", "roll", "slice",
})
_CONTAINER_MUTATORS = frozenset({
    "append", "extend", "insert", "pop", "clear", "update", "setdefault",
})


def _callee_name(node: ast.expr) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        parent = _callee_name(node.value)
        return f"{parent}.{node.attr}" if parent else node.attr
    return "<expr>"


def _leaf_attr(full_name: str) -> str:
    return full_name.rsplit(".", 1)[-1] if "." in full_name else full_name


def _walk_same_scope(root: ast.AST) -> List[ast.AST]:
    """Walk AST nodes strictly within the current callable scope (never descending into nested `def`/`class`)."""
    out: List[ast.AST] = []
    stack: List[ast.AST] = [root]
    while stack:
        node = stack.pop()
        out.append(node)
        children = list(ast.iter_child_nodes(node))
        for child in reversed(children):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            stack.append(child)
    return out


def _collect_expr_analysis(expr: ast.AST) -> Dict[str, Any]:
    """Extract read variables, math categories, function calls, and tap names from an AST subtree."""
    reads: List[str] = []
    reads_seen: Set[str] = set()
    cats: Set[str] = set()
    calls: List[str] = []
    tap_names: List[str] = []

    for sub in _walk_same_scope(expr):
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
            if sub.id not in reads_seen:
                reads.append(sub.id)
                reads_seen.add(sub.id)
        elif isinstance(sub, ast.Attribute) and isinstance(sub.ctx, ast.Load):
            if sub.attr in ("real", "imag"):
                cats.add("spectral_complex")
            if isinstance(sub.value, ast.Name) and sub.value.id == "self":
                key = f"self.{sub.attr}"
                if key not in reads_seen:
                    reads.append(key)
                    reads_seen.add(key)
        elif isinstance(sub, ast.BinOp):
            if isinstance(sub.op, ast.MatMult):
                cats.add("linear_algebra")
            else:
                cats.add("arithmetic")
        elif isinstance(sub, ast.AugAssign):
            if isinstance(sub.op, ast.MatMult):
                cats.add("linear_algebra")
            else:
                cats.add("arithmetic")
            aug_reads, _ = _extract_target_names(sub.target)
            for r_name in aug_reads:
                if r_name not in reads_seen:
                    reads.append(r_name)
                    reads_seen.add(r_name)
        elif isinstance(sub, ast.Subscript):
            cats.add("indexing_reshape")
        elif isinstance(sub, ast.IfExp):
            cats.add("conditional_branch")
        elif isinstance(sub, ast.Call):
            cname = _callee_name(sub.func)
            leaf = _leaf_attr(cname)
            calls.append(cname)
            if leaf == "tap":
                cats.add("tap_point")
                if sub.args and isinstance(sub.args[0], ast.Constant) and isinstance(sub.args[0].value, str):
                    tap_names.append(sub.args[0].value)
                else:
                    for kw in sub.keywords:
                        if kw.arg == "name" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            tap_names.append(kw.value.value)
                            break
            elif leaf in _LINEAR_OPS:
                cats.add("linear_algebra")
            elif leaf in _SPECTRAL_COMPLEX_OPS:
                cats.add("spectral_complex")
            elif leaf in _NONLINEAR_GATING_OPS:
                cats.add("nonlinearity_gating")
            elif leaf in _REDUCTION_NORM_OPS:
                cats.add("reduction_norm")
            elif leaf in _INDEX_RESHAPE_OPS:
                cats.add("indexing_reshape")
            else:
                cats.add("subcall")

    return {
        "reads": reads,
        "categories": sorted(cats),
        "calls": calls,
        "tap_names": tap_names,
    }


def _extract_target_names(target: ast.AST) -> Tuple[List[str], List[str]]:
    """Return `(local_writes, state_mutations)` for an assignment target AST node."""
    writes: List[str] = []
    mutations: List[str] = []

    def _walk(t: ast.AST) -> None:
        if isinstance(t, ast.Name):
            writes.append(t.id)
        elif isinstance(t, ast.Attribute):
            full = _callee_name(t)
            writes.append(full)
            mutations.append(full)
        elif isinstance(t, ast.Subscript):
            base = _callee_name(t.value)
            writes.append(base)
            mutations.append(f"{base}[...]")
        elif isinstance(t, (ast.Tuple, ast.List)):
            for elt in t.elts:
                _walk(elt)
        elif isinstance(t, ast.Starred):
            _walk(t.value)

    _walk(target)
    return writes, mutations


def _resolve_target_callable(target: Any) -> Tuple[Callable[..., Any], str]:
    """Resolve an object, method, or function into its primary forward/step callable and label."""
    if inspect.isfunction(target) or inspect.ismethod(target):
        qual = getattr(target, "__qualname__", getattr(target, "__name__", "callable"))
        return target, str(qual)
    for meth_name in ("forward", "step", "__call__"):
        m = getattr(target, meth_name, None)
        if callable(m) and not isinstance(target, type):
            cls_name = type(target).__name__
            return m, f"{cls_name}.{meth_name}"
    if callable(target):
        return target, str(getattr(target, "__qualname__", getattr(target, "__name__", type(target).__name__)))
    raise TypeError(f"Target {type(target).__name__!r} is not callable and has no forward/step method")


def analyze_callable_math_and_schematic(
    target: Any,
    *,
    name: Optional[str] = None,
) -> Dict[str, Any]:
    """Statically analyze any Python function/method/model via AST to extract its real math & schematic.

    Zero dependency on PyTorch or any specific model framework. Honestly discloses opaque external calls and
    source-unavailable callables instead of guessing or inventing architecture diagrams.
    """
    fn, default_name = _resolve_target_callable(target)
    label_name = name or default_name

    def _black_box_result(reason: str) -> Dict[str, Any]:
        schem = ComputationalSchematic(
            name=label_name,
            graph_completeness="black_box_boundary",
            nodes=(
                SchematicNode(node_id="in", op_kind="input", label="Input"),
                SchematicNode(node_id="call", op_kind="opaque_callable", label=label_name),
                SchematicNode(node_id="out", op_kind="output", label="Output"),
            ),
            edges=(
                SchematicEdge(source="in", target="call", relation="dataflow"),
                SchematicEdge(source="call", target="out", relation="dataflow"),
            ),
            unobserved_boundaries=(f"{reason}:{label_name}",),
            semantic_notes=(
                SCHEMATIC_NON_GEOMETRIC_NOTE,
                f"Static AST inspection unavailable ({reason}); callable treated as opaque boundary.",
            ),
        )
        return {
            "name": label_name,
            "source_available": False,
            "source_file": "",
            "math_op_counts": {},
            "iterative_loops": 0,
            "conditional_branches": 0,
            "discovered_taps": [],
            "state_mutations": [],
            "opaque_calls": [label_name],
            "schematic": schem,
            "schematic_dict": schem.to_dict(),
        }

    try:
        unwrapped = inspect.unwrap(fn)
        src_lines, src_start_lineno = inspect.getsourcelines(unwrapped)
        src = "".join(src_lines)
        src_file = inspect.getsourcefile(unwrapped) or ""
    except (OSError, TypeError, ValueError):
        return _black_box_result("source_unavailable")

    dedented_raw = textwrap.dedent(src)
    dedented_lines = dedented_raw.splitlines(keepends=True)
    line_col_shifts = [
        len(raw_l) - len(ded_l)
        for raw_l, ded_l in zip(src_lines, dedented_lines)
    ]
    tree: Optional[ast.AST] = None
    parsed_with_raw_offsets = False
    for idx_c, candidate in enumerate((dedented_raw, dedented_raw.strip(), dedented_raw.strip().rstrip(",;"))):
        try:
            tree = ast.parse(candidate)
            parsed_with_raw_offsets = (idx_c == 0)
            break
        except SyntaxError:
            continue
    if tree is None:
        return _black_box_result("unparseable_inline_source")

    def _select_lambda_node(parsed_tree: ast.AST) -> Tuple[Optional[ast.Lambda], bool]:
        lambdas = [n for n in ast.walk(parsed_tree) if isinstance(n, ast.Lambda)]
        if not lambdas:
            return None, False
        if len(lambdas) == 1:
            return lambdas[0], False
        code = getattr(unwrapped, "__code__", None)
        if not parsed_with_raw_offsets or code is None or not hasattr(code, "co_positions"):
            return None, True
        rel_spans: List[Tuple[int, int, int, int]] = []
        for ln, end_ln, col, end_col in code.co_positions():
            if ln is None or end_ln is None or col is None or end_col is None:
                continue
            # Skip zero-width synthetic bytecode positions (e.g. Python 3.11+ RESUME / RETURN_VALUE at col 0..0)
            if ln == end_ln and col == end_col:
                continue
            r_ln = ln - src_start_lineno + 1
            r_end_ln = end_ln - src_start_lineno + 1
            if r_ln < 1 or r_ln > len(line_col_shifts) or r_end_ln < 1 or r_end_ln > len(line_col_shifts):
                continue
            r_col = col - line_col_shifts[r_ln - 1]
            r_end_col = end_col - line_col_shifts[r_end_ln - 1]
            if r_col >= 0 and r_end_col >= 0:
                rel_spans.append((r_ln, r_col, r_end_ln, r_end_col))
        if not rel_spans:
            return None, True
        min_start = min((s[0], s[1]) for s in rel_spans)
        max_end = max((s[2], s[3]) for s in rel_spans)

        # Match lambda parameter signature against code object to disambiguate curried/nested lambdas
        n_posonly = int(getattr(code, "co_posonlyargcount", 0))
        n_args = int(getattr(code, "co_argcount", 0))
        n_kwonly = int(getattr(code, "co_kwonlyargcount", 0))
        co_flags = int(getattr(code, "co_flags", 0))
        has_varargs = bool(co_flags & 0x04)
        has_varkw = bool(co_flags & 0x08)
        n_total_params = n_args + n_kwonly + (1 if has_varargs else 0) + (1 if has_varkw else 0)
        code_param_names = tuple(getattr(code, "co_varnames", ())[:n_total_params])

        def _sig_matches(lam: ast.Lambda) -> bool:
            a = lam.args
            if len(a.posonlyargs) != n_posonly:
                return False
            if len(a.posonlyargs) + len(a.args) != n_args:
                return False
            if len(a.kwonlyargs) != n_kwonly:
                return False
            if (a.vararg is not None) != has_varargs or (a.kwarg is not None) != has_varkw:
                return False
            names: List[str] = [p.arg for p in a.posonlyargs] + [p.arg for p in a.args] + [p.arg for p in a.kwonlyargs]
            if a.vararg is not None:
                names.append(a.vararg.arg)
            if a.kwarg is not None:
                names.append(a.kwarg.arg)
            return tuple(names) == code_param_names

        # A lambda's bytecode executes strictly its `lam.body` (never its `lambda ...:` header),
        # so matching against `lam.body` span cleanly separates outer vs inner curried lambdas!
        enclosing: List[ast.Lambda] = []
        for lam in lambdas:
            b = lam.body
            b_start = (getattr(b, "lineno", 0), getattr(b, "col_offset", 0))
            b_end = (getattr(b, "end_lineno", 0) or 0, getattr(b, "end_col_offset", 0) or 0)
            if b_start <= min_start and max_end <= b_end and _sig_matches(lam):
                enclosing.append(lam)
        if not enclosing:
            return None, True
        enclosing.sort(
            key=lambda n: (
                (getattr(n.body, "end_lineno", 0) or 0) - getattr(n.body, "lineno", 0),
                (getattr(n.body, "end_col_offset", 0) or 0) - getattr(n.body, "col_offset", 0),
            )
        )
        best = enclosing[0]
        if len(enclosing) > 1:
            b_span = (
                (getattr(best.body, "end_lineno", 0) or 0) - getattr(best.body, "lineno", 0),
                (getattr(best.body, "end_col_offset", 0) or 0) - getattr(best.body, "col_offset", 0),
            )
            n_span = (
                (getattr(enclosing[1].body, "end_lineno", 0) or 0) - getattr(enclosing[1].body, "lineno", 0),
                (getattr(enclosing[1].body, "end_col_offset", 0) or 0) - getattr(enclosing[1].body, "col_offset", 0),
            )
            if b_span == n_span:
                return None, True
        return best, False

    is_lambda_obj = getattr(unwrapped, "__name__", "") == "<lambda>"
    func_def: Optional[ast.AST] = None
    if is_lambda_obj:
        lam_def, lam_ambig = _select_lambda_node(tree)
        if lam_ambig:
            return _black_box_result("ambiguous_lambda_source")
        if lam_def is not None:
            func_def = ast.FunctionDef(
                name=label_name,
                args=lam_def.args,
                body=[ast.Return(value=lam_def.body, lineno=getattr(lam_def, "lineno", 1))],
                decorator_list=[],
                lineno=getattr(lam_def, "lineno", 1),
            )
    if func_def is None:
        func_def = next(
            (n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))),
            None,
        )
    if func_def is None:
        lam_def, lam_ambig = _select_lambda_node(tree)
        if lam_ambig:
            return _black_box_result("ambiguous_lambda_source")
        if lam_def is None:
            return _black_box_result("no_function_ast_node")
        func_def = ast.FunctionDef(
            name=label_name,
            args=lam_def.args,
            body=[ast.Return(value=lam_def.body, lineno=getattr(lam_def, "lineno", 1))],
            decorator_list=[],
            lineno=getattr(lam_def, "lineno", 1),
        )

    nodes: List[SchematicNode] = []
    edges: List[SchematicEdge] = []
    edge_seen: Set[Tuple[str, str, str]] = set()
    latest_producer: Dict[str, str] = {}

    def _add_edge(src_id: str, dst_id: str, rel: str = "dataflow") -> None:
        if src_id == dst_id:
            return
        key = (src_id, dst_id, rel)
        if key not in edge_seen:
            edge_seen.add(key)
            edges.append(SchematicEdge(source=src_id, target=dst_id, relation=rel))

    # 1. Input parameter nodes (including *args and **kwargs)
    all_args = list(func_def.args.posonlyargs) + list(func_def.args.args) + list(func_def.args.kwonlyargs)
    if func_def.args.vararg is not None:
        all_args.append(func_def.args.vararg)
    if func_def.args.kwarg is not None:
        all_args.append(func_def.args.kwarg)
    for arg in all_args:
        if arg.arg in ("self", "cls"):
            continue
        nid = f"in:{arg.arg}"
        nodes.append(SchematicNode(node_id=nid, op_kind="input", label=f"input {arg.arg}"))
        latest_producer[arg.arg] = nid

    math_counts: Dict[str, int] = {}
    state_mutations: List[str] = []
    mutations_seen: Set[str] = set()
    discovered_taps: List[str] = []
    opaque_calls: List[str] = []
    opaque_seen: Set[str] = set()
    loop_count = 0
    branch_count = 0
    stmt_counter = 0

    def _record_mutation(m: str) -> None:
        if m not in mutations_seen:
            mutations_seen.add(m)
            state_mutations.append(m)

    def _record_opaque(calls_list: Sequence[str]) -> None:
        known = _LINEAR_OPS | _SPECTRAL_COMPLEX_OPS | _NONLINEAR_GATING_OPS | _REDUCTION_NORM_OPS | _INDEX_RESHAPE_OPS | {"tap", "len", "range", "int", "float", "bool", "tuple", "list", "dict", "set", "enumerate", "zip", "min", "max", "abs", "sum", "isinstance", "getattr", "hasattr", "array", "asarray", "zeros", "ones", "empty", "full", "zeros_like", "ones_like", "arange", "linspace", "copy"}
        for cname in calls_list:
            leaf = _leaf_attr(cname)
            if leaf not in known and cname not in opaque_seen:
                opaque_seen.add(cname)
                opaque_calls.append(cname)

    def _collect_nested_mutations(block_node: ast.AST) -> List[str]:
        muts: List[str] = []
        for sub in _walk_same_scope(block_node):
            if isinstance(sub, ast.Assign):
                for tgt in sub.targets:
                    _, ms = _extract_target_names(tgt)
                    muts.extend(ms)
            elif isinstance(sub, ast.AugAssign):
                _, ms = _extract_target_names(sub.target)
                muts.extend(ms)
            elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                _, ms = _extract_target_names(sub.target)
                muts.extend(ms)
            elif isinstance(sub, ast.Delete):
                for tgt in sub.targets:
                    _, ms = _extract_target_names(tgt)
                    muts.extend(ms)
            elif isinstance(sub, (ast.For, ast.AsyncFor)):
                _, ms = _extract_target_names(sub.target)
                muts.extend(ms)
            elif isinstance(sub, (ast.With, ast.AsyncWith)):
                for item in sub.items:
                    if item.optional_vars is not None:
                        _, ms = _extract_target_names(item.optional_vars)
                        muts.extend(ms)
            elif isinstance(sub, ast.comprehension):
                _, ms = _extract_target_names(sub.target)
                muts.extend(ms)
            elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                if sub.func.attr in _CONTAINER_MUTATORS:
                    muts.append(f"{_callee_name(sub.func)}()")
        return muts

    def _record_expr_cats(expr_node: ast.AST, cats: Sequence[str]) -> None:
        nonlocal branch_count
        n_ifexp = sum(1 for n in _walk_same_scope(expr_node) if isinstance(n, ast.IfExp))
        if n_ifexp > 0:
            branch_count += n_ifexp
            math_counts["conditional_branch"] = math_counts.get("conditional_branch", 0) + n_ifexp
        for cat in cats:
            if cat != "conditional_branch":
                math_counts[cat] = math_counts.get(cat, 0) + 1

    def _process_stmt(stmt: ast.stmt) -> None:
        nonlocal stmt_counter, loop_count, branch_count
        line = int(getattr(stmt, "lineno", 0))

        # Ignore docstrings
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return

        if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            if isinstance(stmt, ast.Assign):
                targets = stmt.targets
                val = stmt.value
            elif isinstance(stmt, ast.AnnAssign):
                targets = [stmt.target]
                val = stmt.value
            else:
                targets = [stmt.target]
                val = stmt.value
            if val is None:
                return

            writes: List[str] = []
            for t in targets:
                w, ms = _extract_target_names(t)
                writes.extend(w)
                for m in ms:
                    _record_mutation(m)

            info = _collect_expr_analysis(val)
            for t in targets:
                t_info = _collect_expr_analysis(t)
                for r in t_info["reads"]:
                    if r not in info["reads"]:
                        info["reads"].append(r)
                if t_info["categories"]:
                    info["categories"] = sorted(set(info["categories"]) | set(t_info["categories"]))
                info["calls"].extend(t_info["calls"])
                info["tap_names"].extend(t_info["tap_names"])
            if isinstance(stmt, ast.AugAssign):
                aug_cat = "linear_algebra" if isinstance(stmt.op, ast.MatMult) else "arithmetic"
                info["categories"] = sorted(set(info["categories"]) | {aug_cat})
                for w in writes:
                    if w not in info["reads"]:
                        info["reads"].append(w)

            _record_expr_cats(stmt, info["categories"])
            _record_opaque(info["calls"])
            discovered_taps.extend(info["tap_names"])
            for m in _collect_nested_mutations(val):
                _record_mutation(m)
            for t in targets:
                for m in _collect_nested_mutations(t):
                    _record_mutation(m)

            stmt_counter += 1
            nid = f"op_{stmt_counter:03d}"
            primary_cat = info["categories"][0] if info["categories"] else "assignment"
            w_label = ", ".join(writes[:3]) + ("..." if len(writes) > 3 else "")
            nodes.append(SchematicNode(
                node_id=nid,
                op_kind=primary_cat,
                label=f"{w_label} = [{','.join(info['categories']) or 'assign'}] (L{line})",
                tap_name=(info["tap_names"][0] if info["tap_names"] else None),
                metadata={
                    "line": line,
                    "writes": writes,
                    "reads": info["reads"],
                    "math_categories": info["categories"],
                    "calls": info["calls"],
                },
            ))
            for r in info["reads"]:
                if r in latest_producer:
                    _add_edge(latest_producer[r], nid, "dataflow")
            for w in writes:
                latest_producer[w] = nid
            return

        if isinstance(stmt, ast.Delete):
            for t in stmt.targets:
                _, ms = _extract_target_names(t)
                for m in ms:
                    _record_mutation(m)
                t_info = _collect_expr_analysis(t)
                _record_expr_cats(t, t_info["categories"])
                _record_opaque(t_info["calls"])
                discovered_taps.extend(t_info["tap_names"])
                for m in _collect_nested_mutations(t):
                    _record_mutation(m)
            return

        if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            scope_nodes = _walk_same_scope(stmt)
            n_sub_loops = sum(1 for n in scope_nodes if isinstance(n, (ast.For, ast.AsyncFor, ast.While)))
            _match_cls = getattr(ast, "Match", None)
            n_sub_branches = sum(
                (max(1, len(n.cases)) if (_match_cls is not None and isinstance(n, _match_cls)) else 1)
                for n in scope_nodes
                if isinstance(n, (ast.If, ast.IfExp)) or (_match_cls is not None and isinstance(n, _match_cls))
            )
            loop_count += n_sub_loops
            branch_count += n_sub_branches
            math_counts["control_loop"] = math_counts.get("control_loop", 0) + n_sub_loops
            if n_sub_branches > 0:
                math_counts["conditional_branch"] = math_counts.get("conditional_branch", 0) + n_sub_branches
            info = _collect_expr_analysis(stmt)
            for cat in info["categories"]:
                if cat != "conditional_branch":
                    math_counts[cat] = math_counts.get(cat, 0) + 1
            _record_opaque(info["calls"])
            discovered_taps.extend(info["tap_names"])
            nested_muts = _collect_nested_mutations(stmt)
            for m in nested_muts:
                _record_mutation(m)

            loop_writes: List[str] = []
            for sub in scope_nodes:
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        w, _ = _extract_target_names(t)
                        loop_writes.extend(w)
                elif isinstance(sub, ast.AugAssign):
                    w, _ = _extract_target_names(sub.target)
                    loop_writes.extend(w)
                elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                    w, _ = _extract_target_names(sub.target)
                    loop_writes.extend(w)
            loop_writes_uniq = list(dict.fromkeys(loop_writes))

            stmt_counter += 1
            nid = f"loop_{stmt_counter:03d}"
            nodes.append(SchematicNode(
                node_id=nid,
                op_kind="control_loop",
                label=f"loop ({type(stmt).__name__.lower()}) writes={','.join(loop_writes_uniq[:3])} (L{line})",
                tap_name=(info["tap_names"][0] if info["tap_names"] else None),
                metadata={
                    "line": line,
                    "writes": loop_writes_uniq,
                    "reads": info["reads"],
                    "math_categories": sorted(set(info["categories"]) | {"control_loop"}),
                    "calls": info["calls"],
                    "nested_loops": n_sub_loops,
                    "nested_branches": n_sub_branches,
                },
            ))
            for r in info["reads"]:
                if r in latest_producer:
                    _add_edge(latest_producer[r], nid, "dataflow")
            for w in loop_writes_uniq:
                latest_producer[w] = nid
            return

        if isinstance(stmt, ast.If):
            scope_nodes = _walk_same_scope(stmt)
            n_sub_loops = sum(1 for n in scope_nodes if isinstance(n, (ast.For, ast.AsyncFor, ast.While)))
            _match_cls = getattr(ast, "Match", None)
            n_sub_branches = sum(
                (max(1, len(n.cases)) if (_match_cls is not None and isinstance(n, _match_cls)) else 1)
                for n in scope_nodes
                if isinstance(n, (ast.If, ast.IfExp)) or (_match_cls is not None and isinstance(n, _match_cls))
            )
            branch_count += n_sub_branches
            loop_count += n_sub_loops
            math_counts["conditional_branch"] = math_counts.get("conditional_branch", 0) + n_sub_branches
            if n_sub_loops > 0:
                math_counts["control_loop"] = math_counts.get("control_loop", 0) + n_sub_loops
            info = _collect_expr_analysis(stmt)
            for cat in info["categories"]:
                if cat != "conditional_branch":
                    math_counts[cat] = math_counts.get(cat, 0) + 1
            _record_opaque(info["calls"])
            discovered_taps.extend(info["tap_names"])
            for m in _collect_nested_mutations(stmt):
                _record_mutation(m)

            br_writes: List[str] = []
            for sub in scope_nodes:
                if isinstance(sub, ast.Assign):
                    for t in sub.targets:
                        w, _ = _extract_target_names(t)
                        br_writes.extend(w)
                elif isinstance(sub, ast.AugAssign):
                    w, _ = _extract_target_names(sub.target)
                    br_writes.extend(w)
                elif isinstance(sub, ast.AnnAssign) and sub.value is not None:
                    w, _ = _extract_target_names(sub.target)
                    br_writes.extend(w)
            br_writes_uniq = list(dict.fromkeys(br_writes))

            stmt_counter += 1
            nid = f"branch_{stmt_counter:03d}"
            nodes.append(SchematicNode(
                node_id=nid,
                op_kind="conditional_branch",
                label=f"branch writes={','.join(br_writes_uniq[:3]) or 'control'} (L{line})",
                tap_name=(info["tap_names"][0] if info["tap_names"] else None),
                metadata={
                    "line": line,
                    "writes": br_writes_uniq,
                    "reads": info["reads"],
                    "math_categories": sorted(set(info["categories"]) | {"conditional_branch"}),
                    "calls": info["calls"],
                    "nested_loops": n_sub_loops,
                    "nested_branches": n_sub_branches,
                },
            ))
            for r in info["reads"]:
                if r in latest_producer:
                    _add_edge(latest_producer[r], nid, "dataflow")
            for w in br_writes_uniq:
                latest_producer[w] = nid
            return

        if isinstance(stmt, ast.Expr):
            info = _collect_expr_analysis(stmt.value)
            _record_expr_cats(stmt.value, [c for c in info["categories"] if c != "tap_point"])
            _record_opaque(info["calls"])
            for m in _collect_nested_mutations(stmt):
                _record_mutation(m)
            if info["tap_names"]:
                math_counts["tap_point"] = math_counts.get("tap_point", 0) + len(info["tap_names"])
                discovered_taps.extend(info["tap_names"])
                stmt_counter += 1
                nid = f"tap_{stmt_counter:03d}"
                nodes.append(SchematicNode(
                    node_id=nid,
                    op_kind="tap_point",
                    label=f"tap({info['tap_names'][0]!r}) (L{line})",
                    tap_name=info["tap_names"][0],
                    metadata={"line": line, "reads": info["reads"]},
                ))
                for r in info["reads"]:
                    if r in latest_producer:
                        _add_edge(latest_producer[r], nid, "observation")
            elif "tap_point" in info["categories"]:
                # Dynamic tap(tag_var, x) with non-literal tag still counts as a tap_point!
                math_counts["tap_point"] = math_counts.get("tap_point", 0) + 1
            return

        if isinstance(stmt, (ast.Assert, ast.Raise)):
            ar_info = _collect_expr_analysis(stmt)
            _record_expr_cats(stmt, ar_info["categories"])
            _record_opaque(ar_info["calls"])
            discovered_taps.extend(ar_info["tap_names"])
            for m in _collect_nested_mutations(stmt):
                _record_mutation(m)
            return

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            for item in stmt.items:
                ctx_info = _collect_expr_analysis(item.context_expr)
                _record_expr_cats(item.context_expr, ctx_info["categories"])
                _record_opaque(ctx_info["calls"])
                discovered_taps.extend(ctx_info["tap_names"])
                for m in _collect_nested_mutations(item.context_expr):
                    _record_mutation(m)
                if item.optional_vars is not None:
                    _, ms = _extract_target_names(item.optional_vars)
                    for m in ms:
                        _record_mutation(m)
                    ov_info = _collect_expr_analysis(item.optional_vars)
                    _record_expr_cats(item.optional_vars, ov_info["categories"])
                    _record_opaque(ov_info["calls"])
                    discovered_taps.extend(ov_info["tap_names"])
                    for m in _collect_nested_mutations(item.optional_vars):
                        _record_mutation(m)
            for sub_st in stmt.body:
                _process_stmt(sub_st)
            return

        _try_types: Tuple[type, ...] = (ast.Try, ast.TryStar) if hasattr(ast, "TryStar") else (ast.Try,)
        if isinstance(stmt, _try_types):
            for sub_st in stmt.body:
                _process_stmt(sub_st)
            for h in stmt.handlers:
                if h.type is not None:
                    ht_info = _collect_expr_analysis(h.type)
                    _record_expr_cats(h.type, ht_info["categories"])
                    _record_opaque(ht_info["calls"])
                    discovered_taps.extend(ht_info["tap_names"])
                    for m in _collect_nested_mutations(h.type):
                        _record_mutation(m)
                for sub_st in h.body:
                    _process_stmt(sub_st)
            for sub_st in stmt.orelse:
                _process_stmt(sub_st)
            for sub_st in stmt.finalbody:
                _process_stmt(sub_st)
            return

        if hasattr(ast, "Match") and isinstance(stmt, ast.Match):
            branch_count += max(1, len(stmt.cases))
            math_counts["conditional_branch"] = math_counts.get("conditional_branch", 0) + max(1, len(stmt.cases))
            subj_info = _collect_expr_analysis(stmt.subject)
            _record_expr_cats(stmt.subject, subj_info["categories"])
            _record_opaque(subj_info["calls"])
            discovered_taps.extend(subj_info["tap_names"])
            for m in _collect_nested_mutations(stmt.subject):
                _record_mutation(m)
            for case in stmt.cases:
                if case.guard is not None:
                    g_info = _collect_expr_analysis(case.guard)
                    _record_expr_cats(case.guard, g_info["categories"])
                    _record_opaque(g_info["calls"])
                    discovered_taps.extend(g_info["tap_names"])
                    for m in _collect_nested_mutations(case.guard):
                        _record_mutation(m)
                for sub_st in case.body:
                    _process_stmt(sub_st)
            return

        if isinstance(stmt, ast.Return):
            info = _collect_expr_analysis(stmt.value) if stmt.value is not None else {"reads": [], "categories": [], "calls": [], "tap_names": []}
            if stmt.value is not None:
                _record_expr_cats(stmt.value, info["categories"])
            _record_opaque(info["calls"])
            discovered_taps.extend(info["tap_names"])
            for m in _collect_nested_mutations(stmt):
                _record_mutation(m)
            stmt_counter += 1
            nid = f"out_{stmt_counter:03d}"
            nodes.append(SchematicNode(
                node_id=nid,
                op_kind="output",
                label=f"return (L{line})",
                metadata={"line": line, "reads": info["reads"], "math_categories": info["categories"]},
            ))
            for r in info["reads"]:
                if r in latest_producer:
                    _add_edge(latest_producer[r], nid, "dataflow")

    for st in func_def.body:
        _process_stmt(st)

    unobserved = tuple(f"unexpanded_call:{c}" for c in opaque_calls)
    completeness = "ast_static_graph" if not unobserved else "hybrid"
    notes: List[str] = [SCHEMATIC_NON_GEOMETRIC_NOTE]
    if unobserved:
        notes.append(
            f"Static AST graph captured top-level math/dataflow; {len(unobserved)} external/helper call(s) were not expanded inline."
        )
    if state_mutations:
        notes.append(
            f"Detected {len(state_mutations)} potential state/container mutation(s) inside callable: {state_mutations[:6]}."
        )

    schem = ComputationalSchematic(
        name=label_name,
        graph_completeness=completeness,
        nodes=tuple(nodes),
        edges=tuple(edges),
        unobserved_boundaries=unobserved,
        semantic_notes=tuple(notes),
        metadata={"source_file": src_file, "iterative_loops": loop_count, "conditional_branches": branch_count},
    )
    return {
        "name": label_name,
        "source_available": True,
        "source_file": src_file,
        "math_op_counts": dict(sorted(math_counts.items())),
        "iterative_loops": int(loop_count),
        "conditional_branches": int(branch_count),
        "discovered_taps": list(dict.fromkeys(discovered_taps)),
        "state_mutations": state_mutations,
        "opaque_calls": opaque_calls,
        "schematic": schem,
        "schematic_dict": schem.to_dict(),
    }


def _safe_midpoint(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Overflow- and subnormal-underflow-safe elementwise midpoint `0.5 * (a + b)` in `float64`/`complex128`."""
    def _mid_real(ar: np.ndarray, br: np.ndarray) -> np.ndarray:
        s = ar + br
        return np.where(np.isfinite(s), 0.5 * s, 0.5 * ar + 0.5 * br)

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.iscomplexobj(a) or np.iscomplexobj(b):
            ac = a.astype(np.complex128, copy=False)
            bc = b.astype(np.complex128, copy=False)
            out = np.empty(np.broadcast_shapes(ac.shape, bc.shape), dtype=np.complex128)
            out.real = _mid_real(ac.real, bc.real)
            out.imag = _mid_real(ac.imag, bc.imag)
            return out
        return _mid_real(a.astype(np.float64, copy=False), b.astype(np.float64, copy=False))


def _has_extended_precision_loss(raw_arr: np.ndarray, cast_arr: np.ndarray) -> bool:
    """Detect precision truncation or underflow when downcasting longdouble/clongdouble inputs (no ComplexWarning)."""
    if raw_arr.dtype.type not in (np.longdouble, np.clongdouble):
        return False
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if np.iscomplexobj(cast_arr) and not np.iscomplexobj(raw_arr):
            if not bool(np.all(cast_arr.imag == 0)):
                return True
            back = cast_arr.real.astype(raw_arr.dtype)
        else:
            back = cast_arr.astype(raw_arr.dtype)
    return not bool(np.array_equal(back.ravel(), raw_arr.ravel()))


def _has_output_downcast_loss(raw_arr: np.ndarray, cast_arr: np.ndarray) -> bool:
    """Detect non-zero->zero underflow, finite->inf overflow, or >2^53 int64/uint64 truncation on downcast."""
    r = raw_arr.ravel()
    c = cast_arr.ravel()
    if raw_arr.dtype.type in (np.longdouble, np.clongdouble):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if np.iscomplexobj(r):
                r_fin = np.isfinite(r.real) & np.isfinite(r.imag)
                c_fin = np.isfinite(c.real) & np.isfinite(c.imag)
                uf = ((r.real != 0) & (c.real == 0)) | ((r.imag != 0) & (c.imag == 0))
            else:
                r_fin = np.isfinite(r)
                c_fin = np.isfinite(c)
                uf = (r != 0) & (c == 0)
            ov = r_fin & (~c_fin)
            return bool(np.any(uf | ov))
    if raw_arr.dtype.kind in ("i", "u") and raw_arr.dtype.itemsize >= 8:
        bits = 8 * int(raw_arr.dtype.itemsize)
        if raw_arr.dtype.kind == "i":
            lo = float(-(1 << (bits - 1)))
            hi = float(1 << (bits - 1))
            if bool(np.any((~np.isfinite(c)) | (c < lo) | (c >= hi))):
                return True
        else:
            hi = float(1 << bits)
            if bool(np.any((~np.isfinite(c)) | (c < 0.0) | (c >= hi))):
                return True
        back = c.astype(raw_arr.dtype)
        return not bool(np.array_equal(back, r))
    return False


def _is_raw_finite(arr: np.ndarray) -> bool:
    """Check finiteness directly in the array's native dtype (before any float64 downcast)."""
    if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
        return False
    if np.iscomplexobj(arr):
        return bool(np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag)))
    return bool(np.all(np.isfinite(arr)))


def _factored_diff_l2(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    """Return `(peak, scaled_l2)` such that `||b - a||_2 = peak * scaled_l2` with full 53-bit precision
    across the entire float64 range (eliminates subnormal quantization loss AND DBL_MAX overflow!)."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        is_c = bool(np.iscomplexobj(a) or np.iscomplexobj(b))
        af = a.astype(np.complex128 if is_c else np.float64, copy=False)
        bf = b.astype(np.complex128 if is_c else np.float64, copy=False)
        diff = bf - af
        if _is_raw_finite(diff):
            pk = _component_peak(diff)
            if pk == 0.0:
                return 0.0, 0.0
            if not math.isfinite(pk):
                return float("nan"), float("nan")
            s = _scale_array(diff, pk)
            n_s, _, _ = _safe_l2_and_rms(s)
            return pk, n_s
        pk_ab = float(np.maximum(_component_peak(af), _component_peak(bf)))
        if not (math.isfinite(pk_ab) and pk_ab > 0.0):
            return float("nan"), float("nan")
        sa = _scale_array(af, pk_ab)
        sb = _scale_array(bf, pk_ab)
        n_s = _safe_diff_l2_norm(sa, sb)
        return pk_ab, n_s


def _is_nested_numeric_seq(obj: Any, _seen: Optional[Set[int]] = None) -> bool:
    """Return True iff `obj` is a finite, acyclic nested list/tuple of Python/NumPy scalar numbers/bools."""
    if not isinstance(obj, (list, tuple)) or len(obj) == 0:
        return False
    seen = set() if _seen is None else _seen
    oid = id(obj)
    if oid in seen:
        return False
    seen.add(oid)
    try:
        for v in obj:
            if isinstance(v, (int, float, complex, bool, np.number, np.bool_)):
                continue
            if isinstance(v, (list, tuple)) and _is_nested_numeric_seq(v, seen):
                continue
            return False
        return True
    finally:
        seen.discard(oid)


def _to_flat_numeric_checked(
    out: Any,
    _seen: Optional[Set[int]] = None,
    keep_raw: bool = False,
) -> Tuple[np.ndarray, Tuple[int, ...], str, bool, bool, bool, bool, Optional[np.ndarray]]:
    """Extract owned numeric array copy + raw finiteness + downcast loss flag (cycle-safe).

    Returns `(flat_arr, shape, dtype_str, is_complex, is_numeric, raw_finite, downcast_loss, raw_copy)`.
    Always returns an owned copy (`copy=True`) so callables reusing preallocated output buffers
    cannot alias or overwrite earlier probe outputs.
    """
    seen = set() if _seen is None else _seen
    orig_dtype_str: Optional[str] = None
    if hasattr(out, "detach") and hasattr(out, "cpu") and hasattr(out, "numpy"):
        t = out.detach().cpu()
        if hasattr(t, "resolve_conj"):
            t = t.resolve_conj()
        if hasattr(t, "resolve_neg"):
            t = t.resolve_neg()
        if "bfloat16" in str(getattr(t, "dtype", "")):
            orig_dtype_str = "bfloat16"
            t = t.float()
        if hasattr(t, "contiguous"):
            t = t.contiguous()
        arr = np.asarray(t.numpy())
    elif isinstance(out, dict):
        if not out:
            return np.zeros(0, dtype=np.float64), (0,), "empty_dict", False, False, False, False, None
        oid = id(out)
        if oid in seen:
            return np.zeros(0, dtype=np.float64), (0,), "cyclic_dict", False, False, False, False, None
        seen.add(oid)
        try:
            first = next(iter(out.values()))
            return _to_flat_numeric_checked(first, seen, keep_raw=keep_raw)
        finally:
            seen.discard(oid)
    elif isinstance(out, (tuple, list)):
        if len(out) == 0:
            return np.zeros(0, dtype=np.float64), (0,), "empty_seq", False, False, False, False, None
        oid = id(out)
        if oid in seen:
            return np.zeros(0, dtype=np.float64), (0,), "cyclic_seq", False, False, False, False, None
        seen.add(oid)
        try:
            if _is_nested_numeric_seq(out):
                try:
                    cand = np.asarray(out)
                except ValueError:
                    # Ragged heterogeneous-shape sequence (e.g. ([1.0, 2.0], [3.0])) -> unwrap primary element
                    return _to_flat_numeric_checked(out[0], seen, keep_raw=keep_raw)
                # Keep rectangular big-int (>2^64) object arrays intact so they exit cleanly via `not is_num`!
                arr = cand
            else:
                return _to_flat_numeric_checked(out[0], seen, keep_raw=keep_raw)
        finally:
            seen.discard(oid)
    else:
        arr = np.asarray(out)
    dt_str = orig_dtype_str if orig_dtype_str is not None else str(arr.dtype)
    is_num = bool(np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_))
    if not is_num:
        return np.zeros(0, dtype=np.float64), tuple(int(d) for d in arr.shape), dt_str, False, False, False, False, None
    raw_fin = _is_raw_finite(arr)
    is_c = bool(np.iscomplexobj(arr))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        # Always copy=True so preallocated buffers returned by fn cannot alias across probe calls!
        flat = arr.astype(np.complex128 if is_c else np.float64, copy=True).ravel()
    dc_loss = _has_output_downcast_loss(arr, flat)
    raw_copy = np.array(arr, copy=True) if keep_raw else None
    return flat, tuple(int(d) for d in arr.shape), dt_str, is_c, True, raw_fin, dc_loss, raw_copy


def _to_flat_numeric(out: Any) -> Tuple[np.ndarray, Tuple[int, ...], str, bool, bool]:
    """Extract a numeric array from callable output (supports ndarray, scalar, duck-typed Tensor, tuple/dict)."""
    flat, shp, dt_str, is_c, is_num, _, _, _ = _to_flat_numeric_checked(out)
    return flat, shp, dt_str, is_c, is_num


def probe_empirical_math_properties(
    fn: Callable[[np.ndarray], Any],
    sample_inputs: np.ndarray,
    *,
    sample_input_b: Optional[np.ndarray] = None,
    batched: bool = False,
    state_checksum_fn: Optional[Callable[[], str]] = None,
    seed: int = 0,
    perturbation_rel_eps: float = 1e-3,
) -> Dict[str, Any]:
    """Empirically characterize any callable's mathematical behavior on real inputs (strictly read-only).

    `batched`:
      - `False` (default): `sample_inputs` is passed as-is as a single input `x1` (never strips axis 0).
      - `True`: preserves leading batch axis (`x1 = sample_inputs[:1]`, `x2 = sample_inputs[1:2]` if `B >= 2`).

    Measures:
      - Determinism (`max|f(x) - f(x)|`) and input immutability (`dS == 0`)
      - Optional state-checksum invariance (`sd == 0`)
      - Output shape, dtype, complexness, finiteness across all probes
      - Affine midpoint residual `||f(0.5*(x1+x2)) - 0.5*(f(x1)+f(x2))|| / scale`
        (exact `0.0` for linear & affine maps, `> 0` for genuine nonlinearities)
      - Scale homogeneity residual `||f(2*x1) - 2*f(x1)|| / scale` (guarded when `||x1|| == 0`)
      - Scale invariance residual `||f(2*x1) - f(x1)|| / scale` (guarded when `||x1|| == 0`)
      - Local directional gain `||f(x1 + eps*u) - f(x1)|| / eps` and relative sensitivity
      - Runtime-captured `tap()` names & shapes (if callable emits passive `bugscope.tap()` calls)
    """
    pert_eps_f = float(perturbation_rel_eps)
    if not math.isfinite(pert_eps_f) or pert_eps_f < 0.0:
        raise ValueError(f"perturbation_rel_eps must be finite and >= 0.0, got {perturbation_rel_eps!r}")

    raw = np.asarray(sample_inputs)
    if raw.size == 0:
        raise ValueError("sample_inputs must be non-empty")

    if batched:
        if raw.ndim < 1 or raw.shape[0] < 1:
            raise ValueError(f"Batched sample_inputs must have B >= 1, got shape {raw.shape}")
        x1_raw = raw[:1]
        if sample_input_b is not None:
            b_arr = np.asarray(sample_input_b)
            x2_raw = b_arr[:1] if (b_arr.ndim == raw.ndim and b_arr.shape[0] >= 1) else b_arr
        elif raw.shape[0] >= 2:
            # Scan batch for a row distinct from x1_raw; fall back to synthetic x2_f if all rows are identical!
            x2_raw = None
            for k in range(1, raw.shape[0]):
                cand_row = raw[k : k + 1]
                if not np.array_equal(cand_row, x1_raw):
                    x2_raw = cand_row
                    break
        else:
            x2_raw = None
    else:
        x1_raw = raw
        x2_raw = np.asarray(sample_input_b) if sample_input_b is not None else None

    if x2_raw is not None and x2_raw.shape != x1_raw.shape:
        raise ValueError(f"sample_input_b shape {x2_raw.shape} does not match sample_inputs shape {x1_raw.shape}")
    if x2_raw is not None and np.iscomplexobj(x2_raw) and not np.iscomplexobj(x1_raw):
        raise ValueError("sample_input_b cannot be complex when sample_inputs is real")

    def _is_finite_arr(arr: np.ndarray) -> bool:
        if not (np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_)):
            return False
        return bool(np.all(np.isfinite(arr.real)) and np.all(np.isfinite(arr.imag)))

    def _run_checked(
        x_in: np.ndarray, capture_taps: bool = False, keep_raw: bool = False,
    ) -> Tuple[np.ndarray, Tuple[int, ...], str, bool, bool, bool, bool, bool, Optional[Dict[str, Any]], Optional[np.ndarray]]:
        # Hash the EXACT writable buffer passed into fn so in-place input mutations are detected!
        x_arg = np.array(x_in, copy=True, order="C")
        sha0 = array_sha256(x_arg)
        st0 = state_checksum_fn() if state_checksum_fn is not None else ""
        tap_sum: Optional[Dict[str, Any]] = None
        if capture_taps:
            with TapRecorder(store_values=False) as rec:
                out = fn(x_arg)
            tap_sum = rec.summary()
        else:
            out = fn(x_arg)
        sha1 = array_sha256(x_arg)
        st1 = state_checksum_fn() if state_checksum_fn is not None else ""
        flat, shp, dt, is_c, is_num, raw_fin, ext_loss, raw_cp = _to_flat_numeric_checked(out, keep_raw=keep_raw)
        ro_ok = (sha0 == sha1) and (st0 == st1)
        return flat, shp, dt, is_c, is_num, raw_fin, ext_loss, ro_ok, tap_sum, raw_cp

    y1_a, out_shape, out_dtype, out_complex, out_numeric, raw_fin_1a, ext_loss_1a, ro_1, tap_summary, raw_1a = _run_checked(x1_raw, capture_taps=True, keep_raw=True)
    y1_b, out_shape_b, _, _, out_numeric_b, raw_fin_1b, ext_loss_1b, ro_2, _, raw_1b = _run_checked(x1_raw, capture_taps=False, keep_raw=True)

    same_base_shape = (out_shape == out_shape_b) and (y1_a.shape == y1_b.shape)
    base_raw_finite = bool(out_numeric and out_numeric_b and raw_fin_1a and raw_fin_1b)
    base_ext_loss = bool(ext_loss_1a or ext_loss_1b)
    raw_exact_eq = bool(
        same_base_shape
        and base_raw_finite
        and raw_1a is not None
        and raw_1b is not None
        and raw_1a.dtype == raw_1b.dtype
        and np.array_equal(raw_1a, raw_1b)
    )
    base_f64_finite = bool(base_raw_finite and not base_ext_loss and _is_finite_arr(y1_a) and _is_finite_arr(y1_b))
    is_discrete_out = bool(
        raw_1a is not None
        and raw_1b is not None
        and (raw_1a.dtype.kind in ("i", "u", "b") or raw_1b.dtype.kind in ("i", "u", "b"))
    )
    is_ext_float_out = bool(
        (not is_discrete_out)
        and raw_1a is not None
        and raw_1b is not None
        and (
            raw_1a.dtype.type in (np.longdouble, np.clongdouble)
            or raw_1b.dtype.type in (np.longdouble, np.clongdouble)
        )
    )
    ext_rel_within_tol = False
    det_rel_uf_pos = False
    if raw_exact_eq:
        det_diff = 0.0
        det_rel_diff = 0.0
    elif same_base_shape and y1_a.size > 0 and base_raw_finite and is_ext_float_out:
        # Compute native extended-precision difference (including mixed longdouble/float64) so bits 54..64 are never masked!
        ext_dt = np.clongdouble if (np.iscomplexobj(raw_1a) or np.iscomplexobj(raw_1b)) else np.longdouble
        r1 = raw_1a.astype(ext_dt, copy=False).ravel()
        r2 = raw_1b.astype(ext_dt, copy=False).ravel()
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            if np.iscomplexobj(r1):
                pk1 = np.max(np.maximum(np.abs(r1.real), np.abs(r1.imag)))
                pk2 = np.max(np.maximum(np.abs(r2.real), np.abs(r2.imag)))
            else:
                pk1 = np.max(np.abs(r1))
                pk2 = np.max(np.abs(r2))
            pk_ld = np.maximum(pk1, pk2)
            diff_ld = r1 - r2
            diff_ld_fin = bool(
                np.all(np.isfinite(diff_ld.real))
                and (not np.iscomplexobj(diff_ld) or np.all(np.isfinite(diff_ld.imag)))
            )
            if diff_ld_fin:
                if np.iscomplexobj(diff_ld):
                    pk_diff = np.maximum(np.max(np.abs(diff_ld.real)), np.max(np.abs(diff_ld.imag)))
                else:
                    pk_diff = np.max(np.abs(diff_ld))
                if pk_diff == 0:
                    det_diff = 0.0
                else:
                    max_abs_ld = np.max(np.abs(diff_ld))
                    d_f64 = float(max_abs_ld)
                    det_diff = d_f64 if (math.isfinite(d_f64) and d_f64 > 0.0) else float("nan")
            else:
                pk_diff = np.longdouble(np.inf)
                det_diff = float("nan")
            if pk_ld == 0:
                det_rel_diff = 0.0
                ext_rel_within_tol = True
            elif diff_ld_fin and pk_diff == 0:
                det_rel_diff = 0.0
                ext_rel_within_tol = True
            elif np.isfinite(pk_ld):
                # Componentwise scaling avoids complex-by-subnormal-real division overflow in clongdouble!
                s1 = _scale_array(r1, pk_ld)
                s2 = _scale_array(r2, pk_ld)
                if np.iscomplexobj(s1):
                    n_s1 = np.sqrt(np.sum(s1.real * s1.real + s1.imag * s1.imag))
                    n_s2 = np.sqrt(np.sum(s2.real * s2.real + s2.imag * s2.imag))
                else:
                    n_s1 = np.sqrt(np.sum(s1 * s1))
                    n_s2 = np.sqrt(np.sum(s2 * s2))
                den_ld = np.maximum(n_s1, n_s2)
                if diff_ld_fin and pk_diff > 0 and np.isfinite(pk_diff):
                    # Rescale diff_ld componentwise by its own peak pk_diff before squaring!
                    diff_u = _scale_array(diff_ld, pk_diff)
                    if np.iscomplexobj(diff_u):
                        n_diff_u = np.sqrt(np.sum(diff_u.real * diff_u.real + diff_u.imag * diff_u.imag))
                    else:
                        n_diff_u = np.sqrt(np.sum(diff_u * diff_u))
                    if den_ld > 0 and np.isfinite(n_diff_u) and np.isfinite(den_ld):
                        pk_ratio = pk_diff / pk_ld
                        rel_ld = pk_ratio * (n_diff_u / den_ld)
                        if pk_ratio == 0 or rel_ld == 0:
                            # Strictly positive diff that underflows even longdouble relative ratio (<< 1e-12):
                            # within 1e-12 tolerance, but NEVER misreport positive rel_diff as 0.0!
                            ext_rel_within_tol = True
                            det_rel_diff = float("nan")
                        elif np.isfinite(rel_ld):
                            ext_rel_within_tol = bool(rel_ld <= np.longdouble(1e-12))
                            r_f64 = float(rel_ld)
                            det_rel_diff = r_f64 if (math.isfinite(r_f64) and r_f64 > 0.0) else float("nan")
                        else:
                            det_rel_diff = float("nan")
                    else:
                        det_rel_diff = float("nan")
                else:
                    # diff_ld overflowed longdouble (e.g. +LDBL_MAX vs -LDBL_MAX): subtract scaled arrays & rescale sd!
                    sd = s1 - s2
                    if np.iscomplexobj(sd):
                        pk_sd = np.maximum(np.max(np.abs(sd.real)), np.max(np.abs(sd.imag)))
                        if pk_sd > 0 and np.isfinite(pk_sd):
                            sd_u = _scale_array(sd, pk_sd)
                            n_sd = pk_sd * np.sqrt(np.sum(sd_u.real * sd_u.real + sd_u.imag * sd_u.imag))
                        else:
                            n_sd = pk_sd
                    else:
                        pk_sd = np.max(np.abs(sd))
                        if pk_sd > 0 and np.isfinite(pk_sd):
                            sd_u = _scale_array(sd, pk_sd)
                            n_sd = pk_sd * np.sqrt(np.sum(sd_u * sd_u))
                        else:
                            n_sd = pk_sd
                    if den_ld > 0 and np.isfinite(n_sd) and np.isfinite(den_ld):
                        rel_ld = n_sd / den_ld
                        ext_rel_within_tol = bool(rel_ld <= np.longdouble(1e-12))
                        if rel_ld == 0:
                            det_rel_diff = 0.0
                        else:
                            r_f64 = float(rel_ld)
                            det_rel_diff = r_f64 if (math.isfinite(r_f64) and r_f64 > 0.0) else float("nan")
                    else:
                        det_rel_diff = float("nan")
            else:
                det_rel_diff = float("nan")
    elif same_base_shape and y1_a.size > 0 and base_f64_finite:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            det_diff = float(np.max(np.abs(y1_a - y1_b)))
            det_rel_diff, det_rel_uf_pos = _safe_rel_diff_norm_with_status(y1_a, y1_b, denom_floor=0.0)
    elif same_base_shape and y1_a.size == 0 and base_f64_finite:
        det_diff = 0.0
        det_rel_diff = 0.0
    else:
        det_diff = float("nan")
        det_rel_diff = float("nan")
    # Scale-invariant determinism check: discrete outputs require exact equality (never float 1e-12 tolerance)!
    if is_discrete_out:
        is_det = raw_exact_eq
    elif is_ext_float_out:
        is_det = bool(raw_exact_eq or (same_base_shape and base_raw_finite and (y1_a.size == 0 or ext_rel_within_tol)))
    else:
        is_det = bool(
            raw_exact_eq
            or (
                same_base_shape
                and base_f64_finite
                and (y1_a.size == 0 or det_rel_uf_pos or (math.isfinite(det_rel_diff) and det_rel_diff <= 1e-12))
            )
        )

    res: Dict[str, Any] = {
        "input_shape": [int(d) for d in x1_raw.shape],
        "input_dtype": str(x1_raw.dtype),
        "input_is_complex": bool(np.iscomplexobj(x1_raw)),
        "batched": bool(batched),
        "output_shape": list(out_shape),
        "output_dtype": out_dtype,
        "output_is_complex": out_complex,
        "output_is_numeric": bool(out_numeric),
        "output_all_finite": base_raw_finite,
        "read_only_ok": bool(ro_1 and ro_2),
        "determinism_max_abs_diff": det_diff,
        "determinism_rel_diff": det_rel_diff,
        "is_deterministic": is_det,
        "runtime_taps": tap_summary if tap_summary is not None else {"num_records": 0, "tap_names": [], "records": []},
    }

    is_cont = bool(np.issubdtype(x1_raw.dtype, np.floating) or np.issubdtype(x1_raw.dtype, np.complexfloating))
    if not out_numeric:
        res["continuous_probes_status"] = "skipped_non_numeric_output"
        return strip_private_keys(res)
    in_finite = bool(is_cont and _is_finite_arr(x1_raw) and (x2_raw is None or _is_finite_arr(x2_raw)))
    if not in_finite:
        res["continuous_probes_status"] = "skipped_discrete_or_nonfinite_input"
        return strip_private_keys(res)
    if not base_raw_finite:
        res["continuous_probes_status"] = "skipped_nonfinite_output"
        return strip_private_keys(res)
    if base_ext_loss:
        res["continuous_probes_status"] = "skipped_extended_precision_loss"
        return strip_private_keys(res)

    # Domain-separate internal RNG so caller inputs generated with default_rng(seed) never collide with x2_f!
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), 0x5E75C09E]))
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        x1_f = np.asarray(x1_raw, dtype=np.complex128 if np.iscomplexobj(x1_raw) else np.float64)
    if not _is_finite_arr(x1_f):
        res["continuous_probes_status"] = "skipped_discrete_or_nonfinite_input"
        return strip_private_keys(res)
    if _has_extended_precision_loss(x1_raw, x1_f):
        res["continuous_probes_status"] = "skipped_extended_precision_loss"
        return strip_private_keys(res)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        pk_x1 = _component_peak(x1_f)
        n_x1, _, _ = _safe_l2_and_rms(x1_f)
    n_x1_ok = math.isfinite(n_x1)
    in_eps = float(np.finfo(x1_raw.dtype).eps) if (np.issubdtype(x1_raw.dtype, np.floating) or np.issubdtype(x1_raw.dtype, np.complexfloating)) else 0.0
    out_eps = 0.0
    if out_dtype == "bfloat16":
        out_eps = float(2.0 ** -7)
    else:
        try:
            dt_out = np.dtype(out_dtype)
            if np.issubdtype(dt_out, np.floating) or np.issubdtype(dt_out, np.complexfloating):
                out_eps = float(np.finfo(dt_out).eps)
        except (TypeError, ValueError):
            out_eps = 0.0
    finfo_eps = max(in_eps, out_eps)
    emp_tol = max(1e-5, 4.0 * finfo_eps)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        raw_finfo = np.finfo(x1_raw.dtype)
        f64_finfo = np.finfo(np.float64)
        dtype_max = float(min(raw_finfo.max, f64_finfo.max))
        dtype_tiny = float(max(raw_finfo.tiny, f64_finfo.tiny))

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        if x2_raw is None:
            def _draw_synthetic_x2(scale_override: Optional[float] = None, *, peak_scale: bool = False) -> np.ndarray:
                if np.iscomplexobj(x1_f):
                    n_re = rng.standard_normal(x1_f.shape)
                    n_im = rng.standard_normal(x1_f.shape)
                    if peak_scale:
                        if x1_f.size == 1:
                            # Keep both Re & Im O(1) with distinct magnitudes so 1-element probes stay off |Re| == |Im|!
                            s_re = 1.0 if float(n_re.ravel()[0]) >= 0.0 else -1.0
                            s_im = 1.0 if float(n_im.ravel()[0]) >= 0.0 else -1.0
                            u_mag = float(rng.uniform(0.35, 0.85))
                            swap_axes = bool(rng.integers(0, 2))
                            noise_unit = np.empty(x1_f.shape, dtype=np.complex128)
                            noise_unit.real = s_re * (u_mag if swap_axes else 1.0)
                            noise_unit.imag = s_im * (1.0 if swap_axes else u_mag)
                        else:
                            # Independently peak-normalize Re and Im so neither complex axis can ever vanish!
                            pk_re = _component_peak(np.asarray(n_re, dtype=np.float64))
                            pk_im = _component_peak(np.asarray(n_im, dtype=np.float64))
                            noise_unit = np.empty(x1_f.shape, dtype=np.complex128)
                            noise_unit.real = _scale_array(np.asarray(n_re, dtype=np.float64), max(pk_re, 1e-12))
                            noise_unit.imag = _scale_array(np.asarray(n_im, dtype=np.float64), max(pk_im, 1e-12))
                    else:
                        noise = n_re + 1j * n_im
                        n_noise, _, _ = _safe_l2_and_rms(noise)
                        noise_unit = _scale_array(noise, max(n_noise, 1e-12))
                else:
                    noise = rng.standard_normal(x1_f.shape)
                    if peak_scale:
                        pk_noise = _component_peak(np.asarray(noise, dtype=np.float64))
                        noise_unit = _scale_array(np.asarray(noise, dtype=np.float64), max(pk_noise, 1e-12))
                    else:
                        n_noise, _, _ = _safe_l2_and_rms(noise)
                        noise_unit = _scale_array(noise, max(n_noise, 1e-12))
                # Scale-match x2 to x1 when x1 is non-zero (avoids 1e6x scale mismatch hiding ReLU/abs kinks!)
                if scale_override is not None:
                    raw_scale = float(scale_override)
                else:
                    raw_scale = n_x1 if (n_x1_ok and n_x1 > 0.0) else (pk_x1 if pk_x1 > 0.0 else 1.0)
                x2_scale = min(raw_scale, dtype_max)
                x2_cand = (noise_unit * x2_scale).astype(x1_raw.dtype)
                if scale_override is None and pk_x1 > 0.0 and _is_finite_arr(x2_cand) and _component_peak(np.asarray(x2_cand, dtype=x1_f.dtype)) == 0.0:
                    x2_cand = (-x1_f).astype(x1_raw.dtype)
                # Ensure synthetic x2 crosses at least one coordinate sign when x1 != 0 (real & complex ReLU/abs kinks!)
                if scale_override is None and pk_x1 > 0.0 and _is_finite_arr(x2_cand):
                    if np.iscomplexobj(x1_f):
                        re1, im1 = x1_f.real, x1_f.imag
                        re2 = np.array(x2_cand.real, copy=True)
                        im2 = np.array(x2_cand.imag, copy=True)
                        nz_re = re1 != 0.0
                        if bool(np.any(nz_re)) and bool(np.all(np.sign(re1[nz_re]) == np.sign(re2[nz_re]))):
                            re2 = -re2
                        nz_im = im1 != 0.0
                        if bool(np.any(nz_im)) and bool(np.all(np.sign(im1[nz_im]) == np.sign(im2[nz_im]))):
                            im2 = -im2
                        x2_out = np.empty_like(x2_cand)
                        x2_out.real = re2
                        x2_out.imag = im2
                        x2_cand = x2_out
                    else:
                        nz = x1_f != 0.0
                        if bool(np.any(nz)) and bool(np.all(np.sign(x1_f[nz]) == np.sign(x2_cand[nz]))):
                            x2_cand = (-x2_cand).astype(x1_raw.dtype)
                return x2_cand

            if x1_f.size == 1 and pk_x1 > 0.0 and pk_x1 >= 4.0 * dtype_tiny:
                # Asymmetric opposite-sign scalar probe catches both even (x^2) and odd (sin/x^3) maps;
                # distinct real/imag factors (-0.37, -0.61) break collinearity in C (e.g. (Re-Im)^2 on [1+1j])!
                if np.iscomplexobj(x1_f):
                    x2_f = np.empty(x1_f.shape, dtype=x1_raw.dtype)
                    x2_f.real = (-0.37 * x1_f.real).astype(x2_f.real.dtype)
                    x2_f.imag = (-0.61 * x1_f.imag).astype(x2_f.imag.dtype)
                else:
                    x2_f = (-0.37 * x1_f).astype(x1_raw.dtype)
            else:
                # Cap by finfo(x1_raw.dtype).max so float16/float32 inputs with L2 > dtype_max stay finite!
                x2_f = _draw_synthetic_x2()
                x2_rd, x2_rd_uf = (
                    _safe_rel_diff_norm_with_status(x1_f, np.asarray(x2_f, dtype=x1_f.dtype), denom_floor=0.0)
                    if _is_finite_arr(x2_f)
                    else (float("nan"), False)
                )
                x2_near_x1 = bool(
                    np.array_equal(x2_f, x1_raw)
                    or (
                        _is_finite_arr(x2_f)
                        and (x2_rd_uf or (math.isfinite(x2_rd) and x2_rd <= 4.0 * emp_tol))
                    )
                )
                if x2_near_x1:
                    x2_f = (-0.37 * x1_f).astype(x1_raw.dtype)
                    if (not _is_finite_arr(x2_f)) or np.array_equal(x2_f, x1_raw):
                        x2_f = _draw_synthetic_x2()
        else:
            x2_f = np.asarray(x2_raw, dtype=x1_raw.dtype)

        x2_ok = _is_finite_arr(x2_f)
        if x2_ok:
            x2_f64 = np.asarray(x2_f, dtype=x1_f.dtype)
            x2_ext_loss = _has_extended_precision_loss(x2_f, x2_f64) or (
                x2_raw is not None and _has_extended_precision_loss(x2_raw, x2_f64)
            )
            if (not _is_finite_arr(x2_f64)) or x2_ext_loss:
                x2_ok = False
        def _check_midpoint_ok(xa_f: np.ndarray, xb_f64: np.ndarray, xb_raw: np.ndarray, xm_raw: np.ndarray) -> bool:
            if not (_is_finite_arr(xm_raw) and not np.array_equal(xb_raw, xa_f.astype(x1_raw.dtype))):
                return False
            xm_f = np.asarray(xm_raw, dtype=x1_f.dtype)
            d1 = xm_f - xa_f
            d2 = xb_f64 - xm_f
            pk_d = float(np.maximum(_component_peak(d1), _component_peak(d2)))
            if not (pk_d > 0.0 and math.isfinite(pk_d) and _is_finite_arr(d1) and _is_finite_arr(d2)):
                return False
            sd1 = _scale_array(d1, pk_d)
            sd2 = _scale_array(d2, pk_d)
            d12_s, _, _ = _safe_l2_and_rms(sd1 + sd2)
            if not (math.isfinite(d12_s) and d12_s > 0.0):
                return False
            sym_err = _safe_diff_l2_norm(sd1, sd2) / (2.0 * d12_s)
            return bool(math.isfinite(sym_err) and sym_err <= 0.25 * emp_tol)

        if x2_ok:
            x_mid = _safe_midpoint(x1_f, x2_f64).astype(x1_raw.dtype)
            x_mid_ok = _check_midpoint_ok(x1_f, x2_f64, x2_f, x_mid)
            # If synthetic x2_f failed midpoint symmetry (e.g. subnormal rounding), retry exact opposite -x1_f (x_mid == 0)!
            if (not x_mid_ok) and x2_raw is None and pk_x1 > 0.0:
                x2_neg = (-x1_f).astype(x1_raw.dtype)
                if _is_finite_arr(x2_neg):
                    x2_neg_f64 = np.asarray(x2_neg, dtype=x1_f.dtype)
                    xm_neg = _safe_midpoint(x1_f, x2_neg_f64).astype(x1_raw.dtype)
                    if _is_finite_arr(x2_neg_f64) and not _has_extended_precision_loss(x2_neg, x2_neg_f64) and _check_midpoint_ok(x1_f, x2_neg_f64, x2_neg, xm_neg):
                        x2_f = x2_neg
                        x2_f64 = x2_neg_f64
                        x_mid = xm_neg
                        x_mid_ok = True
            y2, out_shape_2, _, _, num_2, raw_fin_2, ext_loss_2, ro_3, _, _ = _run_checked(x2_f)
            if x_mid_ok:
                y_mid, out_shape_mid, _, _, num_mid, raw_fin_mid, ext_loss_mid, ro_4, _, _ = _run_checked(x_mid)
            else:
                y_mid, out_shape_mid, num_mid, raw_fin_mid, ext_loss_mid, ro_4 = np.zeros(0, dtype=np.float64), (), False, True, False, True
        else:
            x_mid_ok = False
            y2, out_shape_2, num_2, raw_fin_2, ext_loss_2, ro_3 = np.zeros(0, dtype=np.float64), (), False, True, False, True
            y_mid, out_shape_mid, num_mid, raw_fin_mid, ext_loss_mid, ro_4 = np.zeros(0, dtype=np.float64), (), False, True, False, True

        scale_c = 2.0
        x_scaled = (scale_c * x1_f).astype(x1_raw.dtype)
        x_scaled_ok = _is_finite_arr(x_scaled)
        if x_scaled_ok:
            y_scaled, out_shape_sc, _, _, num_sc, raw_fin_sc, ext_loss_sc, ro_5, _, _ = _run_checked(x_scaled)
        else:
            y_scaled, out_shape_sc, num_sc, raw_fin_sc, ext_loss_sc, ro_5 = np.zeros(0, dtype=np.float64), (), False, True, False, True

        # Local directional perturbation gain using exact factored ||dx||_2 = pk_dx * sdx_n!
        if np.iscomplexobj(x1_f):
            u_dir = rng.standard_normal(x1_f.shape) + 1j * rng.standard_normal(x1_f.shape)
        else:
            u_dir = rng.standard_normal(x1_f.shape)
        u_nrm, _, _ = _safe_l2_and_rms(u_dir)
        u_unit = _scale_array(u_dir, max(u_nrm, 1e-12))
        ref_scale = n_x1 if (n_x1_ok and n_x1 > 0.0) else (pk_x1 if pk_x1 > 0.0 else 1.0)
        eps_nom = pert_eps_f * ref_scale
        step = eps_nom * u_unit
        x_pert_pos = (x1_f + step).astype(x1_raw.dtype)
        if _is_finite_arr(x_pert_pos):
            x_pert = x_pert_pos
        else:
            x_pert_neg = (x1_f - step).astype(x1_raw.dtype)
            if _is_finite_arr(x_pert_neg):
                x_pert = x_pert_neg
            else:
                if np.iscomplexobj(x_pert_pos):
                    re_p = np.where(np.isfinite(x_pert_pos.real), x_pert_pos.real, x_pert_neg.real)
                    im_p = np.where(np.isfinite(x_pert_pos.imag), x_pert_pos.imag, x_pert_neg.imag)
                    x_pert = np.empty(x_pert_pos.shape, dtype=x1_raw.dtype)
                    x_pert.real = re_p
                    x_pert.imag = im_p
                else:
                    x_pert = np.where(np.isfinite(x_pert_pos), x_pert_pos, x_pert_neg)
        x_pert_ok = _is_finite_arr(x_pert)
        if x_pert_ok:
            pk_dx, sdx_n = _factored_diff_l2(x1_f, x_pert.astype(x1_f.dtype))
            prod_eps = float(pk_dx * sdx_n) if (math.isfinite(pk_dx) and math.isfinite(sdx_n)) else float("nan")
            actual_eps = prod_eps if math.isfinite(prod_eps) else float("nan")
        else:
            pk_dx, sdx_n, actual_eps = float("nan"), float("nan"), float("nan")
        dx_valid = bool(x_pert_ok and math.isfinite(pk_dx) and math.isfinite(sdx_n))
        if dx_valid:
            y_pert, out_shape_pt, _, _, num_pt, raw_fin_pt, ext_loss_pt, ro_6, _, _ = _run_checked(x_pert)
        else:
            y_pert, out_shape_pt, num_pt, raw_fin_pt, ext_loss_pt, ro_6 = np.zeros(0, dtype=np.float64), (), False, True, False, True

    all_probes_finite = bool(
        base_raw_finite
        and (not x2_ok or (num_2 and raw_fin_2))
        and (not x_mid_ok or (num_mid and raw_fin_mid))
        and (not x_scaled_ok or (num_sc and raw_fin_sc))
        and (not dx_valid or (num_pt and raw_fin_pt))
    )
    same_shape_2 = (out_shape_2 == out_shape) and (y2.shape == y1_a.shape)
    same_shape_mid = (out_shape_mid == out_shape) and (y_mid.shape == y1_a.shape)
    same_shape_sc = (out_shape_sc == out_shape) and (y_scaled.shape == y1_a.shape)
    same_shape_pt = (out_shape_pt == out_shape) and (y_pert.shape == y1_a.shape)
    shapes_consistent = bool(
        same_base_shape
        and (not x2_ok or same_shape_2)
        and (not x_mid_ok or same_shape_mid)
        and (not x_scaled_ok or same_shape_sc)
        and (not dx_valid or same_shape_pt)
    )

    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        def _affine_midpoint_rel_residual(ya: np.ndarray, yb: np.ndarray, ym: np.ndarray) -> Tuple[float, bool]:
            pk = float(np.maximum(np.maximum(_component_peak(ya), _component_peak(yb)), _component_peak(ym)))
            if pk == 0.0:
                return 0.0, False
            if not math.isfinite(pk):
                return float("nan"), False
            sy1 = _scale_array(ya, pk)
            sy2 = _scale_array(yb, pk)
            sym = _scale_array(ym, pk)
            n1, _, _ = _safe_l2_and_rms(sy1)
            n2, _, _ = _safe_l2_and_rms(sy2)
            nm, _, _ = _safe_l2_and_rms(sym)
            if pk > 1.0:
                # Unscaled difference first prevents wide-dynamic-range components (< 2.47e-324 * pk) from
                # underflowing to 0.0 during pre-scaling; falls back to pk-scaled only if d_raw overflows!
                d_raw = ym - _safe_midpoint(ya, yb)
                if _is_finite_arr(d_raw):
                    pk_d = _component_peak(d_raw)
                    if pk_d == 0.0:
                        return 0.0, False
                    if not math.isfinite(pk_d):
                        return float("nan"), False
                    denom_s = max(n1, n2, nm)
                    if not (math.isfinite(denom_s) and denom_s > 0.0):
                        return float("nan"), False
                    n_du, _, _ = _safe_l2_and_rms(_scale_array(d_raw, pk_d))
                    rel = _safe_factored_ratio(pk_d, n_du, pk, denom_s, False)
                    if rel == 0.0:
                        return float("nan"), True
                    return float(rel), False
            # Denominator max(||y1||, ||y2||, ||y_mid||) prevents cancellation explosion when y1 ≈ -y2!
            return _safe_rel_diff_norm_with_status(sym, _safe_midpoint(sy1, sy2), denom_floor=max(n1, n2))

        def _scale_homogeneity_rel_residual(y_sc: np.ndarray, ya: np.ndarray, c_val: float) -> Tuple[float, bool]:
            pk = float(np.maximum(_component_peak(y_sc), _component_peak(ya)))
            if pk == 0.0:
                return 0.0, False
            if not math.isfinite(pk):
                return float("nan"), False
            sy_sc = _scale_array(y_sc, pk)
            sy1_h = _scale_array(ya, pk)
            if pk > 1.0:
                # Multiply by >= 1.0 so tiny/subnormal components cannot underflow before subtraction;
                # falls back to pk-scaled only when scaling/subtraction overflows at DBL_MAX!
                n_sc, _, _ = _safe_l2_and_rms(sy_sc)
                n_y1, _, _ = _safe_l2_and_rms(sy1_h)
                if c_val >= 1.0:
                    scaled_ref = c_val * ya
                    d_raw = y_sc - scaled_ref
                    denom_s = max(n_sc, c_val * n_y1)
                else:
                    inv_c = 1.0 / c_val
                    scaled_ref = inv_c * y_sc
                    d_raw = scaled_ref - ya
                    denom_s = max(inv_c * n_sc, n_y1)
                if _is_finite_arr(scaled_ref) and _is_finite_arr(d_raw):
                    pk_d = _component_peak(d_raw)
                    if pk_d == 0.0:
                        return 0.0, False
                    if not math.isfinite(pk_d):
                        return float("nan"), False
                    if not (math.isfinite(denom_s) and denom_s > 0.0):
                        return float("nan"), False
                    n_du, _, _ = _safe_l2_and_rms(_scale_array(d_raw, pk_d))
                    rel = _safe_factored_ratio(pk_d, n_du, pk, denom_s, False)
                    if rel == 0.0:
                        return float("nan"), True
                    return float(rel), False
            return _safe_rel_diff_norm_with_status(_scale_array(sy_sc, c_val), sy1_h, denom_floor=0.0)

        if (
            x2_ok and x_mid_ok and num_2 and num_mid
            and not ext_loss_2 and not ext_loss_mid
            and _is_finite_arr(y2) and _is_finite_arr(y_mid)
            and same_shape_2 and same_shape_mid
        ):
            affine_res, aff_uf_pos = _affine_midpoint_rel_residual(y1_a, y2, y_mid)
            is_aff: Optional[bool] = True if aff_uf_pos else (bool(affine_res <= emp_tol) if math.isfinite(affine_res) else None)
        else:
            affine_res = float("nan")
            aff_uf_pos = False
            is_aff = None

        # Zero, subnormal, near-zero normal inputs (pk_x1 < 1.0), and axis-aligned/imbalanced complex inputs
        # (Re(x1) or Im(x1) small/zero) can mask positively homogeneous kinks (relu/abs on a zero axis),
        # bias-dominated nonlinearities (relu+1, abs+1, z^2+1), and smooth Taylor-linear regimes (sin).
        # Probe an asymmetric sign-crossing peak-balanced pair (x2_u, -0.37*x2_u) and NEVER overwrite
        # indeterminate is_aff=None with True!
        ro_7 = True
        ro_8 = True
        ro_9 = True
        complex_axis_imbalanced = bool(
            np.iscomplexobj(x1_f)
            and (
                _component_peak(x1_f.real) < 0.1 * max(pk_x1, 1.0)
                or _component_peak(x1_f.imag) < 0.1 * max(pk_x1, 1.0)
            )
        )
        if x2_raw is None and x1_f.size > 0 and (pk_x1 < 1.0 or complex_axis_imbalanced) and (is_aff is True or is_aff is None):
            def _run_fallback_pair(scale_val: float) -> Tuple[bool, float, bool, bool, bool, bool]:
                nonlocal all_probes_finite, shapes_consistent
                x2_u = _draw_synthetic_x2(scale_override=scale_val, peak_scale=True)
                if not _is_finite_arr(x2_u):
                    return False, float("nan"), False, True, True, True
                x2_u_f64 = np.asarray(x2_u, dtype=x1_f.dtype)
                if np.iscomplexobj(x2_u_f64):
                    # Distinct asymmetric real/imag multipliers break collinearity in C on 1-element fallback probes!
                    x2_v = np.empty(x2_u_f64.shape, dtype=x1_raw.dtype)
                    x2_v.real = (-0.37 * x2_u_f64.real).astype(x2_v.real.dtype)
                    x2_v.imag = (-0.61 * x2_u_f64.imag).astype(x2_v.imag.dtype)
                else:
                    x2_v = (-0.37 * x2_u_f64).astype(x1_raw.dtype)
                if not (_is_finite_arr(x2_u_f64) and not _has_extended_precision_loss(x2_u, x2_u_f64) and _is_finite_arr(x2_v)):
                    return False, float("nan"), False, True, True, True
                x2_v_f64 = np.asarray(x2_v, dtype=x1_f.dtype)
                xm_u = _safe_midpoint(x2_u_f64, x2_v_f64).astype(x1_raw.dtype)
                if not (_is_finite_arr(x2_v_f64) and not _has_extended_precision_loss(x2_v, x2_v_f64) and _check_midpoint_ok(x2_u_f64, x2_v_f64, x2_v, xm_u)):
                    return False, float("nan"), False, True, True, True
                y2_u, shp_2u, _, _, num_2u, rf_2u, el_2u, r7, _, _ = _run_checked(x2_u)
                y2_v, shp_2v, _, _, num_2v, rf_2v, el_2v, r8, _, _ = _run_checked(x2_v)
                ym_u, shp_mu, _, _, num_mu, rf_mu, el_mu, r9, _, _ = _run_checked(xm_u)
                all_probes_finite = bool(all_probes_finite and num_2u and rf_2u and num_2v and rf_2v and num_mu and rf_mu)
                shapes_consistent = bool(
                    shapes_consistent
                    and (shp_2u == out_shape and y2_u.shape == y1_a.shape)
                    and (shp_2v == out_shape and y2_v.shape == y1_a.shape)
                    and (shp_mu == out_shape and ym_u.shape == y1_a.shape)
                )
                if not (
                    num_2u and num_2v and num_mu and not el_2u and not el_2v and not el_mu
                    and _is_finite_arr(y2_u) and _is_finite_arr(y2_v) and _is_finite_arr(ym_u)
                    and (shp_2u == out_shape and y2_u.shape == y1_a.shape)
                    and (shp_2v == out_shape and y2_v.shape == y1_a.shape)
                    and (shp_mu == out_shape and ym_u.shape == y1_a.shape)
                ):
                    return False, float("nan"), False, r7, r8, r9
                ar_val, ar_uf_u = _affine_midpoint_rel_residual(y2_u, y2_v, ym_u)
                return bool(math.isfinite(ar_val) or ar_uf_u), ar_val, ar_uf_u, r7, r8, r9

            fb_scale = 0.9 if pk_x1 < 1.0 else min(pk_x1, 0.5 * dtype_max)
            fb_ok, ar_u, ar_uf_u, ro_7, ro_8, ro_9 = _run_fallback_pair(fb_scale)
            # If high-scale balanced complex probe overflowed/failed, retry at moderate unit scale (0.9)!
            if (not fb_ok) and complex_axis_imbalanced and fb_scale > 0.9:
                fb_ok2, ar_u2, ar_uf_u2, r7_2, r8_2, r9_2 = _run_fallback_pair(0.9)
                ro_7 = bool(ro_7 and r7_2)
                ro_8 = bool(ro_8 and r8_2)
                ro_9 = bool(ro_9 and r9_2)
                if fb_ok2:
                    fb_ok = True
                    ar_u = ar_u2
                    ar_uf_u = ar_uf_u2
            if fb_ok:
                if math.isfinite(ar_u) and ar_u > emp_tol:
                    if (not math.isfinite(affine_res)) or ar_u > affine_res:
                        affine_res = ar_u
                        aff_uf_pos = False
                    is_aff = False
                elif is_aff is True:
                    if math.isfinite(ar_u):
                        if aff_uf_pos:
                            if ar_u > 0.0:
                                affine_res = ar_u
                                aff_uf_pos = False
                        elif ar_u > affine_res:
                            affine_res = ar_u
                    elif ar_uf_u and affine_res == 0.0:
                        affine_res = float("nan")
                        aff_uf_pos = True
            elif complex_axis_imbalanced and is_aff is True:
                # Never certify is_aff=True solely from a degenerate 1D complex axis when the balanced probe failed!
                is_aff = None
                affine_res = float("nan")
                aff_uf_pos = False

        if pk_x1 > 0.0 and x_scaled_ok and num_sc and not ext_loss_sc and _is_finite_arr(y_scaled) and same_shape_sc:
            hom_res, hom_uf_pos = _scale_homogeneity_rel_residual(y_scaled, y1_a, scale_c)
            is_hom: Optional[bool] = True if hom_uf_pos else (bool(hom_res <= emp_tol) if math.isfinite(hom_res) else None)
            scale_inv_res, sinv_uf_pos = _safe_rel_diff_norm_with_status(y_scaled, y1_a, denom_floor=0.0)
            is_sinv: Optional[bool] = True if sinv_uf_pos else (bool(scale_inv_res <= emp_tol) if math.isfinite(scale_inv_res) else None)
        else:
            hom_res = float("nan")
            is_hom = None
            scale_inv_res = float("nan")
            is_sinv = None

        if (
            dx_valid and pk_dx > 0.0 and sdx_n > 0.0
            and num_pt and not ext_loss_pt and _is_finite_arr(y_pert) and same_shape_pt
        ):
            # Factored log-space ||dy||_2 / ||dx||_2 eliminates subnormal +41.4%/-29.3% quantization loss AND overflow!
            pk_dy, sdy_n = _factored_diff_l2(y1_a, y_pert)
            pk_y1 = _component_peak(y1_a)
            log_dx = math.log(pk_dx) + math.log(sdx_n)
            if pk_dy == 0.0 or sdy_n == 0.0:
                local_gain = 0.0
                rel_sens = 0.0 if (pk_x1 > 0.0 and pk_y1 > 0.0) else float("nan")
            elif math.isfinite(pk_dy) and math.isfinite(sdy_n) and pk_dy > 0.0 and sdy_n > 0.0:
                log_dy = math.log(pk_dy) + math.log(sdy_n)
                log_lg = log_dy - log_dx
                try:
                    lg_val = float(math.exp(log_lg))
                    local_gain = lg_val if (math.isfinite(lg_val) and lg_val > 0.0) else float("nan")
                except OverflowError:
                    local_gain = float("nan")

                if pk_x1 > 0.0 and pk_y1 > 0.0:
                    sx1_n, _, _ = _safe_l2_and_rms(_scale_array(x1_f, pk_x1))
                    sy1_n, _, _ = _safe_l2_and_rms(_scale_array(y1_a, pk_y1))
                    if sx1_n > 0.0 and sy1_n > 0.0:
                        log_rs = log_dy - math.log(pk_y1) - math.log(sy1_n) - log_dx + math.log(pk_x1) + math.log(sx1_n)
                        try:
                            rs_val = float(math.exp(log_rs))
                            rel_sens = rs_val if (math.isfinite(rs_val) and rs_val > 0.0) else float("nan")
                        except OverflowError:
                            rel_sens = float("nan")
                    else:
                        rel_sens = float("nan")
                else:
                    rel_sens = float("nan")
            else:
                local_gain = float("nan")
                rel_sens = float("nan")
        else:
            local_gain = float("nan")
            rel_sens = float("nan")

    res.update({
        "continuous_probes_status": "ok",
        "output_shape_consistent": shapes_consistent,
        "output_all_finite": all_probes_finite,
        "read_only_ok": bool(ro_1 and ro_2 and ro_3 and ro_4 and ro_5 and ro_6 and ro_7 and ro_8 and ro_9),
        "affine_midpoint_residual": affine_res,
        "is_empirically_affine": is_aff,
        "scale_homogeneity_residual": hom_res,
        "is_empirically_homogeneous": is_hom,
        "scale_invariance_residual": scale_inv_res,
        "is_empirically_scale_invariant": is_sinv,
        "local_perturbation_gain": local_gain,
        "local_relative_sensitivity": rel_sens,
        "actual_perturbation_eps": actual_eps,
    })
    return strip_private_keys(res)


def analyze_architecture(
    target: Any,
    *,
    sample_inputs: Optional[np.ndarray] = None,
    sample_input_b: Optional[np.ndarray] = None,
    batched: Optional[bool] = None,
    callable_fn: Optional[Callable[[np.ndarray], Any]] = None,
    state_checksum_fn: Optional[Callable[[], str]] = None,
    name: Optional[str] = None,
    seed: int = 0,
) -> Dict[str, Any]:
    """Universal architecture & math analysis step: static AST schematic + optional runtime math probing.

    Works on ANY Python model, NumPy/Numba class, adapter, or plain function. If the target
    provides a `.describe_schematic()` method (e.g., `PyTorchEncoderAdapter`, `PyTorchNetworkAdapter`,
    or any custom adapter), both the adapter's schematic AND static AST analysis (when available)
    are reported transparently.
    """
    adapter_schematic: Optional[ComputationalSchematic] = None
    if hasattr(target, "describe_schematic") and callable(target.describe_schematic):
        adapter_schematic = target.describe_schematic()

    mod_attr = getattr(target, "module", None)
    ast_report: Optional[Dict[str, Any]] = None
    for ast_cand in ([mod_attr, target] if mod_attr is not None else [target]):
        try:
            ast_report = analyze_callable_math_and_schematic(ast_cand, name=name)
            break
        except TypeError:
            continue

    primary_schematic = adapter_schematic if adapter_schematic is not None else (
        ast_report["schematic"] if ast_report is not None else None
    )

    runtime_report: Optional[Dict[str, Any]] = None
    if sample_inputs is not None:
        run_fn = callable_fn
        inferred_batched = False
        trace_ro_flags: List[bool] = []
        if run_fn is None:
            if hasattr(target, "trace_batch") and callable(target.trace_batch):
                def _run_trace_batch(x: np.ndarray) -> Any:
                    tr = target.trace_batch(x)
                    trace_ro_flags.append(bool(getattr(tr, "read_only_ok", True)))
                    return tr.output
                run_fn = _run_trace_batch
                inferred_batched = True
            elif hasattr(target, "trace_packet") and callable(target.trace_packet):
                def _run_trace_packet(x: np.ndarray) -> Any:
                    tr = target.trace_packet(x, include_full_scan=False)
                    trace_ro_flags.append(bool(getattr(tr, "read_only_ok", True)))
                    return tr.neuron_activations
                run_fn = _run_trace_packet
                inferred_batched = False
            else:
                run_fn, _ = _resolve_target_callable(target)
                inferred_batched = False
        use_batched = inferred_batched if batched is None else bool(batched)
        chk_fn = state_checksum_fn
        if chk_fn is None and hasattr(target, "state_checksum") and callable(target.state_checksum):
            chk_fn = target.state_checksum
        runtime_report = probe_empirical_math_properties(
            run_fn,
            sample_inputs,
            sample_input_b=sample_input_b,
            batched=use_batched,
            state_checksum_fn=chk_fn,
            seed=seed,
        )
        if trace_ro_flags:
            runtime_report["read_only_ok"] = bool(runtime_report.get("read_only_ok", True) and all(trace_ro_flags))

    return {
        "name": name or (primary_schematic.name if primary_schematic is not None else type(target).__name__),
        "schematic": primary_schematic,
        "schematic_dict": primary_schematic.to_dict() if primary_schematic is not None else None,
        "static_ast_analysis": (
            {k: v for k, v in ast_report.items() if k != "schematic"} if ast_report is not None else None
        ),
        "runtime_math_profile": runtime_report,
    }
