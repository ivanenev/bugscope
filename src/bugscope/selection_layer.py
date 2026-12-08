"""Working-memory occupancy & hypothesis-selection funnel audit instrument for `bugscope`.

WHY THIS MODULE EXISTS
----------------------
Bounded-memory architectures, replay/candidate buffers, beam/hypothesis selectors, and
resource-constrained routing pipelines routinely suffer silent upstream starvation (e.g.
byte-cap eviction dropping 99.9% of candidates before evaluation, TTL expiry, or silent
counter conservation leaks) that scalar end-of-run metrics hide.

This module provides a strictly architecture-independent, read-only diagnostic that audits:
1. **Exact Funnel Attrition & Conservation:** Tracks
   ``generated -> trimmed / evicted_cap / expired_ttl / deferred -> evaluated -> rejected / committed``
   with exact survival fractions, accounting residuals, dominant bottleneck identification, and
   explicit starvation flags.
2. **Bounded Volatile Memory Occupancy:** Tracks unique bytes used vs. byte cap, slot occupancy,
   active candidate counts, cap-saturation fraction, and cap-violation counts over time.
3. **Per-Direction / Per-Group Score Distributions & Observed-vs-Null Separation:** Computes
   exact finite distribution summaries (mean, std, min, p10, median, p90, max, positive fraction)
   and rank-based Mann-Whitney AUROC + Cohen's d separating Observed/Synced vs. Null/Control arms.

DESIGN CONTRACT
---------------
* **Architecture-independent:** ZERO imports of any model or experiment repository.
* **Read-only:** Never mutates caller dicts, lists, or NumPy arrays.
* **Strict-JSON safe (RFC 8259):** Non-finite scalars and undefined ratios are emitted as
  ``None``, never ``NaN`` or ``Infinity``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from bugscope.contracts import sanitize_for_strict_json

__all__ = [
    "CANONICAL_FUNNEL_STAGES",
    "PRE_EVAL_DROP_STAGES",
    "audit_selection_funnel",
]

CANONICAL_FUNNEL_STAGES: Tuple[str, ...] = (
    "generated",
    "trimmed",
    "evicted_cap",
    "expired_ttl",
    "deferred",
    "evaluated",
    "rejected",
    "committed",
)

PRE_EVAL_DROP_STAGES: Tuple[str, ...] = (
    "trimmed",
    "evicted_cap",
    "expired_ttl",
    "deferred",
)


def _finite_or_none(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _require_nonneg_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be a non-negative integer, got {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{label} must be >= 0, got {iv}")
    return iv


def _require_nonneg_float(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{label} must be a finite non-negative number, got {value!r}")
    fv = float(value)
    if not (math.isfinite(fv) and fv >= 0.0):
        raise ValueError(f"{label} must be finite and >= 0, got {value!r}")
    return fv


def _require_unit_thresh(value: Any, label: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{label} must be a finite number in (0, 1], got {value!r}")
    fv = float(value)
    if not (math.isfinite(fv) and 0.0 < fv <= 1.0):
        raise ValueError(f"{label} must be finite in (0, 1], got {value!r}")
    return fv


def _validate_public_key(key: str, where: str) -> str:
    s = str(key)
    if not s or s.startswith("_"):
        raise ValueError(f"{where} key {s!r} must be non-empty and must not start with '_'")
    return s


def _audit_single_funnel(
    counts_in: Mapping[str, Any],
    *,
    starvation_drop_thresh: float,
    label: str,
) -> Dict[str, Any]:
    if not isinstance(counts_in, Mapping):
        raise ValueError(f"{label} must be a mapping of stage counts, got {type(counts_in).__name__}")

    counts: Dict[str, int] = {}
    for stage in CANONICAL_FUNNEL_STAGES:
        raw = counts_in.get(stage, 0)
        counts[stage] = _require_nonneg_int(raw, f"{label}[{stage!r}]")

    extra_stages: Dict[str, int] = {}
    for k, v in counts_in.items():
        ks = _validate_public_key(str(k), label)
        if ks not in counts:
            extra_stages[ks] = _require_nonneg_int(v, f"{label}[{ks!r}]")

    gen = counts["generated"]
    pre_drops = sum(counts[s] for s in PRE_EVAL_DROP_STAGES)
    ev = counts["evaluated"]
    rej = counts["rejected"]
    com = counts["committed"]

    def _ratio(num: int, den: int) -> Optional[float]:
        if den <= 0:
            return None
        try:
            return _finite_or_none(num / den)
        except OverflowError:
            return None

    stages_table: List[Dict[str, Any]] = [
        {
            "stage": s,
            "count": int(counts[s]),
            "frac_of_generated": _ratio(counts[s], gen),
        }
        for s in CANONICAL_FUNNEL_STAGES
    ]

    drop_candidates = [(s, counts[s]) for s in PRE_EVAL_DROP_STAGES]
    max_drop = max(c for _, c in drop_candidates)
    if max_drop > 0:
        dom_drop_stage: Optional[str] = next(s for s, c in drop_candidates if c == max_drop)
        dom_drop_count = int(max_drop)
        dom_drop_frac = _ratio(max_drop, gen)
    else:
        dom_drop_stage = None
        dom_drop_count = 0
        dom_drop_frac = 0.0 if gen > 0 else None

    pre_drop_frac = _ratio(pre_drops, gen)
    eval_rate = _ratio(ev, gen)
    commit_rate_eval = _ratio(com, ev)
    reject_rate_eval = _ratio(rej, ev)
    commit_rate_gen = _ratio(com, gen)

    gen_residual = gen - (pre_drops + ev)
    eval_residual = ev - (rej + com)
    accounting_balanced = bool(gen_residual == 0 and eval_residual == 0)

    starvation_detected = bool(
        gen > 0 and pre_drop_frac is not None and pre_drop_frac >= starvation_drop_thresh
    )

    if gen == 0:
        bottleneck = "empty_input"
    elif starvation_detected and dom_drop_stage is not None:
        bottleneck = dom_drop_stage
    elif ev > 0 and com == 0 and rej > 0:
        bottleneck = "rejected"
    elif com == 0 and dom_drop_stage is not None:
        bottleneck = dom_drop_stage
    else:
        bottleneck = "none"

    return {
        "counts": counts,
        "extra_counts": extra_stages,
        "stages": stages_table,
        "pre_eval_dropped_total": int(pre_drops),
        "pre_eval_drop_frac": pre_drop_frac,
        "dominant_drop_stage": dom_drop_stage,
        "dominant_drop_count": dom_drop_count,
        "dominant_drop_frac": dom_drop_frac,
        "eval_rate_of_generated": eval_rate,
        "commit_rate_of_evaluated": commit_rate_eval,
        "reject_rate_of_evaluated": reject_rate_eval,
        "commit_rate_of_generated": commit_rate_gen,
        "generated_accounting_residual": int(gen_residual),
        "evaluated_outcome_residual": int(eval_residual),
        "accounting_balanced": accounting_balanced,
        "starvation_detected": starvation_detected,
        "dominant_bottleneck": bottleneck,
    }


def _scale_back_f64(pk: float, val: float) -> Optional[float]:
    if val == 0.0 or pk == 0.0:
        return 0.0
    if not (math.isfinite(pk) and math.isfinite(val)):
        return None
    sign = -1.0 if val < 0.0 else 1.0
    mp, ep = math.frexp(abs(pk))
    mv, ev = math.frexp(abs(val))
    m, e_extra = math.frexp(mp * mv)
    total_exp = ep + ev + e_extra
    if total_exp > 1024:
        return None
    try:
        out = math.ldexp(m, total_exp)
    except OverflowError:
        return None
    if out == 0.0:
        return None
    return _finite_or_none(sign * out)


def _summarize_1d_floats(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and math.isfinite(float(v))]
    n_total = len(vals)
    n_fin = len(clean)
    if n_fin == 0:
        return {
            "n_total": n_total,
            "n_finite": 0,
            "n_non_finite": n_total,
            "mean": None,
            "std": None,
            "min": None,
            "p10": None,
            "median": None,
            "p90": None,
            "p95": None,
            "max": None,
            "latest": None,
            "frac_positive": None,
            "frac_non_positive": None,
        }
    arr = np.asarray(clean, dtype=np.float64)
    pk = float(np.max(np.abs(arr)))
    if pk == 0.0:
        mean_v: Optional[float] = 0.0
        std_v: Optional[float] = 0.0
        p10_v: Optional[float] = 0.0
        med_v: Optional[float] = 0.0
        p90_v: Optional[float] = 0.0
        p95_v: Optional[float] = 0.0
    else:
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            arr_s = arr / pk
            mean_v = _scale_back_f64(pk, float(np.mean(arr_s)))
            std_v = _scale_back_f64(pk, float(np.std(arr_s)))
            p10_v = _scale_back_f64(pk, float(np.percentile(arr_s, 10)))
            med_v = _scale_back_f64(pk, float(np.median(arr_s)))
            p90_v = _scale_back_f64(pk, float(np.percentile(arr_s, 90)))
            p95_v = _scale_back_f64(pk, float(np.percentile(arr_s, 95)))
    return {
        "n_total": n_total,
        "n_finite": n_fin,
        "n_non_finite": n_total - n_fin,
        "mean": mean_v,
        "std": std_v,
        "min": _finite_or_none(float(np.min(arr))),
        "p10": p10_v,
        "median": med_v,
        "p90": p90_v,
        "p95": p95_v,
        "max": _finite_or_none(float(np.max(arr))),
        "latest": _finite_or_none(clean[-1]),
        "frac_positive": _finite_or_none(float(np.mean(arr > 0.0))),
        "frac_non_positive": _finite_or_none(float(np.mean(arr <= 0.0))),
    }


def _audit_memory_snapshots(
    snapshots_in: Union[Mapping[str, Any], Iterable[Mapping[str, Any]]],
    *,
    cap_saturation_thresh: float,
) -> Dict[str, Any]:
    snaps_iter: Iterable[Mapping[str, Any]] = (
        (snapshots_in,) if isinstance(snapshots_in, Mapping) else snapshots_in
    )

    steps: List[int] = []
    used_bytes_s: List[float] = []
    cap_bytes_s: List[float] = []
    byte_util_s: List[Optional[float]] = []
    slots_used_s: List[Optional[float]] = []
    slots_cap_s: List[Optional[float]] = []
    slot_util_s: List[Optional[float]] = []
    active_cand_s: List[Optional[float]] = []
    cap_exceeded = 0
    cap_saturated = 0
    util_valid = 0
    n_snaps = 0

    for idx, snap in enumerate(snaps_iter):
        n_snaps += 1
        if not isinstance(snap, Mapping):
            raise ValueError(f"memory_snapshots[{idx}] must be a mapping, got {type(snap).__name__}")
        step = _require_nonneg_int(snap.get("step", idx), f"memory_snapshots[{idx}]['step']")
        ub_raw = snap.get("used_bytes", 0.0)
        cb_raw = snap.get("cap_bytes", 0.0)
        ub = _require_nonneg_float(ub_raw, f"memory_snapshots[{idx}]['used_bytes']")
        cb = _require_nonneg_float(cb_raw, f"memory_snapshots[{idx}]['cap_bytes']")

        # Preserve exact integer comparison above 2**53 before float rounding.
        if isinstance(ub_raw, (int, np.integer)) and isinstance(cb_raw, (int, np.integer)):
            ub_i, cb_i = int(ub_raw), int(cb_raw)
            exceeded = ub_i > cb_i
            if cb_i > 0:
                try:
                    bu = _finite_or_none(ub_i / cb_i)
                except OverflowError:
                    bu = None
                util_valid += 1
                if (bu is not None and bu >= cap_saturation_thresh) or exceeded:
                    cap_saturated += 1
            else:
                bu = None
        else:
            exceeded = ub > cb
            if cb > 0.0:
                with np.errstate(over="ignore", under="ignore"):
                    bu_raw = ub / cb
                bu = _finite_or_none(bu_raw)
                util_valid += 1
                if (bu is not None and bu >= cap_saturation_thresh) or (bu is None and exceeded):
                    cap_saturated += 1
            else:
                bu = None

        steps.append(step)
        used_bytes_s.append(ub)
        cap_bytes_s.append(cb)
        byte_util_s.append(bu)
        if exceeded:
            cap_exceeded += 1

        if "slots_used" in snap and snap["slots_used"] is not None:
            su = float(_require_nonneg_int(snap["slots_used"], f"memory_snapshots[{idx}]['slots_used']"))
            slots_used_s.append(su)
        else:
            slots_used_s.append(None)

        if "slots_cap" in snap and snap["slots_cap"] is not None:
            sc = float(_require_nonneg_int(snap["slots_cap"], f"memory_snapshots[{idx}]['slots_cap']"))
            slots_cap_s.append(sc)
        else:
            slots_cap_s.append(None)

        if slots_used_s[-1] is not None and slots_cap_s[-1] is not None and slots_cap_s[-1] > 0.0:
            slot_util_s.append(_finite_or_none(slots_used_s[-1] / slots_cap_s[-1]))
        else:
            slot_util_s.append(None)

        if "active_candidates" in snap and snap["active_candidates"] is not None:
            ac = float(
                _require_nonneg_int(
                    snap["active_candidates"], f"memory_snapshots[{idx}]['active_candidates']"
                )
            )
            active_cand_s.append(ac)
        else:
            active_cand_s.append(None)

    if n_snaps == 0:
        raise ValueError("memory_snapshots must be non-empty when supplied")

    return {
        "n_snapshots": n_snaps,
        "cap_exceeded_count": int(cap_exceeded),
        "cap_saturated_count": int(cap_saturated),
        "frac_steps_cap_saturated": (
            _finite_or_none(float(cap_saturated) / float(util_valid)) if util_valid > 0 else None
        ),
        "used_bytes": _summarize_1d_floats(used_bytes_s),
        "cap_bytes": _summarize_1d_floats(cap_bytes_s),
        "byte_utilization": _summarize_1d_floats(byte_util_s),
        "slots_used": _summarize_1d_floats(slots_used_s),
        "slots_cap": _summarize_1d_floats(slots_cap_s),
        "slot_utilization": _summarize_1d_floats(slot_util_s),
        "active_candidates": _summarize_1d_floats(active_cand_s),
        "series": {
            "steps": steps,
            "used_bytes": used_bytes_s,
            "cap_bytes": cap_bytes_s,
            "byte_utilization": byte_util_s,
            "slots_used": slots_used_s,
            "active_candidates": active_cand_s,
        },
    }


def _normalize_score_mapping(
    scores_in: Mapping[str, Any],
    label: str,
) -> Dict[str, Dict[str, List[Optional[float]]]]:
    """Normalize `{group: {metric: seq}}` or flat `{metric: seq}` into `{group: {metric: [float|None]}}`."""
    if not isinstance(scores_in, Mapping):
        raise ValueError(f"{label} must be a mapping, got {type(scores_in).__name__}")
    if len(scores_in) == 0:
        return {}

    first_val = next(iter(scores_in.values()))
    is_nested = isinstance(first_val, Mapping)
    grouped: Mapping[str, Mapping[str, Any]]
    if is_nested:
        grouped = scores_in  # type: ignore[assignment]
    else:
        grouped = {"all": scores_in}

    out: Dict[str, Dict[str, List[Optional[float]]]] = {}
    for g_key, m_map in grouped.items():
        gk = _validate_public_key(str(g_key), f"{label} group")
        if not isinstance(m_map, Mapping):
            raise ValueError(f"{label}[{gk!r}] must be a mapping of metric -> values")
        out[gk] = {}
        for m_key, seq in m_map.items():
            mk = _validate_public_key(str(m_key), f"{label}[{gk!r}] metric")
            if isinstance(seq, (str, bytes, bytearray, Mapping)):
                raise ValueError(
                    f"{label}[{gk!r}][{mk!r}] must be a numeric sequence, got {type(seq).__name__}"
                )
            if isinstance(seq, np.ndarray):
                arr = np.array(seq, copy=True)
            elif isinstance(seq, Iterable):
                seq_list = list(seq)
                if any(isinstance(x, (bool, np.bool_)) for x in seq_list):
                    raise ValueError(
                        f"{label}[{gk!r}][{mk!r}] must contain real numeric values (bools rejected)"
                    )
                arr = np.asarray(seq_list)
            else:
                if isinstance(seq, (bool, np.bool_)):
                    raise ValueError(
                        f"{label}[{gk!r}][{mk!r}] must contain real numeric values (bools rejected)"
                    )
                arr = np.asarray(seq)
            if arr.ndim == 0:
                arr = arr.reshape(1)
            elif arr.ndim > 1:
                arr = arr.ravel()
            if arr.size == 0:
                out[gk][mk] = []
                continue
            if np.issubdtype(arr.dtype, np.bool_) or not np.issubdtype(arr.dtype, np.number):
                raise ValueError(
                    f"{label}[{gk!r}][{mk!r}] must contain real numeric values, got dtype {arr.dtype!r}"
                )
            if np.iscomplexobj(arr):
                raise ValueError(
                    f"{label}[{gk!r}][{mk!r}] must be real-valued scores, got complex dtype {arr.dtype!r}"
                )
            vals: List[Optional[float]] = []
            for x in arr.tolist():
                fv = float(x)
                vals.append(fv if math.isfinite(fv) else None)
            out[gk][mk] = vals
    return out


def _mann_whitney_auroc(obs: np.ndarray, null: np.ndarray) -> Optional[float]:
    """Exact rank-based AUROC `P(obs > null) + 0.5 * P(obs == null)` with exact tie handling."""
    n = int(obs.size)
    m = int(null.size)
    if n == 0 or m == 0:
        return None
    combined = np.concatenate([obs, null])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    ranks = np.empty(n + m, dtype=np.float64)
    i = 0
    total = n + m
    while i < total:
        j = i + 1
        while j < total and sorted_vals[j] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (float(i + 1) + float(j))
        ranks[order[i:j]] = avg_rank
        i = j
    rank_sum_obs = float(np.sum(ranks[:n]))
    u_stat = rank_sum_obs - 0.5 * float(n * (n + 1))
    auroc = u_stat / float(n * m)
    return _finite_or_none(max(0.0, min(1.0, auroc)))


def _cohens_d(obs: np.ndarray, null: np.ndarray) -> Optional[float]:
    n, m = int(obs.size), int(null.size)
    if n == 0 or m == 0 or n + m <= 2:
        return None
    pk = max(float(np.max(np.abs(obs))), float(np.max(np.abs(null))))
    if not math.isfinite(pk) or pk == 0.0:
        return None
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        o_s = obs / pk
        n_s = null / pk
        mean_diff = float(np.mean(o_s) - np.mean(n_s))
        v_obs = float(np.var(o_s, ddof=1)) if n > 1 else 0.0
        v_null = float(np.var(n_s, ddof=1)) if m > 1 else 0.0
        pooled_var = ((n - 1) * v_obs + (m - 1) * v_null) / float(n + m - 2)
    if not (math.isfinite(pooled_var) and pooled_var > 0.0):
        return None
    return _finite_or_none(mean_diff / math.sqrt(pooled_var))


def _audit_scores_and_null(
    scores_in: Optional[Mapping[str, Any]],
    null_scores_in: Optional[Mapping[str, Any]],
) -> Tuple[Optional[Dict[str, Any]], bool]:
    if scores_in is None and null_scores_in is None:
        return None, True

    obs_norm = _normalize_score_mapping(scores_in, "scores") if scores_in is not None else {}
    null_norm = _normalize_score_mapping(null_scores_in, "null_scores") if null_scores_in is not None else {}

    all_finite = True
    obs_summary: Dict[str, Dict[str, Any]] = {}
    for gk, mmap in obs_norm.items():
        obs_summary[gk] = {}
        for mk, vals in mmap.items():
            st = _summarize_1d_floats(vals)
            if st["n_non_finite"] > 0:
                all_finite = False
            obs_summary[gk][mk] = st

    null_summary: Dict[str, Dict[str, Any]] = {}
    for gk, mmap in null_norm.items():
        null_summary[gk] = {}
        for mk, vals in mmap.items():
            st = _summarize_1d_floats(vals)
            if st["n_non_finite"] > 0:
                all_finite = False
            null_summary[gk][mk] = st

    comparisons: Dict[str, Dict[str, Any]] = {}
    if obs_norm and null_norm:
        shared_groups = sorted(set(obs_norm.keys()) & set(null_norm.keys()))
        for gk in shared_groups:
            shared_metrics = sorted(set(obs_norm[gk].keys()) & set(null_norm[gk].keys()))
            if not shared_metrics:
                continue
            comparisons[gk] = {}
            for mk in shared_metrics:
                o_clean = np.asarray(
                    [v for v in obs_norm[gk][mk] if v is not None], dtype=np.float64
                )
                n_clean = np.asarray(
                    [v for v in null_norm[gk][mk] if v is not None], dtype=np.float64
                )
                o_st = obs_summary[gk][mk]
                n_st = null_summary[gk][mk]
                mean_delta = (
                    _finite_or_none(float(o_st["mean"]) - float(n_st["mean"]))
                    if (o_st["mean"] is not None and n_st["mean"] is not None)
                    else None
                )
                median_delta = (
                    _finite_or_none(float(o_st["median"]) - float(n_st["median"]))
                    if (o_st["median"] is not None and n_st["median"] is not None)
                    else None
                )
                comparisons[gk][mk] = {
                    "obs_n_finite": int(o_clean.size),
                    "null_n_finite": int(n_clean.size),
                    "obs_mean": o_st["mean"],
                    "null_mean": n_st["mean"],
                    "mean_delta": mean_delta,
                    "obs_median": o_st["median"],
                    "null_median": n_st["median"],
                    "median_delta": median_delta,
                    "cohens_d": _cohens_d(o_clean, n_clean),
                    "auroc_obs_gt_null": _mann_whitney_auroc(o_clean, n_clean),
                }

    return (
        {
            "observed": obs_summary,
            "null": null_summary if null_scores_in is not None else None,
            "observed_vs_null": comparisons if (obs_norm and null_norm) else None,
        },
        all_finite,
    )


def audit_selection_funnel(
    funnel_counts: Mapping[str, Any],
    *,
    memory_snapshots: Optional[Union[Mapping[str, Any], Iterable[Mapping[str, Any]]]] = None,
    scores: Optional[Mapping[str, Any]] = None,
    null_funnel_counts: Optional[Mapping[str, Any]] = None,
    null_scores: Optional[Mapping[str, Any]] = None,
    starvation_drop_thresh: float = 0.50,
    cap_saturation_thresh: float = 0.90,
    name: str = "selection_funnel",
) -> Dict[str, Any]:
    """Audit bounded working-memory occupancy, hypothesis-selection funnel attrition, and score separation.

    Parameters
    ----------
    funnel_counts
        Mapping containing non-negative integer counts for canonical funnel stages
        (``generated``, ``trimmed``, ``evicted_cap``, ``expired_ttl``, ``deferred``,
        ``evaluated``, ``rejected``, ``committed``). Missing canonical keys default to ``0``.
    memory_snapshots
        Optional snapshot dict or iterable of snapshot dicts with ``used_bytes``, ``cap_bytes``,
        and optional ``slots_used``, ``slots_cap``, ``active_candidates``, ``step``.
    scores
        Optional per-direction / per-group score mapping
        ``{group: {metric_name: sequence_of_floats}}`` (or flat ``{metric_name: sequence}``).
    null_funnel_counts, null_scores
        Optional Null/Control arm funnel counts and scores for direct Observed-vs-Null separation.
    starvation_drop_thresh
        Fraction of ``generated`` dropped before evaluation that sets ``starvation_detected=True``.
    cap_saturation_thresh
        ``used_bytes / cap_bytes`` threshold counted as cap-saturated.
    name
        Human-readable label embedded in the output payload.
    """
    st_thresh = _require_unit_thresh(starvation_drop_thresh, "starvation_drop_thresh")
    cs_thresh = _require_unit_thresh(cap_saturation_thresh, "cap_saturation_thresh")

    obs_funnel = _audit_single_funnel(
        funnel_counts, starvation_drop_thresh=st_thresh, label="funnel_counts"
    )
    null_funnel = (
        _audit_single_funnel(
            null_funnel_counts, starvation_drop_thresh=st_thresh, label="null_funnel_counts"
        )
        if null_funnel_counts is not None
        else None
    )

    memory_audit = (
        _audit_memory_snapshots(memory_snapshots, cap_saturation_thresh=cs_thresh)
        if memory_snapshots is not None
        else None
    )

    score_audit, scores_all_finite = _audit_scores_and_null(scores, null_scores)

    funnel_vs_null: Optional[Dict[str, Any]] = None
    if null_funnel is not None:
        o_cr = obs_funnel["commit_rate_of_generated"]
        n_cr = null_funnel["commit_rate_of_generated"]
        funnel_vs_null = {
            "observed_committed": obs_funnel["counts"]["committed"],
            "null_committed": null_funnel["counts"]["committed"],
            "null_clean_zero_commits": bool(null_funnel["counts"]["committed"] == 0),
            "observed_commit_rate": o_cr,
            "null_commit_rate": n_cr,
            "commit_rate_delta": (
                _finite_or_none(float(o_cr) - float(n_cr))
                if (o_cr is not None and n_cr is not None)
                else None
            ),
        }

    summary = {
        "generated": obs_funnel["counts"]["generated"],
        "evaluated": obs_funnel["counts"]["evaluated"],
        "committed": obs_funnel["counts"]["committed"],
        "pre_eval_drop_frac": obs_funnel["pre_eval_drop_frac"],
        "dominant_drop_stage": obs_funnel["dominant_drop_stage"],
        "dominant_drop_frac": obs_funnel["dominant_drop_frac"],
        "starvation_detected": obs_funnel["starvation_detected"],
        "dominant_bottleneck": obs_funnel["dominant_bottleneck"],
        "accounting_balanced": obs_funnel["accounting_balanced"],
        "memory_max_byte_utilization": (
            memory_audit["byte_utilization"]["max"] if memory_audit is not None else None
        ),
        "memory_frac_steps_cap_saturated": (
            memory_audit["frac_steps_cap_saturated"] if memory_audit is not None else None
        ),
        "memory_cap_exceeded_count": (
            memory_audit["cap_exceeded_count"] if memory_audit is not None else None
        ),
        "null_clean_zero_commits": (
            funnel_vs_null["null_clean_zero_commits"] if funnel_vs_null is not None else None
        ),
    }

    return sanitize_for_strict_json(
        {
            "kind": "bugscope_selection_funnel_audit",
            "schema_version": "1.0",
            "name": str(name),
            "all_finite": bool(scores_all_finite),
            "read_only_ok": True,
            "thresholds": {
                "starvation_drop_thresh": st_thresh,
                "cap_saturation_thresh": cs_thresh,
            },
            "funnel": obs_funnel,
            "null_funnel": null_funnel,
            "funnel_vs_null": funnel_vs_null,
            "memory": memory_audit,
            "scores": score_audit,
            "summary": summary,
        }
    )
