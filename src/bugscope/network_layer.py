"""Layer 2 — Network Inspection (Architecture-Independent).

Covers:
1. Per-stage single-packet & multi-packet picture atlas: packet, unit/compartment templates
   overlaid on the `(D, T)` grid at winning window `u*`, full window-position resonance curve
   `z_m(u)`, per-stage activation profiles, and hop-by-hop propagation.
2. Per-neuron and per-compartment receptive fields, signed-safe class selectivity, and
   unbiased df-adjusted speaker/group leakage (`omega^2` + `eta^2`) with per-group breakdowns.
3. Cross-modal neuron & compartment overlap: directly tests whether Modality A digit `k`
   and Modality B digit `k` activate the same units/neurons (shared-language hypothesis),
   strictly guarding constant untuned neurons and dead zero neurons.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bugscope.contracts import (
    NetworkAdapter,
    NetworkPacketTrace,
    ReceptiveUnit,
    array_sha256,
    make_readonly_copy,
)
from bugscope.probes import (
    effective_svd_rank,
    gini_coefficient,
    pairwise_unit_cosine_stats,
    plain_cen_accuracy,
    probe_linear_and_knn,
    ridge_regression_r2,
    validate_disjoint_split_indices,
    variance_explained_eta2,
    variance_explained_omega2,
)


def _selectivity_index(class_means: np.ndarray) -> np.ndarray:
    """Contrast-aware normalized selectivity index in `[0, 1]` for both non-negative and signed/bipolar units.

    For each unit's class-mean profile `m` in `R^C`:
      - Computes positive-peak excess `s^+ = m - min(m)` and negative-trough excess `s^- = max(m) - m`.
      - Computes normalized concentration `H_norm(v) = 1 - H(v / sum(v)) / log(C)` in `[0, 1]` for both.
      - Scales by modulation depth `gamma = min(1.0, ptp(m) / max(|m|))` so nearly-flat DC-shifted units
        (e.g. `[0.99, 1.00, 0.99, ...]`) score near `0.0`, while sparse ReLU (`[0, 0, 0, 1]`) and
        bipolar tanh (`[-1, -1, -1, +1]` or `[+1, +1, +1, -1]`) both achieve `1.0`.
      - Strictly scale-invariant (`SI(c * m) == SI(m)` for `c > 0`) and sign-symmetric (`SI(-m) == SI(m)`).
    """
    M = np.asarray(class_means, dtype=np.float64)
    K, C = M.shape
    if K == 0 or C <= 1:
        return np.zeros(K, dtype=np.float64)

    def _norm_ent_conc(v: np.ndarray) -> np.ndarray:
        s = np.sum(v, axis=1, keepdims=True)
        p = np.where(s > 1e-12, v / np.maximum(s, 1e-12), 1.0 / C)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -np.sum(np.where(p > 1e-15, p * np.log(p), 0.0), axis=1)
        idx = 1.0 - ent / math.log(float(C))
        return np.where(s[:, 0] > 1e-12, np.clip(idx, 0.0, 1.0), 0.0)

    max_abs = np.max(np.abs(M), axis=1)
    ptp = np.ptp(M, axis=1)
    valid = (max_abs > 1e-12) & (ptp > 1e-12)
    s_pos = M - np.min(M, axis=1, keepdims=True)
    s_neg = np.max(M, axis=1, keepdims=True) - M
    conc = np.maximum(_norm_ent_conc(s_pos), _norm_ent_conc(s_neg))
    gamma = np.where(valid, np.minimum(1.0, ptp / np.maximum(max_abs, 1e-12)), 0.0)
    return np.where(valid, np.clip(gamma * conc, 0.0, 1.0), 0.0)


def _summarize_unit_receptive_fields(units: Sequence[ReceptiveUnit]) -> Dict[str, Any]:
    """Summarize geometric properties of receptive-unit templates (e.g. compartment kernels `K_m`)."""
    M = len(units)
    if M == 0:
        return {"num_units": 0, "has_templates": False}
    templated = [u for u in units if u.template is not None]
    if not templated:
        return {"num_units": M, "has_templates": False}

    per_unit: List[Dict[str, Any]] = []
    same_shape = len({u.template.shape for u in templated if u.template is not None}) == 1
    for u in templated:
        tpl = np.asarray(u.template)
        mag = np.abs(tpl)
        norm = float(np.linalg.norm(tpl))
        rec: Dict[str, Any] = {
            "unit_id": int(u.unit_id),
            "parent_id": int(u.parent_id),
            "name": u.name,
            "shape": [int(s) for s in tpl.shape],
            "l2_norm": norm,
            "is_complex": bool(np.iscomplexobj(tpl)),
        }
        if tpl.ndim == 2:
            D, Lw = tpl.shape
            e_d = np.sum(mag ** 2, axis=1)
            e_t = np.sum(mag ** 2, axis=0)
            tot_d = float(np.sum(e_d))
            tot_t = float(np.sum(e_t))
            if tot_d > 1e-12:
                p_d = e_d / tot_d
                d_grid = np.arange(D, dtype=np.float64)
                d_center = float(np.dot(p_d, d_grid))
                d_bw = float(math.sqrt(max(0.0, float(np.dot(p_d, (d_grid - d_center) ** 2)))))
                d_eff = float(1.0 / max(float(np.sum(p_d ** 2)), 1e-15))
            else:
                d_center = float("nan")
                d_bw = 0.0
                d_eff = 0.0
            if tot_t > 1e-12:
                p_t = e_t / tot_t
                t_center = float(np.dot(p_t, np.arange(Lw, dtype=np.float64)))
            else:
                t_center = float("nan")
            rec.update({
                "channel_center": d_center,
                "channel_bandwidth": d_bw,
                "time_center": t_center,
                "d_eff": d_eff,
            })
        if u.support_mask is not None:
            sm = np.asarray(u.support_mask, dtype=np.float64)
            rec["support_active_channels"] = int(np.sum(sm > 0.5))
            rec["support_frac"] = float(np.mean(sm > 0.5)) if sm.size else 0.0
        per_unit.append(rec)

    out: Dict[str, Any] = {
        "num_units": M,
        "num_templated_units": len(templated),
        "has_templates": True,
        "mean_l2_norm": float(np.mean([r["l2_norm"] for r in per_unit])),
        "per_unit_summary": per_unit,
    }
    if same_shape:
        stacked = np.stack([np.asarray(u.template) for u in templated], axis=0)
        out["template_crowding"] = pairwise_unit_cosine_stats(stacked)
    return out


def capture_packet_atlas(
    adapter: NetworkAdapter,
    signal: np.ndarray,
    *,
    top_k_units: int = 8,
    unit_indices: Optional[Sequence[int]] = None,
    packet_label: Optional[Any] = None,
    packet_group: Optional[Any] = None,
    keep_arrays: bool = True,
) -> Dict[str, Any]:
    """Capture a complete oscilloscope picture atlas for one signal packet (strictly read-only).

    If `unit_indices` is provided, inspects those exact unit/compartment IDs (in order, deduplicated,
    bounds-checked against `[0, M)`) instead of auto-selecting `top_k_units` by activation magnitude.
    """
    sig_ro = make_readonly_copy(np.asarray(signal))
    sha0 = array_sha256(sig_ro)
    st0 = adapter.state_checksum()

    trace: NetworkPacketTrace = adapter.trace_packet(sig_ro, include_full_scan=True)

    sha1 = array_sha256(sig_ro)
    st1 = adapter.state_checksum()
    read_only_ok = bool(sha0 == sha1 and st0 == st1 and trace.read_only_ok)
    if not read_only_ok:
        raise RuntimeError(
            f"NetworkAdapter `{adapter.name}` violated read-only invariant! "
            f"(dS_ok={sha0 == sha1}, state_ok={st0 == st1}, trace_ok={trace.read_only_ok})"
        )

    units = adapter.get_units()
    u_act = np.asarray(trace.unit_activations, dtype=np.float64).ravel()
    n_act = np.asarray(trace.neuron_activations, dtype=np.float64).ravel()
    M = int(u_act.size)
    N = int(n_act.size)

    if unit_indices is not None:
        seen_u: set[int] = set()
        top_ids: List[int] = []
        for raw_uid in unit_indices:
            uid_i = int(raw_uid)
            if 0 <= uid_i < M and uid_i not in seen_u:
                top_ids.append(uid_i)
                seen_u.add(uid_i)
    else:
        k_eff = max(0, min(int(top_k_units), M))
        top_ids = np.argsort(np.abs(u_act))[::-1][:k_eff].tolist() if k_eff > 0 else []

    top_unit_records: List[Dict[str, Any]] = []
    top_unit_arrays: List[Dict[str, Any]] = []
    for uid in top_ids:
        u_obj = units[uid] if uid < len(units) else ReceptiveUnit(unit_id=uid, parent_id=uid, name=f"unit_{uid}")
        peak_u = int(trace.unit_peak_positions[uid]) if (trace.unit_peak_positions is not None and uid < len(trace.unit_peak_positions)) else -1
        scan_row = trace.unit_scan_traces[uid] if (trace.unit_scan_traces is not None and uid < len(trace.unit_scan_traces)) else None

        rec: Dict[str, Any] = {
            "unit_id": int(uid),
            "parent_id": int(u_obj.parent_id),
            "name": u_obj.name,
            "activation": float(u_act[uid]),
            "peak_u": peak_u,
            "metadata": dict(u_obj.metadata),
        }
        if scan_row is not None:
            s_mag = np.abs(scan_row)
            rec["scan_len"] = int(len(scan_row))
            rec["scan_max_abs"] = float(np.max(s_mag)) if s_mag.size else 0.0
            rec["scan_mean_abs"] = float(np.mean(s_mag)) if s_mag.size else 0.0
            rec["scan_peak_to_mean"] = (
                float(rec["scan_max_abs"] / rec["scan_mean_abs"]) if rec["scan_mean_abs"] > 1e-12 else 0.0
            )
            if np.iscomplexobj(scan_row) and s_mag.size:
                rec["scan_peak_phase_rad"] = float(np.angle(scan_row[int(np.argmax(s_mag))]))
        top_unit_records.append(rec)

        if keep_arrays:
            top_unit_arrays.append({
                "unit_id": int(uid),
                "parent_id": int(u_obj.parent_id),
                "name": u_obj.name,
                "activation": float(u_act[uid]),
                "peak_u": peak_u,
                "template": np.array(u_obj.template, copy=True) if u_obj.template is not None else None,
                "support_mask": np.array(u_obj.support_mask, copy=True) if u_obj.support_mask is not None else None,
                "scan_trace": np.array(scan_row, copy=True) if scan_row is not None else None,
            })

    stage_summaries: Dict[str, Dict[str, float]] = {}
    for sname, sarr in trace.stage_arrays.items():
        a = np.asarray(sarr)
        mag = np.abs(a).ravel()
        stage_summaries[sname] = {
            "size": int(mag.size),
            "l2_norm": float(np.linalg.norm(mag)) if mag.size else 0.0,
            "mean": float(np.mean(mag)) if mag.size else 0.0,
            "max": float(np.max(mag)) if mag.size else 0.0,
            "active_frac_gt_1e3": float(np.mean(mag > 1e-3)) if mag.size else 0.0,
        }

    hop_summary: Optional[List[Dict[str, float]]] = None
    if trace.propagation_hops is not None:
        hop_summary = [
            {
                "hop": int(h),
                "l2_norm": float(np.linalg.norm(arr)) if np.asarray(arr).size else 0.0,
                "active_count_gt_1e3": int(np.sum(np.abs(arr) > 1e-3)),
            }
            for h, arr in enumerate(trace.propagation_hops)
        ]

    out: Dict[str, Any] = {
        "network_name": adapter.name,
        "packet_label": None if packet_label is None else str(packet_label),
        "packet_group": None if packet_group is None else str(packet_group),
        "read_only_ok": read_only_ok,
        "input_sha256": sha0,
        "state_checksum": st0,
        "num_units": M,
        "num_neurons": N,
        "active_units_gt_1e3": int(np.sum(np.abs(u_act) > 1e-3)),
        "active_neurons_gt_1e3": int(np.sum(np.abs(n_act) > 1e-3)),
        "stage_summaries": stage_summaries,
        "hop_summary": hop_summary,
        "top_units": top_unit_records,
    }
    if keep_arrays:
        out["_atlas"] = {
            "input_signal": np.array(sig_ro, copy=True),
            "unit_activations": u_act,
            "neuron_activations": n_act,
            "unit_scan_traces": trace.unit_scan_traces,
            "unit_peak_positions": trace.unit_peak_positions,
            "stage_arrays": trace.stage_arrays,
            "propagation_hops": trace.propagation_hops,
            "top_unit_arrays": top_unit_arrays,
        }
    return out


def analyze_receptive_fields_and_selectivity(
    adapter: NetworkAdapter,
    signals: np.ndarray,
    labels: np.ndarray,
    groups: Optional[np.ndarray] = None,
    *,
    active_threshold: float = 1e-3,
    keep_arrays: bool = False,
) -> Dict[str, Any]:
    """Compute per-compartment and per-neuron receptive fields, class selectivity, and speaker leakage.

    Uses signed-safe magnitude selectivity and unbiased df-adjusted omega^2 (alongside raw eta^2)
    so class vs speaker comparisons are free of (C-1)/(G-1) cardinality bias.
    """
    sigs_ro = make_readonly_copy(np.asarray(signals))
    sha0 = array_sha256(sigs_ro)
    st0 = adapter.state_checksum()

    scan = adapter.scan_batch(sigs_ro, include_stages=False)

    sha1 = array_sha256(sigs_ro)
    st1 = adapter.state_checksum()
    if sha0 != sha1 or st0 != st1:
        raise RuntimeError(f"NetworkAdapter `{adapter.name}` violated read-only invariant during batch scan!")

    U = np.asarray(scan["unit_activations"], dtype=np.float64)  # (B, M)
    X = np.asarray(scan["neuron_activations"], dtype=np.float64)  # (B, N)
    y = np.asarray(labels)
    classes = sorted(set(y.tolist()), key=str)
    C = len(classes)

    def _profile_matrix(A: np.ndarray, kind: str) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
        B, K = A.shape
        class_means = np.zeros((K, C), dtype=np.float64)
        for ci, c in enumerate(classes):
            m = (y == c)
            if np.any(m):
                class_means[:, ci] = np.mean(A[m], axis=0)
        sel_idx = _selectivity_index(class_means)
        eta_c = variance_explained_eta2(A, y)
        om_c = variance_explained_omega2(A, y)

        abs_cm = np.abs(class_means)
        tuned_mask = (
            (np.max(abs_cm, axis=1) > 1e-12) & (np.ptp(class_means, axis=1) > 1e-12)
            if (K > 0 and C > 0)
            else np.zeros(K, dtype=bool)
        )
        # Signed-safe preferred class & top1-top2 margin:
        # Compare positive deflection (max - mean) vs negative deflection (mean - min) so
        # bipolar tanh neurons (e.g. [-1, -1, -1, -1, +1] or [+1, +1, +1, +1, -1]) identify
        # their true uniquely-selective class and exact deflection margin.
        if K > 0 and C > 0:
            cm_max = np.max(class_means, axis=1)
            cm_min = np.min(class_means, axis=1)
            cm_mean = np.mean(class_means, axis=1)
            pos_def = cm_max - cm_mean
            neg_def = cm_mean - cm_min
            # When pos_def == neg_def (always true for C=2!), tie-break by |min| > |max|
            # so purely negative-selective [0.0, -1.0] selects class 1 with sign -1.
            tied_def = np.abs(neg_def - pos_def) <= 1e-12
            neg_dom = (neg_def > (pos_def + 1e-12)) | (tied_def & (np.abs(cm_min) > (np.abs(cm_max) + 1e-12)))
            pref_ci = np.where(neg_dom, np.argmin(class_means, axis=1), np.argmax(class_means, axis=1))
            pref_sign = np.where(tuned_mask, np.where(neg_dom, -1, 1), 0).astype(np.int8)
        else:
            neg_dom = np.zeros(K, dtype=bool)
            pref_ci = np.zeros(K, dtype=np.int64)
            pref_sign = np.zeros(K, dtype=np.int8)
        pref_class = np.empty(K, dtype=object)
        for ki in range(K):
            pref_class[ki] = classes[int(pref_ci[ki])] if (C > 0 and tuned_mask[ki]) else None

        if K > 0 and C >= 2:
            sorted_cm = np.sort(class_means, axis=1)
            pos_margin = sorted_cm[:, -1] - sorted_cm[:, -2]
            neg_margin = sorted_cm[:, 1] - sorted_cm[:, 0]
            top1_top2_margin = np.where(tuned_mask, np.where(neg_dom, neg_margin, pos_margin), 0.0)
        else:
            top1_top2_margin = np.zeros(K, dtype=np.float64)

        if B > 0 and K > 0:
            active_rate = np.mean(np.abs(A) > active_threshold, axis=0)
            dead_frac = float(np.mean(np.max(np.abs(A), axis=0) <= active_threshold))
        else:
            active_rate = np.zeros(K, dtype=np.float64)
            dead_frac = 0.0 if K == 0 else 1.0
        rk = effective_svd_rank(A)

        summary: Dict[str, Any] = {
            f"num_{kind}s": int(K),
            "active_rate_mean": float(np.mean(active_rate)) if K else 0.0,
            "dead_frac": dead_frac,
            "rank90": rk["rank90"],
            "participation_ratio": rk["participation_ratio"],
            "selectivity_index_mean": float(np.mean(sel_idx)) if K else 0.0,
            "selectivity_index_p90": float(np.quantile(sel_idx, 0.90)) if K else 0.0,
            "class_eta2_mean": float(np.mean(eta_c)) if K else 0.0,
            "class_eta2_p90": float(np.quantile(eta_c, 0.90)) if K else 0.0,
            "class_eta2_max": float(np.max(eta_c)) if K else 0.0,
            "class_omega2_mean": float(max(0.0, float(np.mean(om_c)))) if K else 0.0,
            "class_omega2_p90": float(max(0.0, float(np.quantile(om_c, 0.90)))) if K else 0.0,
            "class_omega2_max": float(max(0.0, float(np.max(om_c)))) if K else 0.0,
            "top1_top2_margin_mean": float(np.mean(top1_top2_margin)) if K else 0.0,
            "preferred_class_histogram": {str(c): int(np.sum(pref_class == c)) for c in classes},
            "untuned_or_dead_count": int(np.sum(~tuned_mask)) if K else 0,
        }
        arrays: Dict[str, np.ndarray] = {
            "class_means": class_means,
            "selectivity_index": sel_idx,
            "class_eta2": eta_c,
            "class_omega2": om_c,
            "preferred_class": pref_class,
            "preferred_sign": pref_sign,
            "top1_top2_margin": top1_top2_margin,
            "active_rate": active_rate,
        }

        if groups is not None:
            g = np.asarray(groups)
            uniq_g = sorted(set(g.tolist()), key=str)
            group_means = np.zeros((K, len(uniq_g)), dtype=np.float64)
            per_group_summary: Dict[str, Dict[str, float]] = {}
            for gi, gv in enumerate(uniq_g):
                mg = (g == gv)
                n_g = int(np.sum(mg))
                if n_g > 0 and K > 0:
                    group_means[:, gi] = np.mean(A[mg], axis=0)
                    yg = y[mg]
                    om_c_g = variance_explained_omega2(A[mg], yg) if len(set(yg.tolist())) >= 2 else np.zeros(K)
                    eta_c_g = variance_explained_eta2(A[mg], yg) if len(set(yg.tolist())) >= 2 else np.zeros(K)
                    per_group_summary[str(gv)] = {
                        "n_samples": n_g,
                        "mean_activation": float(np.mean(np.abs(A[mg]))),
                        "active_frac": float(np.mean(np.max(np.abs(A[mg]), axis=0) > active_threshold)),
                        "within_group_class_eta2_mean": float(np.mean(eta_c_g)),
                        "within_group_class_omega2_mean": float(max(0.0, float(np.mean(om_c_g)))),
                    }
            if len(uniq_g) >= 2 and K > 0:
                eta_g = variance_explained_eta2(A, g)
                om_g = variance_explained_omega2(A, g)
                mean_c_om = float(max(0.0, float(np.mean(om_c))))
                mean_g_om = float(max(0.0, float(np.mean(om_g))))
                ratio_om = float(mean_c_om / mean_g_om) if mean_g_om > 1e-12 else float("nan")
                frac_dom = float(np.mean(om_c > om_g))
                summary.update({
                    "num_groups": int(len(uniq_g)),
                    "group_eta2_mean": float(np.mean(eta_g)),
                    "group_eta2_p90": float(np.quantile(eta_g, 0.90)),
                    "group_eta2_max": float(np.max(eta_g)),
                    "group_omega2_mean": mean_g_om,
                    "group_omega2_p90": float(max(0.0, float(np.quantile(om_g, 0.90)))),
                    "group_omega2_max": float(max(0.0, float(np.max(om_g)))),
                    "class_to_group_selectivity_ratio": ratio_om,
                    "frac_class_dominant_over_group": frac_dom,
                    "per_group_breakdown": per_group_summary,
                })
                arrays["group_means"] = group_means
                arrays["group_eta2"] = eta_g
                arrays["group_omega2"] = om_g
                arrays["group_names"] = np.asarray([str(gv) for gv in uniq_g])
            else:
                summary.update({
                    "num_groups": int(len(uniq_g)),
                    "group_eta2_mean": float("nan"),
                    "group_omega2_mean": float("nan"),
                    "class_to_group_selectivity_ratio": float("nan"),
                    "frac_class_dominant_over_group": float("nan"),
                    "per_group_breakdown": per_group_summary,
                })

        return summary, arrays

    unit_summary, unit_arrays = _profile_matrix(U, "unit")
    neuron_summary, neuron_arrays = _profile_matrix(X, "neuron")
    rf_summary = _summarize_unit_receptive_fields(adapter.get_units())

    out: Dict[str, Any] = {
        "network_name": adapter.name,
        "read_only_ok": True,
        "num_samples": int(len(y)),
        "classes": [int(c) if isinstance(c, (int, np.integer)) else str(c) for c in classes],
        "receptive_fields": rf_summary,
        "unit_selectivity": unit_summary,
        "neuron_selectivity": neuron_summary,
    }
    if keep_arrays:
        out["_arrays"] = {
            "unit_activations": U,
            "neuron_activations": X,
            "units": unit_arrays,
            "neurons": neuron_arrays,
            "classes": np.asarray(classes),
        }
    return out


def analyze_cross_modal_overlap(
    act_a: np.ndarray,
    y_a: np.ndarray,
    act_b: np.ndarray,
    y_b: np.ndarray,
    *,
    modality_a_name: str = "audio",
    modality_b_name: str = "visual",
    top_k: int = 16,
    active_threshold: float = 0.05,
    tuning_eps: float = 1e-6,
    n_permutations: int = 200,
    seed: int = 0,
    keep_arrays: bool = False,
) -> Dict[str, Any]:
    """Directly test the shared-language hypothesis between two modalities on a shared neuron/unit space.

    Guards & Baselines:
      - Filters samples strictly to `shared_classes` before computing activity & taxonomy.
      - Constant untuned neurons (zero class variance) are classified as `shared_constant_untuned`,
        NEVER falsely counted as `shared_class_aligned`.
      - Top-K sets exclude dead/zero neurons (`mu_c <= tuning_eps` for centered, `|mu| <= tuning_eps` for raw)
        so dead units never manufacture spurious Jaccard overlap across modalities.
      - Computes analytical chance baseline (`1 / C`) AND class-alignment permutation null baselines
        (exact exhaustive enumeration when `C <= 5` and `C! <= n_permutations`, otherwise deterministic
        Monte Carlo with Phipson-Smyth `(1 + n_ge) / (1 + n_perm)` p-values).
    """
    A_all = np.asarray(act_a, dtype=np.float64)
    B_all = np.asarray(act_b, dtype=np.float64)
    if A_all.ndim != 2 or B_all.ndim != 2 or A_all.shape[1] != B_all.shape[1]:
        raise ValueError(f"Expected 2D arrays with matching feature dim, got {A_all.shape} and {B_all.shape}")
    N = A_all.shape[1]
    ya_all = np.asarray(y_a)
    yb_all = np.asarray(y_b)
    shared_classes = sorted(set(ya_all.tolist()).intersection(set(yb_all.tolist())), key=str)
    C = len(shared_classes)
    if C < 2:
        raise ValueError(f"Need at least 2 shared classes across modalities, found {shared_classes}")

    # Restrict strictly to shared classes
    mask_a = np.isin(ya_all, shared_classes)
    mask_b = np.isin(yb_all, shared_classes)
    A = A_all[mask_a]
    ya = ya_all[mask_a]
    B = B_all[mask_b]
    yb = yb_all[mask_b]

    mu_a = np.stack([A[ya == c].mean(axis=0) for c in shared_classes], axis=0)  # (C, N)
    mu_b = np.stack([B[yb == c].mean(axis=0) for c in shared_classes], axis=0)  # (C, N)

    mu_a_c = mu_a - mu_a.mean(axis=0, keepdims=True)
    mu_b_c = mu_b - mu_b.mean(axis=0, keepdims=True)

    def _cos_mat(P: np.ndarray, Q: np.ndarray) -> np.ndarray:
        if N == 0:
            return np.zeros((C, C), dtype=np.float64)
        pn = np.linalg.norm(P, axis=1, keepdims=True)
        qn = np.linalg.norm(Q, axis=1, keepdims=True)
        Pu = np.where(pn > 1e-12, P / np.maximum(pn, 1e-12), 0.0)
        Qu = np.where(qn > 1e-12, Q / np.maximum(qn, 1e-12), 0.0)
        return Pu @ Qu.T

    cos_raw = _cos_mat(mu_a, mu_b)
    cos_cen = _cos_mat(mu_a_c, mu_b_c)

    diag_mask = np.eye(C, dtype=bool)
    raw_same = float(np.mean(cos_raw[diag_mask]))
    raw_diff = float(np.mean(cos_raw[~diag_mask]))
    cen_same = float(np.mean(cos_cen[diag_mask]))
    cen_diff = float(np.mean(cos_cen[~diag_mask]))

    # Active-only Top-K sets (strictly exclude dead/zero neurons!)
    k_eff = max(0, min(int(top_k), N))

    def _active_topk(scores: np.ndarray, thresh: float) -> set[int]:
        if k_eff == 0 or scores.size == 0:
            return set()
        valid_ids = np.where(scores > thresh)[0]
        if valid_ids.size == 0:
            return set()
        order = valid_ids[np.argsort(scores[valid_ids])[::-1][:k_eff]]
        return set(int(x) for x in order.tolist())

    topk_a = [_active_topk(np.abs(mu_a[i]), tuning_eps) for i in range(C)]
    topk_b = [_active_topk(np.abs(mu_b[i]), tuning_eps) for i in range(C)]
    topk_a_c = [_active_topk(mu_a_c[i], tuning_eps) for i in range(C)]
    topk_b_c = [_active_topk(mu_b_c[i], tuning_eps) for i in range(C)]

    def _jaccard(s1: set, s2: set) -> float:
        u = len(s1 | s2)
        return float(len(s1 & s2) / u) if u > 0 else 0.0

    jacc_raw = np.array([[_jaccard(topk_a[i], topk_b[j]) for j in range(C)] for i in range(C)], dtype=np.float64)
    jacc_cen = np.array([[_jaccard(topk_a_c[i], topk_b_c[j]) for j in range(C)] for i in range(C)], dtype=np.float64)

    per_class: Dict[str, Dict[str, Any]] = {}
    for i, c in enumerate(shared_classes):
        shared_ids = sorted(topk_a_c[i] & topk_b_c[i])
        per_class[str(c)] = {
            "raw_cos": float(cos_raw[i, i]),
            "centered_cos": float(cos_cen[i, i]),
            "topk_raw_jaccard": float(jacc_raw[i, i]),
            "topk_centered_jaccard": float(jacc_cen[i, i]),
            "num_shared_topk_centered": int(len(shared_ids)),
            "shared_topk_centered_ids": shared_ids,
        }

    # Neuron modality & class-alignment taxonomy:
    # - Gate activity on PEAK class-mean magnitude across shared_classes (invariant to 1/C sparsity!)
    # - Deterministic tolerance tie-break on centered preference (eliminates C=2 1-ULP tie-flip!)
    peak_a_n = np.max(np.abs(mu_a), axis=0) if N > 0 else np.zeros(0, dtype=np.float64)
    peak_b_n = np.max(np.abs(mu_b), axis=0) if N > 0 else np.zeros(0, dtype=np.float64)
    act_a_flag = peak_a_n >= active_threshold
    act_b_flag = peak_b_n >= active_threshold

    tuned_a = (np.ptp(mu_a_c, axis=0) > tuning_eps) if N > 0 else np.zeros(0, dtype=bool)
    tuned_b = (np.ptp(mu_b_c, axis=0) > tuning_eps) if N > 0 else np.zeros(0, dtype=bool)

    def _pref_and_sign(mu_c: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if mu_c.shape[1] == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int8)
        max_v = np.max(mu_c, axis=0)
        min_v = np.min(mu_c, axis=0)
        arg_max = np.argmax(mu_c, axis=0)
        arg_min = np.argmin(mu_c, axis=0)
        # Prefer positive peak unless negative deflection strictly exceeds positive peak beyond 1e-12
        neg_dom = (-min_v) > (max_v + 1e-12)
        pref = np.where(neg_dom, arg_min, arg_max)
        sgn = np.where(neg_dom, -1, 1).astype(np.int8)
        return pref, sgn

    pref_a, sgn_a = _pref_and_sign(mu_a_c)
    pref_b, sgn_b = _pref_and_sign(mu_b_c)
    same_sign = (sgn_a == sgn_b)

    n_silent = int(np.sum(~act_a_flag & ~act_b_flag))
    n_a_only = int(np.sum(act_a_flag & ~act_b_flag))
    n_b_only = int(np.sum(~act_a_flag & act_b_flag))
    both_mask = act_a_flag & act_b_flag
    both_tuned = both_mask & tuned_a & tuned_b
    n_shared_aligned = int(np.sum(both_tuned & (pref_a == pref_b) & same_sign))
    n_shared_misaligned = int(np.sum(both_tuned & ~((pref_a == pref_b) & same_sign)))
    n_shared_constant = int(np.sum(both_mask & ~both_tuned))

    neuron_class_corrs = np.zeros(N, dtype=np.float64)
    for ni in range(N):
        va = mu_a_c[:, ni]
        vb = mu_b_c[:, ni]
        na, nb = float(np.linalg.norm(va)), float(np.linalg.norm(vb))
        neuron_class_corrs[ni] = float(np.dot(va, vb) / (na * nb)) if (na > 1e-12 and nb > 1e-12) else 0.0

    zeroshot_a_to_b = plain_cen_accuracy(A, ya, B, yb, classes=shared_classes)
    zeroshot_b_to_a = plain_cen_accuracy(B, yb, A, ya, classes=shared_classes)

    diag_match_a_to_b = float(np.mean(np.argmax(cos_cen, axis=1) == np.arange(C))) if N > 0 else 0.0
    diag_match_b_to_a = float(np.mean(np.argmax(cos_cen, axis=0) == np.arange(C))) if N > 0 else 0.0

    # Chance & class-alignment permutation null baselines
    chance_acc = float(1.0 / C)
    n_perm_req = max(0, int(n_permutations))
    baselines: Dict[str, Any] = {
        "chance_accuracy": chance_acc,
        "permutation_mode": "disabled",
        "n_permutations_evaluated": 0,
    }
    if N > 0 and n_perm_req > 0:
        cls_to_i = {c: idx for idx, c in enumerate(shared_classes)}
        ya_idx = np.array([cls_to_i[v] for v in ya.tolist()], dtype=np.int64)
        yb_idx = np.array([cls_to_i[v] for v in yb.tolist()], dtype=np.int64)

        def _cen_sims(X_tr: np.ndarray, y_tr_i: np.ndarray, X_te: np.ndarray) -> np.ndarray:
            mu_tr = X_tr.mean(axis=0, keepdims=True)
            xc_tr = X_tr - mu_tr
            xc_te = X_te - mu_tr
            protos = []
            for ci in range(C):
                m = (y_tr_i == ci)
                p = xc_tr[m].mean(axis=0) if np.any(m) else np.zeros(N, dtype=np.float64)
                nrm = float(np.linalg.norm(p))
                protos.append(p / nrm if nrm > 1e-12 else p)
            P_mat = np.stack(protos, axis=0)
            te_n = np.linalg.norm(xc_te, axis=1, keepdims=True)
            xc_te_u = np.where(te_n > 1e-12, xc_te / np.maximum(te_n, 1e-12), 0.0)
            return xc_te_u @ P_mat.T

        sims_ab = _cen_sims(A, ya_idx, B)
        pred_ab = np.argmax(sims_ab, axis=1)
        sims_ba = _cen_sims(B, yb_idx, A)

        exhaustive = (C <= 5) and (math.factorial(C) <= n_perm_req)
        if exhaustive:
            perms = [np.asarray(p, dtype=np.int64) for p in itertools.permutations(range(C))]
            perm_mode = "exact_exhaustive"
        else:
            rng = np.random.default_rng(int(seed))
            perms = [rng.permutation(C).astype(np.int64) for _ in range(n_perm_req)]
            perm_mode = "monte_carlo"

        n_eval = len(perms)
        row_idx = np.arange(C, dtype=np.int64)
        null_cos = np.empty(n_eval, dtype=np.float64)
        null_jacc = np.empty(n_eval, dtype=np.float64)
        null_zs_ab = np.empty(n_eval, dtype=np.float64)
        null_zs_ba = np.empty(n_eval, dtype=np.float64)
        for pi, perm in enumerate(perms):
            null_cos[pi] = float(np.mean(cos_cen[row_idx, perm]))
            null_jacc[pi] = float(np.mean(jacc_cen[row_idx, perm]))
            null_zs_ab[pi] = float(np.mean(pred_ab == perm[yb_idx]))
            inv_perm = np.argsort(perm)
            null_zs_ba[pi] = float(np.mean(np.argmax(sims_ba[:, inv_perm], axis=1) == ya_idx))

        def _pval(null_vals: np.ndarray, obs: float) -> float:
            n_ge = int(np.sum(null_vals >= (obs - 1e-12)))
            if exhaustive:
                return float(n_ge / n_eval)
            return float((1 + n_ge) / (1 + n_eval))

        obs_jacc_same = float(np.mean(jacc_cen[diag_mask]))
        baselines.update({
            "permutation_mode": perm_mode,
            "n_permutations_evaluated": int(n_eval),
            "null_centered_cos_same_mean": float(np.mean(null_cos)),
            "null_centered_cos_same_std": float(np.std(null_cos)),
            "centered_cos_same_pvalue": _pval(null_cos, cen_same),
            "null_topk_centered_jaccard_same_mean": float(np.mean(null_jacc)),
            "null_topk_centered_jaccard_same_std": float(np.std(null_jacc)),
            "topk_centered_jaccard_same_pvalue": _pval(null_jacc, obs_jacc_same),
            "null_zeroshot_a_to_b_mean": float(np.mean(null_zs_ab)),
            "null_zeroshot_a_to_b_std": float(np.std(null_zs_ab)),
            "zeroshot_a_to_b_pvalue": _pval(null_zs_ab, zeroshot_a_to_b),
            "null_zeroshot_b_to_a_mean": float(np.mean(null_zs_ba)),
            "null_zeroshot_b_to_a_std": float(np.std(null_zs_ba)),
            "zeroshot_b_to_a_pvalue": _pval(null_zs_ba, zeroshot_b_to_a),
        })

    out: Dict[str, Any] = {
        "modality_a": modality_a_name,
        "modality_b": modality_b_name,
        "num_features": int(N),
        "shared_classes": [int(c) if isinstance(c, (int, np.integer)) else str(c) for c in shared_classes],
        "top_k": int(k_eff),
        "chance_accuracy": chance_acc,
        "raw_cos_same_class_mean": raw_same,
        "raw_cos_diff_class_mean": raw_diff,
        "raw_shared_language_margin": float(raw_same - raw_diff),
        "centered_cos_same_class_mean": cen_same,
        "centered_cos_diff_class_mean": cen_diff,
        "centered_shared_language_margin": float(cen_same - cen_diff),
        "topk_raw_jaccard_same_mean": float(np.mean(jacc_raw[diag_mask])),
        "topk_raw_jaccard_diff_mean": float(np.mean(jacc_raw[~diag_mask])),
        "topk_centered_jaccard_same_mean": float(np.mean(jacc_cen[diag_mask])),
        "topk_centered_jaccard_diff_mean": float(np.mean(jacc_cen[~diag_mask])),
        "topk_centered_jaccard_margin": float(np.mean(jacc_cen[diag_mask]) - np.mean(jacc_cen[~diag_mask])),
        "diag_match_rate_a_to_b": diag_match_a_to_b,
        "diag_match_rate_b_to_a": diag_match_b_to_a,
        "zeroshot_centroid_acc_a_to_b": zeroshot_a_to_b,
        "zeroshot_centroid_acc_b_to_a": zeroshot_b_to_a,
        "baselines": baselines,
        "neuron_class_tuning_corr_mean": float(np.mean(neuron_class_corrs)) if N else 0.0,
        "neuron_class_tuning_corr_p90": float(np.quantile(neuron_class_corrs, 0.90)) if N else 0.0,
        "taxonomy_counts": {
            f"{modality_a_name}_only": n_a_only,
            f"{modality_b_name}_only": n_b_only,
            "shared_class_aligned": n_shared_aligned,
            "shared_misaligned": n_shared_misaligned,
            "shared_constant_untuned": n_shared_constant,
            "silent": n_silent,
        },
        "taxonomy_fracs": {
            f"{modality_a_name}_only": float(n_a_only / max(N, 1)),
            f"{modality_b_name}_only": float(n_b_only / max(N, 1)),
            "shared_class_aligned": float(n_shared_aligned / max(N, 1)),
            "shared_misaligned": float(n_shared_misaligned / max(N, 1)),
            "shared_constant_untuned": float(n_shared_constant / max(N, 1)),
            "silent": float(n_silent / max(N, 1)),
        },
        "per_class": per_class,
    }
    if keep_arrays:
        out["_arrays"] = {
            "cos_raw_matrix": cos_raw,
            "cos_centered_matrix": cos_cen,
            "jaccard_raw_matrix": jacc_raw,
            "jaccard_centered_matrix": jacc_cen,
            "mu_a_centered": mu_a_c,
            "mu_b_centered": mu_b_c,
            "neuron_class_corrs": neuron_class_corrs,
            "shared_classes": np.asarray(shared_classes),
        }
    return out


def analyze_operator_spectrum(
    matrix: np.ndarray,
    *,
    collapse_top1_thresh: float = 0.50,
    center: bool = False,
) -> Dict[str, Any]:
    """Measure singular-value energy concentration & rank collapse on any 2D activation or coupling matrix.

    Works identically on real or complex 2D arrays `(B, F)` or `(N, N)` (e.g., layer activations,
    attention maps, recurrent/graph propagation operators). Peak-scales internally before squaring
    singular values so large or subnormal magnitudes never overflow or underflow.

    When `center=True`, subtracts the column mean across axis 0 before computing the SVD so
    shared non-negative DC offsets do not masquerade as rank-1 dynamical collapse.
    """
    A_ro = make_readonly_copy(np.asarray(matrix))
    if A_ro.ndim != 2:
        raise ValueError(f"analyze_operator_spectrum expects a 2D array, got shape={A_ro.shape}")
    rows, cols = int(A_ro.shape[0]), int(A_ro.shape[1])
    if rows == 0 or cols == 0:
        return {
            "shape": [rows, cols],
            "is_complex": bool(np.iscomplexobj(A_ro)),
            "centered": bool(center),
            "all_finite": True,
            "top1_energy_frac": 0.0,
            "top3_energy_frac": 0.0,
            "rank90": 0,
            "participation_ratio": 0.0,
            "stable_rank": 0.0,
            "spectral_norm": 0.0,
            "frob_norm": 0.0,
            "collapse_flag": False,
        }

    A = np.asarray(A_ro, dtype=np.complex128 if np.iscomplexobj(A_ro) else np.float64)
    all_finite = bool(np.all(np.isfinite(A)))
    if not all_finite:
        return {
            "shape": [rows, cols],
            "is_complex": bool(np.iscomplexobj(A_ro)),
            "centered": bool(center),
            "all_finite": False,
            "top1_energy_frac": None,
            "top3_energy_frac": None,
            "rank90": 0,
            "participation_ratio": None,
            "stable_rank": None,
            "spectral_norm": None,
            "frob_norm": None,
            "collapse_flag": False,
        }

    pre_peak = float(np.max(np.abs(A)))
    if pre_peak == 0.0:
        return {
            "shape": [rows, cols],
            "is_complex": bool(np.iscomplexobj(A_ro)),
            "centered": bool(center),
            "all_finite": True,
            "top1_energy_frac": 0.0,
            "top3_energy_frac": 0.0,
            "rank90": 0,
            "participation_ratio": 0.0,
            "stable_rank": 0.0,
            "spectral_norm": 0.0,
            "frob_norm": 0.0,
            "collapse_flag": False,
        }

    # Peak-scale BEFORE centering so large finite entries near 1e308 never overflow np.mean,
    # and treat IEEE-754 non-dyadic constant centering dust (<= 1e-12 relative) as exact zero.
    A_s = A / pre_peak
    if center:
        A_s = A_s - np.mean(A_s, axis=0, keepdims=True)
        post_peak = float(np.max(np.abs(A_s)))
        if post_peak <= 1e-12:
            return {
                "shape": [rows, cols],
                "is_complex": bool(np.iscomplexobj(A_ro)),
                "centered": True,
                "all_finite": True,
                "top1_energy_frac": 0.0,
                "top3_energy_frac": 0.0,
                "rank90": 0,
                "participation_ratio": 0.0,
                "stable_rank": 0.0,
                "spectral_norm": 0.0,
                "frob_norm": 0.0,
                "collapse_flag": False,
            }
        sv_scaled = np.linalg.svd(A_s / post_peak, compute_uv=False)
        scale_back = post_peak * pre_peak
    else:
        sv_scaled = np.linalg.svd(A_s, compute_uv=False)
        scale_back = pre_peak

    e = sv_scaled * sv_scaled
    tot = float(np.sum(e))
    if tot <= 0.0 or not math.isfinite(tot):
        return {
            "shape": [rows, cols],
            "is_complex": bool(np.iscomplexobj(A_ro)),
            "centered": bool(center),
            "all_finite": True,
            "top1_energy_frac": 0.0,
            "top3_energy_frac": 0.0,
            "rank90": 0,
            "participation_ratio": 0.0,
            "stable_rank": 0.0,
            "spectral_norm": 0.0,
            "frob_norm": 0.0,
            "collapse_flag": False,
        }

    p = e / tot
    cdf = np.cumsum(p)
    rank90 = int(np.searchsorted(cdf, 0.90) + 1)
    pr = float(1.0 / max(float(np.sum(p * p)), 1e-24))
    top1 = float(p[0])
    top3 = float(np.sum(p[:3]))
    stable_rank = float(tot / max(float(e[0]), 1e-24))
    with np.errstate(over="ignore"):
        spec_norm_raw = float(sv_scaled[0] * scale_back)
        frob_norm_raw = float(math.sqrt(tot) * scale_back)
    spec_ok = math.isfinite(spec_norm_raw)
    frob_ok = math.isfinite(frob_norm_raw)

    return {
        "shape": [rows, cols],
        "is_complex": bool(np.iscomplexobj(A_ro)),
        "centered": bool(center),
        "all_finite": bool(spec_ok and frob_ok),
        "top1_energy_frac": top1,
        "top3_energy_frac": top3,
        "rank90": rank90,
        "participation_ratio": pr,
        "stable_rank": stable_rank,
        "spectral_norm": spec_norm_raw if spec_ok else None,
        "frob_norm": frob_norm_raw if frob_ok else None,
        "collapse_flag": bool(top1 >= float(collapse_top1_thresh)),
    }


def audit_threshold_clipping(
    pre_act: np.ndarray,
    post_act: np.ndarray,
    *,
    active_thresh: float = 1e-3,
    zero_thresh: float = 1e-12,
) -> Dict[str, Any]:
    """Quantify active-unit loss across any thresholding, gating, ReLU, or excess-drive boundary.

    Accepts 1D `(F,)` or 2D `(B, F)` real/complex arrays of matching shape. Measures what fraction of
    active pre-boundary units (`|pre| > active_thresh`) are extinguished (`|post| <= zero_thresh`),
    how many units are extinguished across every sample, and the fraction of L2 norm & power retained.
    """
    pre_ro = make_readonly_copy(np.asarray(pre_act))
    post_ro = make_readonly_copy(np.asarray(post_act))
    if pre_ro.shape != post_ro.shape:
        raise ValueError(f"pre_act and post_act shapes must match, got {pre_ro.shape} vs {post_ro.shape}")
    if pre_ro.ndim == 1:
        pre_2d = pre_ro[None, :]
        post_2d = post_ro[None, :]
    elif pre_ro.ndim == 2:
        pre_2d = pre_ro
        post_2d = post_ro
    else:
        raise ValueError(f"audit_threshold_clipping expects 1D or 2D arrays, got ndim={pre_ro.ndim}")

    B, F = int(pre_2d.shape[0]), int(pre_2d.shape[1])
    if B == 0 or F == 0:
        return {
            "shape": [int(s) for s in pre_ro.shape],
            "num_samples": B,
            "num_units": F,
            "all_finite": True,
            "mean_active_pre": 0.0,
            "mean_frac_active_clipped": 0.0,
            "p90_frac_active_clipped": 0.0,
            "max_frac_active_clipped": 0.0,
            "always_clipped_unit_frac": 0.0,
            "rel_l2_retained": 0.0,
            "power_retained_ratio": 0.0,
        }

    pre_mag = np.abs(pre_2d).astype(np.float64, copy=False)
    post_mag = np.abs(post_2d).astype(np.float64, copy=False)
    all_finite = bool(np.all(np.isfinite(pre_mag)) and np.all(np.isfinite(post_mag)))
    if not all_finite:
        return {
            "shape": [int(s) for s in pre_ro.shape],
            "num_samples": B,
            "num_units": F,
            "all_finite": False,
            "mean_active_pre": float("nan"),
            "mean_frac_active_clipped": float("nan"),
            "p90_frac_active_clipped": float("nan"),
            "max_frac_active_clipped": float("nan"),
            "always_clipped_unit_frac": float("nan"),
            "rel_l2_retained": float("nan"),
            "power_retained_ratio": float("nan"),
        }

    act_pre = pre_mag > float(active_thresh)
    zero_post = post_mag <= float(zero_thresh)
    clipped = act_pre & zero_post

    n_pre_per_sample = np.sum(act_pre, axis=1)
    n_clip_per_sample = np.sum(clipped, axis=1)
    valid_samples = n_pre_per_sample > 0
    if np.any(valid_samples):
        clip_fracs = n_clip_per_sample[valid_samples].astype(np.float64) / n_pre_per_sample[valid_samples].astype(np.float64)
        mean_clip = float(np.mean(clip_fracs))
        p90_clip = float(np.quantile(clip_fracs, 0.90))
        max_clip = float(np.max(clip_fracs))
    else:
        mean_clip = 0.0
        p90_clip = 0.0
        max_clip = 0.0

    ever_active_unit = np.any(act_pre, axis=0)
    always_zero_post_unit = np.all(zero_post, axis=0)
    always_clipped_units = ever_active_unit & always_zero_post_unit
    n_ever_active = int(np.sum(ever_active_unit))
    always_clipped_frac = float(np.sum(always_clipped_units) / n_ever_active) if n_ever_active > 0 else 0.0

    # Peak-scaled L2 and power ratios (overflow/underflow safe)
    peak = max(float(np.max(pre_mag)), float(np.max(post_mag)))
    if peak > 0.0:
        pre_s = pre_mag / peak
        post_s = post_mag / peak
        pre_p = float(np.sum(pre_s * pre_s))
        post_p = float(np.sum(post_s * post_s))
        power_ratio = float(post_p / pre_p) if pre_p > 0.0 else 0.0
        l2_ratio = float(math.sqrt(power_ratio)) if power_ratio >= 0.0 else 0.0
    else:
        power_ratio = 0.0
        l2_ratio = 0.0

    return {
        "shape": [int(s) for s in pre_ro.shape],
        "num_samples": B,
        "num_units": F,
        "all_finite": True,
        "mean_active_pre": float(np.mean(n_pre_per_sample)),
        "mean_frac_active_clipped": mean_clip,
        "p90_frac_active_clipped": p90_clip,
        "max_frac_active_clipped": max_clip,
        "always_clipped_unit_frac": always_clipped_frac,
        "rel_l2_retained": l2_ratio,
        "power_retained_ratio": power_ratio,
    }


def _all_numeric_finite_nl(obj: Any) -> bool:
    """Recursively check finiteness of all numeric values inside nested dicts/lists (None allowed)."""
    if obj is None or isinstance(obj, (bool, str, int, np.integer)):
        return True
    if isinstance(obj, (float, np.floating)):
        return bool(math.isfinite(float(obj)))
    if isinstance(obj, (complex, np.complexfloating)):
        return bool(math.isfinite(float(obj.real)) and math.isfinite(float(obj.imag)))
    if isinstance(obj, dict):
        return all(_all_numeric_finite_nl(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_numeric_finite_nl(v) for v in obj)
    return True


def _rescale_positive_norm_frexp(norm_u: Optional[float], pk_a: float, pk_b: float) -> Tuple[Optional[float], bool]:
    """Rescale unit-space positive norm `norm_u * pk_a * pk_b` via `frexp`/`ldexp`.

    Never masks positive underflow as exact `0.0`: if `norm_u > 0`, `pk_a > 0`, `pk_b > 0`
    overflows `DBL_MAX` OR underflows to `0.0`, returns `(None, False)`.
    """
    if norm_u is None:
        return None, False
    n_f = float(norm_u)
    if not math.isfinite(n_f):
        return None, False
    if n_f == 0.0 or pk_a == 0.0 or pk_b == 0.0:
        return 0.0, True
    mn, en = math.frexp(n_f)
    ma, ea = math.frexp(pk_a)
    mb, eb = math.frexp(pk_b)
    e_tot = en + ea + eb
    m_tot = mn * ma * mb
    try:
        val = math.ldexp(m_tot, e_tot)
    except OverflowError:
        return None, False
    if (not math.isfinite(val)) or (val == 0.0):
        # Strictly positive product overflowed DBL_MAX or underflowed to 0.0
        return None, False
    return float(val), True


def _peak_scaled_spectral_radius(M: np.ndarray) -> Tuple[Optional[float], float, float]:
    """Compute `(rho_or_None, rho_scaled, peak)` safely via peak-scaling before `eigvals`."""
    if M.size == 0:
        return 0.0, 0.0, 0.0
    pk = float(np.max(np.abs(M)))
    if pk == 0.0:
        return 0.0, 0.0, 0.0
    rho_s = float(np.max(np.abs(np.linalg.eigvals(M / pk))))
    with np.errstate(over="ignore"):
        rho = float(rho_s * pk)
    return (rho if math.isfinite(rho) else None), rho_s, pk


def _generate_graph_preserving_nonneg_null(
    G_eff: np.ndarray,
    rng: np.random.Generator,
    *,
    rewire_passes: int = 10,
) -> Tuple[np.ndarray, float, float]:
    """Generate one random non-negative operator from ALREADY-thresholded `G_eff` (`>= 0`).

    Uses Maslov-Sneppen degree-preserving double-edge swaps on the off-diagonal support (`G_off > 0`),
    permutes the exact nonzero weight multiset onto the rewired edges, keeps diagonal entries on the
    diagonal, and rescales by a single scalar `scale` to match `rho(G_eff)` (never clamping scaled
    edges back up to `zero_thresh`).

    Returns `(G_null, weight_scale_factor, edge_rewire_frac)`.
    """
    N = int(G_eff.shape[0])
    peak = float(np.max(G_eff)) if G_eff.size > 0 else 0.0
    if N == 0 or peak == 0.0:
        return G_eff.copy(), 1.0, 0.0

    diag_vals = np.diag(G_eff).copy()
    G_off = G_eff.copy()
    np.fill_diagonal(G_off, 0.0)
    off_mask = G_off > 0.0
    # Symmetry tolerance strictly relative to `peak` (NOT `max(1.0, peak)`)
    is_sym = bool(
        np.array_equal(off_mask, off_mask.T)
        and float(np.max(np.abs(G_off - G_off.T))) <= 1e-10 * peak
    )

    if is_sym:
        iu, iv = np.nonzero(np.triu(G_off, k=1) > 0.0)
        orig_edges = [(int(u), int(v)) for u, v in zip(iu, iv)]
        orig_weights = np.array([float(G_off[u, v]) for u, v in orig_edges], dtype=np.float64)
        edges = list(orig_edges)
        edge_set = set(edges)
        E = len(edges)
        if E >= 2 and int(rewire_passes) > 0:
            n_attempts = int(rewire_passes) * E
            for _ in range(n_attempts):
                i = int(rng.integers(0, E))
                j = int(rng.integers(0, E - 1))
                if j >= i:
                    j += 1
                u1, v1 = edges[i]
                u2, v2 = edges[j]
                if len({u1, v1, u2, v2}) < 4:
                    continue
                if bool(rng.integers(0, 2)):
                    e1 = (u1, v2) if u1 < v2 else (v2, u1)
                    e2 = (u2, v1) if u2 < v1 else (v1, u2)
                else:
                    e1 = (u1, u2) if u1 < u2 else (u2, u1)
                    e2 = (v1, v2) if v1 < v2 else (v2, v1)
                if e1 == e2 or e1 in edge_set or e2 in edge_set:
                    continue
                edge_set.remove((u1, v1))
                edge_set.remove((u2, v2))
                edge_set.add(e1)
                edge_set.add(e2)
                edges[i] = e1
                edges[j] = e2
        perm_w = orig_weights[rng.permutation(E)] if E > 0 else orig_weights
        G_null = np.zeros((N, N), dtype=np.float64)
        for (u, v), w in zip(edges, perm_w):
            G_null[u, v] = w
            G_null[v, u] = w
        orig_set = set(orig_edges)
        rewire_frac = float(1.0 - (len(edge_set & orig_set) / E)) if E > 0 else 0.0
    else:
        iu, iv = np.nonzero(G_off > 0.0)
        orig_edges = [(int(u), int(v)) for u, v in zip(iu, iv)]
        orig_weights = np.array([float(G_off[u, v]) for u, v in orig_edges], dtype=np.float64)
        edges = list(orig_edges)
        edge_set = set(edges)
        E = len(edges)
        if E >= 2 and int(rewire_passes) > 0:
            n_attempts = int(rewire_passes) * E
            for _ in range(n_attempts):
                i = int(rng.integers(0, E))
                j = int(rng.integers(0, E - 1))
                if j >= i:
                    j += 1
                u1, v1 = edges[i]
                u2, v2 = edges[j]
                if u1 == v2 or u2 == v1 or u1 == u2 or v1 == v2:
                    continue
                e1 = (u1, v2)
                e2 = (u2, v1)
                if e1 in edge_set or e2 in edge_set:
                    continue
                edge_set.remove((u1, v1))
                edge_set.remove((u2, v2))
                edge_set.add(e1)
                edge_set.add(e2)
                edges[i] = e1
                edges[j] = e2
        perm_w = orig_weights[rng.permutation(E)] if E > 0 else orig_weights
        G_null = np.zeros((N, N), dtype=np.float64)
        for (u, v), w in zip(edges, perm_w):
            G_null[u, v] = w
        orig_set = set(orig_edges)
        rewire_frac = float(1.0 - (len(edge_set & orig_set) / E)) if E > 0 else 0.0

    # Preserve nonzero diagonal entries on the diagonal (permute among nonzero diagonal slots)
    nz_diag = np.nonzero(diag_vals > 0.0)[0]
    if nz_diag.size > 0:
        G_null[nz_diag, nz_diag] = diag_vals[nz_diag[rng.permutation(nz_diag.size)]]

    # Scale-safe spectral-radius matching on peak-scaled G_eff and G_null (never clamp edges back up)
    _, rho_orig_s, pk_orig = _peak_scaled_spectral_radius(G_eff)
    _, rho_null_s, pk_null = _peak_scaled_spectral_radius(G_null)
    if rho_orig_s > 1e-12 and rho_null_s > 1e-12 and pk_orig > 0.0 and pk_null > 0.0:
        scale = float((rho_orig_s / rho_null_s) * (pk_orig / pk_null))
        with np.errstate(over="ignore", under="ignore"):
            G_null = G_null * scale
    else:
        scale = 1.0

    return G_null, float(scale), rewire_frac


def evaluate_operator_null_ensemble(
    drive: np.ndarray,
    operator: np.ndarray,
    *,
    n_realizations: int = 10,
    seed: int = 0,
    zero_thresh: float = 1e-12,
    rewire_passes: int = 10,
    collapse_top1_thresh: float = 0.50,
    transpose_op: bool = False,
    propagator: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
) -> Dict[str, Any]:
    """Compare observed propagation spectrum against a K-realization graph-preserving non-negative null.

    Thresholds `operator` first (`G_eff = where(G > zero_thresh, G, 0.0)`), computes `rho_orig` on
    peak-scaled `G_eff`, generates `n_realizations` Maslov-Sneppen rewired non-negative nulls
    preserving exact density and degree (`G_null > 0.0`), normalized weight-distribution shape, and
    spectral radius (reporting normalized weight-shape error and absolute weight shift separately),
    and evaluates BOTH uncentered and mean-centered SVD.

    Pass an optional `propagator(drive_ro, op_ro) -> output_2d` callback to evaluate multi-hop or
    nonlinear contractive dynamics (e.g. clipped iterative settling); defaults to 1-hop linear `D @ G`.
    """
    if int(n_realizations) < 1:
        raise ValueError(f"n_realizations must be >= 1, got {n_realizations}")
    zt = float(zero_thresh)
    if not (math.isfinite(zt) and zt >= 0.0):
        raise ValueError(f"zero_thresh must be finite and >= 0, got {zero_thresh}")
    if int(rewire_passes) < 0:
        raise ValueError(f"rewire_passes must be >= 0, got {rewire_passes}")
    if not math.isfinite(float(collapse_top1_thresh)):
        raise ValueError(f"collapse_top1_thresh must be finite, got {collapse_top1_thresh}")

    X_ro = make_readonly_copy(np.asarray(drive))
    G_ro = make_readonly_copy(np.asarray(operator))
    if X_ro.ndim != 2:
        raise ValueError(f"drive must be 2D (B, N), got shape={X_ro.shape}")
    if G_ro.ndim != 2 or G_ro.shape[0] != G_ro.shape[1]:
        raise ValueError(f"operator must be square 2D (N, N), got shape={G_ro.shape}")
    if X_ro.shape[1] != G_ro.shape[0]:
        raise ValueError(f"drive feature dim {X_ro.shape[1]} != operator dim {G_ro.shape[0]}")

    if np.iscomplexobj(G_ro):
        raise ValueError("evaluate_operator_null_ensemble requires a real non-negative operator, got complex dtype")
    X = np.asarray(X_ro, dtype=np.complex128 if np.iscomplexobj(X_ro) else np.float64)
    G = np.asarray(G_ro, dtype=np.float64)
    def _empty_comparison() -> Dict[str, Dict[str, Any]]:
        _none_entry = {
            "observed": None,
            "null_mean": None,
            "null_std": None,
            "null_min": None,
            "null_max": None,
            "observed_minus_null_mean": None,
            "observed_z_score": None,
        }
        _keys = ("top1_energy_frac", "top3_energy_frac", "rank90", "participation_ratio", "stable_rank")
        return {
            "uncentered": {k: dict(_none_entry) for k in _keys},
            "centered": {k: dict(_none_entry) for k in _keys},
        }

    if not (bool(np.all(np.isfinite(X))) and bool(np.all(np.isfinite(G)))):
        # Keep the return schema identical to the finite path: a caller must be able to branch on
        # `all_finite` alone and still read every key. An omitted key is a KeyError, not a verdict.
        # Same generator as the finite and N == 0 paths, so the key set cannot drift: a placeholder
        # written by hand had fewer keys than a real spectrum, and the consumer read them.
        _zero_spec = {
            _key: {**analyze_operator_spectrum(
                np.zeros_like(X), collapse_top1_thresh=collapse_top1_thresh, center=_centre),
                "all_finite": False, "non_finite_input": True}
            for _key, _centre in (("uncentered", False), ("centered", True))
        }
        return {
            "all_finite": False,
            "n_realizations": int(n_realizations),
            "drive_shape": [int(v) for v in np.shape(X)],
            "operator_shape": [int(v) for v in np.shape(G)],
            "seed": int(seed),
            "transpose_op": bool(transpose_op),
            "custom_propagator": bool(propagator is not None),
            # must mirror the nested shape of the finite and N == 0 paths, or a caller that
            # branches on `all_finite` first still gets a KeyError on `["uncentered"]`
            "drive_spectrum": {k: dict(v) for k, v in _zero_spec.items()},
            "observed_spectrum": {k: dict(v) for k, v in _zero_spec.items()},
            "comparison": _empty_comparison(),
            "preservation_audit": {
                "orig_density": 0.0,
                "orig_spectral_radius": 0.0,
                "max_density_err": 0.0,
                "max_degree_l1_err": 0,
                "max_spectral_radius_rel_err": 0.0,
                "max_norm_weight_shape_rel_err": 0.0,
                "max_abs_weight_rel_err": 0.0,
                "weight_scale_factor_mean": 1.0,
                "weight_scale_factor_std": 0.0,
                "mean_edge_rewire_frac": 0.0,
                "non_finite_input": True,
            },
        }
    N = int(G.shape[0])
    if N == 0:
        empty_spec = {
            "uncentered": analyze_operator_spectrum(X, collapse_top1_thresh=collapse_top1_thresh, center=False),
            "centered": analyze_operator_spectrum(X, collapse_top1_thresh=collapse_top1_thresh, center=True),
        }
        return {
            "all_finite": True,
            "drive_shape": [int(X_ro.shape[0]), 0],
            "operator_shape": [0, 0],
            "n_realizations": int(n_realizations),
            "seed": int(seed),
            "transpose_op": bool(transpose_op),
            "custom_propagator": bool(propagator is not None),
            "drive_spectrum": empty_spec,
            "observed_spectrum": empty_spec,
            "comparison": _empty_comparison(),
            "preservation_audit": {
                "orig_density": 0.0,
                "orig_spectral_radius": 0.0,
                "max_density_err": 0.0,
                "max_degree_l1_err": 0,
                "max_spectral_radius_rel_err": 0.0,
                "max_norm_weight_shape_rel_err": 0.0,
                "max_abs_weight_rel_err": 0.0,
                "weight_scale_factor_mean": 1.0,
                "weight_scale_factor_std": 0.0,
                "mean_edge_rewire_frac": 0.0,
            },
        }
    if float(np.min(G)) < -zt:
        raise ValueError(f"evaluate_operator_null_ensemble requires non-negative operator, min={float(np.min(G))}")

    # Threshold G FIRST so density, degrees, weights, rho_orig, observed propagation, and null all use G_eff
    G_eff = np.where(G > zt, G, 0.0)

    def _eval_propagated_spectrum(D_mat: np.ndarray, Op: np.ndarray) -> Dict[str, Dict[str, Any]]:
        if propagator is not None:
            post = np.asarray(propagator(make_readonly_copy(D_mat), make_readonly_copy(Op)))
            return {
                "uncentered": analyze_operator_spectrum(post, collapse_top1_thresh=collapse_top1_thresh, center=False),
                "centered": analyze_operator_spectrum(post, collapse_top1_thresh=collapse_top1_thresh, center=True),
            }
        # Default 1-hop linear: evaluate SVD strictly on unit-scaled `prod_u = D_u @ O_u` (zero overflow,
        # zero positive-underflow masking across [1e-300, 1e300]), then rescale ONLY norms via frexp/ldexp.
        pk_d = float(np.max(np.abs(D_mat))) if D_mat.size > 0 else 0.0
        pk_o = float(np.max(np.abs(Op))) if Op.size > 0 else 0.0
        if pk_d == 0.0 or pk_o == 0.0:
            z_mat = np.zeros_like(D_mat)
            return {
                "uncentered": analyze_operator_spectrum(z_mat, collapse_top1_thresh=collapse_top1_thresh, center=False),
                "centered": analyze_operator_spectrum(z_mat, collapse_top1_thresh=collapse_top1_thresh, center=True),
            }
        D_u = D_mat / pk_d
        O_u = (Op / pk_o).T if transpose_op else (Op / pk_o)
        prod_u = D_u @ O_u
        res_pair: Dict[str, Dict[str, Any]] = {}
        for mode_name, do_center in (("uncentered", False), ("centered", True)):
            sp = analyze_operator_spectrum(prod_u, collapse_top1_thresh=collapse_top1_thresh, center=do_center)
            sn, ok_sn = _rescale_positive_norm_frexp(sp.get("spectral_norm"), pk_d, pk_o)
            fn, ok_fn = _rescale_positive_norm_frexp(sp.get("frob_norm"), pk_d, pk_o)
            sp["spectral_norm"] = sn
            sp["frob_norm"] = fn
            sp["all_finite"] = bool(sp.get("all_finite", False) and ok_sn and ok_fn)
            res_pair[mode_name] = sp
        return res_pair

    drive_spec = {
        "uncentered": analyze_operator_spectrum(X, collapse_top1_thresh=collapse_top1_thresh, center=False),
        "centered": analyze_operator_spectrum(X, collapse_top1_thresh=collapse_top1_thresh, center=True),
    }
    obs_spec = _eval_propagated_spectrum(X, G_eff)

    orig_mask = G_eff > 0.0
    orig_density = float(np.mean(orig_mask))
    orig_out_deg = np.sum(orig_mask, axis=1)
    orig_in_deg = np.sum(orig_mask, axis=0)
    rho_orig, rho_orig_s, pk_orig = _peak_scaled_spectral_radius(G_eff)
    w_orig_sorted = np.sort(G_eff[orig_mask])

    rng = np.random.default_rng(int(seed))
    null_specs_unc: List[Dict[str, Any]] = []
    null_specs_cen: List[Dict[str, Any]] = []
    density_errs: List[float] = []
    deg_l1_errs: List[int] = []
    rho_rel_errs: List[float] = []
    norm_shape_errs: List[float] = []
    abs_weight_errs: List[float] = []
    scale_factors: List[float] = []
    rewire_fracs: List[float] = []
    all_null_finite = True

    for _ in range(int(n_realizations)):
        G_null, scale, rw_frac = _generate_graph_preserving_nonneg_null(
            G_eff, rng, rewire_passes=int(rewire_passes)
        )
        if not bool(np.all(np.isfinite(G_null))):
            all_null_finite = False
        # Check density and degree strictly on G_null > 0.0 (never clamping edges back up to zero_thresh)
        null_mask = G_null > 0.0
        density_errs.append(abs(float(np.mean(null_mask)) - orig_density))
        deg_err = int(np.sum(np.abs(np.sum(null_mask, axis=1) - orig_out_deg))) + int(
            np.sum(np.abs(np.sum(null_mask, axis=0) - orig_in_deg))
        )
        deg_l1_errs.append(deg_err)

        # Verify spectral radius on the FINAL scaled G_null (scale-safe relative error)
        rho_null_final, rho_null_f_s, pk_null_f = _peak_scaled_spectral_radius(G_null)
        if rho_orig_s > 0.0 and pk_orig > 0.0:
            rho_null_in_orig_units = rho_null_f_s * (pk_null_f / pk_orig)
            rho_rel = float(abs(rho_null_in_orig_units - rho_orig_s) / rho_orig_s)
        else:
            rho_rel = 0.0 if (rho_null_f_s == 0.0) else float("inf")
        rho_rel_errs.append(rho_rel)
        if rho_null_final is None or not math.isfinite(rho_rel):
            all_null_finite = False

        # Separate normalized weight-shape error vs absolute weight shift error
        w_null_sorted = np.sort(G_null[null_mask])
        if w_orig_sorted.size == 0 and w_null_sorted.size == 0:
            norm_shape_errs.append(0.0)
            abs_weight_errs.append(0.0)
        elif w_orig_sorted.size == w_null_sorted.size and w_orig_sorted[-1] > 0.0 and w_null_sorted[-1] > 0.0:
            shape_err = float(
                np.max(np.abs((w_null_sorted / w_null_sorted[-1]) - (w_orig_sorted / w_orig_sorted[-1])))
            )
            abs_err = float(np.max(np.abs((w_null_sorted / pk_orig) - (w_orig_sorted / pk_orig))))
            norm_shape_errs.append(shape_err)
            abs_weight_errs.append(abs_err)
        else:
            norm_shape_errs.append(1.0)
            abs_weight_errs.append(1.0)

        scale_factors.append(scale)
        rewire_fracs.append(rw_frac)

        null_pair = _eval_propagated_spectrum(X, G_null)
        sp_u = null_pair["uncentered"]
        sp_c = null_pair["centered"]
        if not (sp_u.get("all_finite", False) and sp_c.get("all_finite", False)):
            all_null_finite = False
        null_specs_unc.append(sp_u)
        null_specs_cen.append(sp_c)

    def _summarize(obs_d: Dict[str, Any], null_list: List[Dict[str, Any]]) -> Dict[str, Any]:
        out_m: Dict[str, Any] = {}
        for key in ("top1_energy_frac", "top3_energy_frac", "rank90", "participation_ratio", "stable_rank"):
            raw_obs = obs_d.get(key)
            raw_nulls = [d.get(key) for d in null_list]
            if raw_obs is None or any(v is None for v in raw_nulls):
                out_m[key] = {
                    "observed": None,
                    "null_mean": None,
                    "null_std": None,
                    "null_min": None,
                    "null_max": None,
                    "observed_minus_null_mean": None,
                    "observed_z_score": None,
                }
                continue
            vals = np.array([float(v) for v in raw_nulls], dtype=np.float64)
            obs_v = float(raw_obs)
            if not (math.isfinite(obs_v) and bool(np.all(np.isfinite(vals)))):
                out_m[key] = {
                    "observed": None if not math.isfinite(obs_v) else obs_v,
                    "null_mean": None,
                    "null_std": None,
                    "null_min": None,
                    "null_max": None,
                    "observed_minus_null_mean": None,
                    "observed_z_score": None,
                }
                continue
            mu = float(np.mean(vals))
            sd = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0
            if sd > 1e-12:
                z: Optional[float] = float((obs_v - mu) / sd)
            elif abs(obs_v - mu) <= 1e-12:
                z = 0.0
            else:
                z = None
            out_m[key] = {
                "observed": obs_v,
                "null_mean": mu,
                "null_std": sd,
                "null_min": float(np.min(vals)),
                "null_max": float(np.max(vals)),
                "observed_minus_null_mean": float(obs_v - mu),
                "observed_z_score": z,
            }
        return out_m

    comparison = {
        "uncentered": _summarize(obs_spec["uncentered"], null_specs_unc),
        "centered": _summarize(obs_spec["centered"], null_specs_cen),
    }
    pres_audit = {
        "orig_density": orig_density,
        "orig_spectral_radius": rho_orig,
        "max_density_err": float(max(density_errs)),
        "max_degree_l1_err": int(max(deg_l1_errs)),
        "max_spectral_radius_rel_err": float(max(rho_rel_errs)) if math.isfinite(max(rho_rel_errs)) else None,
        "max_norm_weight_shape_rel_err": float(max(norm_shape_errs)),
        "max_abs_weight_rel_err": float(max(abs_weight_errs)),
        "weight_scale_factor_mean": float(np.mean(scale_factors)),
        "weight_scale_factor_std": float(np.std(scale_factors, ddof=1)) if len(scale_factors) > 1 else 0.0,
        "mean_edge_rewire_frac": float(np.mean(rewire_fracs)),
    }
    all_fin = (
        all_null_finite
        and drive_spec["uncentered"]["all_finite"]
        and drive_spec["centered"]["all_finite"]
        and obs_spec["uncentered"]["all_finite"]
        and obs_spec["centered"]["all_finite"]
        and (rho_orig is not None)
        and _all_numeric_finite_nl(comparison)
        and _all_numeric_finite_nl(pres_audit)
    )

    return {
        "all_finite": bool(all_fin),
        "drive_shape": [int(X_ro.shape[0]), int(X_ro.shape[1])],
        "operator_shape": [N, N],
        "n_realizations": int(n_realizations),
        "seed": int(seed),
        "transpose_op": bool(transpose_op),
        "custom_propagator": bool(propagator is not None),
        "drive_spectrum": drive_spec,
        "observed_spectrum": obs_spec,
        "comparison": comparison,
        "preservation_audit": pres_audit,
    }


def audit_clipped_population_probes(
    pre_act: np.ndarray,
    post_act: np.ndarray,
    labels: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    cross_modal_targets: Optional[np.ndarray] = None,
    clip_freq_thresh: float = 0.50,
    active_thresh: float = 1e-3,
    zero_thresh: float = 1e-12,
    n_subsamples: int = 10,
    ridge_alpha: float = 10.0,
    min_global_rel_std: float = 1e-12,
    seed: int = 0,
) -> Dict[str, Any]:
    """Capacity-matched probe audit of frequently clipped vs. surviving vs. combined neuron populations.

    Computes per-neuron clipping frequency strictly on `train_idx` (zero test-set leakage), partitions
    ever-active units into `frequently_clipped` (`clip_freq >= clip_freq_thresh`), `surviving`, and
    `combined`, and evaluates identical held-out `test_idx` probes at BOTH full dimensionality AND
    exact capacity-matched dimensionality `matched_dim = min(n_clipped, n_surviving)` across
    `n_subsamples` deterministic random subsets for both `pre_act` and `post_act` using train-only
    standardized Ridge (`standardize=True`) so amplitude scale never confounds population fairness.
    """
    cft = float(clip_freq_thresh)
    if not (math.isfinite(cft) and 0.0 <= cft <= 1.0):
        raise ValueError(f"clip_freq_thresh must be finite in [0, 1], got {clip_freq_thresh}")
    at = float(active_thresh)
    if not (math.isfinite(at) and at >= 0.0):
        raise ValueError(f"active_thresh must be finite and >= 0, got {active_thresh}")
    zt = float(zero_thresh)
    if not (math.isfinite(zt) and zt >= 0.0):
        raise ValueError(f"zero_thresh must be finite and >= 0, got {zero_thresh}")
    if isinstance(n_subsamples, bool) or int(n_subsamples) < 1:
        raise ValueError(f"n_subsamples must be an integer >= 1, got {n_subsamples}")
    alpha_f = float(ridge_alpha)
    if not (math.isfinite(alpha_f) and alpha_f > 0.0):
        raise ValueError(f"ridge_alpha must be finite and > 0, got {ridge_alpha}")
    m_rel = float(min_global_rel_std)
    if not (math.isfinite(m_rel) and m_rel >= 0.0):
        raise ValueError(f"min_global_rel_std must be finite and >= 0, got {min_global_rel_std}")

    pre_ro = make_readonly_copy(np.asarray(pre_act))
    post_ro = make_readonly_copy(np.asarray(post_act))
    if pre_ro.ndim != 2 or post_ro.ndim != 2 or pre_ro.shape != post_ro.shape:
        raise ValueError(f"pre_act and post_act must be matching 2D (N, F), got {pre_ro.shape} vs {post_ro.shape}")
    N, F = int(pre_ro.shape[0]), int(pre_ro.shape[1])
    lbl = np.asarray(labels)
    if lbl.shape[0] != N:
        raise ValueError(f"labels length {lbl.shape[0]} != N ({N})")
    tr_idx, te_idx = validate_disjoint_split_indices(train_idx, test_idx, N)
    cm = None if cross_modal_targets is None else np.asarray(cross_modal_targets, dtype=np.float64)
    if cm is not None and cm.shape[0] != N:
        raise ValueError(f"cross_modal_targets length {cm.shape[0]} != N ({N})")

    finite_ok = (
        bool(np.all(np.isfinite(pre_ro)))
        and bool(np.all(np.isfinite(post_ro)))
        and (True if cm is None else bool(np.all(np.isfinite(cm))))
    )
    if not finite_ok:
        return {
            "all_finite": False,
            "shape": [N, F],
            "n_train": int(tr_idx.size),
            "n_test": int(te_idx.size),
            "clip_freq_thresh": cft,
            "n_ever_active": 0,
            "n_frequently_clipped": 0,
            "n_surviving": 0,
            "matched_dim": 0,
            "n_subsamples": int(n_subsamples),
            "seed": int(seed),
            "per_neuron_clip_freq_summary": {},
            "full_dim_probes": {},
            "capacity_matched_probes": {},
        }

    pre_mag_tr = np.abs(pre_ro[tr_idx]).astype(np.float64, copy=False)
    post_mag_tr = np.abs(post_ro[tr_idx]).astype(np.float64, copy=False)
    act_pre_tr = pre_mag_tr > at
    zero_post_tr = post_mag_tr <= zt
    clipped_tr = act_pre_tr & zero_post_tr

    active_counts = np.sum(act_pre_tr, axis=0)
    clip_counts = np.sum(clipped_tr, axis=0)
    ever_active = active_counts > 0
    clip_freq = np.zeros(F, dtype=np.float64)
    clip_freq[ever_active] = clip_counts[ever_active].astype(np.float64) / active_counts[ever_active].astype(np.float64)

    clipped_units = np.nonzero(ever_active & (clip_freq >= cft))[0]
    surviving_units = np.nonzero(ever_active & (clip_freq < cft))[0]
    combined_units = np.nonzero(ever_active)[0]
    matched_dim = int(min(clipped_units.size, surviving_units.size))

    rng = np.random.default_rng(int(seed))

    had_nonfinite_probe = False

    def _sanitize_probe_dict(d: Dict[str, Any]) -> Dict[str, Any]:
        nonlocal had_nonfinite_probe
        clean: Dict[str, Any] = {}
        for k, v in d.items():
            if isinstance(v, (int, np.integer)):
                clean[k] = int(v)
            elif v is None:
                clean[k] = None
            else:
                fv = float(v)
                if math.isfinite(fv):
                    clean[k] = fv
                else:
                    clean[k] = None
                    had_nonfinite_probe = True
        return clean

    def _eval_subset(mat: np.ndarray, cols: np.ndarray) -> Dict[str, Any]:
        if cols.size == 0:
            res: Dict[str, Any] = {
                "plain_cen": 0.0,
                "ridge_clf": 0.0,
                "knn1_cos": 0.0,
                "n_active_features": 0,
                "n_dropped_features": 0,
            }
            if cm is not None:
                res["cross_modal_r2"] = 0.0
            return res
        sub = mat[:, cols]
        res = probe_linear_and_knn(
            sub[tr_idx], lbl[tr_idx], sub[te_idx], lbl[te_idx], ridge_alpha=alpha_f, min_global_rel_std=m_rel
        )
        if cm is not None:
            res["cross_modal_r2"] = ridge_regression_r2(
                sub[tr_idx],
                cm[tr_idx],
                sub[te_idx],
                cm[te_idx],
                ridge_alpha=alpha_f,
                standardize=True,
                min_global_rel_std=m_rel,
            )
        return _sanitize_probe_dict(res)

    pools = {
        "frequently_clipped": clipped_units,
        "surviving": surviving_units,
        "combined": combined_units,
    }

    # Pre-draw paired column subsets ONCE per pool so pre_act and post_act are compared on
    # identical column subsets (zero spurious Monte Carlo subset-sampling drift).
    pool_draws: Dict[str, List[np.ndarray]] = {}
    for pname, pool in pools.items():
        if matched_dim <= 0 or pool.size < matched_dim:
            pool_draws[pname] = []
        elif pool.size == matched_dim:
            pool_draws[pname] = [pool.copy()]
        else:
            pool_draws[pname] = [
                rng.choice(pool, size=matched_dim, replace=False)
                for _ in range(int(n_subsamples))
            ]

    def _eval_paired_draws(mat: np.ndarray, draw_list: List[np.ndarray], dim: int) -> Dict[str, Any]:
        if dim <= 0 or not draw_list:
            return {"dim": int(dim), "n_draws": 0, "metrics": {}}
        draws = [_eval_subset(mat, cols) for cols in draw_list]
        agg: Dict[str, Dict[str, Optional[float]]] = {}
        for k in draws[0].keys():
            raw_vals = [d[k] for d in draws]
            if any(v is None for v in raw_vals):
                agg[k] = {"mean": None, "std": None}
                continue
            vals = np.array([float(v) for v in raw_vals], dtype=np.float64)
            agg[k] = {
                "mean": float(np.mean(vals)),
                "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            }
        return {"dim": int(dim), "n_draws": len(draws), "metrics": agg}

    full_dim_probes: Dict[str, Dict[str, Any]] = {"pre_act": {}, "post_act": {}}
    matched_dim_probes: Dict[str, Dict[str, Any]] = {"pre_act": {}, "post_act": {}}
    for stage_name, mat in (("pre_act", pre_ro), ("post_act", post_ro)):
        for pname, pool in pools.items():
            full_dim_probes[stage_name][pname] = {
                "dim": int(pool.size),
                "metrics": _eval_subset(mat, pool),
            }
            matched_dim_probes[stage_name][pname] = _eval_paired_draws(mat, pool_draws[pname], matched_dim)

    ea_freqs = clip_freq[ever_active]
    all_fin = (not had_nonfinite_probe) and _all_numeric_finite_nl(full_dim_probes) and _all_numeric_finite_nl(matched_dim_probes)
    return {
        "all_finite": bool(all_fin),
        "shape": [N, F],
        "n_train": int(tr_idx.size),
        "n_test": int(te_idx.size),
        "clip_freq_thresh": cft,
        "n_ever_active": int(combined_units.size),
        "n_frequently_clipped": int(clipped_units.size),
        "n_surviving": int(surviving_units.size),
        "matched_dim": matched_dim,
        "n_subsamples": int(n_subsamples),
        "seed": int(seed),
        "per_neuron_clip_freq_summary": {
            "mean": float(np.mean(ea_freqs)) if ea_freqs.size > 0 else 0.0,
            "median": float(np.median(ea_freqs)) if ea_freqs.size > 0 else 0.0,
            "p90": float(np.quantile(ea_freqs, 0.90)) if ea_freqs.size > 0 else 0.0,
            "frac_never_clipped": float(np.mean(ea_freqs <= 1e-12)) if ea_freqs.size > 0 else 0.0,
            "frac_always_clipped": float(np.mean(ea_freqs >= 1.0 - 1e-12)) if ea_freqs.size > 0 else 0.0,
        },
        "full_dim_probes": full_dim_probes,
        "capacity_matched_probes": matched_dim_probes,
    }


def analyze_coupling_graph(
    weights: np.ndarray,
    *,
    zero_thresh: float = 1e-12,
    group_labels: Optional[np.ndarray] = None,
    max_cap: Optional[float] = None,
    sat_frac_thresh: float = 0.95,
) -> Dict[str, Any]:
    """Analyze topology, E/I balance, hub concentration, saturation, and community/bridge structure of a coupling matrix."""
    zt = float(zero_thresh)
    if not (math.isfinite(zt) and zt >= 0.0):
        raise ValueError(f"zero_thresh must be finite and >= 0, got {zero_thresh}")
    sft = float(sat_frac_thresh)
    if not (math.isfinite(sft) and 0.0 < sft <= 1.0):
        raise ValueError(f"sat_frac_thresh must be finite in (0, 1], got {sat_frac_thresh}")
    if max_cap is not None and not (math.isfinite(float(max_cap)) and float(max_cap) > 0.0):
        raise ValueError(f"max_cap must be finite and > 0 when provided, got {max_cap}")

    W_ro = make_readonly_copy(np.asarray(weights))
    if W_ro.ndim != 2 or W_ro.shape[0] != W_ro.shape[1]:
        raise ValueError(f"analyze_coupling_graph expects square 2D (N, N) array, got shape={W_ro.shape}")
    if np.iscomplexobj(W_ro):
        raise ValueError("analyze_coupling_graph requires a real coupling matrix, got complex dtype")
    N = int(W_ro.shape[0])
    W = np.asarray(W_ro, dtype=np.float64)
    if N == 0:
        return {"num_nodes": 0, "all_finite": True}
    if not bool(np.all(np.isfinite(W))):
        return {"num_nodes": N, "all_finite": False}

    abs_W = np.abs(W)
    nz_mask = abs_W > zt
    W_eff = np.where(nz_mask, W, 0.0)
    abs_W_eff = np.where(nz_mask, abs_W, 0.0)
    n_nz = int(np.sum(nz_mask))
    density = float(n_nz / (N * N))
    out_deg = np.sum(nz_mask, axis=1).astype(np.float64)
    in_deg = np.sum(nz_mask, axis=0).astype(np.float64)
    active_nodes = (out_deg > 0) | (in_deg > 0)

    # Peak-scale W_eff before norm, outer product, and eigvals (overflow/underflow-safe at 1e200 & 1e-200)
    peak = float(np.max(abs_W_eff)) if n_nz > 0 else 0.0
    if peak > 0.0:
        W_s = W_eff / peak
        abs_W_s = abs_W_eff / peak
        frob_s = float(np.linalg.norm(W_s))
        sym_rel_err = float(np.linalg.norm(W_s - W_s.T) / frob_s) if frob_s > 0.0 else 0.0
        out_str_s = np.sum(abs_W_s, axis=1)
        in_str_s = np.sum(abs_W_s, axis=0)
        pos_mask = W_eff > 0.0
        neg_mask = W_eff < 0.0
        pos_cnt = int(np.sum(pos_mask))
        neg_cnt = int(np.sum(neg_mask))
        pos_sum_s = float(np.sum(W_s[pos_mask])) if pos_cnt > 0 else 0.0
        neg_sum_s = float(np.sum(-W_s[neg_mask])) if neg_cnt > 0 else 0.0
        tot_abs_s = pos_sum_s + neg_sum_s
        with np.errstate(over="ignore"):
            pos_sum_raw = float(pos_sum_s * peak)
            neg_sum_raw = float(neg_sum_s * peak)
        pos_sum: Optional[float] = pos_sum_raw if math.isfinite(pos_sum_raw) else None
        neg_sum: Optional[float] = neg_sum_raw if math.isfinite(neg_sum_raw) else None
        ei_balance = float((pos_sum_s - neg_sum_s) / tot_abs_s) if tot_abs_s > 0.0 else 0.0
        k_top = max(1, int(math.ceil(0.10 * N)))
        sorted_str_s = np.sort(out_str_s)[::-1]
        top10_share = float(np.sum(sorted_str_s[:k_top]) / tot_abs_s) if tot_abs_s > 0.0 else 0.0
    else:
        abs_W_s = np.zeros_like(abs_W_eff)
        sym_rel_err = 0.0
        out_str_s = np.zeros(N, dtype=np.float64)
        in_str_s = np.zeros(N, dtype=np.float64)
        pos_cnt = 0
        neg_cnt = 0
        tot_abs_s = 0.0
        pos_sum = 0.0
        neg_sum = 0.0
        ei_balance = 0.0
        top10_share = 0.0

    med_out = float(np.median(out_deg))
    max_out = float(np.max(out_deg))
    if max_out == 0.0:
        max_to_med_out: Optional[float] = 0.0
    elif med_out == 0.0:
        max_to_med_out = None
    else:
        max_to_med_out = float(max_out / med_out)

    # Edge saturation (scale-safe)
    cap = float(max_cap) if max_cap is not None else peak
    if n_nz > 0 and cap > 0.0:
        sat_frac = float(np.mean((abs_W_eff[nz_mask] / cap) >= sft))
    else:
        sat_frac = 0.0

    # Spectral radius strictly on thresholded, peak-scaled W_eff
    rho, _, _ = _peak_scaled_spectral_radius(W_eff)

    out: Dict[str, Any] = {
        "num_nodes": N,
        "all_finite": True,
        "num_nonzero_edges": n_nz,
        "density": density,
        "active_node_frac": float(np.mean(active_nodes)),
        "symmetry_rel_error": sym_rel_err,
        "spectral_radius": rho,
        "ei_balance": {
            "pos_edge_count": pos_cnt,
            "neg_edge_count": neg_cnt,
            "pos_edge_frac": float(pos_cnt / n_nz) if n_nz > 0 else 0.0,
            "neg_edge_frac": float(neg_cnt / n_nz) if n_nz > 0 else 0.0,
            "pos_weight_sum": pos_sum,
            "neg_weight_sum": neg_sum,
            "signed_balance": ei_balance,
        },
        "hub_concentration": {
            "out_degree_gini": gini_coefficient(out_deg),
            "in_degree_gini": gini_coefficient(in_deg),
            "out_strength_gini": gini_coefficient(out_str_s),
            "in_strength_gini": gini_coefficient(in_str_s),
            "top10pct_hub_weight_share": top10_share,
            "max_to_median_out_degree": max_to_med_out,
        },
        "edge_saturation": {
            "cap_used": cap,
            "sat_frac_thresh": sft,
            "saturated_edge_frac": sat_frac,
        },
    }

    if group_labels is not None:
        g_arr = np.asarray(group_labels)
        if g_arr.shape != (N,):
            raise ValueError(f"group_labels must have shape ({N},), got {g_arr.shape}")
        same_grp = g_arr[:, None] == g_arr[None, :]
        diff_grp = ~same_grp
        n_same_slots = int(np.sum(same_grp))
        n_diff_slots = int(np.sum(diff_grp))
        within_dens = float(np.sum(nz_mask & same_grp) / n_same_slots) if n_same_slots > 0 else 0.0
        bridge_dens = float(np.sum(nz_mask & diff_grp) / n_diff_slots) if n_diff_slots > 0 else 0.0
        bridge_w_frac = float(np.sum(abs_W_s[diff_grp]) / tot_abs_s) if tot_abs_s > 0.0 else 0.0
        # Weighted directed Newman modularity Q on peak-scaled |W_s| (overflow-safe; Q == 0.0 for 1 group)
        if tot_abs_s > 0.0:
            expected_s = np.outer(out_str_s / tot_abs_s, in_str_s)
            mod_q = float(np.sum((abs_W_s - expected_s)[same_grp]) / tot_abs_s)
        else:
            mod_q = 0.0
        wb_ratio: Optional[float] = (
            float(within_dens / bridge_dens) if (n_diff_slots > 0 and bridge_dens > 0.0) else None
        )
        out["community_structure"] = {
            "num_groups": int(np.unique(g_arr).size),
            "within_group_density": within_dens,
            "bridge_edge_density": bridge_dens,
            "bridge_weight_frac": bridge_w_frac,
            "within_to_bridge_density_ratio": wb_ratio,
            "modularity_Q": mod_q,
        }

    out["all_finite"] = bool(
        (rho is not None) and (pos_sum is not None) and (neg_sum is not None) and _all_numeric_finite_nl(out)
    )
    return out


def audit_gating_utilization(
    *,
    branch_sizes: Optional[Sequence[int]] = None,
    gate_values: Optional[np.ndarray] = None,
    pre_gate: Optional[np.ndarray] = None,
    post_gate: Optional[np.ndarray] = None,
    sat_low: float = 0.05,
    sat_high: float = 0.95,
    zero_thresh: float = 1e-12,
) -> Dict[str, Any]:
    """Audit conjunctive-gating utilization vs. singleton/bypass collapse and saturation.

    Accepts any combination of:
      - `branch_sizes`: sequence of positive integer input fan-ins (`>= 1`) per branch/gate (`1` => singleton).
      - `gate_values`: real 1D `(G,)` or 2D `(B, G)` gate activations.
      - `pre_gate` & `post_gate`: matching real or complex arrays before/after gating to quantify
        scale-safe causal modulation plus `complex_real_corr` and `complex_mag_corr` (`None` on constant).
    """
    if branch_sizes is None and gate_values is None and pre_gate is None and post_gate is None:
        raise ValueError("Provide at least one of branch_sizes, gate_values, or (pre_gate, post_gate)")
    if (pre_gate is None) != (post_gate is None):
        raise ValueError("pre_gate and post_gate must both be provided together")
    sl = float(sat_low)
    sh = float(sat_high)
    if not (math.isfinite(sl) and math.isfinite(sh) and sl < sh):
        raise ValueError(f"sat_low and sat_high must be finite with sat_low < sat_high, got {sat_low}, {sat_high}")
    zt = float(zero_thresh)
    if not (math.isfinite(zt) and zt >= 0.0):
        raise ValueError(f"zero_thresh must be finite and >= 0, got {zero_thresh}")

    out: Dict[str, Any] = {"all_finite": True}

    if branch_sizes is not None:
        bs_list = list(branch_sizes)
        for v in bs_list:
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)):
                raise ValueError(f"branch_sizes must contain integers >= 1, got {v!r} ({type(v).__name__})")
            if int(v) < 1:
                raise ValueError(f"branch_sizes entries must be >= 1, got {v!r}")
        bs = np.asarray(bs_list, dtype=np.int64)
        n_br = int(bs.size)
        if n_br == 0:
            out["topology"] = {
                "num_branches": 0,
                "singleton_branch_count": 0,
                "singleton_branch_frac": 0.0,
                "multi_input_branch_count": 0,
                "multi_input_branch_frac": 0.0,
                "mean_branch_size": 0.0,
                "max_branch_size": 0,
                "singleton_bypass_collapse_flag": False,
            }
        else:
            n_sing = int(np.sum(bs == 1))
            n_multi = int(np.sum(bs >= 2))
            sing_frac = float(n_sing / n_br)
            out["topology"] = {
                "num_branches": n_br,
                "singleton_branch_count": n_sing,
                "singleton_branch_frac": sing_frac,
                "multi_input_branch_count": n_multi,
                "multi_input_branch_frac": float(n_multi / n_br),
                "mean_branch_size": float(np.mean(bs)),
                "max_branch_size": int(np.max(bs)),
                "singleton_bypass_collapse_flag": bool(sing_frac >= 0.99),
            }

    if gate_values is not None:
        G_raw = np.asarray(gate_values)
        if np.iscomplexobj(G_raw):
            raise ValueError("gate_values must be real-valued, got complex dtype")
        G_ro = make_readonly_copy(G_raw.astype(np.float64, copy=False))
        if G_ro.ndim == 1:
            G2 = G_ro[None, :]
        elif G_ro.ndim == 2:
            G2 = G_ro
        else:
            raise ValueError(f"gate_values must be 1D or 2D, got ndim={G_ro.ndim}")
        if not bool(np.all(np.isfinite(G2))):
            out["all_finite"] = False
            out["gate_activations"] = {"all_finite": False}
        elif G2.size == 0:
            out["gate_activations"] = {"num_entries": 0, "all_finite": True}
        else:
            low_f = float(np.mean(G2 <= sl))
            high_f = float(np.mean(G2 >= sh))
            mid_f = float(np.mean((G2 > sl) & (G2 < sh)))
            dead_u = float(np.mean(np.all(np.abs(G2) <= zt, axis=0)))
            g_peak = float(np.max(np.abs(G2)))
            if g_peak > 0.0:
                G2_s = G2 / g_peak
                g_mean_raw = float(np.mean(G2_s) * g_peak)
                g_std_raw = float(np.std(G2_s) * g_peak)
                g_mean: Optional[float] = g_mean_raw if math.isfinite(g_mean_raw) else None
                g_std: Optional[float] = g_std_raw if math.isfinite(g_std_raw) else None
            else:
                g_mean = 0.0
                g_std = 0.0
            g_fin = (g_mean is not None) and (g_std is not None)
            if not g_fin:
                out["all_finite"] = False
            out["gate_activations"] = {
                "all_finite": g_fin,
                "shape": [int(s) for s in G_ro.shape],
                "num_entries": int(G2.size),
                "mean": g_mean,
                "std": g_std,
                "sat_low_frac": low_f,
                "sat_high_frac": high_f,
                "total_saturated_frac": float(low_f + high_f),
                "midband_active_frac": mid_f,
                "dead_gate_unit_frac": dead_u,
            }

    if pre_gate is not None and post_gate is not None:
        pre_ro = make_readonly_copy(np.asarray(pre_gate))
        post_ro = make_readonly_copy(np.asarray(post_gate))
        if pre_ro.shape != post_ro.shape:
            raise ValueError(f"pre_gate and post_gate shapes must match, got {pre_ro.shape} vs {post_ro.shape}")
        is_c = bool(np.iscomplexobj(pre_ro) or np.iscomplexobj(post_ro))
        a = np.asarray(pre_ro, dtype=np.complex128 if is_c else np.float64).ravel()
        b = np.asarray(post_ro, dtype=np.complex128 if is_c else np.float64).ravel()
        if not (bool(np.all(np.isfinite(a))) and bool(np.all(np.isfinite(b)))):
            out["all_finite"] = False
            out["causal_modulation"] = {"all_finite": False}
        elif a.size == 0:
            out["causal_modulation"] = {
                "all_finite": True,
                "rel_l2_modulation": 0.0,
                "max_abs_diff": 0.0,
                "pearson_corr": None,
                "complex_real_corr": None,
                "complex_mag_corr": None,
                "effective_noop_flag": True,
            }
        else:
            # Peak-scale (a, b) together so 1e200 and 1e-200 never overflow/underflow norms or correlations
            scale_ab = max(float(np.max(np.abs(a))), float(np.max(np.abs(b))))
            if scale_ab == 0.0:
                out["causal_modulation"] = {
                    "all_finite": True,
                    "rel_l2_modulation": 0.0,
                    "max_abs_diff": 0.0,
                    "pearson_corr": None,
                    "complex_real_corr": None,
                    "complex_mag_corr": None,
                    "effective_noop_flag": True,
                }
            else:
                a_s = a / scale_ab
                b_s = b / scale_ab
                diff_s = b_s - a_s
                norm_a_s = float(np.linalg.norm(a_s))
                norm_d_s = float(np.linalg.norm(diff_s))
                if norm_a_s > 0.0:
                    rel_mod: Optional[float] = float(norm_d_s / norm_a_s)
                    noop_flag = bool(rel_mod <= 1e-6)
                elif norm_d_s == 0.0:
                    rel_mod = 0.0
                    noop_flag = True
                else:
                    rel_mod = None
                    noop_flag = False

                with np.errstate(over="ignore"):
                    max_abs_diff_raw = float(np.max(np.abs(diff_s)) * scale_ab)
                max_abs_diff: Optional[float] = max_abs_diff_raw if math.isfinite(max_abs_diff_raw) else None

                # True complex (or real) mean-centered Hermitian inner-product correlation:
                # complex_real_corr = Re(<a-a_bar, b-b_bar>) / (||a-a_bar|| ||b-b_bar||)
                # complex_mag_corr  = |<a-a_bar, b-b_bar>|  / (||a-a_bar|| ||b-b_bar||)
                ac = a_s - np.mean(a_s)
                bc = b_s - np.mean(b_s)
                na = float(np.linalg.norm(ac))
                nb = float(np.linalg.norm(bc))
                norm_b_s = float(np.linalg.norm(b_s))
                # A vector is "constant" only when its spread is at the rounding floor of the
                # centering operation. Comparing the centered norm to the FULL norm (as before)
                # declares any DC/AC ratio >= 1e12 constant, which is false and silently drops a
                # perfectly well-defined correlation.
                _eps = np.finfo(np.float64).eps
                _spread_a = na / math.sqrt(max(a_s.size, 1))
                _spread_b = nb / math.sqrt(max(b_s.size, 1))
                const_a = bool(_spread_a <= 16.0 * _eps * max(float(np.max(np.abs(a_s))), 1e-300))
                const_b = bool(_spread_b <= 16.0 * _eps * max(float(np.max(np.abs(b_s))), 1e-300))
                if const_a or const_b:
                    c_real: Optional[float] = None
                    c_mag: Optional[float] = None
                else:
                    c_corr = np.vdot(ac, bc) / (na * nb)
                    c_real = float(np.clip(float(np.real(c_corr)), -1.0, 1.0))
                    c_mag = float(np.clip(float(abs(c_corr)), 0.0, 1.0))

                cm_fin = (max_abs_diff is not None) and _all_numeric_finite_nl(
                    [rel_mod, max_abs_diff, c_real, c_mag]
                )
                if not cm_fin:
                    out["all_finite"] = False
                out["causal_modulation"] = {
                    "all_finite": cm_fin,
                    "rel_l2_modulation": rel_mod,
                    "max_abs_diff": max_abs_diff,
                    "pearson_corr": c_real,
                    "complex_real_corr": c_real,
                    "complex_mag_corr": c_mag,
                    "effective_noop_flag": noop_flag,
                }

    return out
