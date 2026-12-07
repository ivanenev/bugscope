"""Layer 3 — Learning Inspection (Architecture-Independent).

Inspects what changes over time across training steps/rounds, which structures change,
how localized vs global those updates are, and whether those changes preserve or destroy
useful distinctions (class separability, speaker invariance, template diversity, active
path/unit survival, and cross-modal alignment).
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bugscope.contracts import LearningSnapshot
from bugscope.network_layer import analyze_cross_modal_overlap
from bugscope.probes import (
    effective_svd_rank,
    flatten_real_features,
    gini_coefficient,
    pairwise_unit_cosine_stats,
    plain_cen_accuracy,
    variance_explained_eta2,
    variance_explained_omega2,
    vec_diff_metrics,
)


def _stratified_split_indices(
    y: np.ndarray,
    groups: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, str]:
    """Deterministic stratified train/test split (eliminates cyclic parity bugs like X[::2]).

    If `groups` has >= 2 groups and a clean group-held-out split preserves every class in both
    halves, uses group-held-out splitting (zero speaker leakage). Otherwise alternates indices
    strictly *within each class* so every class is represented 50/50 in train and test.
    """
    ya = np.asarray(y)
    classes = sorted(set(ya.tolist()), key=str)
    if groups is not None:
        ga = np.asarray(groups)
        uniq_g = sorted(set(ga.tolist()), key=str)
        if len(uniq_g) >= 2:
            tr_groups = set(uniq_g[0::2])
            te_groups = set(uniq_g[1::2])
            tr_idx = np.where(np.isin(ga, list(tr_groups)))[0]
            te_idx = np.where(np.isin(ga, list(te_groups)))[0]
            if (
                tr_idx.size > 0
                and te_idx.size > 0
                and set(ya[tr_idx].tolist()) == set(classes)
                and set(ya[te_idx].tolist()) == set(classes)
            ):
                return tr_idx, te_idx, "group_holdout"

    tr_list: List[int] = []
    te_list: List[int] = []
    for c in classes:
        c_idx = np.where(ya == c)[0]
        if c_idx.size == 1:
            tr_list.append(int(c_idx[0]))
        else:
            tr_list.extend(int(i) for i in c_idx[0::2].tolist())
            te_list.extend(int(i) for i in c_idx[1::2].tolist())
    return np.asarray(tr_list, dtype=np.int64), np.asarray(te_list, dtype=np.int64), "class_stratified"


def _align_axis0_by_unit_ids(
    a: np.ndarray,
    b: np.ndarray,
    ids_a: Sequence[Any],
    ids_b: Sequence[Any],
    *,
    group_name: str,
) -> Tuple[np.ndarray, np.ndarray, int, int, int]:
    """Align two tensors strictly along axis 0 by matching unique `unit_ids`.

    Eliminates positional-shift fake drift when units are inserted mid-array, pruned, or reordered.
    Returns `(a_shared, b_shared, n_shared, n_added, n_removed)`.
    """
    if a.ndim == 0 or b.ndim == 0:
        raise ValueError(f"unit_ids alignment for group {group_name!r} requires ndim >= 1 tensors.")
    la = list(ids_a)
    lb = list(ids_b)
    if len(la) != int(a.shape[0]):
        raise ValueError(
            f"unit_ids length mismatch for group {group_name!r}: len(ids_a)={len(la)} != a.shape[0]={a.shape[0]}"
        )
    if len(lb) != int(b.shape[0]):
        raise ValueError(
            f"unit_ids length mismatch for group {group_name!r}: len(ids_b)={len(lb)} != b.shape[0]={b.shape[0]}"
        )
    if len(set(la)) != len(la):
        raise ValueError(f"Duplicate unit_ids in reference snapshot for group {group_name!r}.")
    if len(set(lb)) != len(lb):
        raise ValueError(f"Duplicate unit_ids in current snapshot for group {group_name!r}.")

    b_idx_map = {uid: i for i, uid in enumerate(lb)}
    idx_a: List[int] = []
    idx_b: List[int] = []
    for i, uid in enumerate(la):
        j = b_idx_map.get(uid)
        if j is not None:
            idx_a.append(i)
            idx_b.append(j)

    n_shared = len(idx_a)
    n_added = len(lb) - n_shared
    n_removed = len(la) - n_shared

    if n_shared == 0:
        empty_shape_a = (0,) + a.shape[1:]
        empty_shape_b = (0,) + b.shape[1:]
        return np.zeros(empty_shape_a, dtype=a.dtype), np.zeros(empty_shape_b, dtype=b.dtype), 0, n_added, n_removed

    a_sel = a[np.asarray(idx_a, dtype=np.int64)]
    b_sel = b[np.asarray(idx_b, dtype=np.int64)]
    if a_sel.shape != b_sel.shape:
        if a_sel.ndim == b_sel.ndim:
            sl = (slice(None),) + tuple(slice(0, min(da, db)) for da, db in zip(a_sel.shape[1:], b_sel.shape[1:]))
            a_sel, b_sel = a_sel[sl], b_sel[sl]
        else:
            n = min(a_sel.size, b_sel.size)
            a_sel, b_sel = a_sel.ravel()[:n], b_sel.ravel()[:n]
    return a_sel, b_sel, n_shared, n_added, n_removed


def _compare_param_tensors(
    init_arr: np.ndarray,
    prev_arr: np.ndarray,
    curr_arr: np.ndarray,
    *,
    init_ids: Optional[Sequence[Any]] = None,
    prev_ids: Optional[Sequence[Any]] = None,
    curr_ids: Optional[Sequence[Any]] = None,
    group_name: str = "",
    change_eps: float = 1e-7,
) -> Dict[str, Any]:
    """Compare parameter tensor at current step against init and previous snapshot.

    Supports both exact `unit_ids`-keyed alignment (preventing positional-shift fake drift under
    mid-array growth/pruning/reordering) and legacy positional slicing when `unit_ids` is omitted.
    """
    a0 = np.asarray(init_arr)
    ap = np.asarray(prev_arr)
    ac = np.asarray(curr_arr)

    def _shared_slice(x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if x.shape == y.shape:
            return x, y
        if x.ndim == y.ndim:
            sl = tuple(slice(0, min(dx, dy)) for dx, dy in zip(x.shape, y.shape))
            return x[sl], y[sl]
        n = min(x.size, y.size)
        return x.ravel()[:n], y.ravel()[:n]

    use_uid_init = (init_ids is not None and curr_ids is not None and a0.ndim >= 1 and ac.ndim >= 1)
    use_uid_prev = (prev_ids is not None and curr_ids is not None and ap.ndim >= 1 and ac.ndim >= 1)

    if use_uid_init:
        s0, sc0, n_sh_init, n_add_init, n_rem_init = _align_axis0_by_unit_ids(
            a0, ac, init_ids, curr_ids, group_name=group_name
        )
    else:
        s0, sc0 = _shared_slice(a0, ac)
        n_sh_init = int(min(a0.shape[0], ac.shape[0])) if (a0.ndim >= 1 and ac.ndim >= 1) else 0
        n_add_init = max(0, int(ac.shape[0]) - n_sh_init) if ac.ndim >= 1 else 0
        n_rem_init = max(0, int(a0.shape[0]) - n_sh_init) if a0.ndim >= 1 else 0

    if use_uid_prev:
        sp, scp, _, _, _ = _align_axis0_by_unit_ids(
            ap, ac, prev_ids, curr_ids, group_name=group_name
        )
    else:
        sp, scp = _shared_slice(ap, ac)

    d_init = vec_diff_metrics(s0, sc0)
    d_step = vec_diff_metrics(sp, scp)

    delta_init = np.abs(sc0 - s0)
    delta_step = np.abs(scp - sp)

    if a0.size == 0:
        growth_ratio = float("inf") if ac.size > 0 else 1.0
    else:
        growth_ratio = float(ac.size / a0.size)

    empty_shared = (s0.size == 0)
    out: Dict[str, Any] = {
        "alignment_mode": "unit_id" if use_uid_init else "positional",
        "n_shared_units": int(n_sh_init),
        "n_added_units": int(n_add_init),
        "n_removed_units": int(n_rem_init),
        "n_elements_curr": int(ac.size),
        "n_elements_init": int(a0.size),
        "growth_ratio": growth_ratio,
        "drift_l2_from_init": d_init["l2_diff"],
        "drift_rel_l2_from_init": d_init["rel_l2_diff"],
        "drift_max_abs_from_init": d_init["max_abs_diff"],
        "cos_with_init": float("nan") if empty_shared else d_init["cos_sim"],
        "abs_cos_with_init": float("nan") if empty_shared else d_init["abs_cos_sim"],
        "step_delta_l2": d_step["l2_diff"],
        "step_delta_rel_l2": d_step["rel_l2_diff"],
        "frac_changed_from_init": float(np.mean(delta_init > change_eps)) if delta_init.size else 0.0,
        "frac_changed_this_step": float(np.mean(delta_step > change_eps)) if delta_step.size else 0.0,
        "update_gini_from_init": gini_coefficient(delta_init),
        "update_gini_this_step": gini_coefficient(delta_step),
    }

    # Per-unit drift & crowding when first axis indexes units/filters/kernels (ndim >= 2, M >= 2)
    if ac.ndim >= 2 and ac.shape[0] >= 2:
        if a0.ndim == ac.ndim and s0.ndim >= 2 and sc0.ndim >= 2:
            M_shared = int(min(s0.shape[0], sc0.shape[0]))
            if M_shared > 0:
                u_drifts = [
                    float(np.linalg.norm(sc0[i].ravel() - s0[i].ravel()))
                    for i in range(M_shared)
                ]
                out["per_unit_drift_mean"] = float(np.mean(u_drifts))
                out["per_unit_drift_max"] = float(np.max(u_drifts))
                out["frac_units_changed_from_init"] = float(np.mean(np.asarray(u_drifts) > change_eps))
            else:
                out["per_unit_drift_mean"] = 0.0
                out["per_unit_drift_max"] = 0.0
                out["frac_units_changed_from_init"] = 0.0
        crowd = pairwise_unit_cosine_stats(ac)
        out["crowding_mean_abs_cos"] = crowd["mean_abs_cos"]
        out["crowding_p90_abs_cos"] = crowd["p90_abs_cos"]
        out["crowding_max_abs_cos"] = crowd["max_abs_cos"]
        out["crowding_frac_gt_0p8"] = crowd["frac_gt_0p8"]

    return out


def inspect_learning_trajectory(
    snapshots: Sequence[LearningSnapshot],
    *,
    cross_modal_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    change_eps: float = 1e-7,
    sat_tol: float = 1e-3,
    seed: int = 0,
) -> Dict[str, Any]:
    """Audit structural and functional changes across a sequence of `LearningSnapshot`s."""
    if len(snapshots) < 2:
        raise ValueError("inspect_learning_trajectory requires at least 2 chronological snapshots.")

    ordered = sorted(snapshots, key=lambda s: s.step)
    init_snap = ordered[0]
    group_names = sorted(set().union(*(s.parameter_groups.keys() for s in ordered)))

    param_trajectories: Dict[str, List[Dict[str, Any]]] = {g: [] for g in group_names}
    distinction_trajectories: Dict[str, List[Dict[str, Any]]] = {}
    cross_modal_trajectories: Dict[str, List[Dict[str, Any]]] = {}
    metric_trajectory: List[Dict[str, Any]] = []

    # Auto-infer cross-modal pairs across the UNION of all snapshots (handles N=0->N>0 & late modalities!)
    inferred_pairs: List[Tuple[str, str]] = list(cross_modal_pairs) if cross_modal_pairs is not None else []
    if cross_modal_pairs is None:
        seen_pairs: set[Tuple[str, str]] = set()
        for snap in ordered:
            mods_s = sorted(snap.eval_representations.keys())
            for i in range(len(mods_s)):
                for j in range(i + 1, len(mods_s)):
                    pair = (mods_s[i], mods_s[j])
                    if pair in seen_pairs:
                        continue
                    ra = snap.eval_representations[mods_s[i]]
                    rb = snap.eval_representations[mods_s[j]]
                    xa = flatten_real_features(ra["X"])
                    xb = flatten_real_features(rb["X"])
                    shared_cls = set(np.asarray(ra["y"]).tolist()).intersection(set(np.asarray(rb["y"]).tolist()))
                    if xa.shape[1] == xb.shape[1] and xa.shape[1] > 0 and len(shared_cls) >= 2:
                        seen_pairs.add(pair)
                        inferred_pairs.append(pair)

    init_distinctions: Dict[str, Dict[str, float]] = {}
    first_seen_size: Dict[str, int] = {}
    first_nonempty_param: Dict[str, np.ndarray] = {}
    first_nonempty_ids: Dict[str, Sequence[Any]] = {}
    prev_seen_param: Dict[str, np.ndarray] = {}
    prev_seen_ids: Dict[str, Optional[Sequence[Any]]] = {}
    first_seen_mask: Dict[str, np.ndarray] = {}
    first_seen_mask_ids: Dict[str, Optional[Sequence[Any]]] = {}

    for idx, snap in enumerate(ordered):
        metric_trajectory.append({"step": int(snap.step), "label": snap.label, "metrics": dict(snap.metrics)})

        # 1. Structural parameter trajectories:
        #    Anchor drift against the FIRST NON-EMPTY snapshot (so 0->grown->overwritten detects overwrite!)
        #    while preserving true `n_elements_init` from the very first snapshot where g appeared.
        for g in group_names:
            if g not in snap.parameter_groups:
                continue
            curr_arr = snap.parameter_groups[g]
            curr_ids = snap.unit_ids.get(g) if hasattr(snap, "unit_ids") else None
            if g not in first_seen_size:
                first_seen_size[g] = int(np.asarray(curr_arr).size)
            if g not in first_nonempty_param and np.asarray(curr_arr).size > 0:
                first_nonempty_param[g] = curr_arr
                if curr_ids is not None:
                    first_nonempty_ids[g] = curr_ids
            init_arr = first_nonempty_param.get(g, curr_arr)
            init_ids = first_nonempty_ids.get(g)
            prev_arr = prev_seen_param.get(g, curr_arr)
            prev_ids = prev_seen_ids.get(g, curr_ids)
            prev_seen_param[g] = curr_arr
            prev_seen_ids[g] = curr_ids

            rec = _compare_param_tensors(
                init_arr,
                prev_arr,
                curr_arr,
                init_ids=init_ids,
                prev_ids=prev_ids,
                curr_ids=curr_ids,
                group_name=g,
                change_eps=change_eps,
            )
            true_n0 = first_seen_size[g]
            rec["n_elements_init"] = true_n0
            rec["growth_ratio"] = (
                (float("inf") if rec["n_elements_curr"] > 0 else 1.0)
                if true_n0 == 0
                else float(rec["n_elements_curr"] / true_n0)
            )
            rec["step"] = int(snap.step)
            rec["label"] = snap.label

            if g in snap.active_masks:
                am = np.asarray(snap.active_masks[g], dtype=bool).ravel()
                # Anchor against the FIRST NON-EMPTY mask so empty->born->collapsed detects newly_dead_frac!
                if g not in first_seen_mask and am.size > 0:
                    first_seen_mask[g] = am
                    first_seen_mask_ids[g] = curr_ids
                rec["active_frac"] = float(np.mean(am)) if am.size else 0.0
                rec["dead_frac"] = float(1.0 - rec["active_frac"]) if am.size else 0.0
                am0 = first_seen_mask.get(g)
                am0_ids = first_seen_mask_ids.get(g)
                if am0 is not None and am.size > 0:
                    if am0_ids is not None and curr_ids is not None and len(am0_ids) == am0.size and len(curr_ids) == am.size:
                        am0_al, am_al, n_sh, _, _ = _align_axis0_by_unit_ids(
                            am0, am, am0_ids, curr_ids, group_name=f"{g}.active_mask"
                        )
                        rec["newly_dead_frac"] = float(np.mean(am0_al & ~am_al)) if n_sh else 0.0
                    else:
                        n_sh = min(am0.size, am.size)
                        rec["newly_dead_frac"] = float(np.mean(am0[:n_sh] & ~am[:n_sh])) if n_sh else 0.0
                else:
                    rec["newly_dead_frac"] = 0.0

            if g in snap.saturation_bounds:
                lo, hi = snap.saturation_bounds[g]
                flat_r = np.abs(curr_arr).ravel() if np.iscomplexobj(curr_arr) else np.asarray(curr_arr, dtype=np.float64).ravel()
                at_lo = flat_r <= (lo + sat_tol)
                at_hi = flat_r >= (hi - sat_tol)
                rec["frac_at_low_bound"] = float(np.mean(at_lo)) if flat_r.size else 0.0
                rec["frac_at_high_bound"] = float(np.mean(at_hi)) if flat_r.size else 0.0
                # Logical OR guarantees frac_saturated_total in [0, 1] even when hi - lo <= 2 * sat_tol
                rec["frac_saturated_total"] = float(np.mean(at_lo | at_hi)) if flat_r.size else 0.0

            param_trajectories[g].append(rec)

        # 2. Functional distinction trajectories per modality (complex-safe & stratified split!)
        for mod, rep in snap.eval_representations.items():
            X_raw = np.asarray(rep["X"])
            X = flatten_real_features(X_raw)
            y = np.asarray(rep["y"])
            groups = rep.get("groups")
            eta_c = variance_explained_eta2(X, y)
            om_c = variance_explained_omega2(X, y)
            rk = effective_svd_rank(X_raw)

            if "X_tr" in rep and "y_tr" in rep:
                cen_acc = plain_cen_accuracy(rep["X_tr"], rep["y_tr"], X_raw, y)
                split_mode = "explicit_train_test"
            else:
                tr_i, te_i, split_mode = _stratified_split_indices(y, groups)
                cen_acc = plain_cen_accuracy(X[tr_i], y[tr_i], X[te_i], y[te_i]) if (tr_i.size > 0 and te_i.size > 0) else 0.0

            d_rec: Dict[str, Any] = {
                "step": int(snap.step),
                "label": snap.label,
                "dim": int(X.shape[1]),
                "split_mode": split_mode,
                "class_eta2_mean": float(np.mean(eta_c)) if eta_c.size else 0.0,
                "class_eta2_p90": float(np.quantile(eta_c, 0.90)) if eta_c.size else 0.0,
                "class_omega2_mean": float(max(0.0, float(np.mean(om_c)))) if om_c.size else 0.0,
                "centroid_acc": float(cen_acc),
                "rank90": rk["rank90"],
                "participation_ratio": rk["participation_ratio"],
            }
            if groups is not None and len(set(np.asarray(groups).tolist())) >= 2 and X.shape[1] > 0:
                eta_g = variance_explained_eta2(X, np.asarray(groups))
                om_g = variance_explained_omega2(X, np.asarray(groups))
                mg_om = float(max(0.0, float(np.mean(om_g))))
                d_rec["group_eta2_mean"] = float(np.mean(eta_g))
                d_rec["group_omega2_mean"] = mg_om
                d_rec["class_to_group_ratio"] = float(d_rec["class_omega2_mean"] / mg_om) if mg_om > 1e-12 else float("nan")

            # Anchor initial distinction baseline on the FIRST NON-EMPTY feature representation (dim > 0)!
            if mod not in init_distinctions and int(X.shape[1]) > 0:
                init_distinctions[mod] = {
                    "class_eta2_mean": d_rec["class_eta2_mean"],
                    "class_omega2_mean": d_rec["class_omega2_mean"],
                    "centroid_acc": d_rec["centroid_acc"],
                    "rank90": d_rec["rank90"],
                }
            base = init_distinctions.get(mod)
            if base is not None and int(X.shape[1]) > 0:
                d_rec["delta_class_eta2_vs_init"] = float(d_rec["class_eta2_mean"] - base["class_eta2_mean"])
                d_rec["delta_class_omega2_vs_init"] = float(d_rec["class_omega2_mean"] - base["class_omega2_mean"])
                d_rec["delta_centroid_acc_vs_init"] = float(d_rec["centroid_acc"] - base["centroid_acc"])
                d_rec["delta_rank90_vs_init"] = float(d_rec["rank90"] - base["rank90"])
            else:
                d_rec["delta_class_eta2_vs_init"] = 0.0
                d_rec["delta_class_omega2_vs_init"] = 0.0
                d_rec["delta_centroid_acc_vs_init"] = 0.0
                d_rec["delta_rank90_vs_init"] = 0.0
            distinction_trajectories.setdefault(mod, []).append(d_rec)

        # 3. Cross-modal alignment trajectory (strict shared-class & dim guard)
        for ma, mb in inferred_pairs:
            if ma in snap.eval_representations and mb in snap.eval_representations:
                ra = snap.eval_representations[ma]
                rb = snap.eval_representations[mb]
                xa = flatten_real_features(ra["X"])
                xb = flatten_real_features(rb["X"])
                shared_cls = set(np.asarray(ra["y"]).tolist()).intersection(set(np.asarray(rb["y"]).tolist()))
                if xa.shape[1] != xb.shape[1] or xa.shape[1] == 0 or len(shared_cls) < 2:
                    continue
                xm = analyze_cross_modal_overlap(
                    xa, ra["y"], xb, rb["y"],
                    modality_a_name=ma, modality_b_name=mb, seed=seed, keep_arrays=False,
                )
                pair_key = f"{ma}_vs_{mb}"
                cross_modal_trajectories.setdefault(pair_key, []).append({
                    "step": int(snap.step),
                    "label": snap.label,
                    "centered_shared_language_margin": xm["centered_shared_language_margin"],
                    "topk_centered_jaccard_margin": xm["topk_centered_jaccard_margin"],
                    "zeroshot_a_to_b": xm["zeroshot_centroid_acc_a_to_b"],
                    "zeroshot_b_to_a": xm["zeroshot_centroid_acc_b_to_a"],
                    "shared_class_aligned_frac": xm["taxonomy_fracs"]["shared_class_aligned"],
                })

    # 4. Final structural integrity & distinction preservation summary (init -> final)
    structural_flags: List[str] = []
    final_group_summary: Dict[str, Dict[str, Any]] = {}
    for g, traj in param_trajectories.items():
        if len(traj) < 2:
            continue
        t0, tf = traj[0], traj[-1]
        resized = (tf["n_elements_curr"] != tf["n_elements_init"])
        if tf["frac_changed_from_init"] <= 1e-9:
            regime = "grown_append_only" if (resized and tf["n_elements_curr"] > tf["n_elements_init"]) else ("resized" if resized else "frozen")
        elif tf["frac_changed_from_init"] < 0.50 or tf["update_gini_from_init"] >= 0.45:
            regime = "sparse_local"
        else:
            regime = "dense_global"

        gs: Dict[str, Any] = {
            "alignment_mode": tf.get("alignment_mode", "positional"),
            "n_shared_units": tf.get("n_shared_units", 0),
            "n_added_units": tf.get("n_added_units", 0),
            "n_removed_units": tf.get("n_removed_units", 0),
            "final_drift_rel_l2": tf["drift_rel_l2_from_init"],
            "final_cos_with_init": tf["cos_with_init"],
            "final_abs_cos_with_init": tf["abs_cos_with_init"],
            "frac_changed_from_init": tf["frac_changed_from_init"],
            "update_gini_from_init": tf["update_gini_from_init"],
            "n_elements_init": tf["n_elements_init"],
            "n_elements_final": tf["n_elements_curr"],
            "update_regime": regime,
        }
        # Anchor crowding, active_frac, and saturation deltas against the FIRST NON-EMPTY
        # snapshot that has that measurement (handles empty -> born -> collapsed trajectories!).
        crowd_entries = [(i_t, tr) for i_t, tr in enumerate(traj) if "crowding_p90_abs_cos" in tr]
        if len(crowd_entries) >= 2 and "crowding_p90_abs_cos" in tf:
            t_c0 = crowd_entries[0][1]
            dc = float(tf["crowding_p90_abs_cos"] - t_c0["crowding_p90_abs_cos"])
            gs["crowding_p90_init"] = t_c0["crowding_p90_abs_cos"]
            gs["crowding_p90_final"] = tf["crowding_p90_abs_cos"]
            gs["crowding_p90_delta"] = dc
            if dc > 0.08:
                structural_flags.append(f"CROWDING:{g}(p90_cos {t_c0['crowding_p90_abs_cos']:.3f}->{tf['crowding_p90_abs_cos']:.3f})")
        act_entries = [(i_t, tr) for i_t, tr in enumerate(traj) if "active_frac" in tr and tr["n_elements_curr"] > 0]
        if len(act_entries) >= 2 and "active_frac" in tf and tf["n_elements_curr"] > 0:
            t_a0 = act_entries[0][1]
            da = float(tf["active_frac"] - t_a0["active_frac"])
            gs["active_frac_init"] = t_a0["active_frac"]
            gs["active_frac_final"] = tf["active_frac"]
            gs["active_frac_delta"] = da
            if da < -0.05:
                structural_flags.append(f"DEADENING:{g}(active {t_a0['active_frac']:.3f}->{tf['active_frac']:.3f})")
        sat_entries = [(i_t, tr) for i_t, tr in enumerate(traj) if "frac_saturated_total" in tr and tr["n_elements_curr"] > 0]
        if len(sat_entries) >= 2 and "frac_saturated_total" in tf and tf["n_elements_curr"] > 0:
            t_s0 = sat_entries[0][1]
            dsat = float(tf["frac_saturated_total"] - t_s0["frac_saturated_total"])
            gs["saturation_delta"] = dsat
            if dsat > 0.10:
                structural_flags.append(f"SATURATION:{g}(sat {t_s0['frac_saturated_total']:.3f}->{tf['frac_saturated_total']:.3f})")
        final_group_summary[g] = gs

    distinction_verdict: Dict[str, Dict[str, Any]] = {}
    for mod, traj in distinction_trajectories.items():
        # Anchor distinction verdict on the FIRST NON-EMPTY feature representation (dim > 0)
        # so empty -> born -> collapsed is accurately flagged DEGRADED / DISTINCTION_LOSS!
        nonempty_traj = [tr for tr in traj if int(tr.get("dim", 1)) > 0]
        if len(nonempty_traj) < 2:
            continue
        t0, tf = nonempty_traj[0], nonempty_traj[-1]
        d_acc = float(tf["centroid_acc"] - t0["centroid_acc"])
        d_om = float(tf["class_omega2_mean"] - t0["class_omega2_mean"])
        dim_init = int(t0.get("dim", 0))
        dim_final = int(tf.get("dim", 0))
        grew_dim = dim_final > dim_init

        if d_acc < -0.03:
            status = "DEGRADED"
            structural_flags.append(
                f"DISTINCTION_LOSS:{mod}(cen_acc {t0['centroid_acc']:.3f}->{tf['centroid_acc']:.3f}, "
                f"omega2 {t0['class_omega2_mean']:.3f}->{tf['class_omega2_mean']:.3f})"
            )
        elif d_om < -0.03 and grew_dim and d_acc >= 0.0:
            # Adding units for new episodes/modalities can dilute unweighted mean(omega^2)
            # even while functional class accuracy stays preserved or improves.
            status = "IMPROVED_WITH_DILUTION" if d_acc > 0.02 else "PRESERVED_WITH_DILUTION"
            structural_flags.append(
                f"SELECTIVITY_DILUTION:{mod}(omega2 {t0['class_omega2_mean']:.3f}->{tf['class_omega2_mean']:.3f}, "
                f"dim {dim_init}->{dim_final}, cen_acc {t0['centroid_acc']:.3f}->{tf['centroid_acc']:.3f})"
            )
        elif d_om < -0.03:
            status = "DEGRADED"
            structural_flags.append(
                f"DISTINCTION_LOSS:{mod}(omega2 {t0['class_omega2_mean']:.3f}->{tf['class_omega2_mean']:.3f}, "
                f"cen_acc {t0['centroid_acc']:.3f}->{tf['centroid_acc']:.3f})"
            )
        elif d_acc > 0.02 or d_om > 0.02:
            status = "IMPROVED"
        else:
            status = "PRESERVED"
        distinction_verdict[mod] = {
            "status": status,
            "dim_init": dim_init,
            "dim_final": dim_final,
            "centroid_acc_init": t0["centroid_acc"],
            "centroid_acc_final": tf["centroid_acc"],
            "delta_centroid_acc": d_acc,
            "class_omega2_init": t0["class_omega2_mean"],
            "class_omega2_final": tf["class_omega2_mean"],
            "delta_class_omega2": d_om,
        }

    return {
        "steps": [int(s.step) for s in ordered],
        "labels": [s.label for s in ordered],
        "parameter_trajectories": param_trajectories,
        "distinction_trajectories": distinction_trajectories,
        "cross_modal_trajectories": cross_modal_trajectories,
        "metric_trajectory": metric_trajectory,
        "final_group_summary": final_group_summary,
        "distinction_verdict": distinction_verdict,
        "structural_flags": structural_flags,
    }
