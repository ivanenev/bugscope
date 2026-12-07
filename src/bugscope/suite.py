"""Unified 3-Layer Oscilloscope Suite Orchestrator + Multi-Packet / Multi-Speaker / Multi-Seed Aggregator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from bugscope.analyzer import analyze_architecture
from bugscope.atlas import (
    render_learning_trajectory,
    render_packet_atlas,
    render_selectivity_and_crossmodal,
    render_signal_oscilloscope,
)
from bugscope.contracts import (
    CaptureProvenance,
    EncoderAdapter,
    LearningSnapshot,
    NetworkAdapter,
    SignalBatch,
    array_sha256,
    canonical_config_digest,
    make_readonly_copy,
    strip_private_keys,
)
from bugscope.learning_layer import inspect_learning_trajectory
from bugscope.network_layer import (
    analyze_cross_modal_overlap,
    analyze_receptive_fields_and_selectivity,
    capture_packet_atlas,
)
from bugscope.probes import aggregate_scalar_runs
from bugscope.signal_layer import (
    audit_representation_resolution,
    inspect_encoder_trace,
    inspect_signal_packets,
    probe_encoder_test_signals,
)


def select_representative_packet_indices(
    labels: Optional[np.ndarray],
    groups: Optional[np.ndarray] = None,
    *,
    max_packets: int = 4,
    n_total: int = 1,
) -> List[int]:
    """Select diverse representative packets spanning distinct classes and speakers/groups.

    Uses a Latin-square style cycle over `(class, group)` pairs so off-diagonal combinations
    are covered even when `len(classes) == len(groups)`, then fills up to `min(max_packets, n_total)`.
    """
    k_target = min(max(0, int(max_packets)), max(0, int(n_total)))
    if k_target == 0:
        return []
    if labels is None:
        return np.linspace(0, n_total - 1, k_target, dtype=int).tolist()
    y = np.asarray(labels)
    if y.size == 0:
        return []
    n_eff = min(int(n_total), int(len(y)))
    k_target = min(k_target, n_eff)
    y = y[:n_eff]
    g = np.asarray(groups)[:n_eff] if groups is not None else np.zeros(n_eff, dtype=int)

    uniq_c = sorted(set(y.tolist()), key=str)
    uniq_g = sorted(set(g.tolist()), key=str)
    if not uniq_c or not uniq_g:
        return []

    C = len(uniq_c)
    G = len(uniq_g)
    chosen: List[int] = []
    chosen_set: set[int] = set()

    # O(k_target) Latin-style sweep over (class, group) pairs using O(1) set deduplication
    seen_cg: set[Tuple[Any, Any]] = set()
    for shift in range(max(C, G)):
        if len(chosen) >= k_target:
            break
        for j in range(max(C, G)):
            if len(chosen) >= k_target:
                break
            c_want = uniq_c[(j + shift) % C]
            g_want = uniq_g[j % G]
            pair = (c_want, g_want)
            if pair in seen_cg:
                continue
            seen_cg.add(pair)
            matches = np.where((y == c_want) & (g == g_want))[0]
            for m in matches:
                mi = int(m)
                if mi not in chosen_set:
                    chosen.append(mi)
                    chosen_set.add(mi)
                    break

    # Backfill if some (class, group) pairs had no samples
    if len(chosen) < k_target:
        for ci in range(C):
            if len(chosen) >= k_target:
                break
            for m in np.where(y == uniq_c[ci])[0]:
                mi = int(m)
                if mi not in chosen_set:
                    chosen.append(mi)
                    chosen_set.add(mi)
                    break
    if len(chosen) < k_target:
        for mi in range(n_eff):
            if len(chosen) >= k_target:
                break
            if mi not in chosen_set:
                chosen.append(mi)
                chosen_set.add(mi)
    return chosen[:k_target]


def run_oscilloscope(
    *,
    signal_batches: Dict[str, SignalBatch],
    encoders: Optional[Dict[str, EncoderAdapter]] = None,
    network: Optional[NetworkAdapter] = None,
    learning_snapshots: Optional[Sequence[LearningSnapshot]] = None,
    cross_modal_pairs: Optional[Sequence[Tuple[str, str]]] = None,
    resolution_audits: Optional[Dict[str, Dict[str, Any]]] = None,
    atlas_modality: Optional[str] = None,
    max_atlas_packets: int = 3,
    top_k_units: int = 6,
    unit_indices: Optional[Sequence[int]] = None,
    top_k_overlap: int = 16,
    seed: int = 0,
    figure_dir: Optional[Path] = None,
    keep_private_arrays: bool = False,
    enable_packet_stats: bool = True,
    enable_encoder_trace: bool = True,
    enable_test_signals: bool = True,
    test_signal_kinds: Optional[Sequence[str]] = None,
    enable_packet_atlas: bool = True,
    enable_selectivity: bool = True,
    enable_cross_modal: bool = True,
    enable_learning: bool = True,
    enable_architecture_analysis: bool = True,
    execution_stage: str = "",
    model_version: str = "",
    config_summary: Optional[Dict[str, Any]] = None,
    provenance: Optional[CaptureProvenance] = None,
) -> Dict[str, Any]:
    """Run all 3 independent inspection layers (Signal, Network, Learning) in one call.

    Fine-grained `enable_*` boolean flags (all default `True`) allow toggling any individual
    signal/network/learning probe ON or OFF without changing input structures.
    """
    mod_names = list(signal_batches.keys())
    fig_paths: Dict[str, str] = {}
    fdir = Path(figure_dir) if figure_dir is not None else None

    # =====================================================================
    # LAYER 1: SIGNAL INSPECTION
    # =====================================================================
    layer1: Dict[str, Any] = {
        "packets": {},
        "encoders": {},
        "encoder_test_signals": {},
        "resolution_audits": {},
    }
    if enable_packet_stats:
        for mod, batch in signal_batches.items():
            if np.asarray(batch.encoded).ndim == 3:
                layer1["packets"][mod] = inspect_signal_packets(
                    batch.encoded,
                    labels=batch.labels,
                    groups=batch.groups,
                )

    if encoders:
        kinds_tuple = tuple(test_signal_kinds) if test_signal_kinds is not None else None
        for mod, enc in encoders.items():
            enc_rep: Optional[Dict[str, Any]] = None
            if enable_encoder_trace and mod in signal_batches and signal_batches[mod].raw_inputs is not None:
                b = signal_batches[mod]
                enc_rep = inspect_encoder_trace(
                    enc,
                    b.raw_inputs,
                    labels=b.labels,
                    groups=b.groups,
                    keep_arrays=(fdir is not None or keep_private_arrays),
                )
                layer1["encoders"][mod] = enc_rep

            ts_rep: Optional[Dict[str, Any]] = None
            if enable_test_signals:
                ts_rep = probe_encoder_test_signals(
                    enc,
                    seed=seed,
                    keep_arrays=(fdir is not None or keep_private_arrays),
                    kinds=kinds_tuple,
                )
                layer1["encoder_test_signals"][mod] = ts_rep

            if fdir is not None and enc_rep is not None:
                p = render_signal_oscilloscope(
                    enc_rep,
                    ts_rep,
                    fdir / f"osc_layer1_signal_{mod}.png",
                )
                fig_paths[f"layer1_signal_{mod}"] = str(p)

    if resolution_audits:
        for rname, rspec in resolution_audits.items():
            layer1["resolution_audits"][rname] = audit_representation_resolution(
                stages_tr=rspec["stages_tr"],
                y_tr=rspec["y_tr"],
                stages_te=rspec["stages_te"],
                y_te=rspec["y_te"],
                groups_tr=rspec.get("groups_tr"),
                groups_te=rspec.get("groups_te"),
            )

    # =====================================================================
    # LAYER 2: NETWORK INSPECTION
    # =====================================================================
    layer2: Dict[str, Any] = {
        "packet_atlases": [],
        "selectivity": {},
        "cross_modal_overlap": {},
    }
    if network is not None and mod_names:
        prim_mod = atlas_modality if (atlas_modality in signal_batches) else mod_names[0]
        prim_batch = signal_batches[prim_mod]
        if enable_packet_atlas and max_atlas_packets > 0:
            rep_indices = select_representative_packet_indices(
                prim_batch.labels,
                prim_batch.groups,
                max_packets=max_atlas_packets,
                n_total=len(prim_batch.encoded),
            )
            for rank_i, pkt_i in enumerate(rep_indices):
                lbl = prim_batch.labels[pkt_i] if prim_batch.labels is not None else None
                grp = prim_batch.groups[pkt_i] if prim_batch.groups is not None else None
                atl = capture_packet_atlas(
                    network,
                    prim_batch.encoded[pkt_i],
                    top_k_units=top_k_units,
                    unit_indices=unit_indices,
                    packet_label=lbl,
                    packet_group=grp,
                    keep_arrays=(fdir is not None or keep_private_arrays),
                )
                layer2["packet_atlases"].append(atl)
                if fdir is not None:
                    n_show = len(atl["top_units"]) if unit_indices is not None else min(4, max(0, top_k_units))
                    p = render_packet_atlas(
                        atl,
                        fdir / f"osc_layer2_atlas_{prim_mod}_pkt{rank_i}_c{lbl}.png",
                        max_units_to_show=n_show,
                    )
                    fig_paths[f"layer2_atlas_{prim_mod}_pkt{rank_i}"] = str(p)

        # Per-neuron & per-compartment selectivity per modality
        scans_by_mod: Dict[str, Dict[str, np.ndarray]] = {}
        if enable_selectivity or enable_cross_modal:
            for mod, batch in signal_batches.items():
                if batch.labels is None:
                    continue
                if enable_selectivity:
                    sel = analyze_receptive_fields_and_selectivity(
                        network,
                        batch.encoded,
                        batch.labels,
                        groups=batch.groups,
                        keep_arrays=True,
                    )
                    layer2["selectivity"][mod] = sel
                    scans_by_mod[mod] = {
                        "neurons": sel["_arrays"]["neuron_activations"],
                        "units": sel["_arrays"]["unit_activations"],
                        "y": np.asarray(batch.labels),
                    }
                else:
                    sigs_ro = make_readonly_copy(np.asarray(batch.encoded))
                    sha0 = array_sha256(sigs_ro)
                    st0 = network.state_checksum()
                    sc = network.scan_batch(sigs_ro, include_stages=False)
                    sha1 = array_sha256(sigs_ro)
                    st1 = network.state_checksum()
                    if sha0 != sha1 or st0 != st1:
                        raise RuntimeError(
                            f"NetworkAdapter `{network.name}` violated read-only invariant during batch scan! "
                            f"(dS_ok={sha0 == sha1}, state_ok={st0 == st1})"
                        )
                    scans_by_mod[mod] = {
                        "neurons": np.asarray(sc["neuron_activations"], dtype=np.float64),
                        "units": np.asarray(sc["unit_activations"], dtype=np.float64),
                        "y": np.asarray(batch.labels),
                    }

        # Cross-modal overlap (guarded on >= 2 shared classes and matching feature dims!)
        first_xm_for_plot: Optional[Dict[str, Any]] = None
        if enable_cross_modal:
            explicit_pairs = cross_modal_pairs is not None
            pairs = list(cross_modal_pairs) if explicit_pairs else []
            if not explicit_pairs and len(scans_by_mod) >= 2:
                mkeys = list(scans_by_mod.keys())
                for i in range(len(mkeys)):
                    for j in range(i + 1, len(mkeys)):
                        pairs.append((mkeys[i], mkeys[j]))

            for ma, mb in pairs:
                if ma not in scans_by_mod or mb not in scans_by_mod:
                    continue
                ya = scans_by_mod[ma]["y"]
                yb = scans_by_mod[mb]["y"]
                shared_cls = set(ya.tolist()).intersection(set(yb.tolist()))
                if len(shared_cls) < 2:
                    if explicit_pairs:
                        raise ValueError(f"Explicit cross-modal pair ({ma}, {mb}) has < 2 shared classes: {sorted(shared_cls)}")
                    continue
                na, nb = scans_by_mod[ma]["neurons"], scans_by_mod[mb]["neurons"]
                ua, ub = scans_by_mod[ma]["units"], scans_by_mod[mb]["units"]
                pair_res: Dict[str, Any] = {}
                if na.ndim == 2 and nb.ndim == 2 and na.shape[1] == nb.shape[1] and na.shape[1] > 0:
                    xm_n = analyze_cross_modal_overlap(
                        na, ya, nb, yb,
                        modality_a_name=ma, modality_b_name=mb,
                        top_k=top_k_overlap,
                        seed=seed,
                        keep_arrays=(fdir is not None or keep_private_arrays),
                    )
                    pair_res["neurons"] = xm_n
                    if first_xm_for_plot is None:
                        first_xm_for_plot = xm_n
                if ua.ndim == 2 and ub.ndim == 2 and ua.shape[1] == ub.shape[1] and ua.shape[1] > 0:
                    xm_u = analyze_cross_modal_overlap(
                        ua, ya, ub, yb,
                        modality_a_name=ma, modality_b_name=mb,
                        top_k=top_k_overlap,
                        seed=seed,
                        keep_arrays=keep_private_arrays,
                    )
                    pair_res["units"] = xm_u
                if pair_res:
                    layer2["cross_modal_overlap"][f"{ma}_vs_{mb}"] = pair_res

        if fdir is not None and prim_mod in layer2["selectivity"]:
            p = render_selectivity_and_crossmodal(
                layer2["selectivity"][prim_mod],
                first_xm_for_plot,
                fdir / f"osc_layer2_selectivity_crossmodal_{prim_mod}.png",
            )
            fig_paths[f"layer2_selectivity_{prim_mod}"] = str(p)

    # =====================================================================
    # LAYER 3: LEARNING INSPECTION
    # =====================================================================
    layer3: Optional[Dict[str, Any]] = None
    if enable_learning and learning_snapshots is not None and len(learning_snapshots) >= 2:
        layer3 = inspect_learning_trajectory(
            learning_snapshots,
            cross_modal_pairs=(cross_modal_pairs if enable_cross_modal else []),
            seed=seed,
        )
        if fdir is not None:
            p = render_learning_trajectory(
                layer3,
                fdir / "osc_layer3_learning_trajectory.png",
            )
            fig_paths["layer3_learning_trajectory"] = str(p)

    # =====================================================================
    # LAYER 0: ARCHITECTURE ANALYSIS & REPRODUCIBILITY PROVENANCE
    # =====================================================================
    architecture_analysis: Dict[str, Any] = {}
    if enable_architecture_analysis:
        if encoders:
            enc_arch: Dict[str, Any] = {}
            for mod, enc in encoders.items():
                enc_info = analyze_architecture(enc, name=enc.name)
                enc_arch[mod] = {k: v for k, v in enc_info.items() if k != "schematic"}
            architecture_analysis["encoders"] = enc_arch
        if network is not None:
            net_info = analyze_architecture(network, name=network.name)
            architecture_analysis["network"] = {k: v for k, v in net_info.items() if k != "schematic"}

    if provenance is not None:
        prov_obj = provenance
    else:
        cfg_sum = dict(config_summary) if config_summary is not None else {}
        input_digests = {
            mod: array_sha256(np.asarray(b.encoded))
            for mod, b in signal_batches.items()
        }
        prov_obj = CaptureProvenance(
            input_sha256=canonical_config_digest(input_digests),
            config_digest=canonical_config_digest(cfg_sum) if cfg_sum else "",
            seed=int(seed),
            model_version=str(model_version),
            state_checksum=(network.state_checksum() if network is not None else ""),
            execution_stage=str(execution_stage),
            config_summary=cfg_sum,
            metadata={"modalities": mod_names, "modality_input_sha256": input_digests},
        )

    report = {
        "provenance": prov_obj.to_dict(),
        "architecture_analysis": architecture_analysis,
        "layer1_signal": layer1,
        "layer2_network": layer2,
        "layer3_learning": layer3,
        "figures": fig_paths,
    }
    return report if keep_private_arrays else strip_private_keys(report)


def aggregate_oscilloscope_runs(
    run_reports: Sequence[Dict[str, Any]],
    *,
    run_tags: Optional[Sequence[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Aggregate oscilloscope reports across multiple seeds, speakers, or datasets."""
    clean_runs = [strip_private_keys(r) for r in run_reports]
    return {
        "num_runs": len(clean_runs),
        "run_tags": list(run_tags) if run_tags is not None else [{"run_index": i} for i in range(len(clean_runs))],
        "aggregated": aggregate_scalar_runs(clean_runs),
    }
