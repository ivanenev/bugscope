"""Oscilloscope Picture-Atlas & Multi-Panel Renderer (Architecture-Independent).

All renderers guard empty arrays/batches/classes and handle 1D/2D/3D signals safely.
Figures are built with `Figure` + `FigureCanvasAgg` and never registered with pyplot, so importing
this module cannot change a caller's matplotlib backend and no figure can leak.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle


def _ensure_parent(path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _to_2d_display_map(sig: np.ndarray) -> np.ndarray:
    """Convert a 1D, 2D, or 3D `(C, H, W)` signal into a 2D magnitude map for display."""
    arr = np.asarray(sig)
    if arr.size == 0:
        return np.zeros((1, 1), dtype=np.float64)
    if arr.ndim == 2:
        return np.abs(arr)
    if arr.ndim == 3:
        # (C, H, W) -> L2 norm across channels preserves spatial (H, W) geometry
        return np.sqrt(np.sum(np.abs(arr) ** 2, axis=0))
    return np.abs(arr).reshape(1, -1)


def render_signal_oscilloscope(
    encoder_report: Dict[str, Any],
    test_signal_report: Optional[Dict[str, Any]],
    out_path: Path,
    *,
    sample_idx: int = 0,
    title: Optional[str] = None,
) -> Path:
    """Render Layer 1 Signal Oscilloscope: input->intermediates->output + synthetic test probes."""
    out_path = _ensure_parent(out_path)
    fig = Figure(figsize=(15.5, 9.5), dpi=150)
    FigureCanvasAgg(fig)
    try:
        gs = fig.add_gridspec(2, 4, hspace=0.38, wspace=0.30)
        enc_name = encoder_report.get("encoder_name", "Encoder")
        fig.suptitle(title or f"Layer 1 Signal Oscilloscope — {enc_name}", fontsize=13, fontweight="bold")

        trace = encoder_report.get("_trace")
        # Panel 1: Raw Input
        ax0 = fig.add_subplot(gs[0, 0])
        if trace is not None and len(trace.raw_input) > 0:
            idx = max(0, min(int(sample_idx), len(trace.raw_input) - 1))
            raw_s = np.asarray(trace.raw_input)[idx]
            if raw_s.ndim in (2, 3) and raw_s.size > 0:
                disp = _to_2d_display_map(raw_s)
                im = ax0.imshow(disp, aspect="auto", origin="lower", cmap="magma")
                fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
                ax0.set_title(f"Raw Input (sample {idx})\nshape={raw_s.shape}")
                ax0.set_xlabel("Time / X")
                ax0.set_ylabel("Freq / Y")
            elif raw_s.size > 0:
                ax0.plot(np.abs(raw_s).ravel(), lw=1.2)
                ax0.set_title(f"Raw Input (sample {idx})")
            else:
                ax0.text(0.5, 0.5, "Empty sample", ha="center", va="center")
        else:
            ax0.text(0.5, 0.5, "No raw input array", ha="center", va="center")
            ax0.set_title("Raw Input")

        # Panel 2: Encoder Output |S|
        ax1 = fig.add_subplot(gs[0, 1])
        if trace is not None and len(trace.output) > 0 and np.asarray(trace.output).ndim == 3:
            idx = max(0, min(int(sample_idx), len(trace.output) - 1))
            out_s = np.asarray(trace.output)[idx]
            if out_s.size > 0:
                im = ax1.imshow(np.abs(out_s), aspect="auto", origin="lower", cmap="viridis")
                fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
                ax1.set_title(f"Encoder Output |S|\nshape={out_s.shape}")
                ax1.set_xlabel("Time frame t")
                ax1.set_ylabel("Channel d")
            else:
                ax1.text(0.5, 0.5, "Empty output", ha="center", va="center")
        else:
            ax1.text(0.5, 0.5, "Non-3D or empty output", ha="center", va="center")
            ax1.set_title("Encoder Output |S|")

        # Panel 3: Encoder Output Phase (or Real)
        ax2 = fig.add_subplot(gs[0, 2])
        if trace is not None and len(trace.output) > 0 and np.asarray(trace.output).ndim == 3:
            idx = max(0, min(int(sample_idx), len(trace.output) - 1))
            out_s = np.asarray(trace.output)[idx]
            if out_s.size > 0:
                if np.iscomplexobj(out_s):
                    im = ax2.imshow(np.angle(out_s), aspect="auto", origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
                    ax2.set_title("Encoder Output Phase (rad)")
                else:
                    im = ax2.imshow(out_s, aspect="auto", origin="lower", cmap="coolwarm")
                    ax2.set_title("Encoder Output (Real)")
                fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
                ax2.set_xlabel("Time frame t")
                ax2.set_ylabel("Channel d")
            else:
                ax2.text(0.5, 0.5, "Empty output", ha="center", va="center")
        else:
            ax2.set_title("Encoder Output Phase")

        # Panel 4: Layer-by-Layer Rank90 & Distance Preservation
        ax3 = fig.add_subplot(gs[0, 3])
        lsum = encoder_report.get("layer_summaries", [])
        if lsum:
            xs = np.arange(len(lsum))
            names = [s["stage"][:14] for s in lsum]
            ranks = [s["rank90"] for s in lsum]
            sp = [s["input_distance_spearman"] for s in lsum]
            ax3.bar(xs - 0.18, ranks, width=0.35, color="#2b6cb0", label="rank90")
            ax3.set_xticks(xs)
            ax3.set_xticklabels(names, rotation=30, ha="right", fontsize=7.5)
            ax3.set_ylabel("SVD rank90", color="#2b6cb0")
            ax3b = ax3.twinx()
            ax3b.plot(xs, sp, "o-", color="#c53030", lw=1.8, label="Dist Spearman")
            ax3b.set_ylim(-0.2, 1.05)
            ax3b.set_ylabel("Input Dist Spearman", color="#c53030")
            ax3.set_title("Intermediate Layers: Rank & Dist Preservation")

        # Bottom row: Synthetic test signal responses
        arrs = test_signal_report.get("_arrays", {}) if test_signal_report else {}
        ax4 = fig.add_subplot(gs[1, 0])
        if "tone_cos_matrix" in arrs and np.asarray(arrs["tone_cos_matrix"]).size > 0:
            im = ax4.imshow(arrs["tone_cos_matrix"], origin="lower", cmap="RdBu_r", vmin=-1.0, vmax=1.0)
            fig.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)
            rho = test_signal_report["tone_sweep"].get("centroid_freq_order_spearman", float("nan"))
            ax4.set_title(f"Tone Sweep Output Cos\nfreq order rho={rho:.3f}")
            ax4.set_xlabel("Tone index (low->high)")
            ax4.set_ylabel("Tone index")
        else:
            ax4.text(0.5, 0.5, "No tone sweep data", ha="center", va="center")
            ax4.set_title("Tone Sweep")

        ax5 = fig.add_subplot(gs[1, 1])
        if test_signal_report and "output_channel_centroids" in test_signal_report.get("tone_sweep", {}):
            cents = test_signal_report["tone_sweep"]["output_channel_centroids"]
            doms = test_signal_report["tone_sweep"]["output_dominant_channels"]
            ax5.plot(range(len(cents)), cents, "o-", color="#2b6cb0", label="Spectral centroid")
            dom_valid = [np.nan if d < 0 else float(d) for d in doms]
            ax5.plot(range(len(dom_valid)), dom_valid, "s--", color="#dd6b20", alpha=0.8, label="Dominant ch")
            ax5.set_xlabel("Input tone index (low->high)")
            ax5.set_ylabel("Output channel index")
            ax5.set_title("Frequency Order Preservation")
            ax5.legend(fontsize=8)
            ax5.grid(True, alpha=0.3)
        else:
            ax5.set_title("Frequency Order Preservation")

        ax6 = fig.add_subplot(gs[1, 2])
        if "harmonics_out" in arrs and np.asarray(arrs["harmonics_out"]).ndim == 3 and np.asarray(arrs["harmonics_out"]).size > 0:
            ho = np.abs(arrs["harmonics_out"])
            h_spec = np.sum(ho ** 2, axis=2)
            im = ax6.imshow(h_spec, aspect="auto", origin="lower", cmap="inferno")
            fig.colorbar(im, ax=ax6, fraction=0.046, pad=0.04)
            sc = test_signal_report["harmonic_stacks"].get("harmonic_scale_covariant_corr_mean", float("nan"))
            ax6.set_title(f"Harmonic Stacks Output Power\nscale-cov corr={sc:.3f}")
            ax6.set_xlabel("Output channel d")
            ax6.set_ylabel("Base pitch f0 idx")
        else:
            ax6.set_title("Harmonic Stacks")

        ax7 = fig.add_subplot(gs[1, 3])
        if "chirp_out" in arrs and np.asarray(arrs["chirp_out"]).ndim == 3 and len(arrs["chirp_out"]) > 0 and np.asarray(arrs["chirp_out"][0]).size > 0:
            cm = np.abs(arrs["chirp_out"][0])
            im = ax7.imshow(cm, aspect="auto", origin="lower", cmap="viridis")
            fig.colorbar(im, ax=ax7, fraction=0.046, pad=0.04)
            crho = test_signal_report["tone_sweep"].get("chirp_time_centroid_spearman", float("nan"))
            ax7.set_title(f"Chirp Output |S|\ntime-centroid rho={crho:.3f}")
            ax7.set_xlabel("Time frame t")
            ax7.set_ylabel("Output channel d")
        else:
            ax7.set_title("Chirp Response")

        fig.savefig(out_path, bbox_inches="tight")
    finally:
        fig.clear()
    return out_path


def render_packet_atlas(
    atlas_report: Dict[str, Any],
    out_path: Path,
    *,
    max_units_to_show: int = 4,
    title: Optional[str] = None,
) -> Path:
    """Render Layer 2 Same-Packet Picture Atlas."""
    out_path = _ensure_parent(out_path)
    atlas = atlas_report.get("_atlas")
    if atlas is None:
        raise ValueError("render_packet_atlas requires capture_packet_atlas(..., keep_arrays=True).")

    k_show = max(0, int(max_units_to_show))
    top_units = atlas["top_unit_arrays"][:k_show]
    n_cols = max(4, len(top_units))
    n_rows = 3 if len(top_units) > 0 else 1
    fig = Figure(figsize=(4.0 * n_cols, 3.8 * n_rows), dpi=150)
    FigureCanvasAgg(fig)
    try:
        gs = fig.add_gridspec(n_rows, n_cols, hspace=0.40, wspace=0.30)
        lbl = atlas_report.get("packet_label", "?")
        grp = atlas_report.get("packet_group", "?")
        fig.suptitle(
            title or f"Layer 2 Packet Oscilloscope Atlas — {atlas_report['network_name']} (class={lbl}, group={grp})",
            fontsize=13,
            fontweight="bold",
        )

        sig = np.asarray(atlas["input_signal"])
        sig_mag = _to_2d_display_map(sig)

        # Row 0 Col 0: Packet |S|
        ax = fig.add_subplot(gs[0, 0])
        im = ax.imshow(sig_mag, aspect="auto", origin="lower", cmap="viridis")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_title(f"Input Packet |S|\nshape={sig.shape}")
        ax.set_xlabel("Time / X")
        ax.set_ylabel("Channel / Y")

        # Row 0 Col 1: Packet Phase or Real
        ax = fig.add_subplot(gs[0, 1])
        if np.iscomplexobj(sig) and sig.ndim == 2 and sig.size > 0:
            im = ax.imshow(np.angle(sig), aspect="auto", origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi)
            ax.set_title("Input Packet Phase (rad)")
        else:
            disp_re = sig.real if (sig.ndim == 2 and sig.size > 0) else sig_mag
            im = ax.imshow(disp_re, aspect="auto", origin="lower", cmap="coolwarm")
            ax.set_title("Input Packet Real")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        ax.set_xlabel("Time / X")
        ax.set_ylabel("Channel / Y")

        # Row 0 Col 2: Stage-by-Stage L2 Norm & Active Fraction
        ax = fig.add_subplot(gs[0, 2])
        st_sum = atlas_report.get("stage_summaries", {})
        if st_sum:
            snames = list(st_sum.keys())
            norms = [st_sum[k]["l2_norm"] for k in snames]
            act_f = [st_sum[k]["active_frac_gt_1e3"] for k in snames]
            xs = np.arange(len(snames))
            ax.bar(xs, norms, color="#2b6cb0", alpha=0.85)
            ax.set_xticks(xs)
            ax.set_xticklabels([s[:12] for s in snames], rotation=30, ha="right", fontsize=7.5)
            ax.set_ylabel("L2 norm", color="#2b6cb0")
            axb = ax.twinx()
            axb.plot(xs, act_f, "o-", color="#c53030", lw=1.6)
            axb.set_ylim(-0.05, 1.08)
            axb.set_ylabel("Active frac", color="#c53030")
            ax.set_title("Per-Stage L2 & Sparsity")

        # Row 0 Col 3: Neuron State Profile (+ Hop progression if present)
        ax = fig.add_subplot(gs[0, 3])
        n_act = np.asarray(atlas["neuron_activations"], dtype=np.float64)
        if n_act.size > 0:
            ax.bar(np.arange(len(n_act)), n_act, width=1.0, color="#2f855a", alpha=0.85, label="Final neuron state")
            hops = atlas.get("propagation_hops")
            if hops and len(hops) >= 2 and len(hops[0]) == len(n_act):
                ax.plot(np.arange(len(hops[0])), hops[0], color="#1a202c", lw=1.0, alpha=0.8, label="Hop 0 (drive)")
                ax.legend(fontsize=7.5)
        else:
            ax.text(0.5, 0.5, "No neurons (N=0)", ha="center", va="center")
        ax.set_xlabel("Neuron ID")
        ax.set_ylabel("Activation")
        ax.set_title(f"Neuron State (N={len(n_act)}, act={atlas_report['active_neurons_gt_1e3']})")

        # Row 1 & Row 2: Top-K Units overlay & z_m(u)
        D, T = sig_mag.shape
        for col, uinfo in enumerate(top_units):
            ax_k = fig.add_subplot(gs[1, col])
            ax_k.imshow(sig_mag, aspect="auto", origin="lower", cmap="gray", alpha=0.55)
            tpl = uinfo.get("template")
            peak_u = int(uinfo.get("peak_u", -1))
            if tpl is not None and np.asarray(tpl).ndim == 2 and np.asarray(tpl).size > 0:
                tpl_mag = np.abs(np.asarray(tpl))
                kD, kLw = tpl_mag.shape
                if uinfo.get("support_mask") is not None and len(uinfo["support_mask"]) == kD:
                    tpl_mag = tpl_mag * (np.asarray(uinfo["support_mask"], dtype=np.float64)[:, None] > 0.5)
                u0 = max(0, min(peak_u, max(0, T - kLw))) if peak_u >= 0 else 0
                d_lim = min(D, kD)
                t_lim = min(max(0, T - u0), kLw)
                if d_lim > 0 and t_lim > 0:
                    overlay = np.full((D, T), np.nan, dtype=np.float64)
                    overlay[:d_lim, u0 : u0 + t_lim] = tpl_mag[:d_lim, :t_lim]
                    ax_k.imshow(overlay, aspect="auto", origin="lower", cmap="hot", alpha=0.75)
                    rect = Rectangle((u0 - 0.5, -0.5), t_lim, d_lim, fill=False, edgecolor="#00e5ff", lw=1.6)
                    ax_k.add_patch(rect)
                ax_k.set_title(f"{uinfo['name']} (p={uinfo['parent_id']})\nact={uinfo['activation']:.3f}, u*={peak_u}")
            else:
                ax_k.set_title(f"{uinfo['name']} (no 2D template)\nact={uinfo['activation']:.3f}")
            ax_k.set_xlabel("Time t")
            if col == 0:
                ax_k.set_ylabel("Channel d (|template| overlay)")

            ax_z = fig.add_subplot(gs[2, col])
            scan = uinfo.get("scan_trace")
            if scan is not None and len(scan) > 0:
                us = np.arange(len(scan))
                ax_z.plot(us, np.abs(scan), "o-", color="#2b6cb0", lw=1.8, ms=3.5, label="|z_m(u)|")
                if np.iscomplexobj(scan):
                    ax_z.plot(us, scan.real, "--", color="#c53030", lw=1.2, label="Re z_m(u)")
                    ax_z.plot(us, scan.imag, ":", color="#38a169", lw=1.2, label="Im z_m(u)")
                if 0 <= peak_u < len(scan):
                    ax_z.axvline(peak_u, color="#dd6b20", lw=1.4, ls="-.", label=f"u*={peak_u}")
                ax_z.legend(fontsize=7)
                ax_z.grid(True, alpha=0.3)
                ax_z.set_title(f"Window Resonance z_m(u) — {uinfo['name']}")
                ax_z.set_xlabel("Window position u")
                if col == 0:
                    ax_z.set_ylabel("Resonance amplitude")
            else:
                ax_z.text(0.5, 0.5, "No scan trace", ha="center", va="center")
                ax_z.set_title(f"z_m(u) — {uinfo['name']}")

        fig.savefig(out_path, bbox_inches="tight")
    finally:
        fig.clear()
    return out_path


def render_selectivity_and_crossmodal(
    selectivity_report: Dict[str, Any],
    cross_modal_report: Optional[Dict[str, Any]],
    out_path: Path,
    *,
    title: Optional[str] = None,
) -> Path:
    """Render Layer 2 Selectivity, Speaker-Leakage & Cross-Modal Shared-Language Dashboard."""
    out_path = _ensure_parent(out_path)
    arrs = selectivity_report.get("_arrays")
    if arrs is None:
        raise ValueError("render_selectivity_and_crossmodal requires keep_arrays=True.")

    fig = Figure(figsize=(15.5, 9.2), dpi=150)
    FigureCanvasAgg(fig)
    try:
        gs = fig.add_gridspec(2, 3, hspace=0.38, wspace=0.30)
        fig.suptitle(
            title or f"Layer 2 Selectivity, Speaker Leakage & Cross-Modal Overlap — {selectivity_report['network_name']}",
            fontsize=13,
            fontweight="bold",
        )

        classes = [str(c) for c in arrs["classes"].tolist()]
        # Panel 1: Neuron x Class Tuning Matrix
        ax0 = fig.add_subplot(gs[0, 0])
        ncm = arrs["neurons"]["class_means"]
        if ncm.shape[0] > 0 and ncm.shape[1] > 0:
            order_n = np.argsort(np.argmax(np.abs(ncm), axis=1))
            im = ax0.imshow(ncm[order_n], aspect="auto", cmap="viridis")
            fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)
            ax0.set_xticks(range(len(classes)))
            ax0.set_xticklabels(classes, fontsize=8)
            ax0.set_xlabel("Class")
            ax0.set_ylabel("Neurons (sorted by pref class)")
        else:
            ax0.text(0.5, 0.5, "Empty neuron tuning matrix", ha="center", va="center")
        ax0.set_title(f"Neuron Class Tuning (mean omega2={selectivity_report['neuron_selectivity']['class_omega2_mean']:.3f})")

        # Panel 2: Compartment/Unit x Class Tuning Matrix
        ax1 = fig.add_subplot(gs[0, 1])
        ucm = arrs["units"]["class_means"]
        if ucm.shape[0] > 0 and ucm.shape[1] > 0:
            order_u = np.argsort(np.argmax(np.abs(ucm), axis=1))
            im = ax1.imshow(ucm[order_u], aspect="auto", cmap="magma")
            fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
            ax1.set_xticks(range(len(classes)))
            ax1.set_xticklabels(classes, fontsize=8)
            ax1.set_xlabel("Class")
            ax1.set_ylabel("Units/Compartments (sorted)")
        else:
            ax1.text(0.5, 0.5, "Empty unit tuning matrix", ha="center", va="center")
        ax1.set_title(f"Compartment Class Tuning (mean omega2={selectivity_report['unit_selectivity']['class_omega2_mean']:.3f})")

        # Panel 3: Class Selectivity vs Speaker/Group Leakage Scatter (unbiased omega^2!)
        ax2 = fig.add_subplot(gs[0, 2])
        om_c = arrs["neurons"].get("class_omega2", arrs["neurons"]["class_eta2"])
        om_g = arrs["neurons"].get("group_omega2")
        if om_g is not None and om_c.size > 0 and om_g.size > 0:
            ax2.scatter(om_g, om_c, s=22, alpha=0.75, color="#2b6cb0", edgecolor="white", lw=0.4)
            lim = max(0.05, float(max(np.max(om_c), np.max(om_g))) * 1.1)
            ax2.plot([0, lim], [0, lim], "--", color="#c53030", lw=1.2, label="class == speaker")
            ax2.set_xlim(0, lim)
            ax2.set_ylim(0, lim)
            ax2.set_xlabel("Speaker / Group Leakage (omega2_group)")
            ax2.set_ylabel("Class Selectivity (omega2_class)")
            ratio = selectivity_report["neuron_selectivity"].get("class_to_group_selectivity_ratio", float("nan"))
            r_str = f"{ratio:.2f}x" if np.isfinite(ratio) else "N/A"
            ax2.set_title(f"Class Selectivity vs Speaker Leakage\nomega2 ratio={r_str}")
            ax2.legend(fontsize=8)
            ax2.grid(True, alpha=0.3)
        elif om_c.size > 0:
            ax2.hist(om_c, bins=20, color="#2b6cb0", alpha=0.85)
            ax2.set_xlabel("Class Selectivity (omega2_class)")
            ax2.set_ylabel("Neuron count")
            ax2.set_title("Neuron Class Selectivity Distribution")
        else:
            ax2.text(0.5, 0.5, "No neurons", ha="center", va="center")

        # Bottom row: Cross-modal overlap
        if cross_modal_report is not None and "_arrays" in cross_modal_report:
            xarr = cross_modal_report["_arrays"]
            xcls = [str(c) for c in xarr["shared_classes"].tolist()]
            ma = cross_modal_report["modality_a"]
            mb = cross_modal_report["modality_b"]

            ax3 = fig.add_subplot(gs[1, 0])
            cmat = xarr["cos_centered_matrix"]
            im = ax3.imshow(cmat, cmap="RdBu_r", vmin=-1.0, vmax=1.0)
            fig.colorbar(im, ax=ax3, fraction=0.046, pad=0.04)
            ax3.set_xticks(range(len(xcls)))
            ax3.set_xticklabels(xcls, fontsize=8)
            ax3.set_yticks(range(len(xcls)))
            ax3.set_yticklabels(xcls, fontsize=8)
            ax3.set_xlabel(f"{mb} class")
            ax3.set_ylabel(f"{ma} class")
            ax3.set_title(
                f"Cross-Modal Centered Cos ({ma} vs {mb})\n"
                f"margin={cross_modal_report['centered_shared_language_margin']:+.3f}"
            )

            ax4 = fig.add_subplot(gs[1, 1])
            j_diag = [cross_modal_report["per_class"][c]["topk_centered_jaccard"] for c in xcls]
            j_off = cross_modal_report["topk_centered_jaccard_diff_mean"]
            ax4.bar(range(len(xcls)), j_diag, color="#2f855a", alpha=0.85, label="Same class top-K Jaccard")
            ax4.axhline(j_off, color="#c53030", ls="--", lw=1.4, label=f"Diff class mean ({j_off:.3f})")
            ax4.set_xticks(range(len(xcls)))
            ax4.set_xticklabels(xcls, fontsize=8)
            ax4.set_xlabel("Digit / Class")
            ax4.set_ylabel("Top-K Neuron Jaccard")
            ax4.set_title(f"Shared Neurons per Class (top-{cross_modal_report['top_k']})")
            ax4.legend(fontsize=8)
            ax4.grid(True, axis="y", alpha=0.3)

            ax5 = fig.add_subplot(gs[1, 2])
            tax = cross_modal_report["taxonomy_counts"]
            labels_t = list(tax.keys())
            vals_t = [tax[k] for k in labels_t]
            colors_t = ["#3182ce", "#dd6b20", "#2f855a", "#d69e2e", "#805ad5", "#a0aec0"][: len(labels_t)]
            ax5.barh(labels_t, vals_t, color=colors_t)
            ax5.set_xlabel("Neuron count")
            ax5.set_title(
                f"Shared-Language Taxonomy\n"
                f"0-shot CEN {ma}->{mb}={cross_modal_report['zeroshot_centroid_acc_a_to_b']*100:.1f}%"
            )
            ax5.grid(True, axis="x", alpha=0.3)
        else:
            for c_i in range(3):
                ax = fig.add_subplot(gs[1, c_i])
                ax.text(0.5, 0.5, "Single modality (no cross-modal pair)", ha="center", va="center")
                ax.axis("off")

        fig.savefig(out_path, bbox_inches="tight")
    finally:
        fig.clear()
    return out_path


def render_learning_trajectory(
    learning_report: Dict[str, Any],
    out_path: Path,
    *,
    title: Optional[str] = None,
) -> Path:
    """Render Layer 3 Learning Trajectory Dashboard (Drift, Crowding, Survival & Distinctions)."""
    out_path = _ensure_parent(out_path)
    fig = Figure(figsize=(13.5, 8.8), dpi=150)
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 2)
    try:
        fig.suptitle(title or "Layer 3 Learning Inspection — Structure vs Distinctions Over Time", fontsize=13, fontweight="bold")

        ptraj = learning_report.get("parameter_trajectories", {})
        dtraj = learning_report.get("distinction_trajectories", {})
        xtraj = learning_report.get("cross_modal_trajectories", {})

        ax = axes[0, 0]
        for g, rows in ptraj.items():
            if rows:
                ax.plot([r["step"] for r in rows], [r["drift_rel_l2_from_init"] for r in rows], "o-", lw=1.8, label=g)
        ax.set_xlabel("Step")
        ax.set_ylabel("Relative L2 Drift from Init")
        ax.set_title("Parameter Drift by Structure")
        if ptraj:
            ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[0, 1]
        plotted = False
        for g, rows in ptraj.items():
            c_rows = [r for r in rows if "crowding_p90_abs_cos" in r]
            if c_rows:
                ax.plot([r["step"] for r in c_rows], [r["crowding_p90_abs_cos"] for r in c_rows], "o-", lw=1.8, label=f"{g} p90|cos|")
                plotted = True
            a_rows = [r for r in rows if "active_frac" in r]
            if a_rows:
                ax.plot([r["step"] for r in a_rows], [r["active_frac"] for r in a_rows], "s--", lw=1.6, label=f"{g} active_frac")
                plotted = True
        ax.set_xlabel("Step")
        ax.set_ylabel("Value [0, 1]")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title("Crowding (p90 |cos|) & Active Unit Survival")
        if plotted:
            ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

        ax = axes[1, 0]
        for g, rows in ptraj.items():
            if rows:
                ax.plot([r["step"] for r in rows], [r["frac_changed_from_init"] for r in rows], "o-", lw=1.6, label=f"{g} frac_changed")
                ax.plot([r["step"] for r in rows], [r["update_gini_from_init"] for r in rows], "x--", lw=1.4, label=f"{g} gini")
        ax.set_xlabel("Step")
        ax.set_ylabel("Value [0, 1]")
        ax.set_ylim(-0.05, 1.08)
        ax.set_title("Update Localization (Sparse Local vs Dense Global)")
        if ptraj:
            ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3)

        ax = axes[1, 1]
        plotted_d = False
        for mod, rows in dtraj.items():
            if rows:
                ax.plot([r["step"] for r in rows], [r["centroid_acc"] for r in rows], "o-", lw=1.8, label=f"{mod} CEN acc")
                ax.plot([r["step"] for r in rows], [r["class_omega2_mean"] for r in rows], "s--", lw=1.4, label=f"{mod} class omega2")
                plotted_d = True
        for pk, rows in xtraj.items():
            if rows:
                ax.plot([r["step"] for r in rows], [r["centered_shared_language_margin"] for r in rows], "^-.", lw=1.8, label=f"{pk} xm margin")
                plotted_d = True
        ax.set_xlabel("Step")
        ax.set_ylabel("Score")
        ax.set_title("Useful Distinctions Preserved vs Destroyed")
        if plotted_d:
            ax.legend(fontsize=7.5)
        ax.grid(True, alpha=0.3)

        flags = learning_report.get("structural_flags", [])
        if flags:
            fig.text(0.5, 0.01, "FLAGS: " + " | ".join(flags), ha="center", fontsize=8.5, color="#c53030", fontweight="bold")

        fig.tight_layout(rect=[0, 0.03, 1, 0.96])
        fig.savefig(out_path, bbox_inches="tight")
    finally:
        fig.clear()
    return out_path
