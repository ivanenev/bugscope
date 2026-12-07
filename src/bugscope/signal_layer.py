"""Layer 1 — Signal Inspection (Architecture-Independent).

Covers:
1. Complex/real packet telemetry (Re/Im, magnitude, phase coherence/entropy, per-channel &
   per-frame energy, effective temporal support, complex Hermitian SVD rank, class/group separation).
2. Encoder input -> intermediate layers -> output inspection (dead/sparsity, Hermitian rank90,
   pairwise distance preservation across every intermediate layer, direct input-vs-output view).
3. Encoder-input synthetic test signal suite (impulses, stepped tone sweeps / chirps,
   harmonic stacks across base pitches, and noise) — tests whether the encoder preserves
   frequency order, harmonic spacing/dilation/shift covariance, and localized impulse structure.
4. Resolution & representation information-loss audit (raw input vs intermediate layers vs
   fixed-grid encoded packet, separating class information from group/speaker leakage via
   both eta^2 and df-adjusted omega^2).
"""

from __future__ import annotations

import math
from statistics import NormalDist as _NormalDist
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr

from bugscope.contracts import EncoderAdapter, EncoderTrace, array_sha256, make_readonly_copy
from bugscope.probes import (
    effective_svd_rank,
    flatten_real_features,
    pairwise_distance_preservation,
    probe_linear_and_knn,
    ridge_regression_r2,
    validate_disjoint_split_indices,
    variance_explained_eta2,
    variance_explained_omega2,
)


def _dist_stats(x: np.ndarray) -> Dict[str, float]:
    flat = np.asarray(x, dtype=np.float64).ravel()
    if flat.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "p05": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(flat)),
        "std": float(np.std(flat)),
        "min": float(np.min(flat)),
        "p05": float(np.quantile(flat, 0.05)),
        "p50": float(np.median(flat)),
        "p95": float(np.quantile(flat, 0.95)),
        "max": float(np.max(flat)),
    }


def _effective_support(energies: np.ndarray) -> float:
    """Inverse Simpson participation number of non-negative energy profile (0.0 when energy == 0)."""
    e = np.asarray(energies, dtype=np.float64).ravel()
    tot = float(np.sum(e))
    if e.size == 0 or tot <= 1e-12:
        return 0.0
    p = e / tot
    denom = float(np.sum(p ** 2))
    return float(1.0 / denom) if denom > 1e-15 else 0.0


def _trace_encoder_checked(encoder: EncoderAdapter, raw_inputs: np.ndarray, context: str) -> EncoderTrace:
    """Run `encoder.trace_batch` with strict input SHA-256 and `read_only_ok` verification."""
    raw_ro = make_readonly_copy(np.asarray(raw_inputs))
    sha0 = array_sha256(raw_ro)
    trace = encoder.trace_batch(raw_ro)
    sha1 = array_sha256(raw_ro)
    if sha0 != sha1 or not trace.read_only_ok:
        raise RuntimeError(
            f"Encoder `{encoder.name}` violated read-only invariant during {context}! "
            f"(dS_ok={sha0 == sha1}, trace_ok={trace.read_only_ok})"
        )
    return trace


def inspect_signal_packets(
    packets: np.ndarray,
    labels: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    window_len: int = 8,
    silence_floor: float = 0.05,
    max_corr_samples: int = 256,
) -> Dict[str, Any]:
    """Inspect a batch of complex or real signal packets `(B, D, T)`."""
    arr = np.asarray(packets)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D signal batch (B, D, T), got shape {arr.shape}")
    is_complex = bool(np.iscomplexobj(arr))
    c_arr = arr.astype(np.complex128, copy=False)
    B, D, T = c_arr.shape
    sr = c_arr.real
    si = c_arr.imag
    mag = np.abs(c_arr)
    phase = np.angle(c_arr)
    pkt_norms = np.linalg.norm(c_arr.reshape(B, -1), axis=1) if (B > 0 and D * T > 0) else np.zeros(B, dtype=np.float64)

    act_mask = mag > 1e-6
    if is_complex and np.any(act_mask):
        ph_act = phase[act_mask]
        circ_R = float(np.abs(np.mean(np.exp(1j * ph_act))))
        hist, _ = np.histogram(ph_act, bins=16, range=(-math.pi, math.pi), density=False)
        p_h = hist / np.maximum(hist.sum(), 1)
        p_nz = p_h[p_h > 0]
        phase_entropy_bits = float(-np.sum(p_nz * np.log2(p_nz)))
    else:
        circ_R = 0.0
        phase_entropy_bits = 0.0

    # Per-channel temporal phase-difference coherence (requires >= 2 adjacent phase steps so white noise != 1.0!)
    if is_complex and B > 0 and D > 0 and T >= 3:
        dt_prod = c_arr[:, :, 1:] * np.conj(c_arr[:, :, :-1])  # (B, D, T-1)
        dt_norm = np.abs(dt_prod)
        dt_m = dt_norm > 1e-12
        dt_unit = np.where(dt_m, dt_prod / np.maximum(dt_norm, 1e-12), 0.0 + 0.0j)
        cnt_bd = np.sum(dt_m, axis=2)  # (B, D)
        valid_bd = cnt_bd >= 2
        if np.any(valid_bd):
            r_bd = np.abs(np.sum(dt_unit, axis=2)[valid_bd]) / cnt_bd[valid_bd]
            temp_phase_coh = float(np.mean(r_bd))
        else:
            temp_phase_coh = 0.0
    else:
        temp_phase_coh = 0.0

    # Per-frame inter-channel phase-difference coherence (requires >= 2 adjacent channel steps!)
    if is_complex and B > 0 and D >= 3 and T > 0:
        dc_prod = c_arr[:, 1:, :] * np.conj(c_arr[:, :-1, :])  # (B, D-1, T)
        dc_norm = np.abs(dc_prod)
        dc_m = dc_norm > 1e-12
        dc_unit = np.where(dc_m, dc_prod / np.maximum(dc_norm, 1e-12), 0.0 + 0.0j)
        cnt_bt = np.sum(dc_m, axis=1)  # (B, T)
        valid_bt = cnt_bt >= 2
        if np.any(valid_bt):
            r_bt = np.abs(np.sum(dc_unit, axis=1)[valid_bt]) / cnt_bt[valid_bt]
            ch_phase_coh = float(np.mean(r_bt))
        else:
            ch_phase_coh = 0.0
    else:
        ch_phase_coh = 0.0

    # Channel & temporal energy profiles (zero-energy safe!)
    e_ch = np.mean(np.sum(mag ** 2, axis=2), axis=0) if (B > 0 and T > 0) else np.zeros(D, dtype=np.float64)
    e_time = np.mean(np.sum(mag ** 2, axis=1), axis=0) if (B > 0 and D > 0) else np.zeros(T, dtype=np.float64)
    t_eff = _effective_support(e_time)
    d_eff = _effective_support(e_ch)

    # Sliding window norms (T==0 / B==0 safe!)
    if B > 0 and T > 0 and D > 0:
        lw_eff = max(1, min(int(window_len), T))
        n_win = T - lw_eff + 1
        win_norms = np.empty((B, n_win), dtype=np.float64)
        for u in range(n_win):
            win_norms[:, u] = np.linalg.norm(c_arr[:, :, u : u + lw_eff].reshape(B, -1), axis=1)
        frac_below_sil = float(np.mean(win_norms < silence_floor))
    else:
        win_norms = np.zeros((0, 0), dtype=np.float64)
        frac_below_sil = 0.0

    # Complex Hermitian channel SVD rank on (B*T, D)
    if B > 0 and D > 0 and T > 0:
        ch_mat = (c_arr if is_complex else sr).transpose(0, 2, 1).reshape(-1, D)
        rank_info = effective_svd_rank(ch_mat, energy_threshold=0.90)
    else:
        rank_info = {"rank90": 0.0, "participation_ratio": 0.0, "top1_energy_frac": 0.0}

    # Within vs between class / group cosine similarity
    class_sep: Dict[str, float] = {}
    group_sep: Dict[str, float] = {}
    sub_n = min(B, max_corr_samples)
    if sub_n >= 4 and D * T > 0:
        sub_idx = np.linspace(0, B - 1, sub_n, dtype=np.int64)
        F_sub = flatten_real_features(c_arr[sub_idx])
        fn = np.linalg.norm(F_sub, axis=1, keepdims=True)
        Fu = np.where(fn > 1e-12, F_sub / np.maximum(fn, 1e-12), 0.0)
        sim_mat = Fu @ Fu.T
        iu = np.triu_indices(sub_n, k=1)

        if labels is not None:
            yl = np.asarray(labels)[sub_idx]
            same = yl[iu[0]] == yl[iu[1]]
            diff = ~same
            s_in = float(np.mean(sim_mat[iu][same])) if np.any(same) else float("nan")
            s_out = float(np.mean(sim_mat[iu][diff])) if np.any(diff) else float("nan")
            class_sep = {"within_cos": s_in, "between_cos": s_out, "margin": s_in - s_out}

        if groups is not None:
            gl = np.asarray(groups)[sub_idx]
            same_g = gl[iu[0]] == gl[iu[1]]
            diff_g = ~same_g
            if np.any(same_g) and np.any(diff_g):
                sg_in = float(np.mean(sim_mat[iu][same_g]))
                sg_out = float(np.mean(sim_mat[iu][diff_g]))
                group_sep = {"within_group_cos": sg_in, "between_group_cos": sg_out, "group_margin": sg_in - sg_out}

    tot_mag_e = float(np.sum(mag ** 2))
    return {
        "shape": [int(B), int(D), int(T)],
        "is_complex": is_complex,
        "real": _dist_stats(sr),
        "imag": _dist_stats(si),
        "imag_energy_frac": float(np.sum(si ** 2) / tot_mag_e) if tot_mag_e > 1e-30 else 0.0,
        "magnitude": _dist_stats(mag),
        "packet_l2_norm": _dist_stats(pkt_norms),
        "window_l2_norm": _dist_stats(win_norms),
        "frac_windows_below_silence": frac_below_sil,
        "phase_circ_R": circ_R,
        "phase_entropy_bits": phase_entropy_bits,
        "phase_entropy_max_bits": 4.0,
        "temporal_phase_coherence": temp_phase_coh,
        "channel_phase_coherence": ch_phase_coh,
        "t_eff": t_eff,
        "d_eff": d_eff,
        "channel_rank90": rank_info["rank90"],
        "channel_participation_ratio": rank_info["participation_ratio"],
        "e_time_profile": [float(v) for v in e_time],
        "e_ch_profile": [float(v) for v in e_ch],
        "class_separation": class_sep,
        "group_separation": group_sep,
    }


def inspect_encoder_trace(
    encoder: EncoderAdapter,
    raw_inputs: np.ndarray,
    labels: Optional[np.ndarray] = None,
    groups: Optional[np.ndarray] = None,
    window_len: int = 8,
    silence_floor: float = 0.05,
    keep_arrays: bool = False,
) -> Dict[str, Any]:
    """Inspect raw input -> every encoder intermediate layer -> final complex/real output.

    Preserves native input dtype (float, complex, or int tokens) and mechanically verifies `dS == 0.0`.
    """
    raw_ro = make_readonly_copy(np.asarray(raw_inputs))
    sha0 = array_sha256(raw_ro)
    trace = _trace_encoder_checked(encoder, raw_ro, context="inspect_encoder_trace")

    # Guard against a figure that looks like measurement but is an identity pass-through:
    # a complex stage whose phase is a single constant is degenerate, not "zero phase".
    out_arr = np.asarray(trace.output)
    out_is_complex = np.iscomplexobj(out_arr)
    phase_unique = int(np.unique(np.round(np.angle(out_arr), 9)).size) if (out_is_complex and out_arr.size > 0) else 0
    max_imag = float(np.max(np.abs(out_arr.imag))) if (out_is_complex and out_arr.size > 0) else 0.0
    degenerate_phase_panel = bool(
        out_is_complex and out_arr.size > 0 and phase_unique <= 1 and max_imag < 1e-12
    )

    layer_summaries: List[Dict[str, Any]] = []
    raw_flat = flatten_real_features(raw_ro)

    all_stages: List[Tuple[str, np.ndarray]] = [("00_raw_input", raw_ro)]
    for lname, act in trace.intermediates.items():
        all_stages.append((lname, np.asarray(act)))
    all_stages.append(("ZZ_encoder_output", np.asarray(trace.output)))

    for idx_s, (sname, arr) in enumerate(all_stages):
        flat = flatten_real_features(arr)
        norms = np.linalg.norm(flat, axis=1) if flat.shape[0] > 0 else np.zeros(0, dtype=np.float64)
        zero_frac = float(np.mean(np.abs(flat) < 1e-8)) if flat.size else 0.0
        dead_feat_frac = (
            float(np.mean(np.std(flat, axis=0) < 1e-8))
            if (flat.shape[0] >= 2 and flat.shape[1] > 0)
            else float("nan")
        )
        # Use exact complex Hermitian SVD rank on complex arrays (no 2x real-concat inflation!)
        rk = effective_svd_rank(arr)
        if idx_s == 0:
            dist_pres = 1.0
        elif flat.shape[0] == raw_flat.shape[0]:
            dist_pres = pairwise_distance_preservation(raw_flat, flat)
        else:
            dist_pres = float("nan")
        entry: Dict[str, Any] = {
            "stage": sname,
            "shape": [int(d) for d in arr.shape],
            "is_complex": bool(np.iscomplexobj(arr)),
            "sample_l2_mean": float(np.mean(norms)) if norms.size else 0.0,
            "sample_l2_std": float(np.std(norms)) if norms.size else 0.0,
            "zero_frac": zero_frac,
            "dead_feature_frac": dead_feat_frac,
            "rank90": rk["rank90"],
            "participation_ratio": rk["participation_ratio"],
            "input_distance_spearman": dist_pres,
        }
        if labels is not None and flat.shape[0] == len(labels) and flat.shape[0] >= 4 and flat.shape[1] > 0:
            eta_c = variance_explained_eta2(flat, labels)
            om_c = variance_explained_omega2(flat, labels)
            entry["mean_class_eta2"] = float(np.mean(eta_c))
            entry["mean_class_omega2"] = float(max(0.0, float(np.mean(om_c))))
            entry["max_class_eta2"] = float(np.max(eta_c))
        if (
            groups is not None
            and flat.shape[0] == len(groups)
            and flat.shape[0] >= 4
            and flat.shape[1] > 0
            and len(set(np.asarray(groups).tolist())) >= 2
        ):
            eta_g = variance_explained_eta2(flat, groups)
            om_g = variance_explained_omega2(flat, groups)
            entry["mean_group_eta2"] = float(np.mean(eta_g))
            entry["mean_group_omega2"] = float(max(0.0, float(np.mean(om_g))))
            entry["max_group_eta2"] = float(np.max(eta_g))
        layer_summaries.append(entry)

    out_arr = np.asarray(trace.output)
    output_packet_stats: Optional[Dict[str, Any]] = None
    if out_arr.ndim == 3:
        output_packet_stats = inspect_signal_packets(
            out_arr,
            labels=labels,
            groups=groups,
            window_len=window_len,
            silence_floor=silence_floor,
        )

    in_out_alignment: Dict[str, Any] = {}
    if raw_ro.ndim == 3 and out_arr.ndim == 3 and raw_ro.shape[0] > 0:
        in_mag = np.abs(raw_ro)
        out_mag = np.abs(out_arr)
        in_t = np.mean(np.sum(in_mag ** 2, axis=1), axis=0)
        out_t = np.mean(np.sum(out_mag ** 2, axis=1), axis=0)
        if len(in_t) == len(out_t) and len(in_t) >= 3 and np.std(in_t) > 1e-12 and np.std(out_t) > 1e-12:
            rho_t, _ = spearmanr(in_t, out_t)
            in_out_alignment["temporal_energy_spearman"] = float(rho_t)
        in_f = np.mean(np.sum(in_mag ** 2, axis=2), axis=0)
        out_f = np.mean(np.sum(out_mag ** 2, axis=2), axis=0)
        if len(in_f) == len(out_f) and len(in_f) >= 3 and np.std(in_f) > 1e-12 and np.std(out_f) > 1e-12:
            rho_f, _ = spearmanr(in_f, out_f)
            in_out_alignment["channel_energy_spearman"] = float(rho_f)
        in_out_alignment["input_to_output_distance_spearman"] = layer_summaries[-1]["input_distance_spearman"]
        in_rk = layer_summaries[0]["rank90"]
        in_out_alignment["rank90_ratio_out_over_in"] = (
            float(layer_summaries[-1]["rank90"] / in_rk) if in_rk > 1e-9 else float("nan")
        )

    res: Dict[str, Any] = {
        "encoder_name": encoder.name,
        "input_spec": encoder.input_spec(),
        "output_is_complex": out_is_complex,
        "output_phase_unique_values": phase_unique,
        "degenerate_phase_panel": degenerate_phase_panel,
        "read_only_ok": True,
        "input_sha256": sha0,
        "num_intermediates": len(trace.intermediates),
        "layer_summaries": layer_summaries,
        "output_packet_stats": output_packet_stats,
        "input_vs_output_alignment": in_out_alignment,
    }
    if keep_arrays:
        res["_trace"] = trace
    return res


def generate_encoder_test_signals(
    input_spec: Dict[str, Any],
    seed: int = 0,
    n_tones: int = 12,
    n_harmonics: int = 4,
    n_noise: int = 8,
) -> Dict[str, Dict[str, Any]]:
    """Generate standardized synthetic test signals tailored to the encoder's raw input space."""
    rng = np.random.default_rng(seed)
    domain = str(input_spec.get("domain", "spectrogram")).lower()
    shape = tuple(int(s) for s in input_spec["shape"])
    if any(s <= 0 for s in shape):
        raise ValueError(f"All input_spec['shape'] dimensions must be positive, got {shape}")
    if int(n_tones) < 1 or int(n_harmonics) < 1 or int(n_noise) < 1:
        raise ValueError(f"n_tones, n_harmonics, and n_noise must all be >= 1, got {(n_tones, n_harmonics, n_noise)}")

    if domain == "spectrogram" and len(shape) == 2:
        F, T = shape
        # 1. Impulses (safe even for F=1 or T=1)
        f_lo, f_hi = (min(max(1, F // 8), F - 1), max(0, F - 1 - max(1, F // 8))) if F >= 3 else (0, F - 1)
        t_lo, t_hi = (min(max(1, T // 6), T - 1), max(0, T - 1 - max(1, T // 6))) if T >= 3 else (0, T - 1)
        f_pts = np.unique(np.clip(np.linspace(f_lo, max(f_lo, f_hi), min(4, F), dtype=int), 0, F - 1))
        t_pts = np.unique(np.clip(np.linspace(t_lo, max(t_lo, t_hi), min(4, T), dtype=int), 0, T - 1))
        impulses, imp_meta = [], []
        for fp in f_pts:
            for tp in t_pts:
                x = np.zeros((F, T), dtype=np.float64)
                x[int(fp), int(tp)] = 1.0
                impulses.append(x)
                imp_meta.append({"freq_bin": int(fp), "time_bin": int(tp)})
        imp_arr = np.stack(impulses, axis=0)

        # 2. Stepped tone sweep + chirp
        t_f_lo = 2 if F >= 6 else 0
        t_f_hi = (F - 3) if F >= 6 else (F - 1)
        tone_bins = np.unique(np.clip(np.linspace(t_f_lo, max(t_f_lo, t_f_hi), min(n_tones, F), dtype=int), 0, F - 1))
        grid_f = np.arange(F, dtype=np.float64)[:, None]
        tones = [np.exp(-0.5 * ((grid_f - float(fb)) / 0.85) ** 2) * np.ones((1, T), dtype=np.float64) for fb in tone_bins]
        chirp = np.zeros((F, T), dtype=np.float64)
        f_traj = np.linspace(float(t_f_lo), float(max(t_f_lo, t_f_hi)), T)
        for ti, fc in enumerate(f_traj):
            chirp[:, ti] = np.exp(-0.5 * ((np.arange(F) - fc) / 0.85) ** 2)
        tone_arr = np.stack(tones, axis=0)

        # 3. Harmonic stacks across base fundamentals f0
        max_f0 = max(1, (F - 1) // max(n_harmonics, 2))
        min_f0 = min(2, max_f0)
        f0_list = np.unique(np.clip(np.linspace(min_f0, max_f0, min(8, max(2, max_f0 - min_f0 + 1)), dtype=int), 1, max(1, F - 1)))
        harmonics, harm_meta = [], []
        for f0 in f0_list:
            x = np.zeros((F, T), dtype=np.float64)
            active_bins = []
            for h in range(1, n_harmonics + 1):
                hb = h * int(f0)
                if hb < F:
                    amp = 1.0 / math.sqrt(float(h))
                    x += amp * np.exp(-0.5 * ((grid_f - float(hb)) / 0.75) ** 2)
                    active_bins.append(hb)
            mx = float(np.max(x))
            if mx > 1e-12:
                x = x / mx
            harmonics.append(x)
            harm_meta.append({"f0_bin": int(f0), "harmonic_bins": active_bins})
        harm_arr = np.stack(harmonics, axis=0)

        # 4. Noise
        noise_arr = np.clip(rng.uniform(0.0, 1.0, size=(n_noise, F, T)), 0.0, 1.0)
        return {
            "impulses": {"inputs": imp_arr, "meta": imp_meta},
            "tone_sweep": {"inputs": tone_arr, "freq_bins": tone_bins.tolist(), "chirp": chirp[None, :, :]},
            "harmonic_stacks": {"inputs": harm_arr, "meta": harm_meta},
            "noise": {"inputs": noise_arr, "meta": {"n_samples": n_noise}},
        }

    if domain == "waveform" and len(shape) == 1:
        T = shape[0]
        sr = float(input_spec.get("sample_rate", 8000.0))
        if sr <= 0.0:
            raise ValueError(f"sample_rate must be positive, got {sr}")
        t = np.arange(T, dtype=np.float64) / sr
        t_pts = np.unique(np.clip(np.linspace(max(0, T // 8), max(0, T - 1 - T // 8), min(8, T), dtype=int), 0, T - 1))
        imp_arr = np.zeros((len(t_pts), T), dtype=np.float64)
        for i, tp in enumerate(t_pts):
            imp_arr[i, int(tp)] = 1.0

        f_hi = 0.40 * sr
        f_lo = min(120.0, 0.05 * sr)
        freqs = np.geomspace(f_lo, f_hi, n_tones)
        tone_arr = np.stack([np.sin(2.0 * math.pi * f * t) for f in freqs], axis=0)
        f_inst = np.linspace(f_lo, f_hi, T)
        chirp = np.sin(2.0 * math.pi * np.cumsum(f_inst) / sr)[None, :]

        f0_hi = f_hi / float(max(n_harmonics, 2))
        f0_lo = min(f_lo, 0.25 * f0_hi)
        f0s = np.geomspace(f0_lo, f0_hi, 6)
        harms, harm_meta = [], []
        for f0 in f0s:
            sig = np.zeros(T, dtype=np.float64)
            for h in range(1, n_harmonics + 1):
                sig += (1.0 / math.sqrt(float(h))) * np.sin(2.0 * math.pi * h * f0 * t)
            mx = float(np.max(np.abs(sig)))
            if mx > 1e-12:
                sig = sig / mx
            harms.append(sig)
            harm_meta.append({"f0_hz": float(f0), "harmonics_hz": [float(h * f0) for h in range(1, n_harmonics + 1)]})
        harm_arr = np.stack(harms, axis=0)
        noise_arr = rng.normal(0.0, 0.5, size=(n_noise, T))
        return {
            "impulses": {"inputs": imp_arr, "meta": [{"time_idx": int(tp)} for tp in t_pts]},
            "tone_sweep": {"inputs": tone_arr, "freq_hz": freqs.tolist(), "chirp": chirp},
            "harmonic_stacks": {"inputs": harm_arr, "meta": harm_meta},
            "noise": {"inputs": noise_arr, "meta": {"n_samples": n_noise}},
        }

    if len(shape) == 2 or (len(shape) == 3 and domain == "image"):
        H, W = shape[-2], shape[-1]
        C = shape[0] if len(shape) == 3 else None
        yy, xx = np.meshgrid(np.linspace(0, 1, H), np.linspace(0, 1, W), indexing="ij")

        def _wrap(img2d: np.ndarray) -> np.ndarray:
            return np.repeat(img2d[None, :, :], C, axis=0) if C is not None else img2d

        y_lo, y_hi = (min(2, H - 1), max(0, H - 3)) if H >= 5 else (0, H - 1)
        x_lo, x_hi = (min(2, W - 1), max(0, W - 3)) if W >= 5 else (0, W - 1)
        y_pts = np.unique(np.clip(np.linspace(y_lo, max(y_lo, y_hi), min(3, H), dtype=int), 0, H - 1))
        x_pts = np.unique(np.clip(np.linspace(x_lo, max(x_lo, x_hi), min(3, W), dtype=int), 0, W - 1))
        impulses, imp_meta = [], []
        for yi in y_pts:
            for xi in x_pts:
                im = np.zeros((H, W), dtype=np.float64)
                im[int(yi), int(xi)] = 1.0
                impulses.append(_wrap(im))
                imp_meta.append({"y": int(yi), "x": int(xi)})

        # Stay strictly below vertical spatial Nyquist ((H - 1) / 2 cycles across linspace(0, 1, H))
        nyq_safe = max(0.25, 0.35 * max(1.0, float(H - 1)))
        f_lo_img = min(0.5, 0.25 * nyq_safe)
        freqs = np.linspace(f_lo_img, nyq_safe, n_tones)
        tones = [_wrap(0.5 + 0.5 * np.sin(2.0 * math.pi * f * yy)) for f in freqs]
        # True horizontal-sweep chirp: vertical spatial frequency sweeps linearly across columns x
        f_of_x = f_lo_img + (nyq_safe - f_lo_img) * xx
        chirp = _wrap(0.5 + 0.5 * np.sin(2.0 * math.pi * f_of_x * yy))[None, ...]

        f0_hi_img = nyq_safe / float(max(n_harmonics, 2))
        f0_lo_img = min(f_lo_img, 0.25 * f0_hi_img)
        f0s = np.linspace(f0_lo_img, f0_hi_img, 6)
        harms, harm_meta = [], []
        for f0 in f0s:
            im = np.zeros((H, W), dtype=np.float64)
            for h in range(1, n_harmonics + 1):
                im += (1.0 / math.sqrt(float(h))) * np.sin(2.0 * math.pi * h * f0 * yy)
            span = float(im.max() - im.min())
            im = (im - im.min()) / (span + 1e-12) if span > 1e-12 else np.full_like(im, 0.5)
            harms.append(_wrap(im))
            harm_meta.append({"f0_cycles": float(f0)})

        noise_arr = rng.uniform(0.0, 1.0, size=(n_noise,) + shape)
        return {
            "impulses": {"inputs": np.stack(impulses, axis=0), "meta": imp_meta},
            "tone_sweep": {"inputs": np.stack(tones, axis=0), "freq_cycles": freqs.tolist(), "chirp": chirp},
            "harmonic_stacks": {"inputs": np.stack(harms, axis=0), "meta": harm_meta},
            "noise": {"inputs": noise_arr, "meta": {"n_samples": n_noise}},
        }

    # Generic 1D vector fallback (with genuine Nyquist-safe chirp!)
    dim = int(np.prod(shape))
    idxs = np.unique(np.clip(np.linspace(0, max(0, dim - 1), min(8, dim), dtype=int), 0, max(0, dim - 1)))
    imp_arr = np.zeros((len(idxs), dim), dtype=np.float64)
    for i, p in enumerate(idxs):
        imp_arr[i, int(p)] = 1.0
    t_ax = np.linspace(0.0, 1.0, dim)
    nyq_v = max(0.25, 0.35 * max(1.0, float(dim - 1)))
    f_lo_v = min(0.5, 0.25 * nyq_v)
    freqs = np.linspace(f_lo_v, nyq_v, n_tones)
    tone_arr = np.stack([0.5 + 0.5 * np.sin(2.0 * math.pi * f * t_ax) for f in freqs], axis=0)
    chirp_v = (0.5 + 0.5 * np.sin(2.0 * math.pi * (f_lo_v * t_ax + 0.5 * (nyq_v - f_lo_v) * (t_ax ** 2))))[None, :]
    f0_hi_v = nyq_v / float(max(n_harmonics, 2))
    f0_lo_v = min(f_lo_v, 0.25 * f0_hi_v)
    f0s = np.linspace(f0_lo_v, f0_hi_v, 6)
    harm_arr = np.stack(
        [sum((1.0 / math.sqrt(h)) * np.sin(2.0 * math.pi * h * f0 * t_ax) for h in range(1, n_harmonics + 1)) for f0 in f0s],
        axis=0,
    )
    noise_arr = rng.normal(0.0, 0.5, size=(n_noise, dim))
    return {
        "impulses": {"inputs": imp_arr.reshape((-1,) + shape), "meta": [{"idx": int(p)} for p in idxs]},
        "tone_sweep": {"inputs": tone_arr.reshape((-1,) + shape), "freq_cycles": freqs.tolist(), "chirp": chirp_v.reshape((-1,) + shape)},
        "harmonic_stacks": {"inputs": harm_arr.reshape((-1,) + shape), "meta": [{"f0": float(f0)} for f0 in f0s]},
        "noise": {"inputs": noise_arr.reshape((-1,) + shape), "meta": {"n_samples": n_noise}},
    }


def _find_strict_spectral_peaks(s: np.ndarray, rel_thresh: float = 0.25) -> List[int]:
    """Find strict local spectral peaks above `rel_thresh * max(s)` (returns [] on dead/constant spectra)."""
    arr = np.asarray(s, dtype=np.float64).ravel()
    D = arr.size
    if D < 3:
        return []
    mx = float(np.max(arr))
    mn = float(np.min(arr))
    if mx <= 1e-12 or (mx - mn) <= 1e-9:
        return []
    th = mn + rel_thresh * (mx - mn)
    peaks: List[int] = []
    d = 1
    while d < D - 1:
        if arr[d] >= th and arr[d] > arr[d - 1]:
            # Walk across any flat plateau to check if it strictly drops on the right
            end = d
            while end + 1 < D - 1 and arr[end + 1] == arr[d]:
                end += 1
            if arr[end] > arr[end + 1]:
                peaks.append((d + end) // 2)
            d = end + 1
        else:
            d += 1
    return peaks


def _scale_dilate_profile(s: np.ndarray, scale: float) -> np.ndarray:
    """Resample 1D channel power spectrum `s` by multiplicative frequency factor `scale` (f -> scale * f)."""
    D = len(s)
    if D < 2 or scale <= 0.0:
        return np.zeros_like(s)
    grid = np.arange(D, dtype=np.float64)
    src = grid / scale
    return np.interp(src, grid, s, left=0.0, right=0.0)


def probe_encoder_test_signals(
    encoder: EncoderAdapter,
    seed: int = 0,
    keep_arrays: bool = False,
    kinds: Optional[Tuple[str, ...]] = None,
) -> Dict[str, Any]:
    """Inject impulses, tone sweeps, harmonic stacks, and noise at the ENCODER INPUT.

    `kinds`: optional subset of `("impulses", "tone_sweep", "harmonic_stacks", "noise")`
    to run selectively. Verifies `read_only_ok` and input SHA-256 on every probe batch.
    """
    all_kinds = ("impulses", "tone_sweep", "harmonic_stacks", "noise")
    active_kinds = tuple(k for k in (kinds if kinds is not None else all_kinds) if k in all_kinds)
    spec = encoder.input_spec()
    suite = generate_encoder_test_signals(spec, seed=seed)

    arrays_out: Dict[str, Any] = {}
    out: Dict[str, Any] = {
        "encoder_name": encoder.name,
        "input_spec": spec,
        "read_only_ok": True,
        "active_kinds": list(active_kinds),
    }

    # 1. Impulses
    if "impulses" in active_kinds:
        imp_trace = _trace_encoder_checked(encoder, suite["impulses"]["inputs"], "probe_impulses")
        imp_out = np.asarray(imp_trace.output)
        imp_mag = np.abs(imp_out)
        imp_metrics: Dict[str, Any] = {"n_impulses": int(imp_out.shape[0])}
        if imp_out.ndim == 3 and imp_out.shape[1] > 0 and imp_out.shape[2] > 0:
            B_i, D_o, T_o = imp_out.shape
            t_effs, d_effs, t_peaks, d_peaks = [], [], [], []
            for b in range(B_i):
                et = np.sum(imp_mag[b] ** 2, axis=0)
                ed = np.sum(imp_mag[b] ** 2, axis=1)
                t_effs.append(_effective_support(et))
                d_effs.append(_effective_support(ed))
                t_peaks.append(int(np.argmax(et)) if float(np.sum(et)) > 1e-12 else -1)
                d_peaks.append(int(np.argmax(ed)) if float(np.sum(ed)) > 1e-12 else -1)
            imp_metrics.update({
                "mean_temporal_spread_t_eff": float(np.mean(t_effs)) if t_effs else 0.0,
                "mean_channel_spread_d_eff": float(np.mean(d_effs)) if d_effs else 0.0,
                "t_eff_frac_of_T": float(np.mean(t_effs) / max(T_o, 1)) if t_effs else 0.0,
                "d_eff_frac_of_D": float(np.mean(d_effs) / max(D_o, 1)) if d_effs else 0.0,
                "peak_time_bins": t_peaks,
                "peak_channel_bins": d_peaks,
            })
        else:
            imp_metrics["output_l2_mean"] = (
                float(np.mean(np.linalg.norm(flatten_real_features(imp_out), axis=1))) if imp_out.size else 0.0
            )
        out["impulses"] = imp_metrics
        if keep_arrays:
            arrays_out["impulses_in"] = suite["impulses"]["inputs"]
            arrays_out["impulses_out"] = imp_out

    # 2. Tone sweep (frequency order preservation — silent tones/frames & D_o==0 guarded!)
    tone_norm: Optional[float] = None
    if "tone_sweep" in active_kinds:
        tone_trace = _trace_encoder_checked(encoder, suite["tone_sweep"]["inputs"], "probe_tone_sweep")
        tone_out = np.asarray(tone_trace.output)
        tone_mag = np.abs(tone_out)
        chirp_trace = _trace_encoder_checked(encoder, suite["tone_sweep"]["chirp"], "probe_chirp")
        chirp_out = np.asarray(chirp_trace.output)

        n_tones = tone_out.shape[0]
        freq_order_idx = np.arange(n_tones, dtype=np.float64)
        tone_metrics: Dict[str, Any] = {"n_tones": int(n_tones)}

        tf = flatten_real_features(tone_out)
        tn = np.linalg.norm(tf, axis=1, keepdims=True)
        tone_norm = float(np.mean(tn)) if tn.size else 0.0
        tu = np.where(tn > 1e-12, tf / np.maximum(tn, 1e-12), 0.0)
        tone_cos = tu @ tu.T
        adj_cos = [float(tone_cos[i, i + 1]) for i in range(n_tones - 1)] if n_tones > 1 else [0.0]
        far_cos = [float(tone_cos[i, j]) for i in range(n_tones) for j in range(i + 3, n_tones)]
        tone_metrics["adjacent_tone_cos_mean"] = float(np.mean(adj_cos))
        tone_metrics["distant_tone_cos_mean"] = float(np.mean(far_cos)) if far_cos else 0.0
        tone_metrics["local_vs_global_freq_locality"] = float(
            tone_metrics["adjacent_tone_cos_mean"] - tone_metrics["distant_tone_cos_mean"]
        )

        if tone_out.ndim == 3 and tone_out.shape[1] > 0 and tone_out.shape[2] > 0:
            _, D_o, T_o = tone_out.shape
            ch_power = np.sum(tone_mag ** 2, axis=2)  # (n_tones, D_o)
            tone_pow = np.sum(ch_power, axis=1)
            valid_t = tone_pow > 1e-12
            ch_idx = np.arange(D_o, dtype=np.float64)
            centroids = np.where(valid_t, (ch_power @ ch_idx) / np.maximum(tone_pow, 1e-12), np.nan)
            dom_ch = np.where(valid_t, np.argmax(ch_power, axis=1).astype(np.float64), np.nan)

            if int(np.sum(valid_t)) >= 3 and np.std(centroids[valid_t]) > 1e-12:
                rho_cent, _ = spearmanr(freq_order_idx[valid_t], centroids[valid_t])
            else:
                rho_cent = 0.0
            if int(np.sum(valid_t)) >= 3 and np.std(dom_ch[valid_t]) > 1e-12:
                rho_dom, _ = spearmanr(freq_order_idx[valid_t], dom_ch[valid_t])
            else:
                rho_dom = 0.0

            tone_metrics.update({
                "active_tone_count": int(np.sum(valid_t)),
                "centroid_freq_order_spearman": float(rho_cent) if np.isfinite(rho_cent) else 0.0,
                "dominant_ch_freq_order_spearman": float(rho_dom) if np.isfinite(rho_dom) else 0.0,
                "abs_centroid_order_spearman": float(abs(rho_cent)) if np.isfinite(rho_cent) else 0.0,
                "output_channel_centroids": [float(c) for c in centroids],
                "output_dominant_channels": [int(c) if np.isfinite(c) else -1 for c in dom_ch],
                "tone_rank90": effective_svd_rank(tone_out)["rank90"],
            })

            cmag = np.abs(chirp_out[0])  # (D_o, T_o)
            frame_pow = np.sum(cmag ** 2, axis=0)
            valid_f = frame_pow > 1e-12
            c_t_cent = np.where(valid_f, (ch_idx @ (cmag ** 2)) / np.maximum(frame_pow, 1e-12), np.nan)
            t_idx = np.arange(T_o, dtype=np.float64)
            if int(np.sum(valid_f)) >= 3 and np.std(c_t_cent[valid_f]) > 1e-12:
                rho_chirp, _ = spearmanr(t_idx[valid_f], c_t_cent[valid_f])
            else:
                rho_chirp = 0.0
            tone_metrics["chirp_time_centroid_spearman"] = float(rho_chirp) if np.isfinite(rho_chirp) else 0.0
        out["tone_sweep"] = tone_metrics
        if keep_arrays:
            arrays_out["tones_in"] = suite["tone_sweep"]["inputs"]
            arrays_out["tones_out"] = tone_out
            arrays_out["tone_cos_matrix"] = tone_cos
            arrays_out["chirp_in"] = suite["tone_sweep"]["chirp"]
            arrays_out["chirp_out"] = chirp_out

    # 3. Harmonic stacks
    if "harmonic_stacks" in active_kinds:
        harm_trace = _trace_encoder_checked(encoder, suite["harmonic_stacks"]["inputs"], "probe_harmonic_stacks")
        harm_out = np.asarray(harm_trace.output)
        harm_mag = np.abs(harm_out)
        hf = flatten_real_features(harm_out)
        hn = np.linalg.norm(hf, axis=1, keepdims=True)
        hu = np.where(hn > 1e-12, hf / np.maximum(hn, 1e-12), 0.0)
        h_cos = hu @ hu.T
        n_h = harm_out.shape[0]
        h_off = h_cos[np.triu_indices(n_h, k=1)] if n_h > 1 else np.zeros(1)
        harm_metrics: Dict[str, Any] = {
            "n_stacks": int(n_h),
            "pairwise_stack_cos_mean": float(np.mean(h_off)),
            "stack_rank90": effective_svd_rank(harm_out)["rank90"],
        }
        if harm_out.ndim == 3 and harm_out.shape[1] > 0 and harm_out.shape[2] > 0:
            _, D_o, _ = harm_out.shape
            ch_specs = np.sum(harm_mag ** 2, axis=2)  # (n_h, D_o)
            ch_norms = np.linalg.norm(ch_specs, axis=1, keepdims=True)
            ch_specs_n = np.where(ch_norms > 1e-12, ch_specs / np.maximum(ch_norms, 1e-12), 0.0)
            best_shift_corrs: List[float] = []
            best_shifts: List[int] = []
            dilation_corrs: List[float] = []
            spacing_cvs: List[float] = []
            h_meta = suite["harmonic_stacks"]["meta"]
            max_shift = D_o // 2

            for i in range(n_h):
                peaks = _find_strict_spectral_peaks(ch_specs[i], rel_thresh=0.25)
                if len(peaks) >= 3:
                    diffs = np.diff(peaks).astype(np.float64)
                    spacing_cvs.append(float(np.std(diffs) / (np.mean(diffs) + 1e-12)))
                if i + 1 < n_h:
                    s0, s1 = ch_specs_n[i], ch_specs_n[i + 1]
                    best_c, best_d = 0.0, 0
                    if float(np.linalg.norm(s0)) > 1e-12 and float(np.linalg.norm(s1)) > 1e-12:
                        best_c = -1.0
                        for dd in range(-max_shift, max_shift + 1):
                            if dd == 0:
                                c = float(np.dot(s0, s1))
                            elif dd > 0:
                                c = float(np.dot(s0[:-dd], s1[dd:]))
                            else:
                                c = float(np.dot(s0[-dd:], s1[:dd]))
                            if c > best_c:
                                best_c, best_d = c, dd
                        f0_cur = float(h_meta[i].get("f0_bin", h_meta[i].get("f0_hz", h_meta[i].get("f0_cycles", h_meta[i].get("f0", 1.0)))))
                        f0_nxt = float(h_meta[i + 1].get("f0_bin", h_meta[i + 1].get("f0_hz", h_meta[i + 1].get("f0_cycles", h_meta[i + 1].get("f0", 1.0)))))
                        ratio = f0_nxt / max(f0_cur, 1e-9)
                        s0_dil = _scale_dilate_profile(ch_specs[i], ratio)
                        dn0 = float(np.linalg.norm(s0_dil))
                        dn1 = float(np.linalg.norm(ch_specs[i + 1]))
                        dilation_corrs.append(float(np.dot(s0_dil, ch_specs[i + 1]) / (dn0 * dn1)) if (dn0 > 1e-12 and dn1 > 1e-12) else 0.0)
                    else:
                        dilation_corrs.append(0.0)
                    best_shift_corrs.append(best_c)
                    best_shifts.append(best_d)

            harm_metrics.update({
                "shift_covariant_max_corr_mean": float(np.mean(best_shift_corrs)) if best_shift_corrs else 0.0,
                "harmonic_scale_covariant_corr_mean": float(np.mean(dilation_corrs)) if dilation_corrs else 0.0,
                "best_channel_shifts": best_shifts,
                "peak_spacing_cv_mean": float(np.mean(spacing_cvs)) if spacing_cvs else float("nan"),
            })
        out["harmonic_stacks"] = harm_metrics
        if keep_arrays:
            arrays_out["harmonics_in"] = suite["harmonic_stacks"]["inputs"]
            arrays_out["harmonics_out"] = harm_out

    # 4. Noise control
    if "noise" in active_kinds:
        noise_trace = _trace_encoder_checked(encoder, suite["noise"]["inputs"], "probe_noise")
        noise_out = np.asarray(noise_trace.output)
        nf = flatten_real_features(noise_out)
        noise_norm = float(np.mean(np.linalg.norm(nf, axis=1))) if nf.size else 0.0
        noise_metrics: Dict[str, Any] = {
            "noise_output_l2_mean": noise_norm,
            "tone_to_noise_l2_ratio": (
                float(tone_norm / noise_norm) if (tone_norm is not None and noise_norm > 1e-12) else float("nan")
            ),
            "noise_rank90": effective_svd_rank(noise_out)["rank90"],
        }
        if noise_out.ndim == 3 and noise_out.shape[1] > 0 and noise_out.shape[2] > 0:
            n_pkt = inspect_signal_packets(noise_out)
            noise_metrics["noise_phase_entropy_bits"] = n_pkt["phase_entropy_bits"]
            noise_metrics["noise_t_eff"] = n_pkt["t_eff"]
            noise_metrics["noise_d_eff"] = n_pkt["d_eff"]
        out["noise"] = noise_metrics
        if keep_arrays:
            arrays_out["noise_in"] = suite["noise"]["inputs"]
            arrays_out["noise_out"] = noise_out

    if keep_arrays:
        out["_arrays"] = arrays_out
    return out


def audit_representation_resolution(
    stages_tr: Dict[str, np.ndarray],
    y_tr: np.ndarray,
    stages_te: Dict[str, np.ndarray],
    y_te: np.ndarray,
    groups_tr: Optional[np.ndarray] = None,
    groups_te: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Quantify exact class & group information retained vs lost across signal resolutions/stages.

    Uses unbiased df-adjusted omega^2 (alongside eta^2) and guards single-group test splits
    (such as leave-one-speaker-out evaluation) while also measuring multi-speaker leakage on `groups_tr`.
    """
    results: Dict[str, Any] = {}
    stage_order = [k for k in stages_tr.keys() if k in stages_te]
    prev_ridge: Optional[float] = None
    has_multi_grp_te = groups_te is not None and len(set(np.asarray(groups_te).tolist())) >= 2
    has_multi_grp_tr = groups_tr is not None and len(set(np.asarray(groups_tr).tolist())) >= 2

    for sname in stage_order:
        Xtr = flatten_real_features(stages_tr[sname])
        Xte = flatten_real_features(stages_te[sname])
        clf = probe_linear_and_knn(Xtr, y_tr, Xte, y_te)
        rk = effective_svd_rank(stages_te[sname])
        entry: Dict[str, Any] = {
            "dim": int(Xtr.shape[1]),
            "rank90_te": rk["rank90"],
            "class_probes": clf,
            "delta_ridge_vs_prev": 0.0 if prev_ridge is None else float(clf["ridge_clf"] - prev_ridge),
        }
        prev_ridge = clf["ridge_clf"]

        if Xte.shape[1] > 0 and len(Xte) >= 3:
            eta_c_te = variance_explained_eta2(Xte, y_te)
            om_c_te = variance_explained_omega2(Xte, y_te)
            mc_om_te = float(max(0.0, float(np.mean(om_c_te))))
            entry["mean_class_eta2_te"] = float(np.mean(eta_c_te))
            entry["mean_class_omega2_te"] = mc_om_te
            if has_multi_grp_te:
                eta_g_te = variance_explained_eta2(Xte, np.asarray(groups_te))
                om_g_te = variance_explained_omega2(Xte, np.asarray(groups_te))
                mg_om = float(max(0.0, float(np.mean(om_g_te))))
                entry["mean_group_eta2_te"] = float(np.mean(eta_g_te))
                entry["mean_group_omega2_te"] = mg_om
                entry["class_to_group_omega2_ratio_te"] = (
                    float(mc_om_te / mg_om) if mg_om > 1e-12 else float("nan")
                )

        if has_multi_grp_tr and Xtr.shape[1] > 0 and len(Xtr) >= 3:
            om_c_tr = variance_explained_omega2(Xtr, y_tr)
            om_g_tr = variance_explained_omega2(Xtr, np.asarray(groups_tr))
            mc_tr = float(max(0.0, float(np.mean(om_c_tr))))
            mg_tr = float(max(0.0, float(np.mean(om_g_tr))))
            entry["mean_class_omega2_tr"] = mc_tr
            entry["mean_group_omega2_tr"] = mg_tr
            entry["class_to_group_omega2_ratio_tr"] = (
                float(mc_tr / mg_tr) if mg_tr > 1e-12 else float("nan")
            )

        results[sname] = entry
    return {"stage_order": stage_order, "stages": results}


def analyze_frequency_spectrum(
    signal: np.ndarray,
    *,
    sample_rate: float = 1.0,
    rolloff_frac: float = 0.85,
    top_k_peaks: int = 5,
    detrend_dc: bool = False,
) -> Dict[str, Any]:
    """Universal frequency-domain & complex I/Q analyzer for any 1D `(T,)`, 2D `(D, T)`, or 3D `(B, D, T)` signal.

    - Real signals use one-sided `rfft` with exact Parseval weighting (factor 2 on interior bins).
    - Complex signals use full two-sided `fftshift(fft)` to preserve positive vs negative quadrature
      frequencies, plus complex I/Q circularity ratio `|E[z^2]| / E[|z|^2]` and instantaneous frequency.
    - Scale-invariant spectral flatness (Wiener entropy in `[0, 1]`), spectral centroid, bandwidth,
      rolloff frequency, and dominant peaks.
    """
    sr = float(sample_rate)
    if sr <= 0.0 or not math.isfinite(sr):
        raise ValueError(f"sample_rate must be positive and finite, got {sample_rate}")
    rf = float(np.clip(rolloff_frac, 0.0, 1.0))

    raw = np.asarray(signal)
    if raw.ndim == 1:
        arr = raw[None, None, :]
    elif raw.ndim == 2:
        arr = raw[None, :, :]
    elif raw.ndim == 3:
        arr = raw
    else:
        raise ValueError(f"Expected 1D, 2D, or 3D signal (..., T), got shape {raw.shape}")

    is_complex = bool(np.iscomplexobj(arr))
    B, D, T = arr.shape
    if B == 0 or D == 0 or T == 0:
        return {
            "shape": [int(B), int(D), int(T)],
            "sample_rate": sr,
            "is_complex": is_complex,
            "two_sided": is_complex,
            "freqs": [],
            "psd_mean": [],
            "total_power": 0.0,
            "spectral_centroid": 0.0,
            "spectral_abs_centroid": 0.0,
            "spectral_bandwidth": 0.0,
            "spectral_flatness": 0.0,
            "spectral_rolloff": 0.0,
            "dominant_freq": 0.0,
            "dominant_power_frac": 0.0,
            "top_peaks": [],
        }

    x = arr.astype(np.complex128 if is_complex else np.float64, copy=False)
    if detrend_dc:
        x = x - np.mean(x, axis=-1, keepdims=True)

    if is_complex:
        spec = np.fft.fftshift(np.fft.fft(x, axis=-1), axes=-1)
        freqs = np.fft.fftshift(np.fft.fftfreq(T, d=1.0 / sr))
        psd = (np.abs(spec) ** 2) / float(T * T)
        bin_weights = np.ones(psd.shape[-1], dtype=np.float64)
    else:
        spec = np.fft.rfft(x, axis=-1)
        freqs = np.fft.rfftfreq(T, d=1.0 / sr)
        psd = (np.abs(spec) ** 2) / float(T * T)
        bin_weights = np.ones(psd.shape[-1], dtype=np.float64)
        # Exact Parseval one-sided weighting for ALL T >= 1 (including odd T == 3 where rfft has 2 bins!)
        end_idx = psd.shape[-1] - 1 if (T % 2 == 0) else psd.shape[-1]
        if end_idx > 1:
            psd = psd.copy()
            psd[..., 1:end_idx] *= 2.0
            bin_weights[1:end_idx] = 2.0

    psd_mean = np.mean(psd, axis=(0, 1))  # (F_bins,)
    tot_pow = float(np.sum(psd_mean))
    if tot_pow <= 1e-30:
        centroid = 0.0
        abs_centroid = 0.0
        bandwidth = 0.0
        flatness = 0.0
        rolloff = 0.0
        dom_freq = 0.0
        dom_frac = 0.0
        peaks_out: List[Dict[str, float]] = []
    else:
        p = psd_mean / tot_pow
        centroid = float(np.dot(p, freqs))
        abs_f = np.abs(freqs)
        abs_centroid = float(np.dot(p, abs_f))
        bandwidth = float(math.sqrt(max(0.0, float(np.dot(p, (freqs - centroid) ** 2)))))

        # Exact multiplicity-weighted Wiener entropy over per-two-sided-bin density S_k = |X[k]|^2 / T^2
        # so perfectly flat white spectra (e.g. Kronecker delta) yield exact 1.0 for BOTH real & complex!
        s_unweighted = psd_mean / bin_weights
        w_sum = float(np.sum(bin_weights))
        mean_s = float(np.sum(bin_weights * s_unweighted) / w_sum)
        if np.any(s_unweighted <= 1e-30 * max(float(np.max(s_unweighted)), 1e-30)):
            flatness = 0.0
        else:
            log_ratio = float(np.sum(bin_weights * np.log(s_unweighted / mean_s)) / w_sum)
            flatness = float(np.clip(math.exp(log_ratio), 0.0, 1.0))

        order_abs = np.argsort(abs_f, kind="mergesort")
        cdf = np.cumsum(p[order_abs])
        r_idx = int(np.searchsorted(cdf, rf, side="left"))
        rolloff = float(abs_f[order_abs[min(r_idx, len(order_abs) - 1)]])

        dom_i = int(np.argmax(psd_mean))
        dom_freq = float(freqs[dom_i])
        dom_frac = float(p[dom_i])

        k_pk = max(0, min(int(top_k_peaks), len(psd_mean)))
        top_i = np.argsort(psd_mean)[::-1][:k_pk]
        peaks_out = [
            {"freq": float(freqs[int(i)]), "power": float(psd_mean[int(i)]), "power_frac": float(p[int(i)])}
            for i in top_i
            if psd_mean[int(i)] > 1e-30
        ]

    out: Dict[str, Any] = {
        "shape": [int(B), int(D), int(T)],
        "sample_rate": sr,
        "is_complex": is_complex,
        "two_sided": is_complex,
        "freqs": [float(f) for f in freqs],
        "psd_mean": [float(v) for v in psd_mean],
        "total_power": tot_pow,
        "spectral_centroid": centroid,
        "spectral_abs_centroid": abs_centroid,
        "spectral_bandwidth": bandwidth,
        "spectral_flatness": flatness,
        "spectral_rolloff": rolloff,
        "dominant_freq": dom_freq,
        "dominant_power_frac": dom_frac,
        "top_peaks": peaks_out,
    }

    if is_complex:
        if tot_pow > 1e-30:
            pos_frac = float(np.sum(psd_mean[freqs > 0.0]) / tot_pow)
            neg_frac = float(np.sum(psd_mean[freqs < 0.0]) / tot_pow)
            dc_frac = float(np.sum(psd_mean[freqs == 0.0]) / tot_pow)
        else:
            pos_frac = neg_frac = dc_frac = 0.0

        z_flat = x.ravel()
        e_abs2 = float(np.mean(np.abs(z_flat) ** 2))
        circ_ratio = float(abs(np.mean(z_flat ** 2)) / e_abs2) if e_abs2 > 1e-30 else 0.0
        re_sd = float(np.std(z_flat.real))
        im_sd = float(np.std(z_flat.imag))
        sd_floor = max(1e-30, 1e-12 * math.sqrt(e_abs2)) if e_abs2 > 1e-30 else 1e-30
        if e_abs2 > 1e-30 and re_sd > sd_floor and im_sd > sd_floor:
            iq_corr = float(np.corrcoef(z_flat.real, z_flat.imag)[0, 1])
        else:
            iq_corr = 0.0

        if T >= 2 and e_abs2 > 1e-30:
            prod = x[:, :, 1:] * np.conj(x[:, :, :-1])
            prod_mag = np.abs(prod)
            # Scale-invariant validity threshold + circular statistics on unit phasors (wrap-around safe at ±pi!)
            valid_p = prod_mag > max(1e-30, 1e-12 * e_abs2)
            if np.any(valid_p):
                unit_p = prod[valid_p] / prod_mag[valid_p]
                mean_u = np.mean(unit_p)
                r_u = float(np.clip(abs(mean_u), 0.0, 1.0))
                inst_f_mean = float(np.angle(mean_u) * (sr / (2.0 * math.pi)))
                inst_f_std = float(math.sqrt(max(0.0, -2.0 * math.log(max(r_u, 1e-15)))) * (sr / (2.0 * math.pi)))
            else:
                inst_f_mean = 0.0
                inst_f_std = 0.0
        else:
            inst_f_mean = 0.0
            inst_f_std = 0.0

        out["complex_iq"] = {
            "pos_freq_energy_frac": pos_frac,
            "neg_freq_energy_frac": neg_frac,
            "dc_energy_frac": dc_frac,
            "iq_real_std": re_sd,
            "iq_imag_std": im_sd,
            "iq_corr": iq_corr,
            "iq_circularity_ratio": float(np.clip(circ_ratio, 0.0, 1.0)),
            "inst_freq_mean": inst_f_mean,
            "inst_freq_std": inst_f_std,
        }

    return out


def inspect_reconstruction_boundary(
    reference: np.ndarray,
    reconstructed: np.ndarray,
    *,
    phase_rel_mag_floor: float = 1e-2,
) -> Dict[str, Any]:
    """Compare decoder output against original reference signal (kept separate from internal flow probes).

    Computes complex-domain NMSE, SNR (dB), relative L2 error, power/RMS comparison,
    magnitude relative L2 error, and wrap-around-safe complex phase error `angle(conj(ref) * rec)`
    strictly on entries where reference & reconstructed magnitudes exceed `phase_rel_mag_floor * rms_ref`.
    """
    ref = np.asarray(reference)
    rec = np.asarray(reconstructed)
    if ref.shape != rec.shape:
        raise ValueError(f"Reference shape {ref.shape} != reconstructed shape {rec.shape}")

    is_c = bool(np.iscomplexobj(ref) or np.iscomplexobj(rec))
    if ref.size == 0:
        return {
            "shape": [int(d) for d in ref.shape],
            "is_complex": is_c,
            "all_finite": True,
            "mean_power_ref": 0.0,
            "rms_ref": 0.0,
            "mean_power_rec": 0.0,
            "rms_rec": 0.0,
            "power_ratio": None,
            "mse": 0.0,
            "nmse": None,
            "snr_db": None,
            "rel_l2_error": None,
            "mag_rel_l2_error": None,
        }

    va = ref.astype(np.complex128 if is_c else np.float64, copy=False).ravel()
    vb = rec.astype(np.complex128 if is_c else np.float64, copy=False).ravel()
    fin_a = (np.all(np.isfinite(va.real)) and np.all(np.isfinite(va.imag))) if is_c else bool(np.all(np.isfinite(va)))
    fin_b = (np.all(np.isfinite(vb.real)) and np.all(np.isfinite(vb.imag))) if is_c else bool(np.all(np.isfinite(vb)))
    if not (fin_a and fin_b):
        return {
            "shape": [int(d) for d in ref.shape],
            "is_complex": is_c,
            "all_finite": False,
            "mean_power_ref": None,
            "rms_ref": None,
            "mean_power_rec": None,
            "rms_rec": None,
            "power_ratio": None,
            "mse": None,
            "nmse": None,
            "snr_db": None,
            "rel_l2_error": None,
            "mag_rel_l2_error": None,
        }

    mag_a = np.abs(va)
    mag_b = np.abs(vb)
    p_ref = float(np.mean(mag_a ** 2))
    p_rec = float(np.mean(mag_b ** 2))
    rms_ref = float(math.sqrt(max(0.0, p_ref)))
    rms_rec = float(math.sqrt(max(0.0, p_rec)))
    err = vb - va
    mse = float(np.mean(np.abs(err) ** 2))

    nz_ref = p_ref <= 1e-30
    nmse = None if nz_ref else float(mse / p_ref)
    rel_l2 = None if nz_ref else float(math.sqrt(max(0.0, mse / p_ref)))
    snr_db = float(-10.0 * math.log10(nmse)) if (nmse is not None and nmse > 1e-30) else None
    power_ratio = None if nz_ref else float(p_rec / p_ref)
    mag_ref_norm = float(np.linalg.norm(mag_a))
    mag_rel_l2 = None if (nz_ref or mag_ref_norm <= 1e-15) else float(np.linalg.norm(mag_b - mag_a) / mag_ref_norm)

    out: Dict[str, Any] = {
        "shape": [int(d) for d in ref.shape],
        "is_complex": is_c,
        "all_finite": True,
        "mean_power_ref": p_ref,
        "rms_ref": rms_ref,
        "mean_power_rec": p_rec,
        "rms_rec": rms_rec,
        "power_ratio": power_ratio,
        "mse": mse,
        "nmse": nmse,
        "snr_db": snr_db,
        "rel_l2_error": rel_l2,
        "mag_rel_l2_error": mag_rel_l2,
    }

    if is_c:
        fl = max(1e-15, float(phase_rel_mag_floor) * rms_ref)
        valid_ph = (mag_a > fl) & (mag_b > fl)
        n_v = int(np.sum(valid_ph))
        if n_v > 0:
            cross = np.conj(va[valid_ph]) * vb[valid_ph]
            d_ang = np.angle(cross)
            unit_p = cross / np.maximum(np.abs(cross), 1e-30)
            mean_u = np.mean(unit_p)
            out["complex_phase_error"] = {
                "valid_entry_count": n_v,
                "valid_entry_frac": float(n_v / va.size),
                "circular_mean_error_rad": float(np.angle(mean_u)),
                "mean_abs_error_rad": float(np.mean(np.abs(d_ang))),
                "rms_error_rad": float(math.sqrt(float(np.mean(d_ang ** 2)))),
                "phase_coherence_R": float(np.clip(abs(mean_u), 0.0, 1.0)),
            }
        else:
            out["complex_phase_error"] = {
                "valid_entry_count": 0,
                "valid_entry_frac": 0.0,
                "circular_mean_error_rad": None,
                "mean_abs_error_rad": None,
                "rms_error_rad": None,
                "phase_coherence_R": None,
            }

    return out


def _all_numeric_finite(obj: Any) -> bool:
    """Recursively verify every float/int/complex leaf in a result dict is finite (None allowed)."""
    if obj is None or isinstance(obj, (bool, str)):
        return True
    if isinstance(obj, (int, np.integer)):
        return True
    if isinstance(obj, (float, np.floating)):
        return bool(math.isfinite(float(obj)))
    if isinstance(obj, (complex, np.complexfloating)):
        return bool(math.isfinite(float(obj.real)) and math.isfinite(float(obj.imag)))
    if isinstance(obj, dict):
        return all(_all_numeric_finite(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return all(_all_numeric_finite(v) for v in obj)
    return True


def _ols_1d_residual_train_only(
    m_tr: np.ndarray,
    m_te: np.ndarray,
    y_tr: np.ndarray,
    y_te: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Per-feature 1D OLS residual of `y` on `m` fit strictly on train split (scale-safe).

    Zeroes any feature column `j` where `std(r_tr[:, j]) <= 1e-12 * std(y_tr[:, j])` or `y_tr[:, j]`
    is constant/zero, ensuring constant-phase and static-phase signals yield exact `0.0` residuals.
    """
    n_tr, D = m_tr.shape
    n_te = m_te.shape[0]
    if n_tr < 2 or D == 0:
        return np.zeros((n_tr, D), dtype=np.float64), np.zeros((n_te, D), dtype=np.float64)

    m_pk = np.max(np.abs(m_tr), axis=0)
    y_pk = np.max(np.abs(y_tr), axis=0)
    nz_m = m_pk > 0.0
    nz_y = y_pk > 0.0
    safe_m_pk = np.where(nz_m, m_pk, 1.0)
    safe_y_pk = np.where(nz_y, y_pk, 1.0)

    m_tr_u = np.where(nz_m[None, :], m_tr / safe_m_pk[None, :], 0.0)
    y_tr_u = np.where(nz_y[None, :], y_tr / safe_y_pk[None, :], 0.0)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        m_te_u = np.where(nz_m[None, :], m_te / safe_m_pk[None, :], 0.0)
        y_te_u = np.where(nz_y[None, :], y_te / safe_y_pk[None, :], 0.0)

    mu_m = np.mean(m_tr_u, axis=0)
    mu_y = np.mean(y_tr_u, axis=0)
    mc = m_tr_u - mu_m[None, :]
    yc = y_tr_u - mu_y[None, :]

    var_m = np.mean(mc * mc, axis=0)
    std_y = np.sqrt(np.mean(yc * yc, axis=0))

    has_m_var = nz_m & (var_m > 1e-24)
    safe_var_m = np.where(has_m_var, var_m, 1.0)
    cov_my = np.mean(mc * yc, axis=0)
    beta_u = np.where(has_m_var, cov_my / safe_var_m, 0.0)
    a_u = mu_y - beta_u * mu_m

    res_tr_u = y_tr_u - (a_u[None, :] + beta_u[None, :] * m_tr_u)
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        res_te_u = y_te_u - (a_u[None, :] + beta_u[None, :] * m_te_u)

    mu_r = np.mean(res_tr_u, axis=0)
    rc = res_tr_u - mu_r[None, :]
    std_r = np.sqrt(np.mean(rc * rc, axis=0))

    keep = nz_y & (std_y > 1e-12) & (std_r > 1e-12 * std_y)
    res_tr = np.where(keep[None, :], res_tr_u * y_pk[None, :], 0.0)
    res_te = np.where(keep[None, :], res_te_u * y_pk[None, :], 0.0)
    return res_tr, res_te


def _build_residualized_features_train_only(
    Z_tr: np.ndarray,
    Z_te: np.ndarray,
    rng: np.random.Generator,
) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Build `mag_only`, `ri_only`, `mag_plus_res_ri`, and `mag_plus_perm_res_ri` strictly from train."""
    n_tr = int(Z_tr.shape[0])
    n_te = int(Z_te.shape[0])
    M_tr = np.abs(Z_tr).astype(np.float64, copy=False).reshape(n_tr, -1)
    M_te = np.abs(Z_te).astype(np.float64, copy=False).reshape(n_te, -1)
    R_tr = np.real(Z_tr).astype(np.float64, copy=False).reshape(n_tr, -1)
    R_te = np.real(Z_te).astype(np.float64, copy=False).reshape(n_te, -1)
    I_tr = np.imag(Z_tr).astype(np.float64, copy=False).reshape(n_tr, -1)
    I_te = np.imag(Z_te).astype(np.float64, copy=False).reshape(n_te, -1)

    RI_tr = np.hstack([R_tr, I_tr])
    RI_te = np.hstack([R_te, I_te])

    r_R_tr, r_R_te = _ols_1d_residual_train_only(M_tr, M_te, R_tr, R_te)
    r_I_tr, r_I_te = _ols_1d_residual_train_only(M_tr, M_te, I_tr, I_te)
    r_RI_tr = np.hstack([r_R_tr, r_I_tr])
    r_RI_te = np.hstack([r_R_te, r_I_te])

    # Matched-dimension row-permuted residual control (permuted strictly within train & within test)
    perm_tr = rng.permutation(n_tr) if n_tr > 1 else np.arange(n_tr, dtype=np.int64)
    perm_te = rng.permutation(n_te) if n_te > 1 else np.arange(n_te, dtype=np.int64)
    r_RI_tr_perm = r_RI_tr[perm_tr]
    r_RI_te_perm = r_RI_te[perm_te]

    return {
        "mag_only": (M_tr, M_te),
        "ri_only": (RI_tr, RI_te),
        "mag_plus_res_ri": (np.hstack([M_tr, r_RI_tr]), np.hstack([M_te, r_RI_te])),
        "mag_plus_perm_res_ri": (np.hstack([M_tr, r_RI_tr_perm]), np.hstack([M_te, r_RI_te_perm])),
    }


def _finite_or_none(val: Any) -> Tuple[Optional[float], bool]:
    """Convert numeric value to finite float or `(None, False)` for strict RFC 8259 JSON."""
    if val is None:
        return None, True
    f = float(val)
    if math.isfinite(f):
        return f, True
    return None, False


def _eval_complex_trace_metrics(
    Z: np.ndarray,
    *,
    labels: Optional[np.ndarray],
    tr_idx: np.ndarray,
    te_idx: np.ndarray,
    cross_modal_targets: Optional[np.ndarray],
    ridge_alpha: float,
    mag_floor: float,
    rng: np.random.Generator,
    min_global_rel_std: float = 1e-12,
) -> Dict[str, Any]:
    """Evaluate phase coherence, temporal contrast/order, class probe, cross-modal R^2, and residualized phase-over-mag."""
    N, C, T = Z.shape
    rep_names = ("mag_only", "ri_only", "mag_plus_res_ri", "mag_plus_perm_res_ri")

    if N == 0 or C == 0 or T == 0:
        empty_rep: Dict[str, Optional[float]] = {
            "temporal_order_ridge_acc": None,
            "temporal_order_knn_acc": None,
        }
        if labels is not None:
            empty_rep["class_ridge_acc"] = None
            empty_rep["class_knn1_acc"] = None
        if cross_modal_targets is not None:
            empty_rep["cross_modal_r2"] = None
        zero_inc = {k: None for k in empty_rep.keys()}
        out_empty: Dict[str, Any] = {
            "all_finite": True,
            "temporal_phase_coherence_R": 0.0,
            "sample_phase_coherence_R": 0.0,
            "temporal_peak_contrast": 0.0,
            "temporal_order_ridge_acc": None,
            "temporal_order_knn_acc": None,
            "mag_only_temporal_order_ridge_acc": None,
            "mag_only_temporal_order_knn_acc": None,
            "representations": {rn: dict(empty_rep) for rn in rep_names},
            "phase_incremental_over_mag": dict(zero_inc),
            "phase_incremental_raw_delta": dict(zero_inc),
            "phase_incremental_vs_perm_raw_delta": dict(zero_inc),
            "phase_incremental_vs_perm_residual": dict(zero_inc),
            "phase_incremental_semantics": (
                "LCB: raw delta minus z*se, z = inv_cdf(1 - 0.05/family) over the accuracy score keys; "
                "not a p-value. Non-accuracy keys keep the raw delta."
            ),
        }
        if labels is not None:
            out_empty["class_ridge_acc"] = None
            out_empty["class_knn1_acc"] = None
            out_empty["mag_only_class_ridge_acc"] = None
            out_empty["mag_only_class_knn1_acc"] = None
        if cross_modal_targets is not None:
            out_empty["cross_modal_r2"] = None
            out_empty["mag_only_cross_modal_r2"] = None
        return out_empty

    mag = np.abs(Z).astype(np.float64, copy=False)
    floor = float(mag_floor)

    # Compute unit phasors first (overflow-safe for arbitrary finite |Z|)
    valid_z = mag > floor
    unit_z = np.zeros_like(Z, dtype=np.complex128)
    unit_z[valid_z] = Z[valid_z] / mag[valid_z]

    # 1. Temporal phase-difference coherence R across adjacent frames (requires >= 2 transitions, T >= 3)
    if T >= 3:
        valid_t = valid_z[:, :, 1:] & valid_z[:, :, :-1]
        unit_t = np.where(valid_t, unit_z[:, :, 1:] * np.conj(unit_z[:, :, :-1]), 0.0 + 0.0j)
        cnt_nc = np.sum(valid_t, axis=2)
        active_nc = cnt_nc >= 2
        if np.any(active_nc):
            r_nc = np.abs(np.sum(unit_t, axis=2))[active_nc] / cnt_nc[active_nc]
            temporal_phase_coherence_R = float(np.mean(r_nc))
        else:
            temporal_phase_coherence_R = 0.0
    else:
        temporal_phase_coherence_R = 0.0

    # 2. Cross-sample (or within-class) phase alignment R strictly on held-out te_idx (zero train/test mixing)
    if te_idx.size >= 2:
        uz_te = unit_z[te_idx]
        vz_te = valid_z[te_idx]
        if labels is not None:
            lbl_te = labels[te_idx]
            uniq = np.unique(lbl_te)
            cls_rs: List[float] = []
            for u in uniq:
                m = (lbl_te == u)
                if int(np.sum(m)) < 2:
                    continue
                cnt_ct = np.sum(vz_te[m], axis=0)
                act_ct = cnt_ct >= 2
                if np.any(act_ct):
                    r_ct = np.abs(np.sum(uz_te[m], axis=0))[act_ct] / cnt_ct[act_ct]
                    cls_rs.append(float(np.mean(r_ct)))
            sample_phase_coherence_R = float(np.mean(cls_rs)) if cls_rs else 0.0
        else:
            cnt_ct = np.sum(vz_te, axis=0)
            act_ct = cnt_ct >= 2
            if np.any(act_ct):
                r_ct = np.abs(np.sum(uz_te, axis=0))[act_ct] / cnt_ct[act_ct]
                sample_phase_coherence_R = float(np.mean(r_ct))
            else:
                sample_phase_coherence_R = 0.0
    else:
        sample_phase_coherence_R = 0.0

    # 3. Temporal peak distinguishability (peak-to-mean magnitude ratio across T, overflow-safe)
    max_mag_nc = np.max(mag, axis=2)
    act_peak = max_mag_nc > floor
    if np.any(act_peak):
        mag_scaled = np.zeros_like(mag, dtype=np.float64)
        mag_scaled[act_peak] = mag[act_peak] / max_mag_nc[act_peak][:, None]
        mean_scaled = np.mean(mag_scaled[act_peak], axis=1)
        valid_p = mean_scaled > 1e-15
        temporal_peak_contrast = float(np.mean(1.0 / mean_scaled[valid_p])) if np.any(valid_p) else 0.0
    else:
        temporal_peak_contrast = 0.0

    reps: Dict[str, Dict[str, Any]] = {rn: {} for rn in rep_names}
    had_nonfinite = False

    # 4. Forward vs. time-reversed temporal-order discriminability across all 4 representations (fit strictly on train)
    if T >= 2 and tr_idx.size >= 2 and te_idx.size >= 2:
        Z_ord_tr = np.concatenate([Z[tr_idx], Z[tr_idx, :, ::-1]], axis=0)
        Z_ord_te = np.concatenate([Z[te_idx], Z[te_idx, :, ::-1]], axis=0)
        y_ord_tr = np.concatenate([np.zeros(tr_idx.size, dtype=np.int64), np.ones(tr_idx.size, dtype=np.int64)])
        y_ord_te = np.concatenate([np.zeros(te_idx.size, dtype=np.int64), np.ones(te_idx.size, dtype=np.int64)])
        ord_feats = _build_residualized_features_train_only(Z_ord_tr, Z_ord_te, rng)
        for rn in rep_names:
            x_tr_r, x_te_r = ord_feats[rn]
            ord_res = probe_linear_and_knn(
                x_tr_r, y_ord_tr, x_te_r, y_ord_te, ridge_alpha=ridge_alpha, min_global_rel_std=min_global_rel_std
            )
            v_r, ok_r = _finite_or_none(ord_res["ridge_clf"])
            v_k, ok_k = _finite_or_none(ord_res["knn1_cos"])
            if not (ok_r and ok_k):
                had_nonfinite = True
            reps[rn]["temporal_order_ridge_acc"] = v_r
            reps[rn]["temporal_order_knn_acc"] = v_k
            reps[rn]["temporal_order_n_active_features"] = int(ord_res["n_active_features"])
            reps[rn]["temporal_order_n_dropped_features"] = int(ord_res["n_dropped_features"])
            reps[rn]["temporal_order_knn_excluded_zero_norm_train"] = int(ord_res["knn_excluded_zero_norm_train"])
            reps[rn]["temporal_order_knn_excluded_zero_norm_test"] = int(ord_res["knn_excluded_zero_norm_test"])
    else:
        for rn in rep_names:
            reps[rn]["temporal_order_ridge_acc"] = None
            reps[rn]["temporal_order_knn_acc"] = None

    # 5 & 6. Class discrimination & Cross-modal R^2 across all 4 representations (fit strictly on train_idx)
    need_sample_feats = (tr_idx.size >= 2 and te_idx.size >= 2) and (
        labels is not None or cross_modal_targets is not None
    )
    if need_sample_feats:
        sample_feats = _build_residualized_features_train_only(Z[tr_idx], Z[te_idx], rng)
        if labels is not None:
            y_tr_l = labels[tr_idx]
            y_te_l = labels[te_idx]
            for rn in rep_names:
                x_tr_r, x_te_r = sample_feats[rn]
                cls_res = probe_linear_and_knn(
                    x_tr_r, y_tr_l, x_te_r, y_te_l, ridge_alpha=ridge_alpha, min_global_rel_std=min_global_rel_std
                )
                v_r, ok_r = _finite_or_none(cls_res["ridge_clf"])
                v_k, ok_k = _finite_or_none(cls_res["knn1_cos"])
                if not (ok_r and ok_k):
                    had_nonfinite = True
                reps[rn]["class_ridge_acc"] = v_r
                reps[rn]["class_knn1_acc"] = v_k
                reps[rn]["class_n_active_features"] = int(cls_res["n_active_features"])
                reps[rn]["class_n_dropped_features"] = int(cls_res["n_dropped_features"])
                reps[rn]["class_knn_excluded_zero_norm_train"] = int(cls_res["knn_excluded_zero_norm_train"])
                reps[rn]["class_knn_excluded_zero_norm_test"] = int(cls_res["knn_excluded_zero_norm_test"])
        if cross_modal_targets is not None:
            cm_tr = cross_modal_targets[tr_idx]
            cm_te = cross_modal_targets[te_idx]
            for rn in rep_names:
                x_tr_r, x_te_r = sample_feats[rn]
                r2_diag = ridge_regression_r2(
                    x_tr_r,
                    cm_tr,
                    x_te_r,
                    cm_te,
                    ridge_alpha=ridge_alpha,
                    standardize=True,
                    min_global_rel_std=min_global_rel_std,
                    return_diagnostics=True,
                )
                v_r2, ok_r2 = _finite_or_none(r2_diag["r2"])
                if not ok_r2:
                    had_nonfinite = True
                reps[rn]["cross_modal_r2"] = v_r2
                reps[rn]["cross_modal_n_active_features"] = int(r2_diag["n_active_features"])
                reps[rn]["cross_modal_n_dropped_features"] = int(r2_diag["n_dropped_features"])
    else:
        for rn in rep_names:
            if labels is not None:
                reps[rn]["class_ridge_acc"] = None
                reps[rn]["class_knn1_acc"] = None
            if cross_modal_targets is not None:
                reps[rn]["cross_modal_r2"] = None

    # Incremental phase-over-magnitude & matched-dim row-permuted residual baselines across all 3 tasks
    score_keys = ["temporal_order_ridge_acc", "temporal_order_knn_acc"]
    if labels is not None:
        score_keys.extend(["class_ridge_acc", "class_knn1_acc"])
    if cross_modal_targets is not None:
        score_keys.append("cross_modal_r2")

    phase_inc_over_mag: Dict[str, Optional[float]] = {}
    phase_inc_raw: Dict[str, Optional[float]] = {}
    phase_inc_perm_raw: Dict[str, Optional[float]] = {}
    phase_inc_vs_perm: Dict[str, Optional[float]] = {}
    acc_family = max(1, sum(1 for k in score_keys if k.endswith("_acc")))
    for sk in score_keys:
        v_res = reps["mag_plus_res_ri"].get(sk)
        v_mag = reps["mag_only"].get(sk)
        v_perm = reps["mag_plus_perm_res_ri"].get(sk)
        # M3: a fixed 0.02 gate sits INSIDE the sampling noise of a difference between two
        # accuracies on the same test set. A pure random-phase null cleared it for 22% of seeds in
        # an external audit. Report the noise-corrected excess instead, and keep the raw delta
        # under a separate key so nothing is hidden.
        n_te_sk = int(te_idx.size)
        is_acc = sk.endswith("_acc")
        raw_res = None if (v_res is None or v_mag is None) else float(v_res - v_mag)
        raw_perm = None if (v_res is None or v_perm is None) else float(v_res - v_perm)
        phase_inc_raw[sk] = raw_res
        phase_inc_perm_raw[sk] = raw_perm
        phase_inc_over_mag[sk] = _noise_corrected_excess(
            raw_res, v_res, v_mag, n_te_sk, family=acc_family, is_accuracy=is_acc)
        # the permuted baseline is also a ridge accuracy on the same te_idx: identical binomial
        # noise, so leaving it raw next to a corrected sibling would invite a false comparison
        phase_inc_vs_perm[sk] = _noise_corrected_excess(
            raw_perm, v_res, v_perm, n_te_sk, family=acc_family, is_accuracy=is_acc)

    out: Dict[str, Any] = {
        "all_finite": not had_nonfinite,
        "temporal_phase_coherence_R": temporal_phase_coherence_R,
        "sample_phase_coherence_R": sample_phase_coherence_R,
        "temporal_peak_contrast": temporal_peak_contrast,
        "temporal_order_ridge_acc": reps["ri_only"]["temporal_order_ridge_acc"],
        "temporal_order_knn_acc": reps["ri_only"]["temporal_order_knn_acc"],
        "mag_only_temporal_order_ridge_acc": reps["mag_only"]["temporal_order_ridge_acc"],
        "mag_only_temporal_order_knn_acc": reps["mag_only"]["temporal_order_knn_acc"],
        "representations": reps,
        "phase_incremental_over_mag": phase_inc_over_mag,
        "phase_incremental_raw_delta": phase_inc_raw,
        "phase_incremental_vs_perm_residual": phase_inc_vs_perm,
        "phase_incremental_vs_perm_raw_delta": phase_inc_perm_raw,
        "phase_incremental_semantics": (
            "Both incremental keys are lower confidence bounds: raw delta minus a one-sided "
            "sampling allowance z*se over the number of accuracy score keys tested (z = "
            "NormalDist().inv_cdf(1 - 0.05/family); tail 5% at one key, 1.25% at four). "
            "se = sqrt(2*p*(1-p)/n_test) with p the pooled accuracy, which over-covers because the "
            "two arms are positively correlated on a shared test set. They are not p-values: a "
            "null draw exceeds 0 for ~(5/family)% per key by construction. Effects below z*se are "
            "not detectable at this n. Non-accuracy keys (R^2) keep the raw delta. Uncorrected "
            "deltas are in "
            "phase_incremental_raw_delta and phase_incremental_vs_perm_raw_delta."
        ),
    }
    if labels is not None:
        out["class_ridge_acc"] = reps["ri_only"]["class_ridge_acc"]
        out["class_knn1_acc"] = reps["ri_only"]["class_knn1_acc"]
        out["mag_only_class_ridge_acc"] = reps["mag_only"]["class_ridge_acc"]
        out["mag_only_class_knn1_acc"] = reps["mag_only"]["class_knn1_acc"]
    if cross_modal_targets is not None:
        out["cross_modal_r2"] = reps["ri_only"]["cross_modal_r2"]
        out["mag_only_cross_modal_r2"] = reps["mag_only"]["cross_modal_r2"]

    return out


def _noise_corrected_excess(delta: Optional[float], a: Optional[float], b: Optional[float],
                            n_test: int, *, family: int = 1,
                            is_accuracy: bool = True) -> Optional[float]:
    """Raw accuracy delta minus its multiplicity-adjusted one-sided sampling allowance.

    `se = sqrt(2*p*(1-p)/n)` is the independent-proportion bound. The two arms are positively
    correlated on a shared test set, so the true variance is smaller and this over-covers — the safe
    direction for a gate that must not fire on noise.

    `family` is the number of score keys tested simultaneously. With 5 keys a per-key 5% gate leaks
    ~14-23% family-wise, which is the same failure the fixed 0.02 gate had, so the z-quantile is
    Bonferroni-adjusted to `1 - 0.05/family`. Because that is conservative on two counts
    (independent-proportion variance AND Bonferroni), the result is a lower confidence bound, not a
    p-value: effects below ~1.645*se are simply not detectable at this n.

    Non-accuracy scores (R^2, correlation) are NOT pass/fail proportions; they keep the raw delta.
    """
    if delta is None or a is None or b is None or n_test <= 0:
        return None
    if not is_accuracy:
        return float(delta)
    p = float(np.clip(0.5 * (float(a) + float(b)), 0.0, 1.0))
    se = math.sqrt(max(2.0 * p * (1.0 - p) / float(n_test), 0.0))
    fam = max(int(family), 1)
    z = _NormalDist().inv_cdf(1.0 - 0.05 / fam) if fam > 1 else 1.645
    return float(float(delta) - z * se)


def audit_complex_phase_temporal_retention(
    traces: np.ndarray,
    *,
    labels: Optional[np.ndarray] = None,
    train_idx: Optional[np.ndarray] = None,
    test_idx: Optional[np.ndarray] = None,
    cross_modal_targets: Optional[np.ndarray] = None,
    seed: int = 0,
    ridge_alpha: float = 10.0,
    mag_floor: float = 1e-12,
    min_global_rel_std: float = 1e-12,
) -> Dict[str, Any]:
    """Audit phase, temporal, class, and cross-modal information in complex traces via destruction controls.

    Accepts a 3D complex (or real) tensor `traces` of shape `(N, C, T)` (read-only; input is never
    mutated) and compares `intact` against three deterministic controls:
      1. `phase_scrambled`: exact amplitude preservation (`|z_scr| == |z|`), independent uniform
         random phases in `[-pi, pi)` per `(n, c, t)`.
      2. `time_shuffled`: exact per-`(n, c)` amplitude/phase marginal preservation with independent
         random permutation along the time axis `T`.
      3. `matched_noise`: circular complex Gaussian noise matched to each `(n, c)` trace's active
         support (`|z| > mag_floor`) and active-frame RMS power (preserving finite-sample Rayleigh floor).

    For every condition and all 3 tasks (class, temporal order, cross-modal R^2), evaluates:
      - `mag_only` (`|Z|`),
      - `ri_only` (`[Re, Im]`),
      - `mag_plus_res_ri` (`[|Z|, r_Re, r_Im]` with 1D per-feature OLS residuals fit strictly on `train_idx`),
      - `mag_plus_perm_res_ri` (`[|Z|, permute_rows(r_Re, r_Im)]` matched-dimension null),
    and reports `phase_incremental_over_mag = score([|Z|, r_RI]) - score(|Z|)` and
    `phase_incremental_vs_perm_residual = score([|Z|, r_RI]) - score([|Z|, permute_rows(r_RI)])`.
    """
    alpha_f = float(ridge_alpha)
    if not (math.isfinite(alpha_f) and alpha_f > 0.0):
        raise ValueError(f"ridge_alpha must be finite and > 0, got {ridge_alpha}")
    floor_f = float(mag_floor)
    if not (math.isfinite(floor_f) and floor_f >= 0.0):
        raise ValueError(f"mag_floor must be finite and >= 0, got {mag_floor}")
    m_rel_f = float(min_global_rel_std)
    if not (math.isfinite(m_rel_f) and m_rel_f >= 0.0):
        raise ValueError(f"min_global_rel_std must be finite and >= 0, got {min_global_rel_std}")

    Z_ro = make_readonly_copy(np.asarray(traces))
    if Z_ro.ndim != 3:
        raise ValueError(f"audit_complex_phase_temporal_retention expects 3D (N, C, T) array, got shape={Z_ro.shape}")
    N, C, T = int(Z_ro.shape[0]), int(Z_ro.shape[1]), int(Z_ro.shape[2])
    if (train_idx is None) != (test_idx is None):
        raise ValueError("train_idx and test_idx must both be provided together")

    lbl_arr = None if labels is None else np.asarray(labels)
    if lbl_arr is not None and lbl_arr.shape[0] != N:
        raise ValueError(f"labels length {lbl_arr.shape[0]} != N ({N})")
    cm_arr = None if cross_modal_targets is None else np.asarray(cross_modal_targets, dtype=np.float64)
    if cm_arr is not None and cm_arr.shape[0] != N:
        raise ValueError(f"cross_modal_targets length {cm_arr.shape[0]} != N ({N})")

    rng = np.random.default_rng(int(seed))
    if train_idx is not None and test_idx is not None:
        tr_idx, te_idx = validate_disjoint_split_indices(train_idx, test_idx, N)
    else:
        perm = rng.permutation(N)
        split = N // 2
        tr_idx = perm[:split]
        te_idx = perm[split:]

    Z = np.asarray(Z_ro, dtype=np.complex128)
    z_finite = bool(np.all(np.isfinite(Z)))
    cm_finite = True if cm_arr is None else bool(np.all(np.isfinite(cm_arr)))
    if not (z_finite and cm_finite):
        return {
            "shape": [N, C, T],
            "all_finite": False,
            "seed": int(seed),
            "n_train": int(tr_idx.size),
            "n_test": int(te_idx.size),
            "phase_scramble_max_mag_err": None,
            "conditions": {},
            "deltas_intact_minus_control": {},
            "phase_incremental_over_mag": {},
            "phase_incremental_vs_perm_residual": {},
        }

    if N == 0 or C == 0 or T == 0:
        empty_m = _eval_complex_trace_metrics(
            Z,
            labels=lbl_arr,
            tr_idx=tr_idx,
            te_idx=te_idx,
            cross_modal_targets=cm_arr,
            ridge_alpha=alpha_f,
            mag_floor=floor_f,
            rng=rng,
            min_global_rel_std=m_rel_f,
        )
        conds_empty = {k: dict(empty_m) for k in ("intact", "phase_scrambled", "time_shuffled", "matched_noise")}
        scalar_keys = [
            k for k, v in empty_m.items() if not isinstance(v, dict)
        ]
        deltas_empty = {
            cname: {k: (None if empty_m[k] is None else 0.0) for k in scalar_keys}
            for cname in ("phase_scrambled", "time_shuffled", "matched_noise")
        }
        return {
            "shape": [N, C, T],
            "all_finite": True,
            "seed": int(seed),
            "n_train": int(tr_idx.size),
            "n_test": int(te_idx.size),
            "phase_scramble_max_mag_err": 0.0,
            "conditions": conds_empty,
            "deltas_intact_minus_control": deltas_empty,
            "phase_incremental_over_mag": dict(empty_m["phase_incremental_over_mag"]),
            "phase_incremental_raw_delta": dict(empty_m["phase_incremental_raw_delta"]),
            "phase_incremental_vs_perm_residual": dict(empty_m["phase_incremental_vs_perm_residual"]),
            "phase_incremental_vs_perm_raw_delta": dict(empty_m["phase_incremental_vs_perm_raw_delta"]),
            "phase_incremental_semantics": empty_m["phase_incremental_semantics"],
        }

    mag = np.abs(Z)

    # Control 1: Amplitude-preserving relative phase scrambling
    rand_phases = rng.uniform(-math.pi, math.pi, size=Z.shape)
    Z_phase = mag * np.exp(1j * rand_phases)
    phase_scramble_max_mag_err = float(np.max(np.abs(np.abs(Z_phase) - mag)))

    # Control 2: Temporal frame shuffling (independent per (n, c))
    Z_time = np.empty_like(Z)
    for n in range(N):
        for c in range(C):
            Z_time[n, c] = Z[n, c, rng.permutation(T)]

    # Control 3: Support-matched, peak-scaled active-RMS circular complex Gaussian noise per (n, c)
    # Preserves active frame support `|z| > mag_floor` so sparse traces match the exact Rayleigh floor.
    valid_z = mag > floor_f
    active_mag = np.where(valid_z, mag, 0.0)
    peak_nc = np.max(active_mag, axis=2, keepdims=True)
    safe_peak_nc = np.where(peak_nc > 0.0, peak_nc, 1.0)
    mag_s = np.where(peak_nc > 0.0, active_mag / safe_peak_nc, 0.0)
    active_cnt_nc = np.sum(valid_z, axis=2, keepdims=True)
    safe_cnt_nc = np.where(active_cnt_nc > 0, active_cnt_nc, 1)
    rms_nc = np.sqrt(np.sum(mag_s * mag_s, axis=2, keepdims=True) / safe_cnt_nc) * peak_nc
    raw_noise = (rng.standard_normal(Z.shape) + 1j * rng.standard_normal(Z.shape)) * (rms_nc / math.sqrt(2.0))
    Z_noise = np.where(valid_z, raw_noise, 0.0 + 0.0j)

    conds = {
        "intact": _eval_complex_trace_metrics(
            Z,
            labels=lbl_arr,
            tr_idx=tr_idx,
            te_idx=te_idx,
            cross_modal_targets=cm_arr,
            ridge_alpha=alpha_f,
            mag_floor=floor_f,
            rng=rng,
            min_global_rel_std=m_rel_f,
        ),
        "phase_scrambled": _eval_complex_trace_metrics(
            Z_phase,
            labels=lbl_arr,
            tr_idx=tr_idx,
            te_idx=te_idx,
            cross_modal_targets=cm_arr,
            ridge_alpha=alpha_f,
            mag_floor=floor_f,
            rng=rng,
            min_global_rel_std=m_rel_f,
        ),
        "time_shuffled": _eval_complex_trace_metrics(
            Z_time,
            labels=lbl_arr,
            tr_idx=tr_idx,
            te_idx=te_idx,
            cross_modal_targets=cm_arr,
            ridge_alpha=alpha_f,
            mag_floor=floor_f,
            rng=rng,
            min_global_rel_std=m_rel_f,
        ),
        "matched_noise": _eval_complex_trace_metrics(
            Z_noise,
            labels=lbl_arr,
            tr_idx=tr_idx,
            te_idx=te_idx,
            cross_modal_targets=cm_arr,
            ridge_alpha=alpha_f,
            mag_floor=floor_f,
            rng=rng,
            min_global_rel_std=m_rel_f,
        ),
    }

    deltas: Dict[str, Dict[str, Optional[float]]] = {}
    intact = conds["intact"]
    for cname in ("phase_scrambled", "time_shuffled", "matched_noise"):
        ctrl = conds[cname]
        d_map: Dict[str, Optional[float]] = {}
        for k, v_ctrl in ctrl.items():
            if isinstance(v_ctrl, (dict, str)) or k == "all_finite":
                continue
            v_int = intact.get(k)
            if v_int is None or v_ctrl is None:
                d_map[k] = None
            else:
                d_map[k] = float(v_int - v_ctrl)
        deltas[cname] = d_map

    all_fin = (
        math.isfinite(phase_scramble_max_mag_err)
        and all(bool(c.get("all_finite", True)) for c in conds.values())
        and _all_numeric_finite(conds)
        and _all_numeric_finite(deltas)
    )
    return {
        "shape": [N, C, T],
        "all_finite": bool(all_fin),
        "seed": int(seed),
        "n_train": int(tr_idx.size),
        "n_test": int(te_idx.size),
        "phase_scramble_max_mag_err": phase_scramble_max_mag_err,
        "conditions": conds,
        "deltas_intact_minus_control": deltas,
        "phase_incremental_over_mag": dict(intact["phase_incremental_over_mag"]),
        "phase_incremental_raw_delta": dict(intact["phase_incremental_raw_delta"]),
        "phase_incremental_vs_perm_raw_delta": dict(intact["phase_incremental_vs_perm_raw_delta"]),
        "phase_incremental_semantics": intact["phase_incremental_semantics"],
        "phase_incremental_vs_perm_residual": dict(intact["phase_incremental_vs_perm_residual"]),
    }
