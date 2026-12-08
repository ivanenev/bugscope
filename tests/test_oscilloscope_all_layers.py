"""Comprehensive tests for all 3 `bugscope` layers on generic architectures + mathematical edge cases."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pytest
import torch
import torch.nn as nn

from bugscope import (
    LearningSnapshot,
    SignalBatch,
    aggregate_oscilloscope_runs,
    aggregate_scalar_runs,
    analyze_cross_modal_overlap,
    analyze_receptive_fields_and_selectivity,
    audit_representation_resolution,
    effective_svd_rank,
    gini_coefficient,
    inspect_encoder_trace,
    inspect_learning_trajectory,
    inspect_signal_packets,
    plain_cen_accuracy,
    probe_encoder_test_signals,
    run_oscilloscope,
    select_representative_packet_indices,
    variance_explained_omega2,
    vec_diff_metrics,
)
from bugscope.adapters import PyTorchEncoderAdapter, PyTorchNetworkAdapter


class _FreqPreservingComplexEncoder(nn.Module):
    """Generic Conv2D encoder that preserves frequency ordering & emits complex `(re, im)` packets."""

    def __init__(self, n_freq: int = 32) -> None:
        super().__init__()
        self.conv_local = nn.Conv2d(1, 4, kernel_size=(3, 3), padding=1, bias=False)
        with torch.no_grad():
            self.conv_local.weight.zero_()
            self.conv_local.weight[:, 0, 1, 1] = 1.0
        self.act = nn.GELU()
        self.head_re = nn.Conv2d(4, 1, kernel_size=(1, 1), bias=False)
        self.head_im = nn.Conv2d(4, 1, kernel_size=(1, 1), bias=False)
        with torch.no_grad():
            self.head_re.weight.fill_(0.25)
            self.head_im.weight.copy_(torch.tensor([[[[0.3]], [[-0.2]], [[0.1]], [[0.15]]]]))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.act(self.conv_local(x.unsqueeze(1)))
        return self.head_re(h).squeeze(1), self.head_im(h).squeeze(1)


class _FreqScramblingEncoder(nn.Module):
    def __init__(self, n_freq: int = 32, seed: int = 123) -> None:
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.mix = nn.Linear(n_freq, n_freq, bias=False)
        with torch.no_grad():
            self.mix.weight.copy_(torch.randn(n_freq, n_freq, generator=g) / np.sqrt(n_freq))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.mix(x.transpose(1, 2)).transpose(1, 2)
        return h, 0.5 * torch.roll(h, shifts=3, dims=1)


class _DeadZeroEncoder(nn.Module):
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros_like(x)
        return z, z


class _ConvMLPNetwork(nn.Module):
    """Generic 1D-temporal Conv + BatchNorm + MLP network operating on `[Re, Im]` concatenated `(B, 2*D, T)`."""

    def __init__(self, d_in: int = 64, n_units: int = 12, n_neurons: int = 16, lw: int = 5) -> None:
        super().__init__()
        self.unit_conv = nn.Conv1d(d_in, n_units, kernel_size=lw, bias=True)
        self.bn = nn.BatchNorm1d(n_units)
        self.relu1 = nn.ReLU()
        self.pool = nn.AdaptiveMaxPool1d(1)
        self.fc_neurons = nn.Linear(n_units, n_neurons)
        self.relu2 = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.relu1(self.bn(self.unit_conv(x)))
        p = self.pool(u).squeeze(-1)
        return self.relu2(self.fc_neurons(p))


def test_math_probes_complex_rank1_cosine_gini_strings_and_omega2_unbiased() -> None:
    # 1. Exact complex Hermitian rank-1 quadrature signal -> rank90 == 1.0 (NOT 2.0!)
    rng = np.random.default_rng(7)
    D, B = 16, 40
    v = np.exp(1j * np.pi * np.arange(D) / D)
    phases = np.exp(1j * rng.uniform(0.0, 2.0 * math.pi, size=B))
    Z = phases[:, None] * v[None, :]
    rk = effective_svd_rank(Z, energy_threshold=0.90)
    assert rk["rank90"] == 1.0
    assert abs(rk["participation_ratio"] - 1.0) < 1e-9
    # Boundary energy_threshold == 1.0 must never exceed matrix rank/dim
    rk_full = effective_svd_rank(Z, energy_threshold=1.0)
    assert rk_full["rank90"] <= min(B, D)

    # 2. Complex signed cosine detects sign flips & pi/2 rotations while abs_cos_sim tracks magnitude
    a = np.array([1.0 + 0.0j, 2.0 + 0.0j])
    m_flip = vec_diff_metrics(a, -a)
    assert abs(m_flip["cos_sim"] - (-1.0)) < 1e-12
    assert abs(m_flip["abs_cos_sim"] - 1.0) < 1e-12
    m_rot = vec_diff_metrics(a, 1j * a)
    assert abs(m_rot["cos_sim"]) < 1e-12
    assert abs(m_rot["abs_cos_sim"] - 1.0) < 1e-12

    # 3. Complex-safe Gini (purely imaginary spike must have non-zero Gini!)
    g_im = gini_coefficient(np.array([0j, 0j, 0j, 5j]))
    assert g_im > 0.70

    # 4. plain_cen_accuracy must NOT truncate variable-length string labels
    x_tr = np.array([[1.0, 0.0], [0.0, 1.0]])
    y_tr = np.array(["cat", "caterpillar"])
    x_te = np.array([[0.0, 1.0]])
    y_te = np.array(["cat"])  # true class is "cat", predicted is "caterpillar" -> MUST be 0.0!
    assert plain_cen_accuracy(x_tr, y_tr, x_te, y_te) == 0.0

    # 5. Unbiased omega^2 removes (C-1)/(G-1)=4.5x cardinality bias on pure Gaussian noise!
    noise = rng.normal(size=(300, 64))
    y_10 = np.arange(300) % 10
    g_3 = np.arange(300) % 3
    om_c = variance_explained_omega2(noise, y_10)
    om_g = variance_explained_omega2(noise, g_3)
    assert float(np.mean(om_c)) < 0.015
    assert float(np.mean(om_g)) < 0.015


def test_layer1_signal_edge_cases_phase_coherence_dead_encoder_and_test_signals() -> None:
    # 1. Zero-energy packets must yield t_eff=0.0, d_eff=0.0 (NEVER 1e12!)
    z_pkts = np.zeros((4, 16, 12), dtype=np.complex128)
    z_rep = inspect_signal_packets(z_pkts)
    assert z_rep["t_eff"] == 0.0
    assert z_rep["d_eff"] == 0.0

    # 2. Multi-frequency analytic STFT with distinct constant freq per channel -> temp_phase_coh == 1.0!
    D, T = 16, 20
    t = np.arange(T)[None, :]
    freqs = np.linspace(0.2, 2.5, D)[:, None]
    stft_pkts = np.exp(1j * freqs * t)[None, :, :]
    stft_rep = inspect_signal_packets(stft_pkts)
    assert stft_rep["temporal_phase_coherence"] > 0.999

    # 3. Dead zero encoder must yield peak_spacing_cv_mean = NaN (NOT fake 0.0!) and impulse t_eff = 0.0
    enc_dead = PyTorchEncoderAdapter(
        _DeadZeroEncoder(),
        name="DeadZeroEnc",
        input_spec={"domain": "spectrogram", "shape": (24, 16)},
        complex_pair_output=True,
    )
    rep_dead = probe_encoder_test_signals(enc_dead, seed=0)
    assert rep_dead["impulses"]["mean_temporal_spread_t_eff"] == 0.0
    assert rep_dead["impulses"]["mean_channel_spread_d_eff"] == 0.0
    assert math.isnan(rep_dead["harmonic_stacks"]["peak_spacing_cv_mean"])

    # 4. Frequency-preserving vs frequency-scrambling encoders
    enc_good = PyTorchEncoderAdapter(
        _FreqPreservingComplexEncoder(32),
        name="FreqPreservingConv2D",
        input_spec={"domain": "spectrogram", "shape": (32, 20)},
        complex_pair_output=True,
    )
    enc_bad = PyTorchEncoderAdapter(
        _FreqScramblingEncoder(32),
        name="FreqScramblingLinear",
        input_spec={"domain": "spectrogram", "shape": (32, 20)},
        complex_pair_output=True,
    )
    rep_good = probe_encoder_test_signals(enc_good, seed=0)
    rep_bad = probe_encoder_test_signals(enc_bad, seed=0)

    assert rep_good["read_only_ok"] is True
    assert rep_good["tone_sweep"]["centroid_freq_order_spearman"] > 0.95
    assert rep_good["tone_sweep"]["chirp_time_centroid_spearman"] > 0.90
    assert rep_good["harmonic_stacks"]["harmonic_scale_covariant_corr_mean"] > 0.85
    assert abs(rep_bad["tone_sweep"]["centroid_freq_order_spearman"]) < 0.65

    # 5. Encoder trace preserves intermediates and complex Hermitian rank
    rng = np.random.default_rng(1)
    raw = rng.uniform(0.0, 1.0, size=(24, 32, 20))
    y = np.arange(24) % 4
    g = np.array([f"spk{i % 3}" for i in range(24)])
    etrace = inspect_encoder_trace(enc_good, raw, labels=y, groups=g, keep_arrays=True)
    assert etrace["read_only_ok"] is True
    assert etrace["num_intermediates"] >= 3
    assert etrace["input_vs_output_alignment"]["channel_energy_spearman"] > 0.9


def test_layer1_resolution_audit_grid_loss_and_single_group_guard() -> None:
    rng = np.random.default_rng(42)
    B_tr, B_te = 80, 40
    y_tr = np.arange(B_tr) % 4
    y_te = np.arange(B_te) % 4
    g_tr = np.array([f"spk{i % 3}" for i in range(B_tr)])
    g_te_single = np.array(["heldout_spk"] * B_te)  # standard LOSO single speaker!

    def _make_fine(ys: np.ndarray) -> np.ndarray:
        out = rng.normal(0.0, 0.25, size=(len(ys), 32, 16))
        for i, c in enumerate(ys):
            b0 = 4 * int(c)
            out[i, b0, :] += 2.5
            out[i, b0 + 1, :] -= 2.5
        return out

    hi_tr, hi_te = _make_fine(y_tr), _make_fine(y_te)
    lo_tr = hi_tr.reshape(B_tr, 8, 4, 16).mean(axis=2)
    lo_te = hi_te.reshape(B_te, 8, 4, 16).mean(axis=2)

    aud = audit_representation_resolution(
        stages_tr={"high_res_32x16": hi_tr, "coarse_8x16": lo_tr},
        y_tr=y_tr,
        stages_te={"high_res_32x16": hi_te, "coarse_8x16": lo_te},
        y_te=y_te,
        groups_tr=g_tr,
        groups_te=g_te_single,
    )
    assert aud["stages"]["high_res_32x16"]["class_probes"]["ridge_clf"] > 0.90
    assert aud["stages"]["coarse_8x16"]["delta_ridge_vs_prev"] < -0.30
    # Single-speaker test split must NOT emit bogus ~1e8 ratio; groups_tr must be measured!
    assert "class_to_group_omega2_ratio_te" not in aud["stages"]["high_res_32x16"]
    assert "mean_group_omega2_tr" in aud["stages"]["high_res_32x16"]


def test_layer2_crossmodal_guards_constant_and_dead_neurons() -> None:
    B, N = 50, 20
    y = np.arange(B) % 5

    # 1. Constant active neurons MUST be classified as shared_constant_untuned (0% shared_class_aligned!)
    ones_a = np.ones((B, N), dtype=np.float64)
    ones_b = np.ones((B, N), dtype=np.float64)
    xm_const = analyze_cross_modal_overlap(ones_a, y, ones_b, y, top_k=4)
    assert xm_const["taxonomy_fracs"]["shared_class_aligned"] == 0.0
    assert xm_const["taxonomy_fracs"]["shared_constant_untuned"] == 1.0

    # 2. Dead zero neurons must NEVER contaminate topk_centered Jaccard on scrambled modalities!
    class_codes = np.zeros((5, N), dtype=np.float64)
    for c in range(5):
        class_codes[c, 2 * c : 2 * c + 2] = 2.0  # neurons 10..19 are completely dead zeros!
    act_a = class_codes[y]
    act_b_aligned = class_codes[y]
    act_b_scrambled = class_codes[(y + 2) % 5]

    xm_good = analyze_cross_modal_overlap(act_a, y, act_b_aligned, y, top_k=4)
    xm_bad = analyze_cross_modal_overlap(act_a, y, act_b_scrambled, y, top_k=4)

    assert xm_good["centered_shared_language_margin"] > 0.95
    assert xm_good["zeroshot_centroid_acc_a_to_b"] > 0.99
    assert xm_good["topk_centered_jaccard_same_mean"] == 1.0
    assert xm_bad["topk_centered_jaccard_same_mean"] == 0.0  # NO dead-neuron contamination!
    assert xm_bad["zeroshot_centroid_acc_a_to_b"] == 0.0


def test_layer3_stratified_split_even_classes_growth_from_zero_and_saturation_bounds() -> None:
    rng = np.random.default_rng(11)
    # Even-class cyclic labels y = np.arange(40) % 4 previously broke X[::2] vs X[1::2] (0.000 acc!)
    y = np.arange(40) % 4
    k0 = np.eye(10, 16)
    g0 = np.full(12, 0.6)
    X0 = np.zeros((40, 10))
    for i, c in enumerate(y):
        X0[i, 2 * c : 2 * c + 2] = 1.5
    X0 += rng.normal(0.0, 0.05, size=X0.shape)

    k1 = 0.92 * np.repeat(k0[:1], 10, axis=0) + 0.08 * k0
    g1 = np.array([0.0, 0.0, 0.0, 0.0, 2.0, 2.0, 2.0, 0.5, 0.5, 0.5, 0.5, 0.5])
    X1 = rng.normal(0.5, 0.3, size=X0.shape)

    snaps = [
        LearningSnapshot(
            step=0,
            label="init",
            parameter_groups={"kernels": k0, "gates": g0, "grown": np.zeros((0, 4, 4)), "narrow": np.array([0.0, 0.0])},
            active_masks={"gates": g0 > 0.05},
            saturation_bounds={"gates": (0.0, 2.0), "narrow": (0.0, 1e-4)},
            eval_representations={"audio": {"X": X0, "y": y}},
        ),
        LearningSnapshot(
            step=100,
            label="collapsed",
            parameter_groups={"kernels": k1, "gates": g1, "grown": np.ones((3, 4, 4)), "narrow": np.array([0.0, 1e-4])},
            active_masks={"gates": g1 > 0.05},
            saturation_bounds={"gates": (0.0, 2.0), "narrow": (0.0, 1e-4)},
            eval_representations={"audio": {"X": X1, "y": y}},
        ),
    ]
    l3 = inspect_learning_trajectory(snaps)
    # Stratified split on cyclic 4-class data MUST achieve ~1.0 init accuracy (NOT 0.0!)
    assert l3["distinction_verdict"]["audio"]["centroid_acc_init"] > 0.95
    assert l3["distinction_verdict"]["audio"]["delta_centroid_acc"] < -0.50
    # Narrow saturation bounds must NEVER exceed 1.0
    assert l3["parameter_trajectories"]["narrow"][-1]["frac_saturated_total"] <= 1.0
    flags = " ".join(l3["structural_flags"])
    assert "CROWDING:kernels" in flags
    assert "DEADENING:gates" in flags
    assert "SATURATION:gates" in flags
    assert "DISTINCTION_LOSS:audio" in flags


def test_pytorch_adapter_safety_mixed_training_modes_bn_immutability_hooks_and_copies() -> None:
    torch.manual_seed(0)
    net = _ConvMLPNetwork(d_in=16, n_units=6, n_neurons=8, lw=3)
    # Intentionally set mixed submodule modes: root train(), bn eval()
    net.train(True)
    net.bn.eval()

    adapter = PyTorchNetworkAdapter(
        net,
        name="MixedModeNet",
        unit_layer="unit_conv",
        neuron_layer="relu2",
        complex_input_mode="real_imag_concat",
    )
    ck0 = adapter.state_checksum()
    x_c = np.random.default_rng(5).normal(size=(4, 8, 10)) + 1j * np.random.default_rng(6).normal(size=(4, 8, 10))
    _ = adapter.trace_packet(x_c[0])
    # 1. Mixed submodule .training flags preserved exactly AND BatchNorm running stats immutable!
    assert net.training is True
    assert net.bn.training is False
    assert adapter.state_checksum() == ck0

    # 2. get_units() returns defensive copies that cannot mutate live weights
    units = adapter.get_units()
    units[0].template[:] = 999.0
    assert adapter.state_checksum() == ck0

    # 3. Non-complex 2-tuple intermediate outputs (like GRU/RNN) & dict outputs are NOT misread as complex
    class _WeirdModule(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.rnn = nn.GRU(4, 4, batch_first=True)
            self.dict_blk = _DictLeaf()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out, _ = self.rnn(x)  # 2-tuple (B, 1, 4) & (1, B, 4) — equal shape when B==1!
            return self.dict_blk(out)["y"]

    class _DictLeaf(nn.Module):
        def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
            return {"y": x * 2.0}

    wm = _WeirdModule()
    enc_w = PyTorchEncoderAdapter(wm, name="Weird", input_spec={"domain": "vector", "shape": (1, 4)})
    tr = enc_w.trace_batch(np.ones((1, 1, 4), dtype=np.float32))
    assert tr.read_only_ok is True
    assert not np.iscomplexobj(tr.intermediates["rnn"])
    assert "dict_blk" in tr.intermediates

    # 4. Forward exception cleans up all hooks and restores training modes
    class _FailingNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.unit_conv = nn.Conv1d(4, 3, 2)
            self.fc = nn.Linear(3, 2)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            _ = self.unit_conv(x)
            raise RuntimeError("boom")

    fn = _FailingNet()
    fn.train(True)
    fn.fc.eval()
    fa = PyTorchNetworkAdapter(fn, name="Fail", unit_layer="unit_conv", neuron_layer="fc")
    with pytest.raises(RuntimeError, match="boom"):
        fa.trace_packet(np.zeros((4, 5), dtype=np.float32))
    assert len(fn.unit_conv._forward_hooks) == 0
    assert len(fn.fc._forward_hooks) == 0
    assert fn.training is True and fn.fc.training is False


def test_full_3layer_oscilloscope_and_trajectory_aggregation(tmp_path: Path) -> None:
    torch.manual_seed(0)
    enc_a = PyTorchEncoderAdapter(
        _FreqPreservingComplexEncoder(32),
        name="AudioConvEnc",
        input_spec={"domain": "spectrogram", "shape": (32, 20)},
        complex_pair_output=True,
    )
    enc_v = PyTorchEncoderAdapter(
        _FreqPreservingComplexEncoder(32),
        name="VisualConvEnc",
        input_spec={"domain": "spectrogram", "shape": (32, 20)},
        complex_pair_output=True,
    )
    # 64 input channels = [Re(32), Im(32)] preserving full complex information!
    net = _ConvMLPNetwork(d_in=64, n_units=12, n_neurons=16, lw=5)
    net_adapter = PyTorchNetworkAdapter(
        net,
        name="ConvMLP",
        unit_layer="unit_conv",
        neuron_layer="relu2",
        complex_input_mode="real_imag_concat",
    )

    # Verify Latin-style off-diagonal selection when C == G == 3
    y_eq = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
    g_eq = np.array([0, 1, 2, 0, 1, 2, 0, 1, 2])
    sel_idx = select_representative_packet_indices(y_eq, g_eq, max_packets=6, n_total=9)
    assert len(sel_idx) == 6
    pairs_sel = {(int(y_eq[i]), int(g_eq[i])) for i in sel_idx}
    assert any(c != g for c, g in pairs_sel)  # covers off-diagonal (class, group) pairs!

    runs = []
    for seed in (10, 20):
        rng = np.random.default_rng(seed)
        B = 30
        y = np.arange(B) % 5
        spk = np.array([f"spk{i % 3}" for i in range(B)])
        raw_a = rng.uniform(0.0, 0.3, size=(B, 32, 20))
        raw_v = rng.uniform(0.0, 0.3, size=(B, 32, 20))
        for i, c in enumerate(y):
            raw_a[i, 5 * c : 5 * c + 4, 4:14] += 1.5
            raw_v[i, 5 * c : 5 * c + 4, 6:16] += 1.5

        pkt_a = enc_a.trace_batch(raw_a).output
        pkt_v = enc_v.trace_batch(raw_v).output

        w0 = net.unit_conv.weight.detach().cpu().numpy().copy()
        w1 = w0 + 0.05 * rng.normal(size=w0.shape)
        s_a = net_adapter.scan_batch(pkt_a)["neuron_activations"]
        s_v = net_adapter.scan_batch(pkt_v)["neuron_activations"]
        snaps = [
            LearningSnapshot(
                step=0, label="init",
                parameter_groups={"conv_filters": w0},
                eval_representations={"audio": {"X": s_a, "y": y, "groups": spk}, "visual": {"X": s_v, "y": y}},
            ),
            LearningSnapshot(
                step=50, label="step50",
                parameter_groups={"conv_filters": w1},
                eval_representations={"audio": {"X": s_a, "y": y, "groups": spk}, "visual": {"X": s_v, "y": y}},
            ),
        ]

        fdir = tmp_path / f"seed_{seed}" if seed == 10 else None
        rep = run_oscilloscope(
            signal_batches={
                "audio": SignalBatch(modality="audio", encoded=pkt_a, raw_inputs=raw_a, labels=y, groups=spk),
                "visual": SignalBatch(modality="visual", encoded=pkt_v, raw_inputs=raw_v, labels=y),
            },
            encoders={"audio": enc_a, "visual": enc_v},
            network=net_adapter,
            learning_snapshots=snaps,
            max_atlas_packets=2,
            top_k_units=4,
            seed=seed,
            figure_dir=fdir,
        )
        assert len(rep["layer2_network"]["packet_atlases"]) == 2
        assert rep["layer2_network"]["packet_atlases"][0]["read_only_ok"] is True
        if fdir is not None:
            for pname, fpath in rep["figures"].items():
                p = Path(fpath)
                assert p.exists() and p.stat().st_size > 5000, f"Missing/empty figure {pname}: {p}"
        runs.append(rep)

    agg = aggregate_oscilloscope_runs(runs, run_tags=[{"seed": 10}, {"seed": 20}])
    assert agg["num_runs"] == 2
    # List-of-dicts trajectories MUST be preserved and aggregated!
    l3_traj = agg["aggregated"]["layer3_learning"]["parameter_trajectories"]["conv_filters"]
    assert len(l3_traj) == 2
    assert l3_traj[1]["drift_rel_l2_from_init"]["n"] == 2
    # Single-run std must be NaN (never fake 0.0!)
    agg1 = aggregate_scalar_runs([{"x": 3.0}])
    assert math.isnan(agg1["x"]["std"])


def test_round2_audit_regressions_scale_pr_late_groups_b0_buffers_and_toggles() -> None:
    # 1. Scale-invariant participation ratio: tiny 1e-5 rank-1 complex matrix MUST have PR == 1.0 (NOT < 1.0!)
    rng = np.random.default_rng(101)
    v = np.exp(1j * np.pi * np.arange(16) / 16)
    Z_tiny = (1e-5 * np.exp(1j * rng.uniform(0, 2 * math.pi, size=30)))[:, None] * v[None, :]
    rk_tiny = effective_svd_rank(Z_tiny)
    assert rk_tiny["rank90"] == 1.0
    assert abs(rk_tiny["participation_ratio"] - 1.0) < 1e-9

    # 2. Scale-invariant imag_energy_frac on 1e-7 amplitude signal
    tiny_pkt = np.full((2, 4, 4), 1e-7 + 1e-7j, dtype=np.complex128)
    assert abs(inspect_signal_packets(tiny_pkt)["imag_energy_frac"] - 0.5) < 1e-6

    # 3. flatten_real_features & PyTorch reductions survive B==0 empty batches cleanly
    from bugscope.probes import flatten_real_features
    assert flatten_real_features(np.zeros((0, 4, 5))).shape == (0, 20)
    assert flatten_real_features(np.zeros((0, 4, 5), dtype=np.complex128)).shape == (0, 40)

    # 4. Late-born parameter group & append-only growth from 0 must NOT report "frozen" / 0 drift
    snaps_late = [
        LearningSnapshot(step=0, label="s0", parameter_groups={"grown": np.zeros((0, 3, 3))}),
        LearningSnapshot(
            step=1, label="s1",
            parameter_groups={"grown": np.ones((2, 3, 3)), "late_paths": np.array([0.5, 0.5])},
            active_masks={"late_paths": np.array([True, True])},
        ),
        LearningSnapshot(
            step=2, label="s2",
            parameter_groups={"grown": np.ones((3, 3, 3)), "late_paths": np.array([2.5, 0.02])},
            active_masks={"late_paths": np.array([True, False])},
        ),
    ]
    l3_late = inspect_learning_trajectory(snaps_late, cross_modal_pairs=[])
    assert l3_late["final_group_summary"]["late_paths"]["final_drift_rel_l2"] > 0.5
    assert l3_late["final_group_summary"]["late_paths"]["update_regime"] != "frozen"
    assert l3_late["final_group_summary"]["grown"]["update_regime"] == "grown_append_only"
    assert l3_late["cross_modal_trajectories"] == {}

    # 5. Dead/untuned units excluded from preferred_class_histogram (not dumped into classes[0]!)
    class _DeadNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.u = nn.Linear(4, 4, bias=False)
            self.n = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.u.weight.zero_()
                self.n.weight.zero_()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.n(self.u(x))

    dn = PyTorchNetworkAdapter(_DeadNet(), name="Dead", unit_layer="u", neuron_layer="n")
    sel_dead = analyze_receptive_fields_and_selectivity(dn, np.ones((12, 4)), np.arange(12) % 3)
    assert sel_dead["neuron_selectivity"]["preferred_class_histogram"] == {"0": 0, "1": 0, "2": 0}
    assert sel_dead["neuron_selectivity"]["untuned_or_dead_count"] == 4

    # 6. Non-persistent buffer mutation detected by _module_state_checksum + complex input preserved!
    class _NonPersistBufMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("cache", torch.zeros(2), persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.cache.add_(1.0)
            return x

    enc_npb = PyTorchEncoderAdapter(_NonPersistBufMod(), name="NPB", input_spec={"domain": "vector", "shape": (2,)})
    tr_npb = enc_npb.trace_batch(np.ones((2, 2), dtype=np.float32))
    assert tr_npb.read_only_ok is False  # caught non-persistent buffer mutation!

    class _ComplexIdEnc(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x

    enc_cid = PyTorchEncoderAdapter(_ComplexIdEnc(), name="ComplexId", input_spec={"domain": "vector", "shape": (4,)})
    xc_in = np.array([[1.0 + 2.0j, 3.0 - 4.0j, 0.5j, -1.0]], dtype=np.complex128)
    tr_cid = enc_cid.trace_batch(xc_in)
    assert np.iscomplexobj(tr_cid.output) and float(np.max(np.abs(tr_cid.output - xc_in))) < 1e-12

    # 7. Waveform low sample_rate produces strictly ascending frequencies (never inverted!)
    from bugscope.signal_layer import generate_encoder_test_signals
    sig_low_sr = generate_encoder_test_signals({"domain": "waveform", "shape": (64,), "sample_rate": 200.0})
    f_list = sig_low_sr["tone_sweep"]["freq_hz"]
    assert all(f_list[i] < f_list[i + 1] for i in range(len(f_list) - 1)) and max(f_list) < 100.0

    # 8. Fine-grained run_oscilloscope toggles work cleanly
    enc_g = PyTorchEncoderAdapter(
        _FreqPreservingComplexEncoder(16),
        name="ToggleEnc",
        input_spec={"domain": "spectrogram", "shape": (16, 12)},
        complex_pair_output=True,
    )
    raw_t = rng.uniform(0.0, 1.0, size=(8, 16, 12))
    pkt_t = enc_g.trace_batch(raw_t).output
    rep_sub = run_oscilloscope(
        signal_batches={"audio": SignalBatch(modality="audio", encoded=pkt_t, raw_inputs=raw_t, labels=np.arange(8) % 2)},
        encoders={"audio": enc_g},
        enable_packet_stats=False,
        enable_encoder_trace=False,
        enable_test_signals=True,
        test_signal_kinds=("tone_sweep",),
    )
    assert rep_sub["layer1_signal"]["packets"] == {}
    assert rep_sub["layer1_signal"]["encoders"] == {}
    assert rep_sub["layer1_signal"]["encoder_test_signals"]["audio"]["active_kinds"] == ["tone_sweep"]
    assert "tone_sweep" in rep_sub["layer1_signal"]["encoder_test_signals"]["audio"]
    assert "impulses" not in rep_sub["layer1_signal"]["encoder_test_signals"]["audio"]

    # 9. Explicit unit_indices points directly to chosen unit IDs (in order, deduplicated, bounds-checked)
    net_u = _ConvMLPNetwork(d_in=32, n_units=8, n_neurons=6, lw=3)
    ad_u = PyTorchNetworkAdapter(net_u, name="UnitIdxNet", unit_layer="unit_conv", neuron_layer="relu2", complex_input_mode="real_imag_concat")
    rep_u = run_oscilloscope(
        signal_batches={"audio": SignalBatch(modality="audio", encoded=pkt_t, labels=np.arange(8) % 2)},
        network=ad_u,
        max_atlas_packets=1,
        unit_indices=[5, 2, 5, -1, 999, 0],
        enable_packet_stats=False,
        enable_selectivity=False,
        enable_cross_modal=False,
    )
    assert [u["unit_id"] for u in rep_u["layer2_network"]["packet_atlases"][0]["top_units"]] == [5, 2, 0]


def test_round3_audit_regressions_unbiased_omega2_taxonomy_bfloat16_json_and_readonly() -> None:
    import json

    from bugscope.contracts import strip_private_keys

    rng = np.random.default_rng(2026)

    # 1. Sparse 1-of-10 shared neurons (peak=0.40, mean=0.04 < 0.05) MUST be shared_class_aligned (NOT silent!)
    C = 10
    y10 = np.repeat(np.arange(C), 4)
    A10 = np.zeros((len(y10), C), dtype=np.float64)
    for i, c in enumerate(y10):
        A10[i, c] = 0.40
    xm10 = analyze_cross_modal_overlap(A10, y10, A10, y10, active_threshold=0.05)
    assert xm10["taxonomy_counts"]["shared_class_aligned"] == C
    assert xm10["taxonomy_counts"]["silent"] == 0

    # 2. C=2 ULP tie-break: mu_a=[0.3, 0.1], mu_b=[0.8, 0.2] MUST be shared_class_aligned (NOT misaligned!)
    y2 = np.array([0, 0, 1, 1])
    A2 = np.array([[0.3], [0.3], [0.1], [0.1]])
    B2 = np.array([[0.8], [0.8], [0.2], [0.2]])
    xm2 = analyze_cross_modal_overlap(A2, y2, B2, y2, active_threshold=0.05)
    assert xm2["taxonomy_counts"]["shared_class_aligned"] == 1
    assert xm2["taxonomy_counts"]["shared_misaligned"] == 0

    # 3. White noise with T=2 / D=2 MUST yield 0.0 phase coherence (not 1.0!)
    wn_t2 = rng.normal(size=(4, 8, 2)) + 1j * rng.normal(size=(4, 8, 2))
    assert inspect_signal_packets(wn_t2)["temporal_phase_coherence"] == 0.0
    wn_d2 = rng.normal(size=(4, 2, 8)) + 1j * rng.normal(size=(4, 2, 8))
    assert inspect_signal_packets(wn_d2)["channel_phase_coherence"] == 0.0

    # 4. Unclipped omega^2 population mean under H0 (B=30, C=10 vs G=3, 2000 features) is near 0.0 for BOTH!
    noise_h0 = rng.normal(size=(30, 2000))
    om_c = variance_explained_omega2(noise_h0, np.arange(30) % 10)
    om_g = variance_explained_omega2(noise_h0, np.arange(30) % 3)
    assert abs(float(np.mean(om_c))) < 0.015
    assert abs(float(np.mean(om_g))) < 0.015

    # 5. Growth from empty (0->2->overwritten 10x) MUST detect overwrite drift & NOT label grown_append_only!
    snaps_ow = [
        LearningSnapshot(step=0, label="s0", parameter_groups={"k": np.zeros((0, 3, 3))}),
        LearningSnapshot(step=1, label="s1", parameter_groups={"k": np.ones((2, 3, 3))}),
        LearningSnapshot(step=2, label="s2", parameter_groups={"k": np.full((2, 3, 3), 10.0)}),
    ]
    l3_ow = inspect_learning_trajectory(snaps_ow)
    assert l3_ow["final_group_summary"]["k"]["final_drift_rel_l2"] > 0.8
    assert l3_ow["final_group_summary"]["k"]["update_regime"] != "grown_append_only"

    # 6. Layer 3 auto-discovers cross-modal pairs even when step 0 starts at N=0!
    y_l3 = np.arange(20) % 4
    snaps_grow_xm = [
        LearningSnapshot(step=0, label="s0", parameter_groups={"w": np.zeros((0, 2))},
                         eval_representations={"a": {"X": np.zeros((20, 0)), "y": y_l3}, "b": {"X": np.zeros((20, 0)), "y": y_l3}}),
        LearningSnapshot(step=10, label="s10", parameter_groups={"w": np.ones((4, 2))},
                         eval_representations={"a": {"X": rng.normal(size=(20, 6)), "y": y_l3}, "b": {"X": rng.normal(size=(20, 6)), "y": y_l3}}),
    ]
    l3_gxm = inspect_learning_trajectory(snaps_grow_xm)
    assert "a_vs_b" in l3_gxm["cross_modal_trajectories"]

    # 7. bfloat16 module, custom torch.long input_prep, batch-reshaping encoder, and scan_batch read-only check
    class _BF16Net(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.u = nn.Linear(4, 4).to(torch.bfloat16)
            self.n = nn.Linear(4, 3).to(torch.bfloat16)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.n(self.u(x))

    bf_ad = PyTorchNetworkAdapter(_BF16Net(), name="BF16", unit_layer="u", neuron_layer="n", dtype=torch.bfloat16)
    assert len(bf_ad.get_units()) == 4
    tr_bf = bf_ad.trace_packet(np.ones((4,), dtype=np.float32))
    assert tr_bf.read_only_ok is True

    class _EmbNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(10, 4)
            self.fc = nn.Linear(4, 3)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.fc(self.emb(x).mean(dim=1))

    emb_ad = PyTorchNetworkAdapter(
        _EmbNet(), name="Emb", unit_layer="emb", neuron_layer="fc",
        input_prep=lambda a: torch.as_tensor(a, dtype=torch.long),
    )
    assert emb_ad.trace_packet(np.array([1, 2, 3], dtype=np.int64)).read_only_ok is True

    # Mutating non-persistent buffer MUST raise RuntimeError in run_oscilloscope even when enable_selectivity=False!
    class _MutNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.u = nn.Linear(4, 4)
            self.n = nn.Linear(4, 4)
            self.register_buffer("cnt", torch.zeros(1), persistent=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            self.cnt.add_(1.0)
            return self.n(self.u(x))

    mut_ad = PyTorchNetworkAdapter(_MutNet(), name="Mut", unit_layer="u", neuron_layer="n")
    with pytest.raises(RuntimeError, match="read-only"):
        run_oscilloscope(
            signal_batches={
                "a": SignalBatch(modality="a", encoded=np.ones((8, 4), dtype=np.float32), labels=np.arange(8) % 2),
                "b": SignalBatch(modality="b", encoded=np.ones((8, 4), dtype=np.float32), labels=np.arange(8) % 2),
            },
            network=mut_ad,
            enable_packet_stats=False,
            enable_packet_atlas=False,
            enable_selectivity=False,
            enable_cross_modal=True,
        )

    # Batch-reshaping intermediate layer in encoder does not crash inspect_encoder_trace
    class _ReshapeEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            B, T, D = x.shape
            h = self.proj(x.reshape(B * T, D))
            return h.reshape(B, D, T)

    re_enc = PyTorchEncoderAdapter(_ReshapeEnc(), name="ReshapeEnc", input_spec={"domain": "spectrogram", "shape": (5, 4)})
    re_tr = inspect_encoder_trace(re_enc, rng.normal(size=(8, 5, 4)), labels=np.arange(8) % 2)
    assert re_tr["read_only_ok"] is True

    # strip_private_keys produces strictly json.dumps-compatible output for complex & non-string keys
    cleaned = strip_private_keys({1: np.array([1.0 + 2.0j]), "_priv": 99, "c": 3.0 - 4.0j})
    assert json.loads(json.dumps(cleaned)) == {"1": {"real": [1.0], "imag": [2.0]}, "c": {"real": 3.0, "imag": -4.0}}


def test_round4_fixes_universal_taps_analyzer_fx_schematics_and_baselines() -> None:
    import json

    from bugscope import (
        CaptureProvenance,
        InterventionResult,
        InterventionSpec,
        TapRecorder,
        analyze_architecture,
        analyze_callable_math_and_schematic,
        array_sha256,
        probe_empirical_math_properties,
        tap,
    )
    from bugscope.adapters import analyze_pytorch_schematic
    from bugscope.contracts import EncoderTrace, make_readonly_copy
    from bugscope.network_layer import _selectivity_index

    rng = np.random.default_rng(404)

    # 1. Bipolar/signed tanh selectivity + near-flat DC guard + preferred class & margin
    cm = np.array([
        [-1.0, -1.0, -1.0, -1.0, +1.0],  # uniquely excited on class 4
        [+1.0, -1.0, -1.0, -1.0, -1.0],  # uniquely excited on class 0
        [+1.0, +1.0, +1.0, +1.0, -1.0],  # uniquely suppressed on class 4
        [0.99, 1.00, 0.99, 0.99, 0.99],  # nearly-flat positive DC unit (must stay ~0.01!)
        [-0.99, -1.00, -0.99, -0.99, -0.99],  # nearly-flat negative DC unit (must stay ~0.01!)
        [0.0, 0.0, 0.0, 0.0, 1.0],       # ReLU 1-hot
    ], dtype=np.float64)
    si = _selectivity_index(cm)
    assert abs(float(si[0]) - 1.0) < 1e-9
    assert abs(float(si[1]) - 1.0) < 1e-9
    assert abs(float(si[2]) - 1.0) < 1e-9
    assert float(si[3]) < 0.02 and float(si[4]) < 0.02
    assert abs(float(si[5]) - 1.0) < 1e-9
    # Scale invariance & sign symmetry
    assert float(np.max(np.abs(_selectivity_index(3.7 * cm) - si))) < 1e-12
    assert float(np.max(np.abs(_selectivity_index(-cm) - si))) < 1e-12

    class _BipolarStaticNet:
        name = "BipolarNet"
        def get_units(self): return []
        def state_checksum(self): return "const"
        def trace_packet(self, signal, *, include_full_scan=True): raise NotImplementedError
        def scan_batch(self, signals, *, include_stages=False):
            return {"unit_activations": signals, "neuron_activations": signals}

    y_bp = np.repeat(np.arange(5), 3)
    X_bp = cm[:, y_bp].T  # (15, 6)
    sel_bp = analyze_receptive_fields_and_selectivity(_BipolarStaticNet(), X_bp, y_bp, keep_arrays=True)
    arr_n = sel_bp["_arrays"]["neurons"]
    assert list(arr_n["preferred_class"][:3]) == [4, 0, 4]
    assert list(arr_n["preferred_sign"][:3]) == [1, 1, -1]
    assert np.allclose(arr_n["top1_top2_margin"][:3], [2.0, 2.0, 2.0])

    # 2. Image-domain chirp sweeps vertical spatial frequency across columns x (Spearman == 1.0!)
    class _IdealColFFTEncoder:
        name = "IdealColFFT"
        def input_spec(self): return {"domain": "image", "shape": (32, 24)}
        def trace_batch(self, raw_inputs):
            raw_ro = make_readonly_copy(raw_inputs)
            sha = array_sha256(raw_ro)
            out = np.fft.rfft(raw_ro - raw_ro.mean(axis=1, keepdims=True), axis=1)[:, 1:, :]
            return EncoderTrace(raw_input=raw_ro, intermediates={}, output=out,
                                input_sha256_before=sha, input_sha256_after=sha, read_only_ok=True)

    ts_img = probe_encoder_test_signals(_IdealColFFTEncoder(), seed=0)
    assert ts_img["tone_sweep"]["centroid_freq_order_spearman"] > 0.99
    assert ts_img["tone_sweep"]["chirp_time_centroid_spearman"] > 0.99

    # 3. Layer 3 empty -> born -> collapsed catches CROWDING, DEADENING, SATURATION & newly_dead_frac!
    k0 = np.zeros((0, 8, 4))
    k1 = np.eye(6, 32).reshape(6, 8, 4)
    k2 = 0.99 * np.repeat(k1[:1], 6, axis=0) + 0.01 * k1
    snaps_ebc = [
        LearningSnapshot(
            step=0, label="empty",
            parameter_groups={"k": k0, "g": np.zeros(0)},
            active_masks={"g": np.zeros(0, dtype=bool)},
            saturation_bounds={"g": (0.0, 2.0)},
        ),
        LearningSnapshot(
            step=1, label="born",
            parameter_groups={"k": k1, "g": np.array([1.0, 1.0, 1.0, 1.0])},
            active_masks={"g": np.array([True, True, True, True])},
            saturation_bounds={"g": (0.0, 2.0)},
        ),
        LearningSnapshot(
            step=2, label="collapsed",
            parameter_groups={"k": k2, "g": np.array([0.0, 0.0, 2.0, 2.0])},
            active_masks={"g": np.array([False, False, False, False])},
            saturation_bounds={"g": (0.0, 2.0)},
        ),
    ]
    l3_ebc = inspect_learning_trajectory(snaps_ebc)
    assert l3_ebc["parameter_trajectories"]["g"][2]["newly_dead_frac"] == 1.0
    flags_str = " | ".join(l3_ebc["structural_flags"])
    assert "CROWDING:k" in flags_str
    assert "DEADENING:g" in flags_str
    assert "SATURATION:g" in flags_str

    # 4. Cross-modal chance & permutation null baselines (exact exhaustive C=4 + Monte Carlo C=6)
    C4 = 4
    y4 = np.repeat(np.arange(C4), 6)
    A4 = np.zeros((len(y4), 8), dtype=np.float64)
    B4 = np.zeros((len(y4), 8), dtype=np.float64)
    for i, c in enumerate(y4):
        A4[i, 2 * c : 2 * c + 2] = 1.0 + 0.05 * rng.normal(size=2)
        B4[i, 2 * c : 2 * c + 2] = 1.0 + 0.05 * rng.normal(size=2)
    xm4 = analyze_cross_modal_overlap(A4, y4, B4, y4, n_permutations=200, seed=7)
    assert abs(xm4["chance_accuracy"] - 0.25) < 1e-12
    assert xm4["baselines"]["permutation_mode"] == "exact_exhaustive"
    assert xm4["baselines"]["n_permutations_evaluated"] == 24
    assert abs(xm4["baselines"]["centered_cos_same_pvalue"] - (1.0 / 24.0)) < 1e-12
    assert abs(xm4["baselines"]["zeroshot_a_to_b_pvalue"] - (1.0 / 24.0)) < 1e-12

    C6 = 6
    y6 = np.repeat(np.arange(C6), 5)
    A6 = rng.normal(size=(len(y6), 12))
    B6 = rng.normal(size=(len(y6), 12))
    xm6 = analyze_cross_modal_overlap(A6, y6, B6, y6, n_permutations=100, seed=11)
    assert xm6["baselines"]["permutation_mode"] == "monte_carlo"
    assert xm6["baselines"]["n_permutations_evaluated"] == 100
    assert 0.0 < xm6["baselines"]["centered_cos_same_pvalue"] <= 1.0

    # 5. Strictly passive tap() contract: O(1) no-op parity, read-only copies, bfloat16, 0-D scalar, filtering
    def _custom_math_model(x: np.ndarray) -> np.ndarray:
        z = np.fft.rfft(x, axis=-1)
        tap("custom.fft", z)
        h = np.tanh(np.abs(z))
        tap("custom.act", h)
        s = float(np.mean(h))
        tap("custom.scalar", s)
        return h

    x_sig = rng.normal(size=(4, 16))
    y_no_tap = _custom_math_model(x_sig)
    with TapRecorder(allow_patterns=["custom.*"], deny_patterns=["*.scalar"]) as rec:
        y_with_tap = _custom_math_model(x_sig)
    assert np.array_equal(y_no_tap, y_with_tap)
    assert rec.names() == ["custom.fft", "custom.act"]
    assert rec.latest("custom.fft").value.flags.writeable is False
    assert rec.latest("custom.fft").is_complex is True
    assert tap("ignored.when.inactive", x_sig) is None
    # 0-D scalar + bfloat16 tensor inside TapRecorder
    with TapRecorder() as rec_edge:
        tap("edge.scalar", 3.14)
        tap("edge.bf16", torch.ones((2, 3), dtype=torch.bfloat16))
    assert rec_edge.latest("edge.scalar").shape == ()
    assert rec_edge.latest("edge.bf16").shape == (2, 3)

    # 6. Universal AST + empirical math analyzer works on arbitrary generic, non-PyTorch models!
    ast_rep = analyze_callable_math_and_schematic(_custom_math_model)
    assert ast_rep["source_available"] is True
    assert "spectral_complex" in ast_rep["math_op_counts"]
    assert "nonlinearity_gating" in ast_rep["math_op_counts"]
    assert ast_rep["discovered_taps"] == ["custom.fft", "custom.act", "custom.scalar"]
    assert ast_rep["schematic"].graph_completeness == "ast_static_graph"

    # Empirical math probes distinguish linear, affine, scale-invariant, and nonlinear maps!
    W = rng.normal(size=(4, 6))
    b = rng.normal(size=(4,))
    p_iso = probe_empirical_math_properties(lambda v: 3.0 * v, rng.normal(size=(6,)))
    assert p_iso["is_empirically_affine"] is True and p_iso["is_empirically_homogeneous"] is True
    assert abs(p_iso["local_perturbation_gain"] - 3.0) < 1e-6
    assert abs(p_iso["local_relative_sensitivity"] - 1.0) < 1e-6

    p_lin = probe_empirical_math_properties(lambda v: W @ v, rng.normal(size=(6,)))
    assert p_lin["is_empirically_affine"] is True and p_lin["is_empirically_homogeneous"] is True
    assert p_lin["local_perturbation_gain"] > 0.0

    p_aff = probe_empirical_math_properties(lambda v: W @ v + b, rng.normal(size=(6,)))
    assert p_aff["is_empirically_affine"] is True and p_aff["is_empirically_homogeneous"] is False

    p_sinv = probe_empirical_math_properties(lambda v: v / (np.linalg.norm(v) + 1e-12), rng.normal(size=(6,)))
    assert p_sinv["is_empirically_scale_invariant"] is True

    p_nonlin = probe_empirical_math_properties(_custom_math_model, x_sig)
    assert p_nonlin["is_empirically_affine"] is False
    assert p_nonlin["runtime_taps"]["tap_names"] == ["custom.fft", "custom.act", "custom.scalar"]

    # Zero input must NOT claim fake scale invariance!
    p_zero = probe_empirical_math_properties(lambda v: W @ v, np.zeros((6,)))
    assert p_zero["is_empirically_scale_invariant"] is None

    # 7. PyTorch FX symbolic graph captures functional ops; dynamic control flow falls back honestly!
    class _ResidualFXNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc1 = nn.Linear(8, 8)
            self.fc2 = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.fc1(x))
            return self.fc2(h) + x  # functional relu + residual add!

    schem_fx = analyze_pytorch_schematic(_ResidualFXNet(), name="ResFX", tap_prefix="net.res")
    assert schem_fx.graph_completeness == "fx_symbolic_graph"
    op_kinds_fx = {n.op_kind for n in schem_fx.nodes}
    assert "fn:relu" in op_kinds_fx and "fn:add" in op_kinds_fx

    class _DynamicBranchNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(8, 8)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if float(x.sum()) > 0.0:  # data-dependent branch breaks symbolic trace
                return self.fc(x)
            return -self.fc(x)

    schem_dyn = analyze_pytorch_schematic(_DynamicBranchNet(), name="DynNet")
    assert schem_dyn.graph_completeness == "partial_module_hooks"
    assert len(schem_dyn.unobserved_boundaries) >= 1

    # analyze_architecture works end-to-end on batched PyTorchEncoderAdapter!
    enc_fx = PyTorchEncoderAdapter(_ResidualFXNet(), name="ResEnc", input_spec={"domain": "vector", "shape": (8,)})
    arch_fx = analyze_architecture(enc_fx, sample_inputs=rng.normal(size=(4, 8)).astype(np.float32))
    assert arch_fx["schematic"].graph_completeness == "fx_symbolic_graph"
    assert arch_fx["runtime_math_profile"]["batched"] is True
    assert arch_fx["runtime_math_profile"]["read_only_ok"] is True

    # 8. InterventionSpec / InterventionResult contract & CaptureProvenance in run_oscilloscope
    spec = InterventionSpec(
        target_point="encoder.audio.input",
        signal_kind="impulse",
        bypassed_stages=(),
        state_reset_policy="preserve_restored",
        is_temporary=True,
    )
    with pytest.raises(ValueError, match="state_restored_ok"):
        InterventionResult(
            spec=spec,
            injected_sha256="abc",
            state_checksum_before="s0",
            state_checksum_after="s1",
            state_restored_ok=True,
        )
    ok_res = InterventionResult(
        spec=spec,
        injected_sha256="abc",
        state_checksum_before="s0",
        state_checksum_after="s0",
        state_restored_ok=True,
        provenance=CaptureProvenance(seed=0, execution_stage="unit_test"),
    )
    assert json.loads(json.dumps(ok_res.to_dict()))["state_restored_ok"] is True

    # 9. Universal frequency & complex I/Q analyzer + NetworkX & Perfetto trace bridges!
    from bugscope import analyze_frequency_spectrum

    sr = 100.0
    T = 100
    t = np.arange(T, dtype=np.float64) / sr
    # Pure real 10 Hz sinusoid: exact Parseval total power == 0.5, dominant_freq == 10.0, flatness == 0.0
    x_sin = np.cos(2.0 * np.pi * 10.0 * t)
    f_real = analyze_frequency_spectrum(x_sin, sample_rate=sr)
    assert abs(f_real["dominant_freq"] - 10.0) < 1e-9
    assert abs(f_real["total_power"] - float(np.mean(x_sin ** 2))) < 1e-9
    assert f_real["spectral_flatness"] < 1e-6

    # Pure complex +15 Hz analytic exponential: 100% positive freq, circularity == 0.0, inst_freq == +15.0!
    z_pos = np.exp(1j * 2.0 * np.pi * 15.0 * t)
    f_cplx = analyze_frequency_spectrum(z_pos, sample_rate=sr)
    assert f_cplx["two_sided"] is True
    assert abs(f_cplx["dominant_freq"] - 15.0) < 1e-9
    assert abs(f_cplx["complex_iq"]["pos_freq_energy_frac"] - 1.0) < 1e-9
    assert f_cplx["complex_iq"]["iq_circularity_ratio"] < 1e-9
    assert abs(f_cplx["complex_iq"]["inst_freq_mean"] - 15.0) < 1e-9

    # Real-axis-collapsed complex signal (1+0j)*cos -> circularity == 1.0, pos == neg == 0.5!
    z_col = x_sin.astype(np.complex128)
    f_col = analyze_frequency_spectrum(z_col, sample_rate=sr)
    assert abs(f_col["complex_iq"]["iq_circularity_ratio"] - 1.0) < 1e-9
    assert abs(f_col["complex_iq"]["pos_freq_energy_frac"] - 0.5) < 1e-9

    # NetworkX & Perfetto JSON exports work cleanly
    G_nx = schem_fx.to_networkx()
    assert G_nx.number_of_nodes() == len(schem_fx.nodes)
    assert G_nx.number_of_edges() == len(schem_fx.edges)
    with TapRecorder(run_id="run_test", clock_domain="step", record_wall_timestamps=True) as rec_pf:
        tap("stage.a", np.ones(4), component_id="fc1", unit="act", source="measured")
    pf = rec_pf.to_perfetto_events()
    assert len(json.loads(json.dumps(pf, allow_nan=False))["traceEvents"]) == 1
    assert pf["traceEvents"][0]["args"]["component_id"] == "fc1"
    assert pf["traceEvents"][0]["args"]["source"] == "measured"


def test_round5_audit_regressions_and_boundary_reconstruction_gradients() -> None:
    import json

    from bugscope import (
        TapRecorder,
        analyze_callable_math_and_schematic,
        analyze_frequency_spectrum,
        array_sha256,
        compare_boundary_tensors,
        inspect_reconstruction_boundary,
        probe_empirical_math_properties,
        sanitize_for_strict_json,
        strip_private_keys,
        summarize_boundary_flow,
        tap,
    )
    from bugscope.adapters import capture_pytorch_gradients

    rng = np.random.default_rng(505)

    # 1. Role 2 #1 & #2: Exact Parseval on odd T=3 real signal & exact 1.0 flatness on real Kronecker delta!
    x3 = np.array([1.2, -0.7, 2.5], dtype=np.float64)
    f3 = analyze_frequency_spectrum(x3, sample_rate=30.0)
    assert abs(f3["total_power"] - float(np.mean(x3 ** 2))) < 1e-12
    for T_d in (3, 4, 5, 8, 16, 64):
        delta = np.zeros(T_d, dtype=np.float64)
        delta[0] = 1.0
        fd_r = analyze_frequency_spectrum(delta, sample_rate=100.0)
        fd_c = analyze_frequency_spectrum(delta.astype(np.complex128), sample_rate=100.0)
        assert abs(fd_r["spectral_flatness"] - 1.0) < 1e-12
        assert abs(fd_c["spectral_flatness"] - 1.0) < 1e-12
        assert abs(fd_r["total_power"] - (1.0 / T_d)) < 1e-12

    # 2. Role 2 #3: Instantaneous frequency scale-invariant & Nyquist wrap-around safe!
    t = np.arange(64, dtype=np.float64) / 100.0
    z_tiny = 1e-7 * np.exp(1j * 2.0 * np.pi * 25.0 * t)
    assert abs(analyze_frequency_spectrum(z_tiny, sample_rate=100.0)["complex_iq"]["inst_freq_mean"] - 25.0) < 1e-6
    z_nyq = np.exp(1j * np.pi * np.arange(64, dtype=np.float64))
    assert abs(abs(analyze_frequency_spectrum(z_nyq, sample_rate=100.0)["complex_iq"]["inst_freq_mean"]) - 50.0) < 1e-6
    z_near = np.exp(1j * (2.0 * np.pi * 49.0 * t + 0.02 * rng.normal(size=64)))
    f_near = analyze_frequency_spectrum(z_near, sample_rate=100.0)["complex_iq"]
    assert 48.0 < f_near["inst_freq_mean"] < 50.0 and f_near["inst_freq_std"] < 3.0

    # 3. Role 2 #4: C=2 negative-selective unit [0.0, -1.0] picks class 1 with sign -1!
    class _C2Net:
        name = "C2Net"
        def get_units(self): return []
        def state_checksum(self): return "c2"
        def trace_packet(self, signal, *, include_full_scan=True): raise NotImplementedError
        def scan_batch(self, signals, *, include_stages=False):
            return {"unit_activations": signals, "neuron_activations": signals}

    y2 = np.array([0, 0, 1, 1])
    X2 = np.array([
        [0.0, 0.0, -1.0, 1.0],
        [0.0, 0.0, -1.0, 1.0],
        [1.0, -1.0, 1.0, -1.0],
        [1.0, -1.0, 1.0, -1.0],
    ])
    sel2 = analyze_receptive_fields_and_selectivity(_C2Net(), X2, y2, keep_arrays=True)
    assert list(sel2["_arrays"]["neurons"]["preferred_class"]) == [1, 1, 1, 0]
    assert list(sel2["_arrays"]["neurons"]["preferred_sign"]) == [1, -1, 1, 1]

    # 4. Role 2 #5: Layer 3 distinction_verdict on empty->born->collapsed MUST report DEGRADED + DISTINCTION_LOSS!
    y_c = np.repeat(np.arange(3), 6)
    X_born = np.eye(3)[y_c]
    X_coll = np.ones((len(y_c), 3))
    snaps_d = [
        LearningSnapshot(step=0, label="empty", parameter_groups={}, eval_representations={"a": {"X": np.zeros((len(y_c), 0)), "y": y_c}}),
        LearningSnapshot(step=1, label="born", parameter_groups={}, eval_representations={"a": {"X": X_born, "y": y_c}}),
        LearningSnapshot(step=2, label="collapsed", parameter_groups={}, eval_representations={"a": {"X": X_coll, "y": y_c}}),
    ]
    l3_d = inspect_learning_trajectory(snaps_d)
    assert l3_d["distinction_verdict"]["a"]["status"] == "DEGRADED"
    assert any("DISTINCTION_LOSS:a" in fl for fl in l3_d["structural_flags"])

    # 5. Role 2 #6, #7, #8 & Role 3 #1, #6: mutating input caught, float16 actual_eps, nested loops,
    #    eps=0.0, empty dict / string / variable-shape outputs, keyword tap(name=...)!
    def _mutator(x: np.ndarray) -> np.ndarray:
        x[0] = 999.0
        return x * 2.0

    assert probe_empirical_math_properties(_mutator, np.array([1.0, 2.0]))["read_only_ok"] is False

    p_f16 = probe_empirical_math_properties(lambda v: 3.0 * v.astype(np.float64), np.full(16, 10.0, dtype=np.float16))
    assert abs(p_f16["local_perturbation_gain"] - 3.0) < 1e-12
    assert abs(p_f16["local_relative_sensitivity"] - 1.0) < 1e-12
    p_f16_q = probe_empirical_math_properties(lambda v: 3.0 * v, np.full(16, 10.0, dtype=np.float16), perturbation_rel_eps=2e-2)
    assert abs(p_f16_q["local_perturbation_gain"] - 3.0) < 5e-2

    p_eps0 = probe_empirical_math_properties(lambda v: 2.0 * v, np.array([1.0, 2.0]), perturbation_rel_eps=0.0)
    assert np.isnan(p_eps0["local_perturbation_gain"]) and np.isnan(p_eps0["local_relative_sensitivity"])

    assert probe_empirical_math_properties(lambda v: {}, np.array([1.0, 2.0]))["output_is_numeric"] is False
    assert probe_empirical_math_properties(lambda v: ["a", "b"], np.array([1.0, 2.0]))["output_is_numeric"] is False
    p_var = probe_empirical_math_properties(lambda v: np.ones(2 if float(np.sum(v)) > 0 else 3), np.array([1.0, 1.0]), sample_input_b=np.array([-5.0, -5.0]))
    assert p_var["output_shape_consistent"] is False

    def _nested_fn(x: np.ndarray) -> np.ndarray:
        out = x.copy()
        for i in range(2):
            for j in range(2):
                if i == j:
                    if i == 0:
                        out = out + 1.0
        tap(name="kw_tap", value=out)
        return out

    ast_n = analyze_callable_math_and_schematic(_nested_fn)
    assert ast_n["iterative_loops"] == 2 and ast_n["conditional_branches"] == 2
    assert ast_n["discovered_taps"] == ["kw_tap"]

    # 6. Role 3 #3, #4, #5: conjugate PyTorch views, strict JSON allow_nan=False, object ndarray hash/strip,
    #    PyTorchNetworkAdapter 0-D stage & integer input!
    z_conj = torch.conj(torch.randn(2, 3, dtype=torch.complex64))
    with TapRecorder() as rec_cj:
        tap("conj.view", z_conj)
        tap("nan.arr", np.array([1.0, np.nan, np.inf]))
        tap("str.arr", np.array(["x", "y"]))
    assert rec_cj.latest("conj.view").is_complex is True
    assert rec_cj.latest("nan.arr").nan_count == 1 and rec_cj.latest("nan.arr").inf_count == 1
    assert json.loads(json.dumps(rec_cj.summary(), allow_nan=False))["num_records"] == 3
    assert len(json.loads(json.dumps(rec_cj.to_perfetto_events(), allow_nan=False))["traceEvents"]) == 3

    class _ConjBufMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("z", torch.conj(torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64)))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.z

    ad_cj = PyTorchEncoderAdapter(_ConjBufMod(), name="ConjBuf", input_spec={"domain": "vector", "shape": (2,)}, dtype=torch.complex64)
    assert ad_cj.trace_batch(np.array([[1.0 + 0j, 1.0 + 0j]], dtype=np.complex64)).read_only_ok is True

    # Non-truncated object-array hashing & recursive strip_private_keys
    a_big = np.zeros(5000, dtype=np.float64)
    a_big[2500] = 1.0
    b_big = np.zeros(5000, dtype=np.float64)
    b_big[2500] = 2.0
    assert array_sha256(np.array([a_big], dtype=object)) != array_sha256(np.array([b_big], dtype=object))
    obj_clean = strip_private_keys({"arr": np.array([{"_priv": 1, "v": np.int64(7)}], dtype=object)})
    assert json.loads(json.dumps(obj_clean, allow_nan=False)) == {"arr": [{"v": 7}]}
    assert json.loads(json.dumps(sanitize_for_strict_json({"nan": float("nan"), "inf": float("inf")}), allow_nan=False)) == {"nan": None, "inf": None}

    # PyTorchNetworkAdapter 0-D stage & integer input (without custom input_prep!)
    class _ZeroDimStageNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(8, 4)
            self.fc = nn.Linear(4, 3)
            self.scalar_out = nn.Identity()
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.emb(x).mean(dim=1)
            y = self.fc(h)
            _ = self.scalar_out(y.sum())  # 0-D scalar stage!
            return y

    ad_zd = PyTorchNetworkAdapter(_ZeroDimStageNet(), name="ZDInt", unit_layer="emb", neuron_layer="fc")
    tr_zd = ad_zd.trace_packet(np.array([1, 2, 3], dtype=np.int64))
    assert tr_zd.read_only_ok is True and tr_zd.stage_arrays["scalar_out"].ndim == 0

    # 7. Boundary flow comparison (attenuation vs pure phase rotation, near-zero guard, selective tensor retention),
    #    separate reconstruction probe, and opt-in PyTorch gradient capture!
    z_in = np.exp(1j * np.linspace(-np.pi, np.pi, 32, endpoint=False))
    z_rot = z_in * np.exp(1j * (np.pi / 2.0))  # pure 90-deg rotation (zero attenuation!)
    cmp_rot = compare_boundary_tensors(z_in, z_rot)
    assert abs(cmp_rot["power_ratio"] - 1.0) < 1e-9
    assert abs(cmp_rot["rel_l2_change"] - np.sqrt(2.0)) < 1e-9
    assert abs(cmp_rot["complex_phase_change"]["circular_mean_shift_rad"] - (np.pi / 2.0)) < 1e-9
    cmp_nz = compare_boundary_tensors(np.zeros(8), np.ones(8))
    assert cmp_nz["near_zero_input"] is True and cmp_nz["rel_l2_change"] is None

    with TapRecorder(store_value_patterns=["blk.out"]) as rec_sel:
        tap("blk.in", z_in, axis_labels=("time",))
        tap("blk.out", z_rot, axis_labels=("time",))
    assert rec_sel.latest("blk.in").value is None and rec_sel.latest("blk.out").value is not None
    assert rec_sel.latest("blk.in").axis_labels == ("time",)
    flow = summarize_boundary_flow(rec_sel.records)
    assert len(flow) == 1 and abs(flow[0]["comparison"]["power_ratio"] - 1.0) < 1e-9

    # Reconstruction quality (separate from internal flow): wrap-around-safe phase error at ±pi!
    z_ref = np.exp(1j * np.array([np.pi - 0.05, -np.pi + 0.05, 0.2, -0.3]))
    z_rec = z_ref * np.exp(1j * 0.10)  # +0.10 rad shift crossing ±pi branch cut!
    recon = inspect_reconstruction_boundary(z_ref, z_rec)
    assert abs(recon["complex_phase_error"]["circular_mean_error_rad"] - 0.10) < 1e-9
    assert abs(recon["complex_phase_error"]["mean_abs_error_rad"] - 0.10) < 1e-9
    assert recon["mag_rel_l2_error"] < 1e-12 and recon["nmse"] > 0.0

    # Opt-in PyTorch gradient capture restores existing .grad & preserves state_checksum,
    # works on nn.ReLU(inplace=True), and works inside torch.no_grad()!
    grad_net = nn.Sequential(nn.Linear(6, 5), nn.ReLU(inplace=True), nn.Linear(5, 3))
    grad_net[0].weight.grad = torch.full_like(grad_net[0].weight, 7.0)
    with torch.no_grad():
        with TapRecorder() as rec_g:
            g_rep = capture_pytorch_gradients(grad_net, rng.normal(size=(4, 6)).astype(np.float32), name="GradMLP")
    assert g_rep["read_only_ok"] is True
    assert float(torch.max(torch.abs(grad_net[0].weight.grad - 7.0))) == 0.0
    assert g_rep["param_grads"]["0.weight"]["rms"] > 0.0
    assert any(n.startswith("grad.GradMLP.") for n in rec_g.names())
    assert json.loads(json.dumps(g_rep, allow_nan=False))["read_only_ok"] is True

    # 8. R5 audit regressions: unified near-zero guards, scale-invariant iq_corr, cycle-safe hashing/stripping,
    #    structured np.void object hashing, non-numeric boundary comparison, and NaN input guard!
    cmp_tiny = compare_boundary_tensors(np.full(10000, 5e-13), np.ones(10000), near_zero_eps=1e-12)
    assert cmp_tiny["near_zero_input"] is True and cmp_tiny["power_ratio"] is None and cmp_tiny["rel_l2_change"] is None
    cmp_str = compare_boundary_tensors(np.array(["a", "b"]), np.array(["c", "d"]))
    assert cmp_str["finite_ok"] is False and cmp_str["rel_l2_change"] is None
    with TapRecorder() as rec_str:
        tap("s1", np.array(["a", "b"]))
        tap("s2", np.array(["c", "d"]))
    assert len(rec_str.boundary_flow()) == 1 and rec_str.boundary_flow()[0]["comparison"]["finite_ok"] is False

    rec_tiny = inspect_reconstruction_boundary(np.full(10000, 5e-16), np.ones(10000))
    assert rec_tiny["nmse"] is None and rec_tiny["mag_rel_l2_error"] is None

    z_small_iq = 1e-13 * (np.cos(2.0 * np.pi * 5.0 * np.arange(64) / 64.0) * (1.0 + 1j))
    assert abs(analyze_frequency_spectrum(z_small_iq, sample_rate=64.0)["complex_iq"]["iq_corr"] - 1.0) < 1e-9

    # Cycle-safe array_sha256 & strip_private_keys + structured np.void object array collision resistance
    cyc_list: list = []
    cyc_list.append(cyc_list)
    cyc_arr = np.empty(1, dtype=object)
    cyc_arr[0] = cyc_list
    assert len(array_sha256(cyc_arr)) == 64
    cyc_self = np.empty(1, dtype=object)
    cyc_self[0] = cyc_self
    assert len(array_sha256(cyc_self)) == 64
    cyc_dict: dict = {"ok": 1}
    cyc_dict["self"] = cyc_dict
    assert strip_private_keys(cyc_dict)["self"] == "<cycle>"

    dt_obj = np.dtype([("x", "O"), ("y", "i4")])
    assert array_sha256(np.array([(a_big, 1)], dtype=dt_obj)) != array_sha256(np.array([(b_big, 1)], dtype=dt_obj))

    # NaN input skips continuous empirical probes cleanly
    p_nan_in = probe_empirical_math_properties(lambda x: np.ones(4), np.array([np.nan, 1.0, 2.0]))
    assert p_nan_in["continuous_probes_status"] == "skipped_discrete_or_nonfinite_input"

    # 9. R6 audit regressions: np.void cycle guard, bytes/S/V/0d-struct strict JSON, PyTorch view tensors in
    #    compare_boundary_tensors, unit-phasor scale-invariant phase coherence at 1e-16, all-frozen/no_grad
    #    gradient capture, and float16/non-numeric/shape-mismatched empirical probes!
    from bugscope.contracts import canonical_config_digest

    v_cyc = np.empty(1, dtype=[("x", object), ("y", "f8")])[0]
    v_cyc["x"] = v_cyc
    v_cyc["y"] = 3.14
    arr_v_cyc = np.empty(1, dtype=object)
    arr_v_cyc[0] = v_cyc
    assert len(array_sha256(arr_v_cyc)) == 64
    assert strip_private_keys(v_cyc)["x"] == "<cycle>"

    s0d_nan = np.array((1.0, np.nan), dtype=[("a", "f8"), ("b", "f8")])
    san_bytes = sanitize_for_strict_json({
        "b": np.bytes_(b"hi"),
        "raw": b"\xff\xfe",
        "s_arr": np.array([b"ab", b"cd"], dtype="S2"),
        "v_arr": np.array(b"\x01\x02", dtype="V2"),
        "s0d": s0d_nan,
    })
    assert json.loads(json.dumps(san_bytes, allow_nan=False))["s0d"] == [1.0, None]
    assert len(canonical_config_digest(s0d_nan)) == 64

    # Direct compare_boundary_tensors on PyTorch conj/neg_view/bfloat16/requires_grad tensors + 1e-16 phasors
    t_cj = torch.tensor([1.0 + 2.0j, 3.0 - 4.0j], dtype=torch.complex64).conj()
    t_nv = torch._neg_view(torch.tensor([1.0, -2.0], dtype=torch.float32))
    t_bf = torch.tensor([1.0, 2.0], dtype=torch.bfloat16)
    t_rg = torch.tensor([1.0, 2.0], dtype=torch.float32, requires_grad=True)
    for t_view in (t_cj, t_nv, t_bf, t_rg):
        assert compare_boundary_tensors(t_view, t_view)["rel_l2_change"] == 0.0

    xa_tiny = np.array([1e-16 * np.exp(1j * 0.5), 1e-16 * np.exp(1j * 1.0)])
    xb_tiny = xa_tiny * np.exp(1j * 0.1)
    c_tiny_ph = compare_boundary_tensors(xa_tiny, xb_tiny, near_zero_eps=1e-18)["complex_phase_change"]
    assert abs(c_tiny_ph["phase_shift_coherence_R"] - 1.0) < 1e-12
    assert abs(c_tiny_ph["circular_mean_shift_rad"] - 0.1) < 1e-12

    # capture_pytorch_gradients on all-frozen discrete Embedding & detached no_grad forward
    m_frozen_emb = nn.Sequential(nn.Embedding(10, 4), nn.Linear(4, 2))
    for p in m_frozen_emb.parameters():
        p.requires_grad_(False)
    g_fe = capture_pytorch_gradients(m_frozen_emb, np.array([[1, 2]], dtype=np.int64))
    assert g_fe["has_grad"] is False and g_fe["read_only_ok"] is True
    assert json.loads(json.dumps(g_fe, allow_nan=False))["has_grad"] is False

    class _DetachedMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(4, 2)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return self.lin(x)

    g_det = capture_pytorch_gradients(_DetachedMod(), np.ones((1, 4), dtype=np.float32))
    assert g_det["has_grad"] is False and g_det["read_only_ok"] is True

    # analyzer.py: non-numeric & mismatched sample_input_b, float16 identity, float16 overflow
    p_nonnum_b = probe_empirical_math_properties(lambda x: x, np.array([1.0, 2.0]), sample_input_b=np.array(["a", "b"]))
    assert p_nonnum_b["continuous_probes_status"] == "skipped_discrete_or_nonfinite_input"
    with pytest.raises(ValueError, match="shape"):
        probe_empirical_math_properties(lambda x: x, np.array([1.0, 2.0]), sample_input_b=np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="complex"):
        probe_empirical_math_properties(lambda x: x, np.array([1.0, 2.0]), sample_input_b=np.array([1.0 + 1j, 2.0]))

    p_f16 = probe_empirical_math_properties(lambda x: x, np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16))
    assert p_f16["is_empirically_affine"] is True and abs(p_f16["local_perturbation_gain"] - 1.0) < 1e-6

    p_f16_ov = probe_empirical_math_properties(
        lambda x: np.where(np.isfinite(x), x, 0.0),
        np.array([65504.0, 65504.0], dtype=np.float16),
    )
    assert p_f16_ov["output_all_finite"] is True
    assert abs(p_f16_ov["local_perturbation_gain"] - 1.0) < 1e-6
    p_f16_huge_eps = probe_empirical_math_properties(
        lambda x: np.where(np.isfinite(x), x, 0.0),
        np.array([65504.0, 65504.0], dtype=np.float16),
        perturbation_rel_eps=10.0,
    )
    assert p_f16_huge_eps["output_all_finite"] is True
    assert np.isnan(p_f16_huge_eps["actual_perturbation_eps"]) and np.isnan(p_f16_huge_eps["local_perturbation_gain"])

    # 10. R7 audit regressions: 0-D vs 1-D array_sha256 & list vs tuple tags, collision-free canonical_config_digest,
    #     peak-scaled extreme-magnitude norms/cos_sim/phase/near_zero_eps in taps.py, extreme-magnitude & mixed-precision
    #     empirical probes in analyzer.py, and nested/mixed-tuple + inplace-first-layer gradient capture in pytorch.py!
    from dataclasses import dataclass as _dc

    assert array_sha256(np.array(5.0)) != array_sha256(np.array([5.0]))
    arr_strided = np.arange(12, dtype=np.float64).reshape(3, 4)[:, ::2]
    assert array_sha256(arr_strided) == array_sha256(arr_strided.copy(order="C"))
    o_0d = np.empty(1, dtype=object)
    o_0d[0] = np.array(5.0)
    o_1d = np.empty(1, dtype=object)
    o_1d[0] = np.array([5.0])
    assert array_sha256(o_0d) != array_sha256(o_1d)
    o_list = np.empty(1, dtype=object)
    o_list[0] = [1, 2]
    o_tup = np.empty(1, dtype=object)
    o_tup[0] = (1, 2)
    assert array_sha256(o_list) != array_sha256(o_tup)

    # Collision-free canonical_config_digest
    assert canonical_config_digest({"x": float("nan")}) != canonical_config_digest({"x": "__NaN__"})
    assert canonical_config_digest({"x": 1.0 + 2.0j}) != canonical_config_digest({"x": {"real": 1.0, "imag": 2.0}})
    assert canonical_config_digest({"x": b"abc"}) != canonical_config_digest({"x": "abc"})
    assert canonical_config_digest({"_alpha": 0.1, "beta": 1.0}) != canonical_config_digest({"_alpha": 0.9, "beta": 1.0})
    assert canonical_config_digest({1: "a", "1": "b"}) != canonical_config_digest({"1": "b"})

    @_dc
    class _CfgWithArr:
        w: np.ndarray

    arr_big1 = np.zeros(2000, dtype=np.float64)
    arr_big2 = np.zeros(2000, dtype=np.float64)
    arr_big2[1000] = 999999.0
    assert canonical_config_digest(_CfgWithArr(arr_big1)) != canonical_config_digest(_CfgWithArr(arr_big2))

    # taps.py extreme magnitudes (1e160, 1e200, 1e-200) & caller near_zero_eps=1e-20
    cmp_orth_big = compare_boundary_tensors(np.array([1e160, 1e160]), np.array([1e160, -1e160]))
    assert abs(cmp_orth_big["cos_sim"]) < 1e-12 and abs(cmp_orth_big["abs_cos_sim"]) < 1e-12
    assert abs(cmp_orth_big["rms_in"] - 1e160) / 1e160 < 1e-12

    cmp_big_scale = compare_boundary_tensors(np.array([1e200, 1e200]), np.array([2e200, 2e200]))
    assert abs(cmp_big_scale["power_ratio"] - 4.0) < 1e-12
    assert abs(cmp_big_scale["rel_l2_change"] - 1.0) < 1e-12
    assert abs(cmp_big_scale["cos_sim"] - 1.0) < 1e-12

    cmp_big_rot = compare_boundary_tensors(
        np.array([1e200 + 0j, 0 + 1e200j]),
        np.array([0 + 1e200j, -1e200 + 0j]),
    )
    assert cmp_big_rot["complex_phase_change"]["valid_entry_count"] == 2
    assert abs(cmp_big_rot["complex_phase_change"]["circular_mean_shift_rad"] - (np.pi / 2.0)) < 1e-12

    cmp_sub = compare_boundary_tensors(
        np.array([1e-16, 2e-16]), np.array([2e-16, 4e-16]), near_zero_eps=1e-20
    )
    assert cmp_sub["near_zero_input"] is False
    assert abs(cmp_sub["power_ratio"] - 4.0) < 1e-12 and abs(cmp_sub["rel_l2_change"] - 1.0) < 1e-12

    # analyzer.py extreme magnitudes, DBL_MAX output homogeneity, and mixed-precision float64 -> float16 affine
    p_big = probe_empirical_math_properties(lambda z: 2.0 * z, np.array([1e160, -2e160, 3e160], dtype=np.float64))
    assert p_big["is_empirically_affine"] is True and p_big["is_empirically_homogeneous"] is True
    assert abs(p_big["local_perturbation_gain"] - 2.0) < 1e-6

    p_dbl = probe_empirical_math_properties(
        lambda z: (z / max(float(np.linalg.norm(z)), 1e-12)) * 1e308,
        np.array([1.0, 0.0], dtype=np.float64),
    )
    assert abs(p_dbl["scale_homogeneity_residual"] - 0.5) < 1e-9
    assert p_dbl["is_empirically_homogeneous"] is False

    p_mixed = probe_empirical_math_properties(
        lambda z: (2.5 * z + 1.0).astype(np.float16),
        np.array([1.0, -2.0, 3.0, -4.0], dtype=np.float64),
    )
    assert p_mixed["is_empirically_affine"] is True

    # pytorch.py: inplace first layer, nested tuple output, mixed non-grad/bool + grad tuple output
    m_inplace_first = nn.Sequential(nn.ReLU(inplace=True), nn.Linear(4, 2))
    g_ipf = capture_pytorch_gradients(m_inplace_first, np.ones((2, 4), dtype=np.float32))
    assert g_ipf["has_grad"] is True and g_ipf["read_only_ok"] is True
    assert g_ipf["input_grad"] is not None

    class _NestedMixedLayer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 2)
        def forward(self, x: torch.Tensor):
            y = self.fc(x)
            return (torch.zeros(x.shape[0], dtype=torch.long), (y, y > 0))

    m_nm = nn.Sequential(_NestedMixedLayer())
    x_nm = np.ones((2, 4), dtype=np.float32)
    with torch.no_grad():
        y_expected = m_nm[0].fc(torch.as_tensor(x_nm))
        expected_loss = float((y_expected ** 2).sum().item())
    g_nm = capture_pytorch_gradients(m_nm, x_nm, layer_names=["0"])
    assert g_nm["has_grad"] is True and g_nm["read_only_ok"] is True
    assert "0" in g_nm["layer_grads"]
    assert abs(g_nm["loss_value"] - expected_loss) < 1e-5

    # 11. R8 audit regressions: huge/subnormal boundary tensors (1e308, 1.5e308+1.5e308j, 1e-320), wide-dynamic-range
    #     diff, float16 L2, scale-free analyzer residuals, bfloat16 output_dtype, float16 nonlinearities,
    #     bool PyTorch inputs, 0-D weight get_units, int8(-128)/complex64/1e308 reductions, aliased outputs,
    #     set/dataclass strict JSON & hashing, delimiter collision resistance, and NaN-key dict ordering!
    import warnings

    from bugscope.taps import _safe_diff_l2_norm, _safe_l2_and_rms

    # taps.py: 1e308 L2 overflow is NOT near_zero_input
    x_huge = np.array([1e308, 1e308, 1e308, 1e308], dtype=np.float64)
    c_huge = compare_boundary_tensors(x_huge, -x_huge)
    assert c_huge["near_zero_input"] is False
    assert abs(c_huge["power_ratio"] - 1.0) < 1e-12
    assert abs(c_huge["rel_l2_change"] - 2.0) < 1e-12
    assert abs(c_huge["cos_sim"] - (-1.0)) < 1e-12
    assert abs(c_huge["abs_cos_sim"] - 1.0) < 1e-12

    xc_huge = np.array([1.5e308 + 1.5e308j, 1.5e308 - 1.5e308j], dtype=np.complex128)
    yc_huge = np.array([1.5e308 - 1.5e308j, -1.5e308 - 1.5e308j], dtype=np.complex128)
    c_chuge = compare_boundary_tensors(xc_huge, yc_huge)
    assert c_chuge["near_zero_input"] is False
    assert abs(c_chuge["power_ratio"] - 1.0) < 1e-12
    assert c_chuge["complex_phase_change"]["valid_entry_count"] == 2
    assert abs(c_chuge["complex_phase_change"]["circular_mean_shift_rad"] - (-np.pi / 2.0)) < 1e-12

    # taps.py: subnormal complex 1e-320 with zero RuntimeWarnings
    with warnings.catch_warnings(record=True) as w_sub:
        warnings.simplefilter("always", RuntimeWarning)
        c_subn = compare_boundary_tensors(
            np.array([1e-320 + 1e-320j], dtype=np.complex128),
            np.array([1e-320 - 1e-320j], dtype=np.complex128),
            near_zero_eps=0.0,
        )
    assert len(w_sub) == 0
    assert abs(c_subn["cos_sim"]) < 1e-12
    assert abs(c_subn["complex_phase_change"]["circular_mean_shift_rad"] - (-np.pi / 2.0)) < 1e-12
    assert abs(c_subn["complex_phase_change"]["phase_shift_coherence_R"] - 1.0) < 1e-12

    # taps.py: wide dynamic range diff & large float16 array L2
    assert abs(_safe_diff_l2_norm(np.array([1e200, 1e-200]), np.array([1e200, 2e-200])) - 1e-200) < 1e-212
    l2_f16, rms_f16, _ = _safe_l2_and_rms(np.ones(100000, dtype=np.float16))
    assert abs(l2_f16 - np.sqrt(100000.0)) < 1e-9 and abs(rms_f16 - 1.0) < 1e-12

    # analyzer.py: scale-free small-output nonlinearities, bfloat16 linear, 1e308 scalar, float16 nonlinearities, zero warnings
    p_sq_small = probe_empirical_math_properties(lambda z: z * z, np.array([1e-10, 2e-10]))
    assert p_sq_small["is_empirically_homogeneous"] is False and p_sq_small["is_empirically_scale_invariant"] is False
    p_sin_small = probe_empirical_math_properties(lambda z: 1e-18 * np.sin(z), np.array([1.0, 2.0, 3.0]))
    assert p_sin_small["is_empirically_affine"] is False and p_sin_small["is_empirically_homogeneous"] is False

    p_bf16 = probe_empirical_math_properties(
        lambda z: torch.as_tensor(z, dtype=torch.bfloat16) * 3.0,
        np.array([1.0, -2.0, 3.0, -0.5]),
    )
    assert p_bf16["output_dtype"] == "bfloat16" and p_bf16["is_empirically_affine"] is True

    for s_id in range(10):
        p_1e308 = probe_empirical_math_properties(lambda z: z, np.array([1e308]), seed=s_id)
        assert p_1e308["is_empirically_affine"] is True

    x_f16_nl = np.array([1.0, -2.0, 3.0, -0.5], dtype=np.float16)
    assert probe_empirical_math_properties(lambda z: (z * z).astype(np.float16), x_f16_nl)["is_empirically_affine"] is False
    assert probe_empirical_math_properties(lambda z: np.abs(z).astype(np.float16), x_f16_nl)["is_empirically_affine"] is False
    assert probe_empirical_math_properties(lambda z: np.array([np.nan, np.nan]), np.array([1.0, 2.0]))["continuous_probes_status"] == "skipped_nonfinite_output"

    flip_cnt = [0]
    def _flip_huge(z: np.ndarray) -> np.ndarray:
        flip_cnt[0] += 1
        return np.array([1e308 if flip_cnt[0] % 2 else -1e308])
    with warnings.catch_warnings(record=True) as w_det:
        warnings.simplefilter("always", RuntimeWarning)
        p_flip = probe_empirical_math_properties(_flip_huge, np.array([1.0]))
    assert len(w_det) == 0 and p_flip["is_deterministic"] is False

    # pytorch.py: bool mask input, 0-D scalar weight get_units, int8(-128)/complex64/1e308 reductions, aliased output, complex loss_fn
    class _BoolMaskMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4))
        def forward(self, mask: torch.Tensor) -> torch.Tensor:
            return torch.where(mask, self.w, -self.w)

    mask_in = np.array([True, False, True, False], dtype=bool)
    g_bm = capture_pytorch_gradients(_BoolMaskMod(), mask_in)
    assert g_bm["has_grad"] is True and g_bm["input_grad"] is None and g_bm["read_only_ok"] is True
    assert PyTorchEncoderAdapter(_BoolMaskMod(), name="BM", input_spec={"domain": "vector", "shape": (4,)}).trace_batch(mask_in).read_only_ok is True

    class _ScalarWMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.tensor(2.0))
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x * self.weight
    class _WrapSW(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.s = _ScalarWMod()
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.s(x)
    assert len(PyTorchNetworkAdapter(_WrapSW(), name="SW", unit_layer="s", neuron_layer="s").get_units()) == 1

    pv_i8, _, pu_i8 = PyTorchNetworkAdapter._reduce_unit_activation(np.array([[[-128, 10]]], dtype=np.int8))
    assert float(pv_i8[0, 0]) == 128.0 and int(pu_i8[0, 0]) == 0
    pv_c64, _, _ = PyTorchNetworkAdapter._reduce_unit_activation(np.array([[[3e38 + 3e38j, 1.0 + 0j]]], dtype=np.complex64))
    assert np.isfinite(pv_c64[0, 0]) and abs(float(pv_c64[0, 0]) - 3e38 * np.sqrt(2.0)) / (3e38 * np.sqrt(2.0)) < 1e-5
    nr_huge = PyTorchNetworkAdapter._reduce_neuron_activation(np.array([[[1e308, 1e308, 1e308]]], dtype=np.float64))
    assert np.isfinite(nr_huge[0, 0]) and abs(float(nr_huge[0, 0]) - 1e308) / 1e308 < 1e-12

    class _AliasedOutMod(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 2)
        def forward(self, x: torch.Tensor):
            y = self.fc(x)
            return (y, {"alias": y})

    m_al = _AliasedOutMod()
    with torch.no_grad():
        y_al = m_al.fc(torch.ones((2, 4)))
        exp_al_loss = float((y_al ** 2).sum().item())
    g_al = capture_pytorch_gradients(m_al, np.ones((2, 4), dtype=np.float32))
    assert abs(g_al["loss_value"] - exp_al_loss) < 1e-5
    g_closs = capture_pytorch_gradients(nn.Identity(), np.ones((1, 2), dtype=np.float32), loss_fn=lambda o: torch.tensor(1.0 + 2.0j))
    assert g_closs["has_grad"] is False and g_closs["loss_value"] == {"real": 1.0, "imag": 2.0}

    # contracts.py: set/dataclass in strict JSON & object arrays, delimiter collision resistance, NaN-key dict order invariance
    with TapRecorder() as rec_set:
        tap("t_set", np.array([1.0]), metadata={"tags": {"b", "a"}, "cfg": _CfgWithArr(np.array([1.0]))})
    assert json.loads(json.dumps(rec_set.summary(), allow_nan=False))["records"][0]["metadata"]["tags"] == ["a", "b"]

    oa1 = np.empty(1, dtype=object)
    oa1[0] = _CfgWithArr(arr_big1)
    oa2 = np.empty(1, dtype=object)
    oa2[0] = _CfgWithArr(arr_big2)
    assert array_sha256(oa1) != array_sha256(oa2)
    assert canonical_config_digest(oa1) != canonical_config_digest(oa2)

    class _RawRepr:
        def __init__(self, s: str) -> None: self.s = s
        def __repr__(self) -> str: return self.s
    od1 = np.empty(2, dtype=object)
    od1[0], od1[1] = _RawRepr("a;_RawRepr:b"), _RawRepr("c")
    od2 = np.empty(2, dtype=object)
    od2[0], od2[1] = _RawRepr("a"), _RawRepr("b;_RawRepr:c")
    assert array_sha256(od1) != array_sha256(od2)

    n1, n2 = float("nan"), float("nan")
    assert canonical_config_digest({n1: "first", n2: "second"}) == canonical_config_digest({n2: "second", n1: "first"})

    # 12. R9 audit regressions: non-finite/non-numeric near_zero_input=None & power_ratio=None, _safe_rel_diff_norm
    #     denom_floor scaling, _scale_array float16 upcast, analyzer finfo.max x2_scale & boundary x_pert & peak-scaled
    #     rel_sens & 2D nested lists & AST MatMult/AnnAssign, pytorch subnormal neuron mean & np.complex128 loss_fn!
    from bugscope.analyzer import _to_flat_numeric
    from bugscope.taps import _safe_rel_diff_norm, _scale_array

    for bad_in in (np.array([np.inf]), np.array([-np.inf]), np.array([np.nan]), np.array([np.inf + 0j]), np.array(["a", "b"])):
        c_bad = compare_boundary_tensors(bad_in, np.array([1.0]))
        assert c_bad["near_zero_input"] is None and c_bad["power_ratio"] is None
    assert compare_boundary_tensors(np.array([1.0, np.nan]), np.array([2.0, 2.0]))["power_ratio"] is None
    assert compare_boundary_tensors(np.array([1.0, 2.0]), np.array([]))["power_ratio"] is None
    assert abs(_safe_rel_diff_norm(np.array([1e-320]), np.array([2e-320]), denom_floor=1.0) - 1e-320) < 1e-323
    assert abs(_safe_rel_diff_norm(np.array([1e-200]), np.array([2e-200]), denom_floor=1e110) - 1e-310) / 1e-310 < 1e-12
    with warnings.catch_warnings(record=True) as w_sc16:
        warnings.simplefilter("always", RuntimeWarning)
        sc16 = _scale_array(np.array([1.0], dtype=np.float16), 1e-5)
    assert len(w_sc16) == 0 and np.isfinite(sc16[0]) and abs(float(sc16[0]) - 1e5) < 1e-6

    assert probe_empirical_math_properties(lambda x: x, np.full((4,), 50000.0, dtype=np.float16))["is_empirically_affine"] is True
    assert probe_empirical_math_properties(lambda x: x, np.full((4,), 2e38, dtype=np.float32))["is_empirically_affine"] is True
    for s_b in range(5):
        pb = probe_empirical_math_properties(lambda x: x, np.array([65504.0], dtype=np.float16), seed=s_b)
        assert abs(pb["local_perturbation_gain"] - 1.0) < 1e-6
    p_rs_huge = probe_empirical_math_properties(lambda x: x, np.full((4,), 1e308, dtype=np.float64))
    assert abs(p_rs_huge["local_perturbation_gain"] - 1.0) < 1e-9
    assert abs(p_rs_huge["local_relative_sensitivity"] - 1.0) < 1e-9
    p_rs_chuge = probe_empirical_math_properties(lambda x: x, np.array([1.5e308 + 1.5e308j]))
    assert abs(p_rs_chuge["local_relative_sensitivity"] - 1.0) < 1e-9

    fl_2d, shp_2d, _, _, num_2d = _to_flat_numeric([[1.0, 2.0], [3.0, 4.0]])
    assert num_2d is True and shp_2d == (2, 2) and fl_2d.tolist() == [1.0, 2.0, 3.0, 4.0]

    def _ast_matmul_ann(x: np.ndarray, W: np.ndarray) -> np.ndarray:
        x @= W
        for _ in range(1):
            y: np.ndarray = x
        return y
    ast_ma = analyze_callable_math_and_schematic(_ast_matmul_ann)
    assert "linear_algebra" in ast_ma["math_op_counts"]
    loop_nodes = [n for n in ast_ma["schematic"].nodes if n.op_kind == "control_loop"]
    assert loop_nodes and "y" in loop_nodes[0].metadata["writes"]

    nr_sub = PyTorchNetworkAdapter._reduce_neuron_activation(np.full((1, 1, 10000), 1e-320, dtype=np.float64))
    assert abs(float(nr_sub[0, 0]) - 1e-320) < 1e-323
    with warnings.catch_warnings(record=True) as w_cl:
        warnings.simplefilter("always")
        g_npc = capture_pytorch_gradients(nn.Identity(), np.ones((1, 2), dtype=np.float32), loss_fn=lambda o: np.complex128(1.0 + 2.0j))
    assert len(w_cl) == 0 and g_npc["loss_value"] == {"real": 1.0, "imag": 2.0}

    # 13. R10 audit regressions: float16 grad zero_frac, 3D complex128 |z|>DBL_MAX reductions, NaN-propagating
    #     norm helpers & empty non-numeric stats, peak-scaled local_gain & deep-subnormal 5e-324 affine/hom,
    #     and AugAssign reads inside loops/branches!
    from bugscope.taps import _component_peak, _compute_signal_level_stats

    m16 = nn.Linear(4, 2, bias=False).half()
    with torch.no_grad():
        m16.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]], dtype=torch.float16))
    g16 = capture_pytorch_gradients(m16, np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float16), dtype=torch.float16)
    assert abs(g16["param_grads"]["weight"]["zero_frac"] - 0.875) < 1e-12
    assert abs(g16["input_grad"]["zero_frac"] - 0.75) < 1e-12

    nr_c_huge = PyTorchNetworkAdapter._reduce_neuron_activation(
        np.array([[[1.5e308 + 1.5e308j, 0.0, 0.0, 0.0]]], dtype=np.complex128)
    )
    assert np.isfinite(nr_c_huge[0, 0]) and abs(float(nr_c_huge[0, 0]) - (1.5e308 / 4.0) * np.sqrt(2.0)) / 5.3e307 < 1e-12
    _, _, upk_c_huge = PyTorchNetworkAdapter._reduce_unit_activation(
        np.array([[[1.5e308 + 1.5e308j, 1.7e308 + 1.5e308j]]], dtype=np.complex128)
    )
    assert int(upk_c_huge[0, 0]) == 1

    z_nan_im = np.array([complex(0.0, float("nan"))])
    assert np.isnan(_component_peak(z_nan_im))
    assert all(np.isnan(v) for v in _safe_l2_and_rms(z_nan_im))
    with warnings.catch_warnings(record=True) as w_inf:
        warnings.simplefilter("always", RuntimeWarning)
        assert _safe_l2_and_rms(np.array([1.0, np.inf])) == (float("inf"), float("inf"), float("inf"))
        assert _safe_diff_l2_norm(np.array([1.0, np.inf]), np.array([1.0, 2.0])) == float("inf")
        assert np.isnan(_safe_diff_l2_norm(np.zeros(2), np.array([0.0, np.nan])))
        assert np.isnan(_safe_rel_diff_norm(np.array([1.0, np.nan]), np.array([1.0, 2.0]), float("inf")))
        assert np.isnan(_safe_rel_diff_norm(np.array([np.inf, 1.0]), np.array([1.0, 1.0]), float("inf")))
    assert len(w_inf) == 0
    st_s_empty = _compute_signal_level_stats(np.array([], dtype=str))
    assert st_s_empty["rms"] is None and st_s_empty["finite_frac"] == 0.0

    def _flip_15e308(x: np.ndarray) -> np.ndarray:
        return np.where(x[0] == 1.5e308, np.full_like(x, 1.5e308), np.full_like(x, -1.5e308))
    p_lg_ov = probe_empirical_math_properties(_flip_15e308, np.array([1.5e308, 1.5e308], dtype=np.float64), seed=0)
    assert np.isfinite(p_lg_ov["local_perturbation_gain"]) and p_lg_ov["local_perturbation_gain"] > 1000.0

    min_sub = np.nextafter(0.0, 1.0)
    p_sub_const = probe_empirical_math_properties(lambda x: np.full_like(x, min_sub), np.array([1.0, 2.0]))
    assert p_sub_const["is_empirically_affine"] is True and p_sub_const["affine_midpoint_residual"] == 0.0
    assert abs(p_sub_const["scale_homogeneity_residual"] - 0.5) < 1e-12

    def _aug_only_in_loop(x: np.ndarray) -> np.ndarray:
        y = x * 2.0
        for _ in range(3):
            y += 1.0
        return y
    ast_aug = analyze_callable_math_and_schematic(_aug_only_in_loop)
    loop_ns = [n for n in ast_aug["schematic"].nodes if n.op_kind == "control_loop"]
    assert loop_ns and "y" in loop_ns[0].metadata["reads"]
    assert any(e.target == loop_ns[0].node_id for e in ast_aug["schematic"].edges)

    # 14. R11 audit regressions: subnormal rel_l2_change & near_zero_input, 1j*inf component-wise complex
    #     assembly in _scale_array & _extract_primary_tensor, fx.Node inside slice, and subnormal scalar/midpoint probes!
    from bugscope.adapters.pytorch import _extract_primary_tensor, analyze_pytorch_schematic

    c_sub_rel = compare_boundary_tensors(
        np.array([5e-324 + 0j]), np.array([0.0 + 5e-324j]), near_zero_eps=0.0
    )
    assert abs(c_sub_rel["rel_l2_change"] - np.sqrt(2.0)) < 1e-12
    c_sub_sparse = compare_boundary_tensors(
        np.array([5e-324, 0.0, 0.0, 0.0]), np.array([5e-324, 0.0, 0.0, 0.0]), near_zero_eps=0.0
    )
    assert c_sub_sparse["near_zero_input"] is False
    assert abs(c_sub_sparse["power_ratio"] - 1.0) < 1e-12 and c_sub_sparse["rel_l2_change"] == 0.0
    assert abs(c_sub_sparse["cos_sim"] - 1.0) < 1e-12

    with warnings.catch_warnings(record=True) as w_cj_inf:
        warnings.simplefilter("always", RuntimeWarning)
        sc_inf = _scale_array(np.array([complex(1.0, np.inf)], dtype=np.complex128), 2.0)
        z_pair_inf = _extract_primary_tensor(
            (torch.tensor([1.0, 2.0]), torch.tensor([float("inf"), 3.0])), allow_complex_pair=True
        )
    assert len(w_cj_inf) == 0
    assert sc_inf[0].real == 0.5 and np.isinf(sc_inf[0].imag)
    assert z_pair_inf[0].real == 1.0 and np.isinf(z_pair_inf[0].imag)

    class _SliceMod(nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            n = x.shape[1] // 2
            return x[:, :n]
    sc_sl = analyze_pytorch_schematic(_SliceMod(), name="slice_mod")
    assert sc_sl.graph_completeness == "fx_symbolic_graph"
    assert ("floordiv", "getitem_1") in {(e.source, e.target) for e in sc_sl.edges}

    for dt_sub in (np.float16, np.float32, np.float64):
        sub_val = np.nextafter(dt_sub(0), dt_sub(1))
        r_sub_id = probe_empirical_math_properties(lambda z: z, np.array([sub_val], dtype=dt_sub))
        assert r_sub_id["is_empirically_affine"] is True
    r_sub_mid = probe_empirical_math_properties(
        lambda z: z,
        np.array([np.nextafter(np.float16(0), np.float16(1)), np.float16(0.0)], dtype=np.float16),
        sample_input_b=np.array([np.float16(0.0), np.float16(0.0)], dtype=np.float16),
    )
    assert r_sub_mid["is_empirically_affine"] is None and np.isnan(r_sub_mid["affine_midpoint_residual"])

    # 15. R12 audit regressions: exact subnormal float64/complex128 midpoint & endpoint-scale denominator (no y1≈-y2 cancellation!)
    u64 = np.nextafter(np.float64(0.0), np.float64(1.0))
    r_sub_exact = probe_empirical_math_properties(lambda z: z, np.array([1.0 * u64]), sample_input_b=np.array([5.0 * u64]))
    assert r_sub_exact["is_empirically_affine"] is True and r_sub_exact["affine_midpoint_residual"] == 0.0
    r_sub_lin = probe_empirical_math_properties(
        lambda z: np.array([z[0] * 1e300, z[1]], dtype=np.float64),
        np.array([1.0 * u64, 1e-317], dtype=np.float64),
        sample_input_b=np.array([5.0 * u64, 1e-317], dtype=np.float64),
    )
    assert r_sub_lin["is_empirically_affine"] is True and r_sub_lin["affine_midpoint_residual"] == 0.0

    r_cancel_sum = probe_empirical_math_properties(
        lambda z: np.sum(z),
        np.array([1.0, 1e-16], dtype=np.float64),
        sample_input_b=np.array([-1.0, 1e-16], dtype=np.float64),
    )
    assert r_cancel_sum["is_empirically_affine"] is True and r_cancel_sum["affine_midpoint_residual"] < 1e-15

    x_c32 = np.array([1.0, 2.0, -3.0], dtype=np.float32)
    r_cancel_aff = probe_empirical_math_properties(
        lambda z: (z + np.float32(1e-8)).astype(np.float32), x_c32, sample_input_b=-x_c32
    )
    assert r_cancel_aff["is_empirically_affine"] is True and r_cancel_aff["affine_midpoint_residual"] < 1e-6
    r_nl_opp = probe_empirical_math_properties(lambda z: z * z, np.array([1.0]), sample_input_b=np.array([-1.0]))
    assert r_nl_opp["is_empirically_affine"] is False and abs(r_nl_opp["affine_midpoint_residual"] - 1.0) < 1e-12

    # 16. R13 audit regressions: unflattened output shape consistency, AST target subscripts / With / Return taps,
    #     cyclic __wrapped__ ValueError, and longdouble downcast without RuntimeWarning!
    def _shape_flip(z: np.ndarray) -> np.ndarray:
        arr = np.arange(6, dtype=np.float64) * float(z[0])
        return arr.reshape(2, 3) if float(z[0]) >= 0 else arr.reshape(3, 2)
    r_sf = probe_empirical_math_properties(_shape_flip, np.array([1.0, 2.0]), sample_input_b=np.array([-1.0, 2.0]))
    assert r_sf["output_shape_consistent"] is False and r_sf["is_empirically_affine"] is None

    def _ast_sub_with_ret(x: np.ndarray, idx: int):
        buf = x.copy()
        buf[opaque_idx_fn(idx)] = x[0]  # noqa: F821
        with external_ctx(x) as ctx_v:  # noqa: F821
            y = ctx_v + buf
        return (tap("ret_y", y), y)
    ast_swr = analyze_callable_math_and_schematic(_ast_sub_with_ret)
    assert "opaque_idx_fn" in ast_swr["opaque_calls"] and "external_ctx" in ast_swr["opaque_calls"]
    assert "ret_y" in ast_swr["discovered_taps"]
    assert ast_swr["schematic"].graph_completeness == "hybrid"

    def _cyc_wrap(x: np.ndarray) -> np.ndarray:
        return x
    _cyc_wrap.__wrapped__ = _cyc_wrap
    assert analyze_callable_math_and_schematic(_cyc_wrap)["schematic"].graph_completeness == "black_box_boundary"

    with warnings.catch_warnings(record=True) as w_ld:
        warnings.simplefilter("always", RuntimeWarning)
        r_ld = probe_empirical_math_properties(
            lambda z: np.array([1.0], dtype=np.float64),
            np.array([np.longdouble("1e400")], dtype=np.longdouble),
        )
    assert len(w_ld) == 0 and r_ld["continuous_probes_status"] == "skipped_discrete_or_nonfinite_input"

    # 17. R14 audit regression: longdouble / clongdouble at x=[0.0] and x=[5e-324] must not underflow dtype_tiny to 0!
    for dt_ld in (np.longdouble, np.clongdouble):
        for val_ld in (0.0, 5e-324):
            with warnings.catch_warnings(record=True) as w_ld0:
                warnings.simplefilter("always", RuntimeWarning)
                r_ld0 = probe_empirical_math_properties(lambda z: z * z + 1.0, np.array([val_ld], dtype=dt_ld), seed=0)
            assert len(w_ld0) == 0
            assert r_ld0["is_empirically_affine"] is False and r_ld0["affine_midpoint_residual"] > 0.01

    # 18. R15 audit regressions:
    # (a) Identical endpoints (batched repeated rows, explicit x2==x1, float16 collapse) must NEVER certify nonlinear maps affine!
    r_rep_batch = probe_empirical_math_properties(
        lambda z: np.exp(z * z) + np.sin(5.0 * z), np.ones((4, 8)), batched=True
    )
    assert r_rep_batch["is_empirically_affine"] is False
    r_same_x = probe_empirical_math_properties(lambda z: z ** 3, np.array([2.0, 3.0]), sample_input_b=np.array([2.0, 3.0]))
    assert r_same_x["is_empirically_affine"] is None and math.isnan(r_same_x["affine_midpoint_residual"])
    r_f16_col = probe_empirical_math_properties(
        lambda z: (z * z).astype(np.float16),
        np.array([2.0, 3.0], dtype=np.float16),
        sample_input_b=np.array([2.0 + 1e-5, 3.0], dtype=np.float64),
    )
    assert r_f16_col["is_empirically_affine"] is None and math.isnan(r_f16_col["affine_midpoint_residual"])

    # (b) Exact Sterbenz midpoint-symmetry ratio rejects few-ULP displaced midpoints on exact affine maps!
    r_3ulp = probe_empirical_math_properties(
        lambda z: z - 1.0,
        np.array([1.0], dtype=np.float64),
        sample_input_b=np.array([1.0 + 3.0 * np.finfo(np.float64).eps], dtype=np.float64),
    )
    assert r_3ulp["is_empirically_affine"] is None and math.isnan(r_3ulp["affine_midpoint_residual"])
    r_1ulp_f16 = probe_empirical_math_properties(
        lambda z: (z.astype(np.float64) - 1.0) * 1000.0,
        np.array([1.0], dtype=np.float16),
        sample_input_b=np.array([np.nextafter(np.float16(1.0), np.float16(2.0))], dtype=np.float16),
    )
    assert r_1ulp_f16["is_empirically_affine"] is None

    # (c) Extended-precision truncation / underflow on longdouble inputs & outputs is cleanly detected and skipped!
    r_ld_trunc = probe_empirical_math_properties(
        lambda z: np.array([z[0] - z[1]]),
        np.array([np.longdouble("1.0") + np.longdouble("1e-18"), np.longdouble("1.0")], dtype=np.longdouble),
    )
    assert r_ld_trunc["continuous_probes_status"] == "skipped_extended_precision_loss"
    r_ld_out_uf = probe_empirical_math_properties(
        lambda z: (z * z).astype(np.longdouble) * np.longdouble("1e-350"),
        np.array([1.0, 2.0], dtype=np.float64),
    )
    assert r_ld_out_uf["continuous_probes_status"] == "skipped_extended_precision_loss"

    # (d) Log-space local_relative_sensitivity avoids intermediate overflow (true ~1.5e303 stays finite!)
    r_log_rs = probe_empirical_math_properties(
        lambda z: np.full_like(z, 1e-15) if float(np.max(np.abs(z))) < 10.0 else np.full_like(z, 1.5e308),
        np.array([1.0, 1.0], dtype=np.float64),
        perturbation_rel_eps=1e20,
    )
    assert math.isfinite(r_log_rs["local_relative_sensitivity"]) and r_log_rs["local_relative_sensitivity"] > 1e300

    # (e) Scale-invariant is_deterministic rejects 1e-15 stochastic noise and accepts 1-ULP at 1e10!
    rng_det = np.random.default_rng(7)
    r_stoch_tiny = probe_empirical_math_properties(lambda z: 1e-15 * rng_det.standard_normal(z.shape), np.array([1.0, 2.0]))
    assert r_stoch_tiny["is_deterministic"] is False
    call_cnt = {"n": 0}
    def _jitter_1ulp(z: np.ndarray) -> np.ndarray:
        call_cnt["n"] += 1
        v = 1e10 if call_cnt["n"] == 1 else float(np.nextafter(1e10, 2e10))
        return np.array([v], dtype=np.float64)
    r_1ulp_big = probe_empirical_math_properties(_jitter_1ulp, np.array([1.0]))
    assert r_1ulp_big["is_deterministic"] is True

    # (f) analyze_architecture propagates trace.read_only_ok from PyTorchEncoderAdapter!
    from bugscope import analyze_architecture
    class _DynMutBufEnc(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("cache", torch.zeros(2), persistent=False)
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if float(x.sum()) > -1e9:
                self.cache.add_(1.0)
            return x * 2.0
    enc_dyn_mut = PyTorchEncoderAdapter(_DynMutBufEnc(), name="DynMutEnc", input_spec={"domain": "vector", "shape": (2,)})
    arch_mut = analyze_architecture(enc_dyn_mut, sample_inputs=np.ones((2, 2), dtype=np.float32))
    assert arch_mut["runtime_math_profile"]["read_only_ok"] is False

    # (g) Cyclic container outputs do not crash with RecursionError!
    cyc_list: list = []
    cyc_list.append(cyc_list)
    r_cyc_l = probe_empirical_math_properties(lambda z: cyc_list, np.array([1.0]))
    assert r_cyc_l["output_is_numeric"] is False and r_cyc_l["output_dtype"] == "cyclic_seq"
    cyc_dict: dict = {}
    cyc_dict["k"] = cyc_dict
    r_cyc_d = probe_empirical_math_properties(lambda z: cyc_dict, np.array([1.0]))
    assert r_cyc_d["output_is_numeric"] is False and r_cyc_d["output_dtype"] == "cyclic_dict"

    # (h) AST fixes: RHS mutations, ast.Delete, *args/**kwargs input nodes, async for/with, ast.Expr math categories!
    async def _async_ast_fn(*args, **kwargs):
        v = self_buf.pop()  # noqa: F821
        del self_cache[0]  # noqa: F821
        tap("spec", np.fft.rfft(args[0]))
        async with ext_async_ctx(kwargs) as ctx:  # noqa: F821
            async for chunk in ctx:
                y = args[0] + ext_async_op(chunk) + v  # noqa: F821
        return y
    ast_async = analyze_callable_math_and_schematic(_async_ast_fn)
    assert any(n.node_id == "in:args" for n in ast_async["schematic"].nodes)
    assert any(n.node_id == "in:kwargs" for n in ast_async["schematic"].nodes)
    assert ast_async["iterative_loops"] == 1
    assert "ext_async_op" in ast_async["opaque_calls"] and "ext_async_ctx" in ast_async["opaque_calls"]
    assert "self_buf.pop()" in ast_async["state_mutations"] and "self_cache[...]" in ast_async["state_mutations"]
    assert ast_async["math_op_counts"].get("spectral_complex", 0) >= 1
    assert ast_async["schematic"].graph_completeness == "hybrid"

    # 19. R16 audit regressions:
    # (a) Preallocated reused output buffer cannot alias across probe calls!
    reused_buf = np.zeros(4, dtype=np.float64)
    rng_alias = np.random.default_rng(123)
    def _alias_stoch_exp(z: np.ndarray) -> np.ndarray:
        reused_buf[:] = np.exp(z) + rng_alias.standard_normal(z.shape)
        return reused_buf
    r_alias = probe_empirical_math_properties(_alias_stoch_exp, np.array([1.0, 2.0, -1.0, 0.5]))
    assert r_alias["is_deterministic"] is False
    assert r_alias["is_empirically_affine"] is False

    # (b) Subnormal factored log-space gain & relative sensitivity have full 53-bit precision (no +41.4%/-29.3% error!)
    r_sub_gain = probe_empirical_math_properties(
        lambda z: 1e200 * z,
        np.array([u64, u64], dtype=np.float64),
        perturbation_rel_eps=1.0,
        seed=0,
    )
    assert abs(r_sub_gain["local_perturbation_gain"] - 1e200) / 1e200 < 1e-12
    assert abs(r_sub_gain["local_relative_sensitivity"] - 1.0) < 1e-12

    # (c) Wide-dynamic-range Sterbenz midpoint symmetry accepts exact linear maps on [1e200, 0] vs [1e200, 1e-200]!
    r_wide_sterb = probe_empirical_math_properties(
        lambda z: 2.0 * z + 1.0,
        np.array([1e200, 0.0], dtype=np.float64),
        sample_input_b=np.array([1e200, 1e-200], dtype=np.float64),
    )
    assert r_wide_sterb["is_empirically_affine"] is True and r_wide_sterb["affine_midpoint_residual"] < 1e-12

    # (d) Extended-precision overflow/underflow & int64 > 2^53 truncation preserve true raw finiteness & exact determinism!
    r_ld_ov = probe_empirical_math_properties(
        lambda z: np.array([np.longdouble("1e400")], dtype=np.longdouble),
        np.array([1.0], dtype=np.float64),
    )
    assert r_ld_ov["output_all_finite"] is True
    assert r_ld_ov["is_deterministic"] is True and r_ld_ov["determinism_max_abs_diff"] == 0.0
    assert r_ld_ov["continuous_probes_status"] == "skipped_extended_precision_loss"

    uf_cnt = [0]
    def _stoch_ld_uf(z: np.ndarray) -> np.ndarray:
        uf_cnt[0] += 1
        return np.array([np.longdouble("1e-350") * uf_cnt[0]], dtype=np.longdouble)
    r_ld_uf_stoch = probe_empirical_math_properties(_stoch_ld_uf, np.array([1.0], dtype=np.float64))
    assert r_ld_uf_stoch["output_all_finite"] is True
    assert r_ld_uf_stoch["is_deterministic"] is False and math.isnan(r_ld_uf_stoch["determinism_max_abs_diff"])
    assert r_ld_uf_stoch["continuous_probes_status"] == "skipped_extended_precision_loss"

    i64_cnt = [0]
    def _stoch_i64(z: np.ndarray) -> np.ndarray:
        i64_cnt[0] += 1
        return np.array([(1 << 53) + (i64_cnt[0] % 2)], dtype=np.int64)
    r_i64 = probe_empirical_math_properties(_stoch_i64, np.array([1.0], dtype=np.float64))
    assert r_i64["is_deterministic"] is False and math.isnan(r_i64["determinism_max_abs_diff"])
    assert r_i64["continuous_probes_status"] == "skipped_extended_precision_loss"

    # (e) Complex x1 + real longdouble x2 emits zero ComplexWarning!
    with warnings.catch_warnings(record=True) as w_cw:
        warnings.simplefilter("always")
        r_cw = probe_empirical_math_properties(
            lambda z: 2.0 * z,
            np.array([1.0 + 2.0j], dtype=np.complex128),
            sample_input_b=np.array([np.longdouble("3.0")], dtype=np.longdouble),
        )
    assert len(w_cw) == 0 and r_cw["is_empirically_affine"] is True

    # (f) Invalid perturbation_rel_eps raises ValueError upfront!
    for bad_eps in (float("nan"), float("inf"), -1e-3):
        with pytest.raises(ValueError, match="perturbation_rel_eps"):
            probe_empirical_math_properties(lambda z: z, np.array([1.0]), perturbation_rel_eps=bad_eps)

    # (g) AST: match/case, try/except & try/except* (TryStar on Python >= 3.11), nested for/with target mutations, dynamic tap(), inline lambda on def line!
    def _ast_r16_real(self, x, mode, tag_var):
        tap(tag_var, x)
        match mode:
            case 1 if ext_guard(x):  # noqa: F821
                y = np.sin(x)
            case _:
                y = x * 2.0
        for self.idx in range(2):
            with ext_ctx() as self.cur:  # noqa: F821
                y = y + ext_inner(self.cur)  # noqa: F821
        try:
            z = y
        except ValueError:
            z = y + ext_except_op(x)  # noqa: F821
        return z

    ast_r16 = analyze_callable_math_and_schematic(_ast_r16_real)
    assert ast_r16["math_op_counts"].get("tap_point", 0) >= 1
    assert ast_r16["conditional_branches"] >= 2
    assert "ext_guard" in ast_r16["opaque_calls"]
    assert "ext_inner" in ast_r16["opaque_calls"]
    assert "ext_except_op" in ast_r16["opaque_calls"]
    assert "self.idx" in ast_r16["state_mutations"] and "self.cur" in ast_r16["state_mutations"]

    import sys as _sys

    if _sys.version_info >= (3, 11):
        import importlib.util as _ilu
        import tempfile as _tf

        with _tf.TemporaryDirectory() as _td:
            _p_star = Path(_td) / "_trystar_probe.py"
            _p_star.write_text(
                "def _trystar_fn(x):\n"
                "    try:\n"
                "        z = x\n"
                "    except* ValueError:\n"
                "        z = x + ext_except_star_op(x)\n"
                "    return z\n",
                encoding="utf-8",
            )
            _spec = _ilu.spec_from_file_location("_trystar_probe", str(_p_star))
            assert _spec is not None and _spec.loader is not None
            _mod = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            ast_star = analyze_callable_math_and_schematic(_mod._trystar_fn)
            assert "ext_except_star_op" in ast_star["opaque_calls"]

    import inspect as _inspect
    def _outer_with_cb(x, cb=lambda z: np.sin(z)):
        return cb(x)
    cb_lam = _inspect.signature(_outer_with_cb).parameters["cb"].default
    ast_lam = analyze_callable_math_and_schematic(cb_lam)
    assert ast_lam["math_op_counts"].get("nonlinearity_gating", 0) >= 1
    assert any(n.node_id == "in:z" for n in ast_lam["schematic"].nodes)
    assert not any(n.node_id == "in:cb" for n in ast_lam["schematic"].nodes)

    # 20. R17 audit regressions (all 5 Role 2 math fixes + all 5 Role 3 AST fixes):
    # (a) RNG seed collision: default_rng(sd).standard_normal inputs with matching seed=sd never collapse x2_f!
    for dt_col in (np.float16, np.float32, np.float64, np.complex64, np.complex128):
        for sd_col in (0, 1, 7):
            if np.issubdtype(dt_col, np.complexfloating):
                g_c = np.random.default_rng(sd_col)
                x_col = (g_c.standard_normal(16) + 1j * g_c.standard_normal(16)).astype(dt_col)
            else:
                x_col = np.random.default_rng(sd_col).standard_normal(16).astype(dt_col)
            r_lin_c = probe_empirical_math_properties(lambda z: 2.0 * z, x_col, seed=sd_col)
            r_nl_c = probe_empirical_math_properties(lambda z: z * z, x_col, seed=sd_col)
            assert r_lin_c["is_empirically_affine"] is True and math.isfinite(r_lin_c["affine_midpoint_residual"])
            assert r_nl_c["is_empirically_affine"] is False and math.isfinite(r_nl_c["affine_midpoint_residual"])

    # (b) longdouble/clongdouble native determinism diff does NOT mask bits 54..64 as 0.0!
    ld_cnt = [0]
    ld_base = np.longdouble("1e100")
    ld_bumped = ld_base + np.longdouble("1e83")
    ld_true_diff = float(abs(ld_bumped - ld_base))
    def _ld_ext_jitter(z: np.ndarray) -> np.ndarray:
        ld_cnt[0] += 1
        return np.array([ld_base if ld_cnt[0] == 1 else ld_bumped], dtype=np.longdouble)
    r_ld_j = probe_empirical_math_properties(_ld_ext_jitter, np.array([1.0]))
    assert r_ld_j["determinism_max_abs_diff"] > 0.0 and abs(r_ld_j["determinism_max_abs_diff"] - ld_true_diff) / ld_true_diff < 1e-12
    assert r_ld_j["determinism_rel_diff"] > 0.0 and abs(r_ld_j["determinism_rel_diff"] - (ld_true_diff / 1e100)) / (ld_true_diff / 1e100) < 1e-12

    # (c) INT64_MAX / UINT64_MAX downcast loss checked without UB, and discrete outputs require exact equality!
    r_i64_max = probe_empirical_math_properties(
        lambda z: np.array([np.iinfo(np.int64).max], dtype=np.int64), np.array([1.0])
    )
    assert r_i64_max["continuous_probes_status"] == "skipped_extended_precision_loss"
    assert r_i64_max["is_deterministic"] is True
    r_u64_max = probe_empirical_math_properties(
        lambda z: np.array([np.iinfo(np.uint64).max], dtype=np.uint64), np.array([1.0])
    )
    assert r_u64_max["continuous_probes_status"] == "skipped_extended_precision_loss"
    assert r_u64_max["is_deterministic"] is True

    i64_nondet = [0]
    def _i64_step5(z: np.ndarray) -> np.ndarray:
        i64_nondet[0] += 1
        return np.array([10**13 + (5 if i64_nondet[0] > 1 else 0)], dtype=np.int64)
    r_i64_nd = probe_empirical_math_properties(_i64_step5, np.array([1.0]))
    assert r_i64_nd["determinism_max_abs_diff"] == 5.0 and r_i64_nd["is_deterministic"] is False

    # (d) actual_perturbation_eps maps overflow product to nan (never +inf)!
    r_eps_ov = probe_empirical_math_properties(
        lambda z: 0.5 * z,
        np.array([1.7976931348623157e308, 1.7976931348623157e308], dtype=np.float64),
        perturbation_rel_eps=1.0,
        seed=4,
    )
    assert not math.isinf(r_eps_ov["actual_perturbation_eps"])
    assert abs(r_eps_ov["local_perturbation_gain"] - 0.5) < 1e-9

    # (e) AST fixes: Assert, Raise, With optional_vars subscript expr, Try h.type expr, comprehension target, multi-lambda!
    def _ast_r17_stmts(self, x):
        assert ext_assert_fn(x) and self.buf.pop() > 0  # noqa: F821
        with ext_ctx_r17() as self.tbl[ext_idx_r17(x)]:  # noqa: F821
            vals = [self.loop_i for self.loop_i in range(2)]
        try:
            if len(vals) < 0:
                raise ext_raise_fn(x)  # noqa: F821
        except ext_exc_factory():  # noqa: F821
            return x
        return x * 2.0
    ast_r17 = analyze_callable_math_and_schematic(_ast_r17_stmts)
    for exp_call in ("ext_assert_fn", "ext_ctx_r17", "ext_idx_r17", "ext_raise_fn", "ext_exc_factory"):
        assert exp_call in ast_r17["opaque_calls"], f"missing {exp_call} in {ast_r17['opaque_calls']}"
    assert "self.buf.pop()" in ast_r17["state_mutations"]
    assert "self.loop_i" in ast_r17["state_mutations"]
    assert ast_r17["schematic"].graph_completeness == "hybrid"

    if _sys.version_info >= (3, 11):
        f_sin_l, f_fft_l = lambda x: np.sin(x), lambda x: np.fft.fft(x)
        ast_sin_l = analyze_callable_math_and_schematic(f_sin_l, name="f_sin_l")
        ast_fft_l = analyze_callable_math_and_schematic(f_fft_l, name="f_fft_l")
        assert "nonlinearity_gating" in ast_sin_l["math_op_counts"] and "spectral_complex" not in ast_sin_l["math_op_counts"]
        assert "spectral_complex" in ast_fft_l["math_op_counts"] and "nonlinearity_gating" not in ast_fft_l["math_op_counts"]

    # 21. R18 audit regressions: scale-matched x2_scale for ReLU/abs at tiny scales, top-level 0-indent
    #     multi-lambda & nested lambda disambiguation, non-callable target.module fallback, zero underflow warnings!
    for sc_r18 in (1e-6, 1e-8, 1e-100, 1e-315):
        x_small = np.array([sc_r18, 2.0 * sc_r18], dtype=np.float64)
        assert probe_empirical_math_properties(lambda z: np.maximum(z, 0.0), x_small, seed=0)["is_empirically_affine"] is False
        assert probe_empirical_math_properties(lambda z: np.abs(z), x_small, seed=0)["is_empirically_affine"] is False
    assert probe_empirical_math_properties(lambda z: np.abs(z), np.array([1e-315], dtype=np.float64), seed=0)["is_empirically_affine"] is False

    import linecache

    if _sys.version_info >= (3, 11):
        src_tl = "f1, f2 = lambda x: np.sin(x), lambda x: np.fft.fft(x)\nouter = lambda x: (lambda y: np.fft.fft(y))(np.sin(x))\n"
        fn_tl = "<test_r18_top_level_lambdas>"
        linecache.cache[fn_tl] = (len(src_tl), None, src_tl.splitlines(keepends=True), fn_tl)
        ns_tl: Dict[str, Any] = {"np": np}
        exec(compile(src_tl, fn_tl, "exec"), ns_tl)
        r_tl1 = analyze_callable_math_and_schematic(ns_tl["f1"], name="f1")
        r_tl2 = analyze_callable_math_and_schematic(ns_tl["f2"], name="f2")
        r_tl_out = analyze_callable_math_and_schematic(ns_tl["outer"], name="outer")
        assert r_tl1["source_available"] is True and "nonlinearity_gating" in r_tl1["math_op_counts"] and "spectral_complex" not in r_tl1["math_op_counts"]
        assert r_tl2["source_available"] is True and "spectral_complex" in r_tl2["math_op_counts"] and "nonlinearity_gating" not in r_tl2["math_op_counts"]
        assert r_tl_out["source_available"] is True and "nonlinearity_gating" in r_tl_out["math_op_counts"] and "spectral_complex" in r_tl_out["math_op_counts"]

    class _AdapterWithNoneModule:
        module = None
        def forward(self, x: np.ndarray) -> np.ndarray:
            return np.sin(x)
    ar_nm = analyze_architecture(_AdapterWithNoneModule(), sample_inputs=np.array([1.0, 2.0]))
    assert ar_nm["static_ast_analysis"] is not None and ar_nm["schematic"] is not None
    assert ar_nm["runtime_math_profile"]["is_empirically_affine"] is False

    with np.errstate(all="warn"):
        with warnings.catch_warnings(record=True) as w_sub_all:
            warnings.simplefilter("always", RuntimeWarning)
            r_sub_w = probe_empirical_math_properties(lambda z: 2.0 * z, np.array([5e-324, -5e-324], dtype=np.float64))
    assert len(w_sub_all) == 0 and r_sub_w["is_empirically_affine"] is True

    # 22. R19 audit regressions: curried nested lambdas, subnormal relu/abs/relu+1/abs+1 across dtypes,
    #     mixed longdouble/float64 determinism, ternary ast.IfExp branch counts, wide-range zero warnings, rectangular big-int!
    if _sys.version_info >= (3, 11):
        src_cur = "cur_out = lambda x: lambda y: y + 1\nf_cur = lambda x: (lambda y: np.sin(x) + y)\n"
        fn_cur = "<test_r19_curried_lambdas>"
        linecache.cache[fn_cur] = (len(src_cur), None, src_cur.splitlines(keepends=True), fn_cur)
        ns_cur: Dict[str, Any] = {"np": np}
        exec(compile(src_cur, fn_cur, "exec"), ns_cur)
        a_co = analyze_callable_math_and_schematic(ns_cur["cur_out"], name="cur_out")
        a_ci = analyze_callable_math_and_schematic(ns_cur["cur_out"](0), name="cur_in")
        a_fo = analyze_callable_math_and_schematic(ns_cur["f_cur"], name="f_cur")
        assert [n.node_id for n in a_co["schematic"].nodes if n.op_kind == "input"] == ["in:x"]
        assert [n.node_id for n in a_ci["schematic"].nodes if n.op_kind == "input"] == ["in:y"]
        assert [n.node_id for n in a_fo["schematic"].nodes if n.op_kind == "input"] == ["in:x"]

    for x_sn in (
        np.full((4,), 5e-324, dtype=np.float64),
        np.full((4,), 1.4e-45, dtype=np.float32),
        np.full((4,), np.float16(2**-24), dtype=np.float16),
    ):
        for fn_sn in (lambda z: np.maximum(z, 0.0), lambda z: np.abs(z), lambda z: np.maximum(z, 0.0) + 1.0, lambda z: np.abs(z) + 1.0):
            assert probe_empirical_math_properties(fn_sn, x_sn, seed=0)["is_empirically_affine"] is False
    assert probe_empirical_math_properties(lambda z: np.abs(z), np.array([5e-324 + 0j], dtype=np.complex128), seed=0)["is_empirically_affine"] is False

    m_ld_cnt = [0]
    ld_eps = np.finfo(np.longdouble).eps
    def _mixed_ld_f64(z: np.ndarray) -> np.ndarray:
        m_ld_cnt[0] += 1
        return np.array([np.longdouble(1.0) + np.longdouble(10.0) * ld_eps], dtype=np.longdouble) if m_ld_cnt[0] == 1 else np.array([1.0], dtype=np.float64)
    r_mld = probe_empirical_math_properties(_mixed_ld_f64, np.array([1.0]))
    assert r_mld["determinism_max_abs_diff"] > 0.0 and r_mld["determinism_rel_diff"] > 0.0

    def _tern_fn(x: float) -> float:
        if x > 0:
            y = x if x > 1 else 1.0
            return y
        return -x if x < -1 else 0.0
    a_tern = analyze_callable_math_and_schematic(_tern_fn)
    assert a_tern["conditional_branches"] == 3 and a_tern["math_op_counts"]["conditional_branch"] == 3

    with np.errstate(all="warn"):
        with warnings.catch_warnings(record=True) as w_wr:
            warnings.simplefilter("always", RuntimeWarning)
            probe_empirical_math_properties(lambda z: z, np.array([1e308, 1.0], dtype=np.float64))
            probe_empirical_math_properties(lambda z: z, np.array([1.0, 5e-324], dtype=np.float64))
            probe_empirical_math_properties(lambda z: z, np.array([np.finfo(np.float64).max + 1j, 1.0 - np.finfo(np.float64).max * 1j], dtype=np.complex128))
    assert len(w_wr) == 0

    bi_c = [0]
    def _stoch_bi(x: np.ndarray):
        bi_c[0] += 1
        return [1, 10**30 + bi_c[0]]
    r_bi = probe_empirical_math_properties(_stoch_bi, np.array([1.0, 2.0]))
    assert r_bi["output_is_numeric"] is False and r_bi["output_dtype"] == "object" and r_bi["output_shape"] == [2]

    # 23. R20 audit regressions: near-zero normal & exact-zero affine fallback (relu/abs/relu+1/abs+1/z^2+1/sin),
    #     longdouble sub-sqrt(LDBL_TRUE_MIN) determinism rescaling, and complex real/imag sign-crossing guard!
    for dt_r20 in (np.float16, np.float32, np.float64, np.complex64, np.complex128, np.longdouble, np.clongdouble):
        for sc_r20 in (0.0, 1e-6, 1e-5, 1e-2):
            x_r20 = (
                np.array([sc_r20 + 0.5j * sc_r20, -0.7 * sc_r20 + 0.3j * sc_r20], dtype=dt_r20)
                if np.issubdtype(dt_r20, np.complexfloating)
                else np.array([sc_r20, -0.7 * sc_r20], dtype=dt_r20)
            )
            assert probe_empirical_math_properties(lambda z: 2.5 * z + 1.0, x_r20, seed=0)["is_empirically_affine"] is True
            for fn_r20 in (
                lambda z: (np.maximum(z.real, 0.0) + 1j * np.maximum(z.imag, 0.0)) if np.iscomplexobj(z) else np.maximum(z, 0.0),
                lambda z: np.abs(z),
                lambda z: np.abs(z) + 1.0,
                lambda z: z * z + 1.0,
                lambda z: np.sin(z),
            ):
                assert probe_empirical_math_properties(fn_r20, x_r20, seed=0)["is_empirically_affine"] is False

    ld_s_cnt = [0]
    ld_s1 = np.array([np.longdouble("1.0"), np.longdouble("1e-2500")])
    ld_s2 = np.array([np.longdouble("1.0"), np.longdouble("0.0")])
    def _ld_sub_det(z: np.ndarray) -> np.ndarray:
        ld_s_cnt[0] += 1
        return ld_s1 if ld_s_cnt[0] == 1 else ld_s2
    r_ld_sub = probe_empirical_math_properties(_ld_sub_det, np.array([1.0]))
    assert math.isnan(r_ld_sub["determinism_max_abs_diff"]) and math.isnan(r_ld_sub["determinism_rel_diff"]) and r_ld_sub["is_deterministic"] is True

    for seed_c in range(25):
        assert probe_empirical_math_properties(
            lambda z: np.maximum(z.real, 0.0),
            np.array([1.0 + 0j, 1.0 + 0j], dtype=np.complex128),
            seed=seed_c,
        )["is_empirically_affine"] is False
        assert probe_empirical_math_properties(
            lambda z: np.maximum(z.imag, 0.0),
            np.array([0.0 + 1.0j, 0.0 + 1.0j], dtype=np.complex128),
            seed=seed_c,
        )["is_empirically_affine"] is False

    # 24. R21 audit regressions: zero RuntimeWarning under np.errstate(all="warn") in taps.py & analyzer.py helpers!
    from bugscope.analyzer import _factored_diff_l2
    from bugscope.taps import (
        _component_peak,
        _safe_diff_l2_norm,
        _safe_rel_diff_norm,
        compare_boundary_tensors,
    )
    with np.errstate(all="warn"):
        with warnings.catch_warnings(record=True) as w_r21:
            warnings.simplefilter("always", RuntimeWarning)
            for x_w21 in (
                np.array([1e-200, 1e200], dtype=np.float64),
                np.array([1e-200 + 1e200j, 1e200 - 1e-200j], dtype=np.complex128),
                np.asarray(np.complex128(1e-200 + 1e200j)),
                np.array([np.longdouble("1e-4000"), np.longdouble("1e4000")], dtype=np.longdouble),
                np.array([1e-170, 1.0], dtype=np.float64),
                np.array([1e-170 + 0j, 1.0 + 0j], dtype=np.complex128),
            ):
                probe_empirical_math_properties(lambda z: (tap("in", z), z)[1], x_w21, seed=0)
            w_f = np.array([1e-200, 1e200], dtype=np.float64)
            w_c = np.array([1e-200 + 1e200j, 1e200 - 1e-200j], dtype=np.complex128)
            w_ld = np.array([np.longdouble("1e-4000"), np.longdouble("1e4000")], dtype=np.longdouble)
            _factored_diff_l2(np.zeros_like(w_f), w_f)
            _factored_diff_l2(np.zeros_like(w_c), w_c)
            _component_peak(w_ld)
            _safe_diff_l2_norm(np.zeros_like(w_ld), w_ld)
            _safe_rel_diff_norm(np.zeros_like(w_ld), w_ld)
            compare_boundary_tensors(w_c, w_c * np.exp(0.3j))
            compare_boundary_tensors(w_f, w_f)
    assert len(w_r21) == 0, [f"{w.filename}:{w.lineno}: {w.message}" for w in w_r21]

    # 25. R22 audit regressions: native longdouble/clongdouble in taps.py, NaN/neg threshold validation,
    #     clongdouble subnormal determinism scaling, _safe_midpoint zero warnings, _factored_diff_l2 bool/uint8,
    #     axis-aligned complex linearity probe, and nested def/class scope isolation in AST branch/loop counts!
    from bugscope.analyzer import _safe_midpoint
    from bugscope.taps import _compute_signal_level_stats
    ld_hi = np.array([np.longdouble("1e1000"), np.longdouble("2e1000")])
    st_ld_hi = _compute_signal_level_stats(ld_hi)
    assert st_ld_hi["finite_count"] == 2 and st_ld_hi["inf_count"] == 0 and st_ld_hi["l2_norm"] is None
    assert abs(_safe_rel_diff_norm(ld_hi, 2 * ld_hi) - 0.5) < 1e-12
    cb_ld_hi = compare_boundary_tensors(ld_hi, 2 * ld_hi)
    assert cb_ld_hi["finite_ok"] is True and cb_ld_hi["near_zero_input"] is False
    assert abs(cb_ld_hi["power_ratio"] - 4.0) < 1e-12 and abs(cb_ld_hi["rel_l2_change"] - 1.0) < 1e-12

    ld_lo = np.array([np.longdouble("1e-1000"), np.longdouble("2e-1000")])
    assert _compute_signal_level_stats(ld_lo)["l2_norm"] is None
    assert abs(_safe_rel_diff_norm(ld_lo, 2 * ld_lo) - 0.5) < 1e-12
    cb_ld_lo = compare_boundary_tensors(ld_lo, 2 * ld_lo, near_zero_eps=0.0)
    assert cb_ld_lo["finite_ok"] is True and cb_ld_lo["near_zero_input"] is False and cb_ld_lo["abs_l2_diff"] is None
    assert abs(cb_ld_lo["power_ratio"] - 4.0) < 1e-12 and abs(cb_ld_lo["rel_l2_change"] - 1.0) < 1e-12

    ld_53a = np.array([np.longdouble("1.0")])
    ld_53b = np.array([np.longdouble("1.0") + np.longdouble("1e-18")])
    exp_53 = float(ld_53b[0] - ld_53a[0])
    assert abs(_safe_diff_l2_norm(ld_53a, ld_53b) - exp_53) < 1e-30
    assert abs(compare_boundary_tensors(ld_53a, ld_53b)["abs_l2_diff"] - exp_53) < 1e-30

    with pytest.raises(ValueError):
        compare_boundary_tensors(np.array([1.0 + 0j]), np.array([1.0 + 0j]), near_zero_eps=float("nan"))
    with pytest.raises(ValueError):
        compare_boundary_tensors(np.array([1.0 + 0j]), np.array([1.0 + 0j]), phase_rel_mag_floor=float("nan"))

    for x_cax, fn_cax in (
        (np.array([1.0 + 0.0j]), lambda z: z.real + 1j * np.maximum(z.imag, 0.0)),
        (np.array([0.0 + 1.0j]), lambda z: np.maximum(z.real, 0.0) + 1j * z.imag),
        (np.array([1.0 + 0.0j, 2.0 + 0.0j]), lambda z: z.real + 1j * np.maximum(z.imag, 0.0)),
        (np.array([1e-6 + 1.0j]), lambda z: np.maximum(z.real, 0.0) + 1j * z.imag),
    ):
        assert probe_empirical_math_properties(fn_cax, x_cax, seed=0)["is_empirically_affine"] is False

    base_sub_c = np.finfo(np.longdouble).tiny * np.longdouble(0.25)
    cld_s1 = np.array([np.clongdouble(base_sub_c) + 1j * base_sub_c])
    cld_s2 = np.array([np.clongdouble(2 * base_sub_c) + 2j * base_sub_c])
    c_cs = [0]
    r_cs = probe_empirical_math_properties(lambda z: (c_cs.__setitem__(0, c_cs[0] + 1) or (cld_s1 if c_cs[0] == 1 else cld_s2)), np.array([1.0]))
    assert r_cs["is_deterministic"] is False and abs(r_cs["determinism_rel_diff"] - 0.5) < 1e-6

    with np.errstate(all="warn"):
        with warnings.catch_warnings(record=True) as w_mid:
            warnings.simplefilter("always", RuntimeWarning)
            _safe_midpoint(ld_hi, -ld_hi)
    assert len(w_mid) == 0
    pk_bl, ns_bl = _factored_diff_l2(np.array([True, False]), np.array([False, True]))
    assert abs(pk_bl * ns_bl - math.sqrt(2.0)) < 1e-12

    def _fn_nested_def_in_if(x: float) -> float:
        if x > 0:
            def _helper(z: float) -> float:
                for i in range(3):
                    if i > 0:
                        z = z + 1.0
                return z
            return _helper(x)
        return x
    a_ndif = analyze_callable_math_and_schematic(_fn_nested_def_in_if)
    assert a_ndif["iterative_loops"] == 0 and a_ndif["conditional_branches"] == 1
    assert a_ndif["math_op_counts"].get("control_loop", 0) == 0 and a_ndif["math_op_counts"].get("conditional_branch", 0) == 1

    # 26. R23 audit regressions: longdouble mean_power/power_ratio/rel_diff underflow -> None/nan (never 0.0),
    #     and complex_axis_imbalanced fallback retry at moderate scale & None on persistent fallback failure!
    ld_u2500 = np.array([np.longdouble("1e-2500"), np.longdouble("2e-2500")])
    st_u2500 = _compute_signal_level_stats(ld_u2500)
    assert st_u2500["mean_power"] is None and st_u2500["rms"] is None and st_u2500["l2_norm"] is None
    cb_pr_u = compare_boundary_tensors(np.array([np.longdouble("1e2000")]), np.array([np.longdouble("1e-1000")]), near_zero_eps=0.0)
    assert cb_pr_u["power_ratio"] is None
    ld_rd1 = np.array([np.longdouble("1e3000"), np.longdouble("1e-3000")])
    ld_rd2 = np.array([np.longdouble("1e3000"), np.longdouble("2e-3000")])
    assert math.isnan(_safe_rel_diff_norm(ld_rd1, ld_rd2))
    assert compare_boundary_tensors(ld_rd1, ld_rd2, near_zero_eps=0.0)["rel_l2_change"] is None

    for x_hi_c, fn_hi_c in (
        (np.array([2000.0 + 0.0j]), lambda z: np.exp(z.imag)),
        (np.array([1e100 + 0.0j]), lambda z: np.exp(z.imag)),
        (np.array([1e200 + 0.0j]), lambda z: z.real * z.imag),
        (np.array([1e200 + 0.0j]), lambda z: z.imag * z.imag),
        (np.array([1e308 + 0.0j]), lambda z: z.real * z.imag),
    ):
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            assert probe_empirical_math_properties(fn_hi_c, x_hi_c, seed=0)["is_empirically_affine"] is False
    # Persistent non-finite off-axis returns None (never False-True from degenerate real axis!)
    r_off_nan = probe_empirical_math_properties(
        lambda z: np.where(z.imag == 0.0, 2.0 * z, np.nan + 0j),
        np.array([2.0 + 0.0j]),
        seed=0,
    )
    assert r_off_nan["is_empirically_affine"] is None and math.isnan(r_off_nan["affine_midpoint_residual"])

    # 27. R24 regressions: non-native byte-order longdouble/clongdouble (>f16/>c32) and complex scalar collinearity ([1+1j])!
    ld_be_lo1 = np.array([np.longdouble(10.0) ** -4000]).byteswap().view(np.dtype(np.longdouble).newbyteorder())
    ld_be_lo2 = np.array([2 * (np.longdouble(10.0) ** -4000)]).byteswap().view(np.dtype(np.longdouble).newbyteorder())
    cnt_be = [0]
    def _fn_be_ld(z: np.ndarray) -> np.ndarray:
        cnt_be[0] += 1
        return ld_be_lo1 if cnt_be[0] == 1 else ld_be_lo2
    pr_be_ld = probe_empirical_math_properties(_fn_be_ld, np.array([1.0]))
    assert pr_be_ld["is_deterministic"] is False and abs(pr_be_ld["determinism_rel_diff"] - 0.5) < 1e-12

    ld_be_hi1 = np.array([np.longdouble(10.0) ** 1000, 2 * (np.longdouble(10.0) ** 1000)]).byteswap().view(np.dtype(np.longdouble).newbyteorder())
    ld_be_hi2 = np.array([2 * (np.longdouble(10.0) ** 1000), 4 * (np.longdouble(10.0) ** 1000)]).byteswap().view(np.dtype(np.longdouble).newbyteorder())
    cb_be = compare_boundary_tensors(ld_be_hi1, ld_be_hi2)
    assert cb_be["finite_ok"] is True and abs(cb_be["power_ratio"] - 4.0) < 1e-12 and abs(cb_be["rel_l2_change"] - 1.0) < 1e-12

    cld_be = np.array([np.longdouble(10.0) ** 1000 + 1j * (np.longdouble(10.0) ** 1000)], dtype=np.clongdouble).byteswap().view(np.dtype(np.clongdouble).newbyteorder())
    st_cld_be = _compute_signal_level_stats(cld_be)
    assert st_cld_be["finite_count"] == 1 and st_cld_be["inf_count"] == 0

    r_c_diag = probe_empirical_math_properties(lambda z: (z.real - z.imag) ** 2, np.array([1.0 + 1.0j], dtype=np.complex128))
    assert r_c_diag["is_empirically_affine"] is False and abs(r_c_diag["affine_midpoint_residual"] - 0.25) < 1e-12

    # 28. R25 regressions: frexp/ldexp factored ratio (no spurious intermediate overflow/underflow),
    #     float64 mean_power non-zero underflow -> None, and 1-element complex fallback off |Re|==|Im| diagonal!
    va_ov = np.full(10000, 1e-10, dtype=np.float64)
    vb_ov = va_ov.copy()
    vb_ov[0] = 1e300
    rc_ov = compare_boundary_tensors(va_ov, vb_ov)["rel_l2_change"]
    assert rc_ov is not None and abs(rc_ov - 1e308) / 1e308 < 1e-12

    va_uf = np.zeros(10001, dtype=np.float64)
    va_uf[0] = 1e200
    vb_uf = va_uf.copy()
    vb_uf[1:] = 1e-124
    rd_uf = _safe_rel_diff_norm(va_uf, vb_uf)
    rc_uf = compare_boundary_tensors(va_uf, vb_uf)["rel_l2_change"]
    assert abs(rd_uf - 1e-322) / 1e-322 < 1e-2 and abs(rc_uf - 1e-322) / 1e-322 < 1e-2

    st_f64_uf = _compute_signal_level_stats(np.array([1e-200], dtype=np.float64))
    assert st_f64_uf["rms"] == 1e-200 and st_f64_uf["mean_power"] is None

    for fn_fb, x_fb in (
        (lambda z: (z.real ** 2 - z.imag ** 2) * z.imag, np.array([1.0 + 0.0j])),
        (lambda z: (np.abs(z.real) - np.abs(z.imag)) * z.imag, np.array([1.0 + 0.0j])),
        (lambda z: np.real(z * z) + 1.0, np.array([1e-5 + 0.0j])),
        (lambda z: np.real(z * z) + 1.0, np.array([1e-4 + 1e-4j])),
        (lambda z: z.real ** 2 - z.imag ** 2, np.array([5e-324 + 5e-324j])),
    ):
        for s_fb in range(10):
            assert probe_empirical_math_properties(fn_fb, x_fb, seed=s_fb)["is_empirically_affine"] is False

    # 29. R26 regressions: never mask positive float64 underflow as exact 0.0 in power_ratio, rel_l2_change,
    #     summarize_boundary_flow, _safe_rel_diff_norm, determinism_rel_diff, local_perturbation_gain, and rel_sens!
    assert compare_boundary_tensors(np.array([1e100]), np.array([1e-100]))["power_ratio"] is None
    assert compare_boundary_tensors(np.array([1e300]), np.array([1e-10]))["power_ratio"] is None
    assert compare_boundary_tensors(np.array([1e200, 0.0]), np.array([1e200, 1e-124]))["rel_l2_change"] is None
    assert math.isnan(_safe_rel_diff_norm(np.array([1e200, 0.0]), np.array([1e200, 1e-124])))
    with TapRecorder(store_values=False) as rec_uf:
        tap("in", np.array([1e100]))
        tap("out", np.array([1e-100]))
    assert rec_uf.boundary_flow()[0]["comparison"]["power_ratio"] is None

    uf_cnt = [0]
    def _fn_f64_uf(z: np.ndarray) -> np.ndarray:
        uf_cnt[0] += 1
        return np.array([1e200, 0.0 if uf_cnt[0] == 1 else 1e-124], dtype=np.float64)
    pr_f64_uf = probe_empirical_math_properties(_fn_f64_uf, np.array([1.0]))
    assert pr_f64_uf["is_deterministic"] is True and math.isnan(pr_f64_uf["determinism_rel_diff"])

    pr_lg_uf = probe_empirical_math_properties(
        lambda x: np.array([(float(x[0]) - 1e200) / 1e200 * 1e-200]),
        np.array([1e200]),
    )
    assert math.isnan(pr_lg_uf["local_perturbation_gain"])

    # 30. R27 regressions: multi-scale positive underflow in affine_midpoint_residual (primary & fallback)
    #     and scale_homogeneity_residual must report nan (NOT 0.0) while preserving is_aff/is_hom=True!
    def _fn_wide_ms(x: np.ndarray) -> np.ndarray:
        v = float(x[0])
        return np.array([v * 1e200, (v * v) * 1e-124], dtype=np.float64)
    r_ms = probe_empirical_math_properties(_fn_wide_ms, np.array([1.0]))
    assert r_ms["is_empirically_affine"] is True and math.isnan(r_ms["affine_midpoint_residual"])
    assert r_ms["is_empirically_homogeneous"] is True and math.isnan(r_ms["scale_homogeneity_residual"])

    def _fn_primary_uf_fb_zero(x: np.ndarray) -> np.ndarray:
        v = float(x[0])
        return np.array([1e200, (v * v) * 1e-124 if abs(v) <= 0.6 else 0.0], dtype=np.float64)
    r_fb_uf = probe_empirical_math_properties(_fn_primary_uf_fb_zero, np.array([0.5]))
    assert r_fb_uf["is_empirically_affine"] is True and math.isnan(r_fb_uf["affine_midpoint_residual"])
    assert r_fb_uf["is_empirically_scale_invariant"] is True and math.isnan(r_fb_uf["scale_invariance_residual"])

    def _fn_primary_zero_fb_uf(x: np.ndarray) -> np.ndarray:
        v = float(x[0])
        return np.array([1e200, (v * v) * 1e-124 if abs(v) > 0.6 else 0.0], dtype=np.float64)
    r_fb_uf2 = probe_empirical_math_properties(_fn_primary_zero_fb_uf, np.array([0.5]))
    assert r_fb_uf2["is_empirically_affine"] is True and math.isnan(r_fb_uf2["affine_midpoint_residual"])


def test_unit_id_growth_alignment_dilution_flag_spectrum_and_clipping() -> None:
    """Verify ID-keyed learning alignment, dilution flag accuracy, operator spectrum, and threshold clipping."""
    from bugscope import (
        LearningSnapshot,
        analyze_operator_spectrum,
        audit_threshold_clipping,
        inspect_learning_trajectory,
    )

    rng = np.random.default_rng(1234)
    # 1. Mid-array insertion: unit inserted at index 1 shifts units 1..4 right by +1.
    #    Positional slicing sees huge fake drift; unit_ids alignment sees exact 0.0 drift!
    w0 = rng.standard_normal((5, 8, 4)) + 1j * rng.standard_normal((5, 8, 4))
    w_new = rng.standard_normal((1, 8, 4)) + 1j * rng.standard_normal((1, 8, 4))
    w1 = np.concatenate([w0[:1], w_new, w0[1:]], axis=0)
    mask0 = np.array([True, True, False, True, True], dtype=bool)
    mask1 = np.array([True, False, True, False, True, True], dtype=bool)

    snaps_pos = [
        LearningSnapshot(step=0, label="t0", parameter_groups={"K": w0}, active_masks={"K": mask0}),
        LearningSnapshot(step=1, label="t1", parameter_groups={"K": w1}, active_masks={"K": mask1}),
    ]
    tr_pos = inspect_learning_trajectory(snaps_pos)
    assert tr_pos["final_group_summary"]["K"]["alignment_mode"] == "positional"
    assert tr_pos["final_group_summary"]["K"]["final_drift_rel_l2"] > 0.5  # fake shift drift

    snaps_uid = [
        LearningSnapshot(
            step=0,
            label="t0",
            parameter_groups={"K": w0},
            active_masks={"K": mask0},
            unit_ids={"K": ["N0.C0", "N1.C0", "N2.C0", "N3.C0", "N4.C0"]},
        ),
        LearningSnapshot(
            step=1,
            label="t1",
            parameter_groups={"K": w1},
            active_masks={"K": mask1},
            unit_ids={"K": ["N0.C0", "N0.C1", "N1.C0", "N2.C0", "N3.C0", "N4.C0"]},
        ),
    ]
    tr_uid = inspect_learning_trajectory(snaps_uid)
    gs_uid = tr_uid["final_group_summary"]["K"]
    assert gs_uid["alignment_mode"] == "unit_id"
    assert gs_uid["n_shared_units"] == 5 and gs_uid["n_added_units"] == 1 and gs_uid["n_removed_units"] == 0
    assert gs_uid["final_drift_rel_l2"] == 0.0
    assert abs(gs_uid["final_abs_cos_with_init"] - 1.0) <= 1e-12
    assert tr_uid["parameter_trajectories"]["K"][-1]["newly_dead_frac"] == 0.0

    # Duplicate unit_ids must raise ValueError cleanly (zero silent corruption)
    try:
        inspect_learning_trajectory([
            LearningSnapshot(step=0, label="t0", parameter_groups={"K": w0}, unit_ids={"K": ["a", "a", "b", "c", "d"]}),
            LearningSnapshot(step=1, label="t1", parameter_groups={"K": w0}, unit_ids={"K": ["a", "b", "c", "d", "e"]}),
        ])
        raise AssertionError("Duplicate unit_ids should raise ValueError")
    except ValueError:
        pass

    # 2. Growing-dim selectivity dilution MUST NOT fire false DISTINCTION_LOSS when cen_acc improves!
    y = np.repeat(np.arange(4), 10)
    X0 = np.zeros((40, 4), dtype=np.float64)
    for c in range(4):
        X0[y == c, c] = 1.0
    X0 += rng.normal(0.0, 0.25, size=X0.shape)
    # Append 20 silent/unrelated units (dim 4 -> 24) while sharpening the 4 signal units!
    X1 = np.zeros((40, 24), dtype=np.float64)
    for c in range(4):
        X1[y == c, c] = 2.0
    X1[:, :4] += rng.normal(0.0, 0.05, size=(40, 4))
    X1[:, 4:] = rng.normal(0.0, 0.01, size=(40, 20))
    tr_dil = inspect_learning_trajectory([
        LearningSnapshot(step=0, label="t0", parameter_groups={"W": np.ones(4)}, eval_representations={"m": {"X": X0, "y": y}}),
        LearningSnapshot(step=1, label="t1", parameter_groups={"W": np.ones(24)}, eval_representations={"m": {"X": X1, "y": y}}),
    ])
    assert tr_dil["distinction_verdict"]["m"]["status"] in ("IMPROVED_WITH_DILUTION", "PRESERVED_WITH_DILUTION")
    assert any(f.startswith("SELECTIVITY_DILUTION:m(") for f in tr_dil["structural_flags"])
    assert not any(f.startswith("DISTINCTION_LOSS:m(") for f in tr_dil["structural_flags"])

    # 3. analyze_operator_spectrum exact analytical checks (rank-1 collapse, identity, extreme magnitude)
    u = np.array([[1.0], [2.0], [3.0], [4.0]])
    v = np.array([[1.0, -1.0, 0.5, 2.0]])
    sp_r1 = analyze_operator_spectrum(u @ v)
    assert abs(sp_r1["top1_energy_frac"] - 1.0) <= 1e-12
    assert abs(sp_r1["stable_rank"] - 1.0) <= 1e-12
    assert sp_r1["rank90"] == 1 and sp_r1["collapse_flag"] is True

    sp_id = analyze_operator_spectrum(np.eye(8) * 1e200)
    assert abs(sp_id["top1_energy_frac"] - 0.125) <= 1e-12
    assert abs(sp_id["stable_rank"] - 8.0) <= 1e-12
    assert sp_id["collapse_flag"] is False
    assert math.isfinite(sp_id["spectral_norm"])

    # 4. audit_threshold_clipping exact analytical 75% clipping check
    pre = np.ones((10, 8), dtype=np.float64)
    post = pre.copy()
    post[:, :6] = 0.0  # exactly 6/8 = 75% clipped on every sample; 6/8 units always clipped!
    cl = audit_threshold_clipping(pre, post, active_thresh=1e-3, zero_thresh=1e-12)
    assert abs(cl["mean_active_pre"] - 8.0) <= 1e-12
    assert abs(cl["mean_frac_active_clipped"] - 0.75) <= 1e-12
    assert abs(cl["always_clipped_unit_frac"] - 0.75) <= 1e-12
    assert abs(cl["power_retained_ratio"] - 0.25) <= 1e-12
    assert abs(cl["rel_l2_retained"] - 0.5) <= 1e-12

























