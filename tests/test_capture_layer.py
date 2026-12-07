"""Analytic ground-truth tests for `bugscope.capture_layer` (long-capture renderer).

Every expectation is derived independently here (closed form / first principles), never copied
from the implementation.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from bugscope.capture_layer import (
    _circular_std,
    _decimation_plan,
    _valid_mask,
    _video_tile,
    coherent_downsample,
    mask_threshold,
    render_long_capture,
)


# =============================================================================================
# coherent_downsample
# =============================================================================================
def test_downsample_identity_when_within_budget():
    rng = np.random.default_rng(0)
    f = rng.standard_normal((4, 10)) + 1j * rng.standard_normal((4, 10))
    out = coherent_downsample(f, 10)
    assert np.array_equal(out, f)          # exact copy, no averaging
    out2 = coherent_downsample(f, 99)
    assert out2.shape == f.shape


def test_downsample_of_identical_columns_reproduces_them():
    """Block-averaging identical complex values must return that value exactly."""
    col = np.array([[1.0 + 2.0j], [3.0 - 1.0j]])
    f = np.repeat(col, 12, axis=1)         # (2, 12)
    out = coherent_downsample(f, 3)        # block of 4
    assert out.shape == (2, 3)
    assert np.allclose(out, col, atol=0, rtol=0)


def test_downsample_cancels_anti_phase_pair():
    """+1 and -1 in the same block must average to 0 magnitude: code is COHERENT, not |.|-mean."""
    f = np.array([[1.0, -1.0]])
    out = coherent_downsample(f, 1)
    assert out.shape == (1, 1)
    assert abs(out[0, 0]) == pytest.approx(0.0, abs=1e-15)
    # a magnitude-only average would have given 1.0 -> this test proves the distinction
    assert abs(np.mean(np.abs(f))) == pytest.approx(1.0)


def test_downsample_preserves_slow_phasor_phase():
    """Block mean of a constant-increment phasor = Dirichlet factor x phasor at the block centre.

    The mean of N unit phasors advancing by theta has magnitude sin(N*theta/2)/(N*sin(theta/2)),
    NOT 1, and phase exactly theta*(block_start + (N-1)/2). Both parts are asserted here, so a
    magnitude-only or a phase-scrambling implementation cannot pass.
    """
    inc, block, n_blocks = 0.05, 10, 4
    cols = np.exp(1j * inc * np.arange(block * n_blocks))[None, :]
    out = coherent_downsample(cols, n_blocks)
    centres = np.arange(n_blocks) * block + (block - 1) / 2.0
    dpk = math.sin(block * inc / 2.0) / (block * math.sin(inc / 2.0))   # Dirichlet magnitude
    expected = dpk * np.exp(1j * inc * centres)
    assert np.allclose(out[0], expected, atol=1e-12)
    assert abs(out[0][0]) < 1.0          # and it is strictly less than unit magnitude


def test_downsample_rejects_bad_input():
    with pytest.raises(ValueError):
        coherent_downsample(np.zeros((3, 3)), 0)
    with pytest.raises(ValueError):
        coherent_downsample(np.zeros((2, 2, 2)), 4)


# =============================================================================================
# render_long_capture
# =============================================================================================
def _tone_frames(n_frames=6, D=8, T=12, f=0.25):
    """Deterministic phasor frames: phase advances by 2*pi*f per time column, continuous across frames."""
    total = n_frames * T
    t = np.arange(total)
    base = np.exp(1j * 2 * np.pi * f * t)
    frames = []
    for i in range(n_frames):
        fr = np.tile(base[i * T:(i + 1) * T], (D, 1)).astype(np.complex128)
        fr *= np.linspace(1.0, 0.5, D)[:, None]      # amplitude taper over channels
        frames.append(fr)
    return frames


def test_render_writes_png_and_sidecar(tmp_path):
    out = tmp_path / "cap.png"
    frames = _tone_frames()
    p = render_long_capture(frames, out, title="t")
    assert p.exists() and p.stat().st_size > 1000
    side = json.loads((tmp_path / "cap.png.json").read_text())
    assert side["n_frames"] == 6
    assert side["t_per_frame"] == 12
    assert side["cols_raw"] == 72
    assert side["D"] == 8
    assert side["strip"] == "mag+phase"
    assert side["coherent_downsample_applied"] is False
    assert side["masked_phase_frac"] == 0.0
    # phasor field: |S| ranges 0.5..1.0
    assert side["mag_max"] == pytest.approx(1.0, abs=1e-12)
    assert side["mag_mean"] == pytest.approx(0.75, abs=1e-12)
    json.dumps(side, allow_nan=False)


def test_render_masks_phase_below_floor(tmp_path):
    """A silent capture must report fully-masked phase, never random phase."""
    frames = [np.zeros((4, 10), dtype=np.complex128) for _ in range(3)]
    render_long_capture(frames, tmp_path / "silent.png")
    side = json.loads((tmp_path / "silent.png.json").read_text())
    assert side["masked_phase_frac"] == pytest.approx(1.0)
    assert side["mag_max"] == 0.0
    assert side["phase_std"] is None          # no samples is not the same fact as zero spread
    assert side["phase_valid_cells"] == 0
    # the mask itself must be empty, not merely reported as empty
    valid = _valid_mask(np.zeros((4, 10), dtype=np.complex128), 1e-6, 0.0)
    assert not valid.any()


def test_render_respects_max_frames(tmp_path):
    frames = _tone_frames(n_frames=20)
    render_long_capture(frames, tmp_path / "c.png", max_frames=5)
    side = json.loads((tmp_path / "c.png.json").read_text())
    assert side["n_frames"] == 5
    assert side["cols_raw"] == 5 * 12


def test_render_applies_coherent_downsample(tmp_path):
    frames = _tone_frames(n_frames=40, T=12)       # 480 columns
    render_long_capture(frames, tmp_path / "c.png", max_cols=60)
    side = json.loads((tmp_path / "c.png.json").read_text())
    assert side["cols_raw"] == 480
    assert side["cols_rendered"] <= 62
    assert side["coherent_downsample_applied"] is True


def test_render_single_strip_modes(tmp_path):
    for mode in ("mag", "phase"):
        render_long_capture(_tone_frames(3), tmp_path / f"{mode}.png", strip=mode)
        side = json.loads((tmp_path / f"{mode}.png.json").read_text())
        assert side["strip"] == mode


def test_render_frames_dir_and_gif(tmp_path):
    fd = tmp_path / "frames"
    gif = tmp_path / "cap.gif"
    # f=0.1 with T=12 => frames are NOT identical modulo 2*pi (f=0.25 would make them so)
    render_long_capture(_tone_frames(4, f=0.1), tmp_path / "c.png", frames_dir=fd, video_path=gif,
                        fps=5.0)
    side = json.loads((tmp_path / "c.png.json").read_text())
    assert side["frames_written"] == 4
    assert len(list(fd.glob("frame_*.png"))) == 4
    assert gif.exists() and gif.stat().st_size > 0
    import imageio.v2 as imageio
    back = imageio.mimread(str(gif))
    assert len(back) == 4                 # one gif frame per capture frame


def test_render_validation_errors(tmp_path):
    with pytest.raises(ValueError):
        render_long_capture(_tone_frames(2), tmp_path / "x.png", strip="nope")
    with pytest.raises(ValueError):
        render_long_capture(_tone_frames(2), tmp_path / "x.png", max_frames=0)
    with pytest.raises(ValueError):
        render_long_capture([], tmp_path / "x.png")
    with pytest.raises(ValueError):
        # inconsistent D between frames
        render_long_capture([np.zeros((4, 6)), np.zeros((5, 6))], tmp_path / "x.png")
    bad = np.zeros((4, 6), dtype=np.complex128)
    bad[0, 0] = np.nan
    with pytest.raises(ValueError):
        render_long_capture([bad], tmp_path / "x.png")
    with pytest.raises(ValueError):
        # 3-D frame is not a packet
        render_long_capture([np.zeros((2, 4, 6))], tmp_path / "x.png")


def test_render_accepts_generator_and_skips_empty(tmp_path):
    def gen():
        yield np.ones((3, 4), dtype=np.complex128)
        yield np.zeros((0,), dtype=np.complex128)   # empty -> skipped
        yield np.full((3, 4), 2.0, dtype=np.complex128)

    render_long_capture(gen(), tmp_path / "g.png")
    side = json.loads((tmp_path / "g.png.json").read_text())
    assert side["n_frames"] == 2
    assert side["skipped_empty_frames"] == 1
    assert side["mag_max"] == pytest.approx(2.0)      # proves frames were consumed, not zeroed
    assert side["mag_mean"] == pytest.approx(1.5)     # (1 + 2) / 2 over the two consumed frames


def test_render_accepts_real_frames(tmp_path):
    """Real input is legitimate: it must render with fully-masked-or-zero phase, not crash."""
    frames = [np.ones((3, 5), dtype=np.float64)]
    render_long_capture(frames, tmp_path / "r.png")
    side = json.loads((tmp_path / "r.png.json").read_text())
    assert side["mag_max"] == pytest.approx(1.0)


def test_render_does_not_mutate_input(tmp_path):
    frames = _tone_frames(3)
    before = [f.copy() for f in frames]
    render_long_capture(frames, tmp_path / "c.png")
    for a, b in zip(frames, before):
        assert np.array_equal(a, b)


# =============================================================================================
# Rev 2 regression tests — one per defect found in review
# =============================================================================================
def test_valid_mask_follows_charter_rule():
    """Charter §3.3: valid iff |S| > max(eps_rel*||S||_F, eps_abs), strict."""
    f = np.array([[0.0 + 0j, 1e-9 + 0j, 1.0 + 0j]])
    # absolute floor: strict '>' means a cell exactly at the floor is masked
    assert list(_valid_mask(f, 1e-9, 0.0)[0]) == [False, False, True]
    # exact zeros are always masked when the floor is 0
    assert not _valid_mask(np.zeros((2, 3), complex), 0.0, 0.0).any()
    # relative floor scales with the capture, and is column-count invariant
    big = np.array([[0.01 + 0j, 1.0 + 0j]])
    assert list(_valid_mask(big, 0.0, 0.1)[0]) == [False, True]
    tiled = np.tile(big, (1, 8))
    assert np.array_equal(_valid_mask(big, 0.0, 0.1), _valid_mask(tiled, 0.0, 0.1)[:, :2])
    assert np.array_equal(_valid_mask(tiled, 0.0, 0.1)[:, :2],
                          _valid_mask(tiled, 0.0, 0.1)[:, 2:4])


def test_circular_std_survives_angle_wrap():
    """Linear std over angles reports ~pi for a tight cluster at +/-pi. Circular must not."""
    rng = np.random.default_rng(7)
    ang = np.angle(np.exp(1j * (np.pi + rng.normal(0.0, 0.05, 10000))))
    assert _circular_std(ang) < 0.1
    assert float(np.std(ang)) > 3.0          # the linear statistic is the broken one
    assert _circular_std(np.array([])) == 0.0


def test_video_tile_keeps_phase_at_large_magnitude():
    """Detector for the shared-normalisation bug: |S| = 100 once collapsed phase to one value."""
    mag = np.full((4, 5), 100.0)
    # endpoint=False: -pi and +pi are the same angle and must map to one value
    phase = np.linspace(-np.pi, np.pi, 20, endpoint=False).reshape(4, 5)
    tile = _video_tile(mag, phase, np.ones_like(mag, dtype=bool))
    assert tile.shape == (8, 5)
    phase_half = tile[4:]
    assert np.unique(phase_half).size == 20     # every phase survives
    assert phase_half.min() == pytest.approx(0.0) and phase_half.max() < 1.0
    # masked cells are black in BOTH halves
    half = _video_tile(mag, phase, np.zeros_like(mag, dtype=bool))
    assert np.all(half[4:] == 0.0)


def test_stats_are_pre_decimation(tmp_path):
    """A phasor on a Dirichlet null renders to ~0 but its packets are full strength.

    block = ceil(480/60) = 8, null at theta = 2*pi/8 => f = 0.125. The strip collapses,
    the statistics must not: they describe the packets, not the renderer.
    """
    frames = _tone_frames(n_frames=40, T=12, f=0.125)      # 480 columns
    render_long_capture(frames, tmp_path / "null.png", max_cols=60)
    side = json.loads((tmp_path / "null.png.json").read_text())
    assert side["block_len"] == 8
    assert side["cols_rendered"] <= 62
    assert side["stats_domain"] == "pre_decimation"
    assert side["mag_max"] == pytest.approx(1.0, abs=1e-12)      # raw, not attenuated
    assert side["masked_phase_frac"] == 0.0                      # raw packets are valid
    # and the null is declared rather than hidden
    assert 0.125 in side["decimation_null_cycles_per_column"]


def test_render_rejects_inconsistent_T(tmp_path):
    with pytest.raises(ValueError):
        render_long_capture([np.zeros((4, 6), complex), np.zeros((4, 7), complex)],
                            tmp_path / "x.png")


def test_render_does_not_create_dirs_on_failure(tmp_path):
    out = tmp_path / "nested" / "x.png"
    with pytest.raises(ValueError):
        render_long_capture([], out)
    assert not out.parent.exists()


def test_one_threshold_for_the_whole_capture(tmp_path):
    """Regression guard: the mask must come from the capture, not from the rendered array.

    A phasor at f = 1/8 with block 8 lands exactly on a boxcar null, so the packets are |S| = 1.0
    while the rendered columns are ~7e-15. With a relative floor of 0.1:

      capture threshold 0.1      -> every rendered cell is masked  (correct)
      per-render threshold ~7e-16 -> every rendered cell is "valid" (the old defect)

    `masked_frac_rendered` is the observable that separates the two, so this test fails on the
    old behaviour instead of merely restating the sidecar.
    """
    T = 24
    t = np.arange(T * 20)
    probe = np.tile(np.exp(2j * np.pi * 0.125 * t), (8, 1))
    frames = [probe[:, i * T:(i + 1) * T] for i in range(20)]        # 480 columns
    render_long_capture(frames, tmp_path / "c.png", max_cols=60, phase_floor=1e-30,
                        phase_floor_rel=0.1)
    side = json.loads((tmp_path / "c.png.json").read_text())

    stacked = np.concatenate(frames, axis=1)
    decimated = coherent_downsample(stacked, 60)
    capture_thr = mask_threshold(stacked, 1e-30, 0.1)
    render_only_thr = mask_threshold(decimated, 1e-30, 0.1)

    # the two thresholds this test exists to distinguish really do differ
    assert capture_thr == pytest.approx(0.1, rel=1e-9)
    assert render_only_thr < 1e-12
    # and the render used the capture one
    assert side["phase_floor_effective"] == pytest.approx(capture_thr)
    assert side["masked_frac_rendered"] == pytest.approx(1.0)        # old code: 0.0
    assert side["rendered_valid_cells"] == 0
    # packets themselves are full strength, so the pre-decimation statistic disagrees
    assert side["mag_max"] == pytest.approx(1.0, abs=1e-12)


def test_decimation_plan_matches_the_downsampler():
    """The reported block/tail must be the block/tail actually used, for every shape."""
    rng = np.random.default_rng(3)
    for n_cols in (1, 2, 7, 11, 24, 59, 60, 61, 480, 481):
        for max_cols in (1, 2, 5, 7, 23, 60):
            block, n_full, tail = _decimation_plan(n_cols, max_cols)
            field = rng.standard_normal((2, n_cols)) + 1j * rng.standard_normal((2, n_cols))
            out = coherent_downsample(field, max_cols)
            assert out.shape[1] == n_full + (1 if tail else 0), (n_cols, max_cols)
            if tail:
                # the final column is the mean of exactly `tail` columns
                expected = field[:, n_full * block:].sum(axis=1) / tail
                assert np.allclose(out[:, -1], expected)


def test_decimation_plan_reports_the_tail():
    """A short final column has its own block length, hence its own Dirichlet nulls."""
    assert _decimation_plan(480, 60) == (8, 60, 0)
    block, n_full, tail = _decimation_plan(481, 60)
    assert (block, n_full, tail) == (9, 53, 4)


def test_sidecar_reports_tail_nulls(tmp_path):
    frames = [np.ones((3, 7), dtype=np.complex128) for _ in range(69)]      # 483 cols
    render_long_capture(frames, tmp_path / "t.png", max_cols=60)
    side = json.loads((tmp_path / "t.png.json").read_text())
    assert side["block_len"] == 9
    assert side["tail_len"] == 6
    assert side["tail_null_cycles_per_column"][0] == pytest.approx(1.0 / 6.0)


def test_explicit_threshold_overrides_derivation():
    f = np.array([[0.01 + 0j, 1.0 + 0j]])
    assert list(_valid_mask(f, threshold=0.5)[0]) == [False, True]
    assert list(_valid_mask(f, 0.0, 0.1)[0]) == [False, True]


def test_video_tile_constant_magnitude_is_not_silence():
    """A constant non-zero |S| has no dynamic range; it must not render as 0 (silence)."""
    mag = np.full((4, 5), 100.0)
    ph = np.zeros((4, 5))
    tile = _video_tile(mag, ph, np.ones_like(mag, dtype=bool))
    assert np.all(tile[:4] == 1.0)          # constant non-zero magnitude -> full scale
    assert np.all(tile[4:] == 0.0)          # phase 0 maps to 0 by definition
    zero = _video_tile(np.zeros((4, 5)), ph, np.ones((4, 5), dtype=bool))
    assert np.all(zero[:4] == 0.0)          # true silence stays at 0


def test_event_stats_report_density_runs_and_truncation(tmp_path):
    """Digital-source parity: density, run structure, and what a window cannot see."""
    T = 4
    frames = [np.zeros((3, T), complex) for _ in range(6)]      # 24 columns, all silent
    for i in (2, 3, 5):                                          # three isolated active packets
        frames[i] = np.ones((3, T), complex)
    render_long_capture(frames, tmp_path / "e.png", frame_period_s=0.004)
    ev = json.loads((tmp_path / "e.png.json").read_text())["events"]
    assert ev["n_columns"] == 24
    # packets 2 and 3 are adjacent in time, so they form ONE run of 8 columns; packet 5 is second
    assert ev["n_events"] == 2
    assert ev["active_frac"] == pytest.approx(12 / 24)
    assert ev["event_duration_columns"]["max"] == 8              # two adjacent packets
    assert ev["event_duration_columns"]["min"] == 4              # one packet = T columns
    assert ev["inter_event_columns"]["min"] == 12                # run start 8 -> run start 20
    assert ev["truncated_at_start"] is False
    assert ev["truncated_at_end"] is True      # packet 5 is the last packet in the window
    assert ev["cols_per_frame"] == T
    assert ev["frame_period_s"] == pytest.approx(0.004)
    assert ev["column_period_s"] == pytest.approx(0.004 / T)
    assert ev["timing_resolution_s"] == pytest.approx(0.004 / T)
    assert ev["window_duration_s"] == pytest.approx(6 * 0.004)
    assert ev["event_duration_s"] == pytest.approx([2 * 0.004, 1 * 0.004])
    assert "merged" in ev["merge_warning"]

    # an event touching the first or last column is flagged as truncated by the window
    frames[0] = np.ones((3, T), complex)
    render_long_capture(frames, tmp_path / "e2.png")
    ev2 = json.loads((tmp_path / "e2.png.json").read_text())["events"]
    assert ev2["truncated_at_start"] is True


def test_circular_std_constant_phase_no_domain_error():
    """Constant phase can yield |mean(exp(i*theta))| = 1.0000000000000002 in float64."""
    for n in (1, 3, 5, 7, 13, 64):
        assert _circular_std(np.full(n, 0.1, dtype=np.float64)) == 0.0
        assert _circular_std(np.full(n, -np.pi / 3.0, dtype=np.float64)) == 0.0


def test_render_rejects_invalid_frame_period_s(tmp_path):
    frames = _tone_frames(2)
    for bad in (0.0, -0.1, float("nan"), float("inf")):
        out = tmp_path / f"bad_{bad}.png"
        with pytest.raises(ValueError, match="frame_period_s"):
            render_long_capture(frames, out, frame_period_s=bad)
        assert not out.exists()
