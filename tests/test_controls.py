"""The control transforms must be exact, or the arms they define prove nothing."""

from __future__ import annotations

import numpy as np
import pytest

from bugscope import global_rotate, magnitude_only, scramble_phase


def _packets(n=6, D=5, T=7, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, D, T)) + 1j * rng.standard_normal((n, D, T))


def test_scramble_phase_preserves_magnitude_exactly():
    s = _packets()
    out = scramble_phase(s, seed=3)
    assert out.shape == s.shape
    assert np.iscomplexobj(out)
    # the whole point: the control differs only in phase, and |S| is preserved to 2 ulp
    # elementwise: 2 ulp PER CELL, not 1 ulp of the largest cell (measured 2 ulp at all scales)
    dev = np.abs(np.abs(out) - np.abs(s))
    assert np.all(dev <= 2.0 * np.spacing(np.abs(s)))
    assert not np.allclose(np.angle(out), np.angle(s))
    assert not np.allclose(np.angle(out), np.angle(s))


def test_scramble_phase_is_deterministic_and_seed_dependent():
    s = _packets()
    assert np.array_equal(scramble_phase(s, seed=1), scramble_phase(s, seed=1))
    assert not np.array_equal(scramble_phase(s, seed=1), scramble_phase(s, seed=2))


def test_scramble_phase_keeps_zeros_at_zero():
    s = np.zeros((2, 3, 4), dtype=np.complex128)
    s[0, 0, 0] = 1.0 + 2.0j
    out = scramble_phase(s, seed=0)
    assert np.count_nonzero(out) == 1                      # only the seeded cell survives
    assert np.allclose(np.abs(out), np.abs(s), rtol=0, atol=0)


def test_scramble_phase_respects_a_silence_floor():
    s = np.array([[[1e-9 + 0j, 1.0 + 0j]]])
    out = scramble_phase(s, seed=0, silence_floor=1e-6)
    assert out[0, 0, 0] == 0.0
    assert abs(out[0, 0, 1]) == pytest.approx(1.0)


def test_scramble_phase_uniformity_is_not_a_single_value():
    """A control that produced one constant phase would itself be a degenerate stimulus."""
    out = scramble_phase(_packets(n=40), seed=5)
    assert np.unique(np.round(np.angle(out), 6)).size > 100


def test_magnitude_only_has_no_imaginary_part():
    s = _packets()
    m = magnitude_only(s)
    assert m.dtype == np.float64
    assert np.allclose(m, np.abs(s), rtol=0.0, atol=0.0)


def test_global_rotate_preserves_magnitude_and_shifts_every_phase():
    s = _packets()
    theta = np.pi / 3
    out = global_rotate(s, theta)
    assert np.allclose(np.abs(out), np.abs(s), rtol=0.0, atol=1e-15)
    delta = np.angle(out * np.conj(s))
    assert np.allclose(delta, theta, atol=1e-12)


def test_controls_do_not_mutate_their_input():
    s = _packets()
    before = s.copy()
    scramble_phase(s, seed=0)
    magnitude_only(s)
    global_rotate(s, 0.5)
    assert np.array_equal(s, before)


def test_global_rotate_leaves_the_inner_product_magnitude_unchanged():
    """The score-level claim behind arm D: |<K,S>| is origin-invariant, max(Re<K,S>,0) is not.

    This is the mechanical backing for the statement in the module docstring. It cannot be exact:
    the rotation re-rounds per cell and the sum accumulates, so the tolerance is relative.
    """
    rng = np.random.default_rng(11)
    K = rng.standard_normal((4, 6)) + 1j * rng.standard_normal((4, 6))
    S = rng.standard_normal((4, 6)) + 1j * rng.standard_normal((4, 6))

    base_mag = abs(np.vdot(K, S))
    base_re = float(np.real(np.vdot(K, S)))
    rotated_re = []
    for theta in (0.3, np.pi / 3, np.pi):
        v = np.vdot(K, global_rotate(S, theta))
        assert abs(abs(v) - base_mag) <= 1e-12 * base_mag      # magnitude: invariant
        rotated_re.append(float(np.real(v)))
    # Re() is NOT invariant: the origin matters for the re_pos arm, which is the point
    assert max(abs(r - base_re) for r in rotated_re) > 1e-3
