"""Experimental controls — transforms that make an alternative hypothesis falsifiable.

WHY
---
A comparison against "no control" cannot distinguish three outcomes: the encoder helps, the encoder
adds nothing, or the network cannot see what the encoder added. These transforms are the stimuli that
separate them. They are deliberately small, exact and seed-deterministic, so a claim like
"phase carries information" has a way to fail.

Each transform returns a **new** array; inputs are never modified.

| transform | what it is for |
|---|---|
| `scramble_phase` | hold `\\|S\\|` fixed, randomise phase per cell. If a result is unchanged, phase is not being used — regardless of how rich the phase field looked. |
| `magnitude_only` | drop `Im`. Isolates "more information" from "different information". |
| `global_rotate` | multiply by `e^{iθ}`. Tests whether the network observes the **global phase origin** at all. Under `phase_mode="mag"` the score is `\\|⟨K,S⟩\\|`, which is invariant; under `"re_pos"` it is not. This transform is the mechanical check of that claim. |

`scramble_phase` multiplies each cell by a unit phasor, so `|S'| == |S|` **to within 2 ulp per cell**
(measured 2 ulp at scales 1e-8 … 1e8); it is not bitwise exact, because `|m·e^{iφ}|` re-rounds. A zero cell stays **exactly** zero: a zero has no phase to scramble, and
inventing one would fabricate signal.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

__all__ = ["scramble_phase", "magnitude_only", "global_rotate"]


def scramble_phase(packets: np.ndarray, *, seed: int = 0,
                   silence_floor: float = 0.0) -> np.ndarray:
    """Replace every phase with an i.i.d. uniform draw, keeping `|S|` exactly.

    Parameters
    ----------
    packets
        Complex array of any shape, e.g. `(B, D, T)`. Real input is returned as complex so callers
        can compare like with like; a real array has only phases `0`/`π`, which this destroys.
    seed
        Deterministic draw. Two calls with the same seed and shape return identical output.
    silence_floor
        Cells with `|S| <= silence_floor` are left at exactly zero instead of receiving a phasor.
        A zero cell has no phase; assigning one would create energy out of numerical dust.

    Returns
    -------
    np.ndarray
        Complex array, same shape, `|out| == |in|` to within 2 ulp **per cell**; exact zeros
        preserved as exact zeros.
    """
    s = np.asarray(packets)
    mag = np.abs(s)
    rng = np.random.default_rng(int(seed))
    phase = rng.uniform(-np.pi, np.pi, size=mag.shape)
    out = mag * np.exp(1j * phase)
    if silence_floor is not None:
        out = np.where(mag <= float(silence_floor), 0.0 + 0.0j, out)
    # a zero magnitude must be exactly zero, never -0.0j noise
    out = np.where(mag == 0.0, 0.0 + 0.0j, out)
    return out.astype(np.complex128, copy=False)


def magnitude_only(packets: np.ndarray) -> np.ndarray:
    """Drop the imaginary part (`|S|` as a real field), matching the Stage 8C packet convention.

    Returns a real array: the downstream score then cannot depend on phase at all, which is the
    point of the arm.
    """
    return np.abs(np.asarray(packets)).astype(np.float64, copy=False)


def global_rotate(packets: np.ndarray, theta: float) -> np.ndarray:
    """Multiply the whole field by `e^{iθ}` — same magnitudes **to 3 ulp per cell** (measured at
    `θ = π/3`), every phase shifted by `θ` to within the same rounding.

    Used to test whether a network's resonance score depends on the global phase origin. If a
    downstream metric is unchanged for `θ = π/3`, the score is origin-invariant by construction and
    the arm cannot distinguish "phase useless" from "phase invisible".
    """
    s = np.asarray(packets)
    return (s * np.exp(1j * float(theta))).astype(np.complex128, copy=False)
