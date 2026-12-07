"""Known defects in `bugscope` statistical instruments, pinned as reproducible tests.

PURPOSE
-------
M2, M3, M4 and F3 were **fixed on 2026-12-05**; their tests are now ordinary regression tests.
M1 remains a documented property (the claim, not the arithmetic, was the defect) and is not xfail.

The four fixes:
  M2  "constant" is judged against the machine-precision floor of the centering operation, not
      against the DC-dominated full norm.
  M3  `phase_incremental_over_mag` is now the raw delta minus its one-sided 95% sampling
      allowance; the uncorrected delta is kept in `phase_incremental_raw_delta`. A pure
      random-phase null now scores <= 0 instead of clearing a fixed 0.02 gate.
  M4  zero-norm rows are excluded from the cosine 1-NN fit AND score, so a dead stage reports 0.0
      instead of winning a tie-break. Exclusion counts are reported.
  F3  the non-finite early return keeps the full schema, including `preservation_audit`, with
      `non_finite_input: True`.

OWNERSHIP
---------
The instrument math under `src/bugscope/` is authored by its own maintainers
(Gemini "neon-high" / GPT "Astra"). This file adds coverage only. It deliberately contains no
remedy: each test states the defect and the expected post-fix behaviour, so the fix can be
applied and reviewed by the code owners.

Run just this file:
    PYTHONPATH=src python3 -m pytest \
        tests/test_audit_findings_known_defects.py -q
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from bugscope import (
    audit_complex_phase_temporal_retention,
    audit_gating_utilization,
    evaluate_operator_null_ensemble,
    probe_linear_and_knn,
)


# ---------------------------------------------------------------------------------------------
# M1 — "spectral-radius-matched" null is a tautology on the default 1-hop LINEAR path
# ---------------------------------------------------------------------------------------------
# Severity: MAJOR (misleading claim, not a wrong average)
#
# `evaluate_operator_null_ensemble` reports `max_spectral_radius_rel_err` (~1e-16) as evidence
# that the surrogate graphs were spectral-radius matched. On the default linear path the
# evaluated matrix is `prod_u = (D/pk_d) @ (O/pk_o)`, and every reported metric (top1/top3 energy
# fraction, rank90, participation_ratio, stable_rank) is a function of `sv^2 / sum(sv^2)`. Because
# `sv(c*M) = c*sv(M)`, any single scalar rescale cancels EXACTLY. So the audit field re-derives
# the constraint it just imposed and can never fail for a generator defect.
#
# This test asserts the INVARIANCE (which is true) and therefore documents that the field carries
# no information about the null generator. It is not marked xfail: the defect is the CLAIM, not
# the arithmetic. Recorded here so the claim is either withdrawn or gated on `propagator is not
# None` (where clipping makes absolute scale genuinely load-bearing).
def test_m1_linear_path_spectral_radius_matching_is_metric_invariant() -> None:
    rng = np.random.default_rng(4242)
    N, B = 6, 40
    drive = np.abs(rng.standard_normal((B, N))) + 0.2
    G = np.array(
        [
            [0.0, 0.7, 0.2, 0.0, 0.3, 0.0],
            [0.7, 0.0, 0.4, 0.1, 0.0, 0.2],
            [0.2, 0.4, 0.0, 0.8, 0.0, 0.0],
            [0.0, 0.1, 0.8, 0.0, 0.5, 0.0],
            [0.3, 0.0, 0.0, 0.5, 0.0, 0.6],
            [0.0, 0.2, 0.0, 0.0, 0.6, 0.0],
        ],
        dtype=np.float64,
    )

    r1 = evaluate_operator_null_ensemble(drive, G, n_realizations=8, seed=7)
    r2 = evaluate_operator_null_ensemble(drive, 1000.0 * G, n_realizations=8, seed=7)

    # Every scale-invariant metric is bit-identical under a 1000x operator rescale.
    for mode in ("centered", "uncentered"):
        z1 = r1["comparison"][mode]["top1_energy_frac"]["observed_z_score"]
        z2 = r2["comparison"][mode]["top1_energy_frac"]["observed_z_score"]
        if z1 is not None and z2 is not None:
            assert abs(z1 - z2) < 1e-12, f"{mode}: z-score changed under scalar rescale"
    # ...therefore the reported rho-matching error is small BY CONSTRUCTION and cannot certify
    # the generator. This is the defect: it is reported as if it could.
    assert r1["preservation_audit"]["max_spectral_radius_rel_err"] < 1e-12


# ---------------------------------------------------------------------------------------------
# M2 — DC-dominant (but non-constant) complex vectors are misreported as "constant" -> None
# ---------------------------------------------------------------------------------------------
# Severity: MINOR. `const_a` compares the CENTERED norm to a fixed 1e-12 fraction of the FULL
# (DC-dominated) norm, so any DC/AC ratio >= 1e12 is silently declared constant and the
# correlation is returned as None even though it is exactly 1.0 for a == b.
def test_m2_dc_dominant_nonconstant_vector_reports_exact_self_correlation() -> None:
    a_dc = 1e12 + np.array([0.0, 1.0, -1.0, 0.5, -0.5], dtype=np.complex128)
    cm = audit_gating_utilization(pre_gate=a_dc, post_gate=a_dc)["causal_modulation"]
    # For a == b, <ac,ac> / (|ac||ac|) == 1 exactly, regardless of the DC level.
    assert abs(cm["complex_real_corr"] - 1.0) < 1e-12
    assert abs(cm["complex_mag_corr"] - 1.0) < 1e-12


# ---------------------------------------------------------------------------------------------
# M3 — `phase_incremental_over_mag <= 0.02` fires on a PURE random-phase null
# ---------------------------------------------------------------------------------------------
# Severity: MAJOR (false scientific claim). The 0.02 threshold sits inside the sampling noise of
# the estimator. With phase drawn independently of the label, the delta still exceeds 0.02 for
# seed 1 below. Across 80 seeds an external audit measured a 22% panel-level false-positive rate.
#
# This is the single most dangerous defect for an open-source instrument: it reports "phase
# carries information" on data where phase provably carries none.
def test_m3_pure_random_phase_null_must_not_exceed_phase_gate() -> None:
    rng = np.random.default_rng(1)
    N, C, T = 120, 4, 12
    labels = np.repeat(np.arange(2), N // 2)
    amp = np.abs(rng.standard_normal((N, C, T))) + 0.5
    # Phase is independent of the label by construction: there is NOTHING to detect.
    Z = amp * np.exp(1j * rng.uniform(-math.pi, math.pi, size=amp.shape))
    tr = np.concatenate([np.arange(0, 30), np.arange(60, 90)])
    te = np.concatenate([np.arange(30, 60), np.arange(90, 120)])

    res = audit_complex_phase_temporal_retention(
        Z, labels=labels, train_idx=tr, test_idx=te, seed=7, ridge_alpha=1.0
    )
    assert res["all_finite"] is True
    for key, val in res["phase_incremental_over_mag"].items():
        if val is not None:
            assert val <= 0.02, f"false positive on pure random phase: {key}={val:+.4f}"


# ---------------------------------------------------------------------------------------------
# M4 — KNN fabricated accuracy on zero-norm (dead) test rows
# ---------------------------------------------------------------------------------------------
# Severity: MINOR but dangerous at the report layer: a stage that emits all-zero features is
# scored by sklearn's cosine tie-break (lowest-index train label) as if it were a real
# prediction. On an all-zero test set whose labels happen to equal that tie-break, the probe
# reports knn1_cos == 1.0 for a completely dead representation.
def test_m4_zero_norm_test_rows_must_not_be_scored_as_correct() -> None:
    x_tr = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.2, 0.9]], dtype=np.float64)
    y_tr = np.array([0, 1, 0, 1])
    x_te = np.zeros((12, 2), dtype=np.float64)  # dead stage: no information at all
    y_te = np.zeros(12, dtype=int)  # equals the lowest-index train label -> tie-break "wins"

    p = probe_linear_and_knn(x_tr, y_tr, x_te, y_te, ridge_alpha=1.0)
    assert p["knn1_cos"] == 0.0, f"dead stage scored as {p['knn1_cos']:.3f} instead of 0.0"

    # Partially-dead stage (19/20 zero-norm test rows, 1 surviving correct row) must NOT score 1.0
    x_te_partial = np.zeros((20, 2), dtype=np.float64)
    x_te_partial[0] = [1.0, 0.0]
    y_te_partial = np.zeros(20, dtype=int)
    p_part = probe_linear_and_knn(x_tr, y_tr, x_te_partial, y_te_partial, ridge_alpha=1.0)
    assert p_part["knn_excluded_zero_norm_test"] == 19
    assert p_part["knn1_cos"] == pytest.approx(1.0 / 20.0, abs=1e-12)


# ---------------------------------------------------------------------------------------------
# F3 — non-finite input returns a payload with NO `preservation_audit` key
# ---------------------------------------------------------------------------------------------
# Severity: MEDIUM for an open-source API (not a wrong number, a shape inconsistency).
# On non-finite drive/operator the function returns `{"all_finite": False, "n_realizations": N}`
# and omits `preservation_audit` entirely, so any consumer that reads
# `res["preservation_audit"][...]` raises KeyError instead of seeing `all_finite == False`.
# The Step 0c run script does not touch this key (verified: 0 references), so it cannot crash the
# experiment -- but external users of the published package can.
def test_f3_nonfinite_input_must_return_full_preservation_audit_schema() -> None:
    res = evaluate_operator_null_ensemble(np.array([[np.nan, 1.0]]), np.ones((2, 2)))
    assert res["all_finite"] is False
    assert "preservation_audit" in res
    assert res["preservation_audit"]["non_finite_input"] is True
    # Must be readable without a KeyError so a caller can branch on all_finite alone.
    assert res["preservation_audit"]["max_density_err"] == 0.0
    for mode in ("uncentered", "centered"):
        for k in ("top1_energy_frac", "top3_energy_frac", "rank90", "participation_ratio", "stable_rank"):
            assert k in res["comparison"][mode]
            assert res["comparison"][mode][k]["observed"] is None


def test_inspect_encoder_trace_empty_complex_output_does_not_crash() -> None:
    from bugscope import EncoderAdapter, EncoderTrace, inspect_encoder_trace

    class _EmptyComplexEncoder(EncoderAdapter):
        name = "empty_complex"

        def input_spec(self):
            return {"kind": "empty"}

        def trace_batch(self, raw_inputs):
            return EncoderTrace(
                raw_input=raw_inputs,
                intermediates={},
                output=np.zeros((0, 4, 6), dtype=np.complex128),
            )

    res = inspect_encoder_trace(_EmptyComplexEncoder(), np.zeros((0, 4, 6), dtype=np.float64))
    assert res["output_is_complex"] is True
    assert res["degenerate_phase_panel"] is False
