"""Comprehensive unit, edge-case, workbench, and independence tests for `selection_layer` and `boundary_codec_layer`."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from bugscope import (
    audit_boundary_codec,
    audit_selection_funnel,
    observe,
)
from bugscope.contracts import array_sha256


def _assert_strict_rfc8259_json(payload: dict) -> str:
    txt = json.dumps(payload, allow_nan=False)
    json.loads(txt, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(f"Non-RFC8259: {c}")))
    assert "NaN" not in txt and "Infinity" not in txt
    return txt


# =============================================================================================
# 1. Working-Memory & Hypothesis-Selection Funnel (`selection_layer.py`)
# =============================================================================================


def test_selection_funnel_catches_99_9_percent_byte_cap_starvation() -> None:
    """Reproduces the exact 99.90% byte-cap starvation scenario and verifies immediate detection."""
    counts = {
        "generated": 1000,
        "trimmed": 0,
        "evicted_cap": 999,
        "expired_ttl": 0,
        "deferred": 0,
        "evaluated": 1,
        "rejected": 1,
        "committed": 0,
    }
    mem_gen = (
        {"step": t, "used_bytes": 4096, "cap_bytes": 4096, "slots_used": 8, "slots_cap": 8, "active_candidates": 1}
        for t in range(5)
    )
    res = audit_selection_funnel(counts, memory_snapshots=mem_gen, name="starved_run")
    assert res["all_finite"] is True
    assert res["read_only_ok"] is True
    f = res["funnel"]
    assert f["pre_eval_dropped_total"] == 999
    assert f["pre_eval_drop_frac"] == pytest.approx(0.999, abs=1e-12)
    assert f["dominant_drop_stage"] == "evicted_cap"
    assert f["starvation_detected"] is True
    assert f["dominant_bottleneck"] == "evicted_cap"
    assert f["accounting_balanced"] is True
    assert f["eval_rate_of_generated"] == pytest.approx(0.001, abs=1e-12)
    assert res["memory"]["n_snapshots"] == 5
    assert res["memory"]["frac_steps_cap_saturated"] == pytest.approx(1.0, abs=1e-12)
    assert res["memory"]["cap_exceeded_count"] == 0
    _assert_strict_rfc8259_json(res)


def test_selection_funnel_observed_vs_null_scores_and_auroc() -> None:
    obs_counts = {"generated": 20, "trimmed": 2, "evicted_cap": 0, "expired_ttl": 0, "deferred": 0, "evaluated": 18, "rejected": 6, "committed": 12}
    null_counts = {"generated": 20, "trimmed": 0, "evicted_cap": 0, "expired_ttl": 0, "deferred": 0, "evaluated": 20, "rejected": 20, "committed": 0}
    obs_scores = {
        "audio->visual": {"F_pred": [0.8, 0.9, 0.85, 0.92], "F_lcb": [0.7, 0.8, 0.75, 0.82], "J": [0.5, 0.6, 0.55, 0.65], "harm": [0.0, 0.0, 0.0, 0.0]},
        "visual->audio": {"F_pred": [0.5, 0.5, 0.5], "harm": [0.01, 0.02, 0.01]},
    }
    null_scores = {
        "audio->visual": {"F_pred": [0.1, 0.2, 0.15, 0.05], "F_lcb": [0.0, 0.05, 0.02, 0.01], "J": [-0.1, -0.2, -0.05, -0.15], "harm": [0.0, 0.0, 0.0, 0.0]},
        "visual->audio": {"F_pred": [0.5, 0.5, 0.5], "harm": [0.01, 0.02, 0.01]},
    }
    res = audit_selection_funnel(
        obs_counts,
        null_funnel_counts=null_counts,
        scores=obs_scores,
        null_scores=null_scores,
    )
    assert res["summary"]["starvation_detected"] is False
    assert res["summary"]["dominant_bottleneck"] == "none"
    assert res["summary"]["null_clean_zero_commits"] is True
    assert res["funnel_vs_null"]["commit_rate_delta"] == pytest.approx(0.6, abs=1e-12)

    av = res["scores"]["observed_vs_null"]["audio->visual"]
    assert av["F_pred"]["auroc_obs_gt_null"] == pytest.approx(1.0, abs=1e-12)
    assert av["F_pred"]["cohens_d"] > 5.0
    assert av["harm"]["auroc_obs_gt_null"] == pytest.approx(0.5, abs=1e-12)
    assert av["harm"]["cohens_d"] is None  # zero pooled variance

    # Identical distributions yield exact tie-handled AUROC = 0.5
    va = res["scores"]["observed_vs_null"]["visual->audio"]
    assert va["F_pred"]["auroc_obs_gt_null"] == pytest.approx(0.5, abs=1e-12)
    assert va["harm"]["auroc_obs_gt_null"] == pytest.approx(0.5, abs=1e-12)
    _assert_strict_rfc8259_json(res)


def test_selection_funnel_accounting_leak_cap_violation_nonfinite_and_guards() -> None:
    # Accounting residual + cap exceeded + non-finite score
    res = audit_selection_funnel(
        {"generated": 100, "evaluated": 50, "rejected": 30, "committed": 10},
        memory_snapshots={"step": 0, "used_bytes": 5000, "cap_bytes": 4096},
        scores={"F_pred": [0.5, float("nan"), float("inf")]},
    )
    assert res["funnel"]["accounting_balanced"] is False
    assert res["funnel"]["generated_accounting_residual"] == 50
    assert res["funnel"]["evaluated_outcome_residual"] == 10
    assert res["memory"]["cap_exceeded_count"] == 1
    assert res["all_finite"] is False
    assert res["scores"]["observed"]["all"]["F_pred"]["n_non_finite"] == 2
    assert res["scores"]["observed"]["all"]["F_pred"]["n_finite"] == 1
    _assert_strict_rfc8259_json(res)

    # Strict validation guards
    with pytest.raises(ValueError, match="non-negative integer"):
        audit_selection_funnel({"generated": True})
    with pytest.raises(ValueError, match=">= 0"):
        audit_selection_funnel({"generated": -1})
    with pytest.raises(ValueError, match="'_'"):
        audit_selection_funnel({"generated": 1, "_hidden": 1})
    with pytest.raises(ValueError, match="real-valued"):
        audit_selection_funnel({"generated": 1}, scores={"z": [1.0 + 2.0j]})
    with pytest.raises(ValueError, match="bools rejected"):
        audit_selection_funnel({"generated": 1}, scores={"z": [0.5, True]})


def test_selection_funnel_edge_cases_zero_gen_overflow_cap_and_generators() -> None:
    # gen == 0, cap_bytes == 0, n=1/m=1 Cohen's d -> None, one-shot generator scores
    res_empty = audit_selection_funnel(
        {"generated": 0},
        memory_snapshots=[
            {"step": 0, "used_bytes": 0.0, "cap_bytes": 0.0},
            {"step": 1, "used_bytes": 1e308, "cap_bytes": 1e-308},  # ub/cb overflows to +inf -> saturated!
        ],
        scores={"g": {"m": (x for x in [0.9])}},
        null_scores={"g": {"m": (x for x in [0.1])}},
    )
    assert res_empty["funnel"]["dominant_bottleneck"] == "empty_input"
    assert res_empty["funnel"]["starvation_detected"] is False
    assert res_empty["memory"]["cap_exceeded_count"] == 1
    assert res_empty["memory"]["frac_steps_cap_saturated"] == pytest.approx(1.0, abs=1e-12)
    cmp_g = res_empty["scores"]["observed_vs_null"]["g"]["m"]
    assert cmp_g["cohens_d"] is None  # n=1, m=1 -> n+m <= 2
    assert cmp_g["auroc_obs_gt_null"] == pytest.approx(1.0, abs=1e-12)
    _assert_strict_rfc8259_json(res_empty)


# =============================================================================================
# 2. Encoder <-> Network <-> Decoder Boundary Codec (`boundary_codec_layer.py`)
# =============================================================================================


def test_boundary_codec_identity_and_exact_mag_phase_error_decomposition() -> None:
    rng = np.random.default_rng(17)
    s_real = rng.standard_normal((12, 24)) + 1j * rng.standard_normal((12, 24))
    sha0 = array_sha256(s_real)

    # 1) Exact round-trip identity
    r_id = audit_boundary_codec(s_real, s_real)
    assert array_sha256(s_real) == sha0
    assert r_id["read_only_ok"] is True
    assert r_id["roundtrip"]["exact_match"] is True
    assert r_id["roundtrip"]["complex_l2_rel"] == 0.0
    assert r_id["roundtrip"]["mag_l2_rel"] == 0.0
    assert r_id["roundtrip"]["complex_cos_re"] == pytest.approx(1.0, abs=1e-12)
    assert r_id["roundtrip"]["mag_pearson_r"] == pytest.approx(1.0, abs=1e-12)
    assert r_id["roundtrip"]["mag_error_energy_share"] is None
    _assert_strict_rfc8259_json(r_id)

    # 2) Pure phase error (90 deg rotation): mag error share == 0.0, phase error share == 1.0
    r_ph = audit_boundary_codec(s_real, s_real * 1j)
    assert r_ph["roundtrip"]["mag_l2_rel"] == pytest.approx(0.0, abs=1e-12)
    assert r_ph["roundtrip"]["mag_error_energy_share"] == pytest.approx(0.0, abs=1e-12)
    assert r_ph["roundtrip"]["phase_error_energy_share"] == pytest.approx(1.0, abs=1e-12)

    # 3) Pure amplitude scaling error (0.5x): mag error share == 1.0, phase error share == 0.0
    r_amp = audit_boundary_codec(s_real, 0.5 * s_real)
    assert r_amp["roundtrip"]["complex_l2_rel"] == pytest.approx(0.5, abs=1e-12)
    assert r_amp["roundtrip"]["mag_l2_rel"] == pytest.approx(0.5, abs=1e-12)
    assert r_amp["roundtrip"]["mag_error_energy_share"] == pytest.approx(1.0, abs=1e-12)
    assert r_amp["roundtrip"]["phase_error_energy_share"] == pytest.approx(0.0, abs=1e-12)


def test_boundary_codec_band_distribution_top_k_and_code_compression() -> None:
    rng = np.random.default_rng(29)
    B, D, T = 4, 12, 20
    s_real = rng.standard_normal((B, D, T)) + 1j * rng.standard_normal((B, D, T))

    # Small uniform round-trip error everywhere
    s_rt = s_real + 0.05 * (rng.standard_normal((B, D, T)) + 1j * rng.standard_normal((B, D, T)))
    # Predicted wave has big localized error ONLY in high bands 10 and 11
    s_pred = s_real.copy()
    s_pred[:, 10:12, :] += 2.0 * (rng.standard_normal((B, 2, T)) + 1j * rng.standard_normal((B, 2, T)))

    # Internal code: (B=4, 60) float64 with exactly 6 active units per sample
    code = np.zeros((B, 60), dtype=np.float64)
    code[:, :6] = 1.0

    res = audit_boundary_codec(
        s_real,
        s_rt,
        s_pred,
        internal_code=code,
        active_thresh=1e-6,
        top_k_bands=3,
    )
    assert res["all_finite"] is True
    assert res["read_only_ok"] is True

    # Predicted band error localized 100% in high region (bands 8..12) and top-2 bands are {10, 11}
    p_bg = res["predicted"]["band_groups"]
    assert p_bg["low"]["error_energy_share"] == pytest.approx(0.0, abs=1e-12)
    assert p_bg["mid"]["error_energy_share"] == pytest.approx(0.0, abs=1e-12)
    assert p_bg["high"]["error_energy_share"] == pytest.approx(1.0, abs=1e-12)
    top2 = {b["band_index"] for b in res["predicted"]["top_k_worst_bands"][:2]}
    assert top2 == {10, 11}

    # Degradation gap: predicted worse than roundtrip
    gap = res["predicted_vs_roundtrip"]
    assert gap["complex_l2_rel_gap"] > 0.0
    assert gap["snr_loss_db"] > 0.0
    assert 0.0 < gap["prediction_retention_ratio"] < 1.0

    # Exact code compression math:
    # raw = 12 * 20 * 16 = 3840 bytes; dense = 60 * 8 = 480 bytes -> 8.0x
    # active = 6 * (8 + 1) = 54 bytes (n_dims=60 <= 256 -> 1-byte index) -> 3840/54 = 71.1111x
    cc = res["code_compression"]
    assert cc["raw_wave_bytes_per_sample"] == 3840
    assert cc["dense_code_bytes_per_sample"] == 480
    assert cc["sparse_index_bytes"] == 1
    assert cc["dense_compression_ratio"] == pytest.approx(8.0, abs=1e-12)
    assert cc["active_compression_ratio"] == pytest.approx(3840.0 / 54.0, abs=1e-12)
    assert cc["code_sparsity"] == pytest.approx(0.9, abs=1e-12)
    assert cc["is_compressed_dense"] is True
    assert cc["is_compressed_active"] is True
    _assert_strict_rfc8259_json(res)


@pytest.mark.parametrize("scale", [1e-300, 1e300])
def test_boundary_codec_extreme_scales_and_nonfinite_schema(scale: float) -> None:
    rng = np.random.default_rng(71)
    base = rng.standard_normal((6, 12)) + 1j * rng.standard_normal((6, 12))
    r = audit_boundary_codec(base * scale, 0.5 * base * scale)
    assert r["all_finite"] is True
    assert r["roundtrip"]["complex_l2_rel"] == pytest.approx(0.5, abs=1e-12)
    assert r["roundtrip"]["mag_l2_rel"] == pytest.approx(0.5, abs=1e-12)
    _assert_strict_rfc8259_json(r)

    bad = base.copy()
    bad[0, 0] = np.nan + 0j
    r_nf = audit_boundary_codec(bad, base, base)
    assert r_nf["all_finite"] is False
    assert r_nf["non_finite_input"] is True
    assert r_nf["roundtrip"]["complex_l2_rel"] is None
    assert r_nf["predicted"]["complex_l2_rel"] is None
    _assert_strict_rfc8259_json(r_nf)


def test_boundary_codec_cross_scale_support_mask_intmin_pearson_and_longdouble() -> None:
    rng = np.random.default_rng(131)
    # 1) Cross-scale s_predicted = 1e200 must NOT crash or perturb roundtrip (~1.0)
    s_real = rng.standard_normal((6, 12)) + 1j * rng.standard_normal((6, 12))
    s_rt = s_real * 0.9
    s_pred_huge = s_real * 1e200
    r_cs = audit_boundary_codec(s_real, s_rt, s_pred_huge)
    assert r_cs["all_finite"] is True
    assert r_cs["roundtrip"]["complex_l2_rel"] == pytest.approx(0.1, abs=1e-12)
    assert r_cs["roundtrip"]["complex_cos_re"] == pytest.approx(1.0, abs=1e-12)
    assert r_cs["predicted"]["complex_cos_re"] == pytest.approx(1.0, abs=1e-12)

    # 2) Quiet band (1e-200 relative to global peak) still gets exact per-band complex_l2_rel
    s_q = s_real.copy()
    s_q[0, :] *= 1e-200
    s_q_rt = s_q.copy()
    s_q_rt[0, :] *= 0.5
    r_q = audit_boundary_codec(s_q, s_q_rt)
    assert r_q["roundtrip"]["per_band"]["complex_l2_rel"][0] == pytest.approx(0.5, abs=1e-12)

    # 3) support_mask restricts global, per_band, band_groups, top_k_worst_bands, and common_scale consistently
    supp = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
    s_m_real = s_real.copy()
    s_m_rt = s_real.copy()
    s_m_rt[3:, :] = 1e200  # huge error strictly in masked-out bands!
    r_m = audit_boundary_codec(s_m_real, s_m_rt, support_mask=supp)
    assert r_m["roundtrip"]["exact_match"] is True
    assert r_m["roundtrip"]["complex_l2_rel"] == 0.0
    assert r_m["roundtrip"]["per_band"]["complex_l2_rel"][3:] == [None, None, None]
    assert r_m["roundtrip"]["band_groups"]["high"]["n_bands"] == 0
    assert r_m["roundtrip"]["band_groups"]["high"]["complex_l2_rel"] is None
    assert all(b["band_index"] < 3 for b in r_m["roundtrip"]["top_k_worst_bands"])
    active_r_shares = [x for x in r_m["roundtrip"]["per_band"]["real_energy_share"][:3] if x is not None]
    assert sum(active_r_shares) == pytest.approx(1.0, abs=1e-12)

    # 4) _centered_pearson_nonneg scale invariance: anti-correlated envelopes at 1e-14 relative scale -> -1.0
    a_env = np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float64) * 1e-14
    b_env = np.array([[4.0, 3.0, 2.0, 1.0]], dtype=np.float64) * 1e-14
    r_anti = audit_boundary_codec(a_env, b_env)
    assert r_anti["roundtrip"]["mag_pearson_r"] == pytest.approx(-1.0, abs=1e-12)
    # Constant-modulus envelopes -> +1.0
    const_c = np.exp(1j * np.linspace(0.0, 3.0, 8))[None, :]
    r_cm = audit_boundary_codec(const_c, const_c * 1j)
    assert r_cm["roundtrip"]["mag_pearson_r"] == pytest.approx(1.0, abs=1e-12)

    # 5) Signed INT_MIN (-2**63) in internal_code + zero-active internal_code
    code_intmin = np.array([np.int64(-2**63), np.int64(0), np.int64(0), np.int64(0)], dtype=np.int64)
    r_im = audit_boundary_codec(s_real, s_rt, internal_code=code_intmin, active_thresh=0.5)
    assert r_im["code_compression"]["active_code_count_mean"] == pytest.approx(1.0, abs=1e-12)
    r_za = audit_boundary_codec(s_real, s_rt, internal_code=np.zeros(8, dtype=np.float64))
    assert r_za["code_compression"]["active_code_count_mean"] == 0.0
    assert r_za["code_compression"]["active_compression_ratio"] is None

    # 6) longdouble 1e-400 scale preservation
    if np.finfo(np.longdouble).maxexp > 1024:
        ld_r = np.array([[1.0, 2.0, -1.0, 0.5]], dtype=np.longdouble) * np.longdouble("1e-400")
        r_ld = audit_boundary_codec(ld_r, np.longdouble(0.5) * ld_r)
        assert r_ld["all_finite"] is True
        assert r_ld["roundtrip"]["complex_l2_rel"] == pytest.approx(0.5, abs=1e-12)
        _assert_strict_rfc8259_json(r_ld)


# =============================================================================================
# 3. End-to-End `observe()` + Offline Workbench HTML + Isolated Subprocess Independence
# =============================================================================================


def test_observe_renders_both_new_panels_and_valid_workbench_js(tmp_path: Path) -> None:
    rng = np.random.default_rng(91)
    s_real = rng.standard_normal((9, 16)) + 1j * rng.standard_normal((9, 16))
    s_rt = s_real + 0.1 * (rng.standard_normal((9, 16)) + 1j * rng.standard_normal((9, 16)))
    s_pred = s_real + 0.3 * (rng.standard_normal((9, 16)) + 1j * rng.standard_normal((9, 16)))
    code = np.zeros(32, dtype=np.float64)
    code[:4] = 1.0

    obs = observe(
        selection_funnel={
            "funnel_counts": {"generated": 500, "evicted_cap": 450, "evaluated": 50, "rejected": 40, "committed": 10},
            "null_funnel_counts": {"generated": 500, "evaluated": 500, "rejected": 500, "committed": 0},
            "memory_snapshots": [
                {"step": 0, "used_bytes": 2048, "cap_bytes": 4096},
                {"step": 1, "used_bytes": 4096, "cap_bytes": 4096},
            ],
            "scores": {"a->v": {"F_pred": [0.7, 0.8]}},
            "null_scores": {"a->v": {"F_pred": [0.1, 0.2]}},
        },
        boundary_codec={
            "s_real": s_real,
            "s_roundtrip": s_rt,
            "s_predicted": s_pred,
            "internal_code": code,
        },
        out_dir=tmp_path,
        name="stage9a_bench",
    )

    assert obs.selection_funnel is not None
    assert obs.boundary_codec is not None
    assert "selection_funnel" in obs.bundle["active_sections"]
    assert "boundary_codec" in obs.bundle["active_sections"]
    assert obs.paths["workbench_html"].is_file()
    assert obs.paths["numbers_json"].is_file()

    # Strict RFC-8259 JSON on disk
    raw_json = obs.paths["numbers_json"].read_text(encoding="utf-8")
    parsed = json.loads(raw_json, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert parsed["selection_funnel"]["summary"]["starvation_detected"] is True
    assert parsed["boundary_codec"]["code_compression"]["is_compressed_dense"] is True

    # Offline HTML contains both renderers and valid JS syntax
    html = obs.paths["workbench_html"].read_text(encoding="utf-8")
    assert "renderSelectionFunnel" in html
    assert "renderBoundaryCodec" in html

    if shutil.which("node") is not None:
        scripts = re.findall(r"<script>(.*?)</script>", html, flags=re.DOTALL)
        assert len(scripts) == 1
        js_file = tmp_path / "workbench_check.js"
        js_file.write_text(scripts[0], encoding="utf-8")
        proc = subprocess.run(["node", "--check", str(js_file)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Workbench JS syntax error:\n{proc.stderr}"

        bundle_match = re.search(
            r'<script type="application/json" id="bugscope-bundle">(.*?)</script>',
            html,
            flags=re.DOTALL,
        )
        assert bundle_match is not None
        bundle_file = tmp_path / "workbench_bundle.json"
        bundle_file.write_text(bundle_match.group(1), encoding="utf-8")

        # Execute the bundle script in Node with a minimal DOM shim to verify both new cards & tabs register cleanly.
        dom_runner = tmp_path / "workbench_dom_smoke.js"
        dom_runner.write_text(
            r"""
const fs = require("fs");
class FakeEl {
  constructor(tag) {
    this.tag = tag;
    this.children = [];
    this.attrs = {};
    this.dataset = {};
    this.style = {};
    this.className = "";
    this.textContent = "";
    this.classList = {
      _set: new Set(),
      add(c) { this._set.add(c); },
      remove(c) { this._set.delete(c); },
      toggle(c, f) { if (f) this._set.add(c); else this._set.delete(c); },
    };
  }
  get lastChild() { return this.children[this.children.length - 1]; }
  appendChild(c) { this.children.push(c); return c; }
  setAttribute(k, v) { this.attrs[k] = String(v); }
  addEventListener() {}
  querySelectorAll() { return []; }
}
const bundleEl = new FakeEl("script");
bundleEl.textContent = fs.readFileSync(process.argv[3], "utf8");
const roots = {
  "bugscope-bundle": bundleEl,
  "manifest-badges": new FakeEl("div"),
  "tab-bar": new FakeEl("div"),
  "workbench-root": new FakeEl("div"),
};
global.document = {
  getElementById: (id) => roots[id] || (roots[id] = new FakeEl("div")),
  createElement: (tag) => new FakeEl(tag),
  createElementNS: (_ns, tag) => new FakeEl(tag),
  querySelectorAll: () => [],
};
const src = fs.readFileSync(process.argv[2], "utf8");
new Function(src)();
const tabLabels = roots["tab-bar"].children.map((c) => c.textContent);
const badgeLabels = roots["manifest-badges"].children.map((c) => c.textContent);
const cardHeadings = roots["workbench-root"].children.map((card) => {
  const h = card.children.find((ch) => ch.tag === "h2");
  return h ? h.textContent : "";
});
if (!tabLabels.includes("Selection Funnel") || !tabLabels.includes("Boundary Codec")) {
  throw new Error("Missing tabs: " + JSON.stringify(tabLabels));
}
if (!badgeLabels.includes("ACTIVE:selection_funnel") || !badgeLabels.includes("ACTIVE:boundary_codec")) {
  throw new Error("Missing badges: " + JSON.stringify(badgeLabels));
}
if (!cardHeadings.some((h) => h.includes("Selection Funnel")) || !cardHeadings.some((h) => h.includes("Boundary Codec"))) {
  throw new Error("Missing cards: " + JSON.stringify(cardHeadings));
}
console.log("DOM_SMOKE_OK", JSON.stringify({ tabLabels, cardHeadings }));
""",
            encoding="utf-8",
        )
        run_proc = subprocess.run(
            ["node", str(dom_runner), str(js_file), str(bundle_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert run_proc.returncode == 0, f"Workbench DOM smoke failed:\n{run_proc.stderr}"
        assert "DOM_SMOKE_OK" in run_proc.stdout


def test_new_layers_isolated_subprocess_independence(tmp_path: Path) -> None:
    pkg_src = str(Path(__file__).resolve().parents[1] / "src")
    code = r"""
import numpy as np
import bugscope

f = bugscope.audit_selection_funnel({"generated": 100, "evicted_cap": 99, "evaluated": 1, "rejected": 1, "committed": 0})
assert f["summary"]["starvation_detected"] is True

rng = np.random.default_rng(3)
s = rng.standard_normal((6, 12)) + 1j * rng.standard_normal((6, 12))
b = bugscope.audit_boundary_codec(s, s * 0.5, internal_code=np.ones(8))
assert abs(b["roundtrip"]["mag_error_energy_share"] - 1.0) < 1e-12
print("ISOLATED_NEW_LAYERS_OK")
"""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["PYTHONPATH"] = pkg_src
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {pkg_src!r}); " + code],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ISOLATED_NEW_LAYERS_OK" in proc.stdout


def test_coderabbit_edge_cases_selection_and_boundary_codec(tmp_path: Path) -> None:
    # 1. api.observe deep-copies precomputed dicts so caller mutation cannot desync Observation
    pre_sf = audit_selection_funnel({"generated": 10, "evaluated": 10, "committed": 5, "rejected": 5})
    pre_bc = audit_boundary_codec(np.ones((3, 4), dtype=np.float64), np.ones((3, 4), dtype=np.float64))
    obs = observe(out_dir=tmp_path / "deep_copy", selection_funnel=pre_sf, boundary_codec=pre_bc)
    pre_sf["summary"]["committed"] = 9999
    pre_bc["roundtrip"]["exact_match"] = False
    assert obs.selection_funnel is not None and obs.selection_funnel["summary"]["committed"] == 5
    assert obs.boundary_codec is not None and obs.boundary_codec["roundtrip"]["exact_match"] is True

    # 2. Subnormal float64 norm preserved (not dropped to None)
    s_sub = np.array([1e-315, 0.0], dtype=np.float64)
    out_sub = audit_boundary_codec(s_sub, np.zeros_like(s_sub))
    assert out_sub["roundtrip"]["complex_l2_abs"] is not None
    assert np.isclose(out_sub["roundtrip"]["complex_l2_abs"], 1e-315, rtol=1e-6)

    # 3. Masked-out huge channel does NOT raise under np.seterr(all="raise")
    s_r = np.array([[1e308, 1e308], [1e-100, 2e-100]], dtype=np.float64)
    s_h = np.array([[1e308, 1e308], [1e-100, 1e-100]], dtype=np.float64)
    with np.errstate(all="raise"):
        out_masked = audit_boundary_codec(s_r, s_h, support_mask=np.array([False, True]))
    assert out_masked["roundtrip"]["complex_l2_abs"] is not None
    assert np.isclose(out_masked["roundtrip"]["complex_l2_abs"], 1e-100, rtol=1e-6)

    # 4. Small residual beside huge shared component preserved (exact_match=False, exact norm)
    s_big_a = np.array([1e308, 1e-100], dtype=np.float64)
    s_big_b = np.array([1e308, 0.0], dtype=np.float64)
    out_big = audit_boundary_codec(s_big_a, s_big_b)
    assert out_big["roundtrip"]["exact_match"] is False
    assert out_big["roundtrip"]["complex_l2_abs"] is not None
    assert np.isclose(out_big["roundtrip"]["complex_l2_abs"], 1e-100, rtol=1e-6)
    assert out_big["roundtrip"]["mag_error_energy_share"] == pytest.approx(1.0)

    # 5. Per-pair finiteness + masked n_bands on empty block when only s_predicted is non-finite
    s_clean = np.ones((3, 4), dtype=np.float64)
    s_pred_nan = np.ones((3, 4), dtype=np.float64)
    s_pred_nan[0, 0] = np.nan
    out_pf = audit_boundary_codec(
        s_clean,
        s_clean * 0.5,
        s_pred_nan,
        support_mask=np.array([False, True, True]),
    )
    assert out_pf["all_finite"] is False
    assert out_pf["non_finite_input"] is True
    assert out_pf["roundtrip"]["complex_l2_rel"] == pytest.approx(0.5)
    assert out_pf["predicted"]["complex_l2_rel"] is None
    assert out_pf["predicted"]["band_groups"]["low"]["n_bands"] == 0
    assert out_pf["predicted"]["band_groups"]["mid"]["n_bands"] == 1
    assert out_pf["predicted"]["band_groups"]["high"]["n_bands"] == 1

    # 6. Exact int64 threshold above 2**53 in _audit_code_compression
    code_i64 = np.array([2**53, 2**53 + 1, -(2**63)], dtype=np.int64)
    out_i64 = audit_boundary_codec(
        np.ones((2, 4), dtype=np.float64),
        np.ones((2, 4), dtype=np.float64),
        internal_code=code_i64,
        active_thresh=float(2**53),
    )
    assert out_i64["code_compression"]["active_code_count_mean"] == pytest.approx(2.0)

    # 7. Huge Python int funnel counts (10**309 / 10**309 == 1.0)
    big_n = 10**309
    out_huge_f = audit_selection_funnel({"generated": big_n, "evaluated": big_n, "committed": big_n})
    assert out_huge_f["funnel"]["eval_rate_of_generated"] == pytest.approx(1.0)
    assert out_huge_f["funnel"]["commit_rate_of_generated"] == pytest.approx(1.0)

    # 8. Extreme float64 scores (1e308 mean/std/median, 1e200 Cohen's d)
    out_ext_s = audit_selection_funnel(
        {"generated": 2, "evaluated": 2, "committed": 2},
        scores={"g": {"s": [1e308, 1e308]}},
    )
    assert out_ext_s["scores"]["observed"]["g"]["s"]["mean"] == pytest.approx(1e308)
    assert out_ext_s["scores"]["observed"]["g"]["s"]["std"] == pytest.approx(0.0)
    assert out_ext_s["scores"]["observed"]["g"]["s"]["median"] == pytest.approx(1e308)

    out_cd = audit_selection_funnel(
        {"generated": 2, "evaluated": 2, "committed": 2},
        scores={"g": {"s": [1e200, 2e200]}},
        null_scores={"g": {"s": [0.0, 0.0]}},
    )
    assert out_cd["scores"]["observed_vs_null"]["g"]["s"]["cohens_d"] == pytest.approx(3.0)

    # 9. Reused mutated snapshot dict generator + exact int64 byte cap above 2**53
    def _reused_snap_gen():
        d = {"step": 0, "used_bytes": 2**53, "cap_bytes": 2**53}
        yield d
        d["step"] = 1
        d["used_bytes"] = 2**53 + 1
        yield d

    out_mem = audit_selection_funnel(
        {"generated": 10, "evaluated": 10, "committed": 10},
        memory_snapshots=_reused_snap_gen(),
    )
    assert out_mem["memory"]["n_snapshots"] == 2
    assert out_mem["memory"]["series"]["steps"] == [0, 1]
    assert out_mem["memory"]["cap_exceeded_count"] == 1

