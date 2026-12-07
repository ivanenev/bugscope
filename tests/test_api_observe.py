"""Integration tests for `bugscope.observe` — the one call that composes every instrument.

These are deliberately end-to-end: they assert that files exist, that the JSON is strict, and that
the produced images are not blank. A unit-level mock of the renderers would pass even if the
composition were broken, which is the failure this file exists to catch.
"""

from __future__ import annotations

import json

import matplotlib.image as mpimg
import numpy as np
import pytest

from bugscope import observe
from bugscope.atlas import render_signal_oscilloscope
from bugscope.contracts import EncoderTrace


def _packets(n=6, D=8, T=12, f=0.1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n * T)
    base = np.exp(2j * np.pi * f * t)
    frames = []
    for i in range(n):
        fr = np.tile(base[i * T:(i + 1) * T], (D, 1)).astype(np.complex128)
        fr *= np.linspace(1.0, 0.5, D)[:, None]
        frames.append(fr)
    return np.stack(frames, axis=0) + 1e-6 * rng.standard_normal((n, D, T))


def _kernels(M=5, D=8, Lw=6, seed=1):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((M, D, Lw)) + 1j * rng.standard_normal((M, D, Lw))


def test_observe_packets_only_writes_openable_bundle(tmp_path):
    obs = observe(packets={"audio": _packets()}, out_dir=tmp_path, name="enc",
                  max_frames=6, max_cols=256)

    assert obs.paths["workbench_html"].is_file()
    assert obs.paths["numbers_json"].is_file()
    assert obs.paths["capture_audio"].is_file()

    html = obs.paths["workbench_html"].read_text()
    assert "renderCaptures" in html and "renderMetrics" in html
    assert "captures" in obs.bundle["active_sections"]

    # the strip must actually contain ink
    img = mpimg.imread(obs.paths["capture_audio"])
    assert img.size > 10_000
    assert np.unique(np.round(img.reshape(-1, img.shape[-1])[:, :3], 3), axis=0).shape[0] > 20


def test_observe_declares_omitted_layers_instead_of_faking_them(tmp_path):
    obs = observe(packets={"audio": _packets()}, out_dir=tmp_path, name="enc",
                  max_frames=4, max_cols=128)
    assert obs.numbers["oscilloscope_supplied"] is False
    assert "provide both `batches` and `network`" in obs.numbers["oscilloscope_omitted_because"]
    assert obs.oscilloscope is None
    # the reason must also be readable in the rendered page, not only in the JSON
    html = obs.paths["workbench_html"].read_text()
    assert "omitted layers" in html
    assert "provide both" in html


def test_observe_carries_supplied_metrics_into_the_panel(tmp_path):
    obs = observe(packets={"audio": _packets()}, out_dir=tmp_path, name="enc",
                  metrics={"encoder": {"mag_max": 1.25, "phase_std": None},
                           "decoder": {"mse": 0.031}},
                  max_frames=4, max_cols=128)
    titles = [g["title"] for g in obs.bundle["sections"]["metrics"]["groups"]]
    assert "supplied metrics" in titles
    rows = dict(obs.bundle["sections"]["metrics"]["groups"][0]["rows"])
    assert rows["encoder.mag_max"] == pytest.approx(1.25)
    assert rows["encoder.phase_std"] is None
    assert rows["decoder.mse"] == pytest.approx(0.031)


def test_observe_runs_the_three_resonance_instruments(tmp_path):
    k = _kernels()
    acts = np.abs(np.random.default_rng(2).standard_normal((40, 6)))

    def forward(kern: np.ndarray) -> np.ndarray:
        return np.array([float(np.sum(np.abs(x) ** 2)) for x in kern])

    obs = observe(packets={"audio": _packets()}, out_dir=tmp_path, name="enc",
                  kernels=k, activations=acts, forward_fn=forward,
                  max_frames=4, max_cols=128)

    res = obs.resonance
    assert "compartment_profile" in res and "partial_resonance" in res
    assert "geometry_permutation" in res
    # identity permutation must be exactly inert, or the whole audit is void
    assert res["geometry_permutation"]["deterministic_baseline"] is True
    assert res["geometry_permutation"]["per_mode"]["identity"]["rel_l2"] == 0.0
    titles = [g["title"] for g in obs.bundle["sections"]["metrics"]["groups"]]
    assert "resonance" in titles


def test_numbers_json_is_strict_rfc8259(tmp_path):
    obs = observe(packets={"audio": _packets()}, out_dir=tmp_path, name="enc",
                  kernels=_kernels(), activations=np.zeros((3, 4)),
                  max_frames=4, max_cols=128)
    text = obs.paths["numbers_json"].read_text()
    json.loads(text, parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))
    assert "NaN" not in text and "Infinity" not in text


def test_observe_rejects_non_3d_packets(tmp_path):
    with pytest.raises(ValueError):
        observe(packets={"audio": np.zeros((4, 5))}, out_dir=tmp_path, name="bad")


def test_atlas_signal_oscilloscope_smoke(tmp_path):
    """The atlas port must keep producing ink, not a blank canvas."""
    D, T, B = 8, 24, 2
    rng = np.random.default_rng(5)
    raw = rng.standard_normal((B, 32))
    out = np.exp(2j * np.pi * 0.1 * np.arange(D * T)).reshape(D, T)
    trace = EncoderTrace(
        raw_input=raw,
        intermediates={"stage1": np.abs(raw)[:, None, :]},
        output=np.stack([out] * B),
    )
    p = render_signal_oscilloscope({"encoder_name": "probe", "_trace": trace}, None,
                                   tmp_path / "atlas.png", title="smoke")
    assert p.is_file() and p.stat().st_size > 10_000
    img = mpimg.imread(p)
    assert np.unique(np.round(img.reshape(-1, img.shape[-1])[:, :3], 3), axis=0).shape[0] > 10


def test_observe_rejects_private_metric_labels(tmp_path):
    """`_`-prefixed keys are stripped by the strict-JSON sanitiser, so they must be refused."""
    with pytest.raises(ValueError, match="reserved '_' prefix"):
        observe(packets={"a": _packets(n=2)}, out_dir=tmp_path, name="bad",
                metrics={"ok": 1.0, "_hidden": 0.9})
    with pytest.raises(ValueError, match="reserved '_' prefix"):
        observe(packets={"a": _packets(n=2)}, out_dir=tmp_path, name="bad",
                metrics={"outer": {"_inner": 1}})


def test_observe_rejects_private_fields_in_dataclass_metrics(tmp_path):
    """The sanitiser also expands dataclasses and structured arrays, so the guard must too."""
    import dataclasses

    @dataclasses.dataclass(frozen=True)
    class LayerMetrics:
        keep: float
        _priv: float

    with pytest.raises(ValueError, match="reserved '_' prefix"):
        observe(packets={"a": _packets(n=2)}, out_dir=tmp_path, name="bad",
                metrics={"layer": LayerMetrics(keep=1.0, _priv=2.0)})

    struct = np.zeros(1, dtype=[("ok", "f8"), ("_secret", "f8")])
    with pytest.raises(ValueError, match="reserved '_' prefix"):
        observe(packets={"a": _packets(n=2)}, out_dir=tmp_path, name="bad",
                metrics={"rows": struct})

    # sets and object-dtype arrays are expanded by the sanitiser too
    with pytest.raises(ValueError, match="reserved '_' prefix"):
        observe(packets={"a": _packets(n=2)}, out_dir=tmp_path, name="bad",
                metrics={"s": {LayerMetrics(keep=1.0, _priv=2.0)}})
    with pytest.raises(ValueError, match="reserved '_' prefix"):
        observe(packets={"a": _packets(n=2)}, out_dir=tmp_path, name="bad",
                metrics={"od": np.array([{"_x": 1.0}], dtype=object)})


def test_identity_encoder_is_flagged_as_a_degenerate_phase_panel():
    """A pass-through wrapper renders a flat phase panel that looks like a measurement.

    The suite must say so, otherwise the figure is a fake.
    """
    from bugscope.signal_layer import inspect_encoder_trace

    class _Identity:
        name = "identity_probe"

        def input_spec(self):
            return {"domain": "packet", "shape": (4, 6)}

        def trace_batch(self, raw):
            from bugscope.contracts import EncoderTrace
            arr = np.asarray(raw)
            return EncoderTrace(raw_input=arr, intermediates={}, output=arr.astype(np.complex128))

    class _Real:
        name = "real_probe"

        def input_spec(self):
            return {"domain": "packet", "shape": (2, 4, 6)}

        def trace_batch(self, raw):
            from bugscope.contracts import EncoderTrace
            arr = np.asarray(raw)
            return EncoderTrace(raw_input=arr, intermediates={}, output=arr.astype(np.complex128))

    packets = np.abs(_packets(n=2)).astype(np.complex128)          # real-valued "complex" data
    rep_id = inspect_encoder_trace(_Identity(), packets)
    assert rep_id["output_phase_unique_values"] == 1
    assert rep_id["degenerate_phase_panel"] is True

    genuine = _packets(n=2)
    rep_real = inspect_encoder_trace(_Real(), genuine)
    assert rep_real["output_phase_unique_values"] > 2
    assert rep_real["degenerate_phase_panel"] is False
