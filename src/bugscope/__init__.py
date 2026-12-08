"""`bugscope` — Universal, Architecture-Independent 3-Layer Read-Only Network Oscilloscope."""

from bugscope.analyzer import (
    analyze_architecture,
    analyze_callable_math_and_schematic,
    probe_empirical_math_properties,
)
from bugscope.atlas import (
    render_learning_trajectory,
    render_packet_atlas,
    render_selectivity_and_crossmodal,
    render_signal_oscilloscope,
)
from bugscope.contracts import (
    SCHEMATIC_NON_GEOMETRIC_NOTE,
    CaptureProvenance,
    ComputationalSchematic,
    EncoderAdapter,
    EncoderTrace,
    InterventionResult,
    InterventionSpec,
    LearningSnapshot,
    NetworkAdapter,
    NetworkPacketTrace,
    ReceptiveUnit,
    SchematicEdge,
    SchematicNode,
    SignalBatch,
    array_sha256,
    canonical_config_digest,
    make_readonly_copy,
    sanitize_for_strict_json,
    strip_private_keys,
)
from bugscope.frequency_layer import (
    compute_spectral_waterfall,
    measure_broadband_coherence,
    measure_thd_sfdr,
    measure_vna_bode,
    probe_precision_diff,
    probe_step_refinement,
)
from bugscope.learning_layer import inspect_learning_trajectory
from bugscope.mso_layer import (
    build_four_panel_boundary_flow,
    extract_mso_digital_lanes,
)
from bugscope.network_layer import (
    analyze_coupling_graph,
    analyze_cross_modal_overlap,
    analyze_operator_spectrum,
    analyze_receptive_fields_and_selectivity,
    audit_clipped_population_probes,
    audit_gating_utilization,
    audit_threshold_clipping,
    capture_packet_atlas,
    evaluate_operator_null_ensemble,
)
from bugscope.probes import (
    aggregate_scalar_runs,
    effective_svd_rank,
    gini_coefficient,
    pairwise_distance_preservation,
    pairwise_unit_cosine_stats,
    plain_cen_accuracy,
    probe_linear_and_knn,
    ridge_regression_r2,
    standardize_features_train_only,
    variance_explained_eta2,
    variance_explained_omega2,
    vec_diff_metrics,
)
from bugscope.signal_layer import (
    analyze_frequency_spectrum,
    audit_complex_phase_temporal_retention,
    audit_representation_resolution,
    generate_encoder_test_signals,
    inspect_encoder_trace,
    inspect_reconstruction_boundary,
    inspect_signal_packets,
    probe_encoder_test_signals,
)
from bugscope.suite import (
    aggregate_oscilloscope_runs,
    run_oscilloscope,
    select_representative_packet_indices,
)
from bugscope.taps import (
    TapRecord,
    TapRecorder,
    active_tap_recorder,
    compare_boundary_tensors,
    is_tap_active,
    summarize_boundary_flow,
    tap,
)
from bugscope.workbench import (
    build_workbench_bundle,
    render_workbench_html,
    save_workbench_html,
)

__all__ = [
    "SCHEMATIC_NON_GEOMETRIC_NOTE",
    "CaptureProvenance",
    "SchematicNode",
    "SchematicEdge",
    "ComputationalSchematic",
    "InterventionSpec",
    "InterventionResult",
    "TapRecord",
    "TapRecorder",
    "active_tap_recorder",
    "compare_boundary_tensors",
    "is_tap_active",
    "summarize_boundary_flow",
    "tap",
    "sanitize_for_strict_json",
    "inspect_reconstruction_boundary",
    "analyze_callable_math_and_schematic",
    "probe_empirical_math_properties",
    "analyze_architecture",
    "SignalBatch",
    "EncoderTrace",
    "ReceptiveUnit",
    "NetworkPacketTrace",
    "LearningSnapshot",
    "EncoderAdapter",
    "NetworkAdapter",
    "array_sha256",
    "canonical_config_digest",
    "make_readonly_copy",
    "strip_private_keys",
    "vec_diff_metrics",
    "effective_svd_rank",
    "pairwise_distance_preservation",
    "plain_cen_accuracy",
    "probe_linear_and_knn",
    "ridge_regression_r2",
    "standardize_features_train_only",
    "variance_explained_eta2",
    "variance_explained_omega2",
    "pairwise_unit_cosine_stats",
    "gini_coefficient",
    "aggregate_scalar_runs",
    "inspect_signal_packets",
    "inspect_encoder_trace",
    "generate_encoder_test_signals",
    "probe_encoder_test_signals",
    "audit_complex_phase_temporal_retention",
    "audit_representation_resolution",
    "analyze_frequency_spectrum",
    "capture_packet_atlas",
    "analyze_receptive_fields_and_selectivity",
    "analyze_cross_modal_overlap",
    "analyze_coupling_graph",
    "analyze_operator_spectrum",
    "evaluate_operator_null_ensemble",
    "audit_threshold_clipping",
    "audit_clipped_population_probes",
    "audit_gating_utilization",
    "inspect_learning_trajectory",
    "render_signal_oscilloscope",
    "render_packet_atlas",
    "render_selectivity_and_crossmodal",
    "render_learning_trajectory",
    "select_representative_packet_indices",
    "run_oscilloscope",
    "aggregate_oscilloscope_runs",
    "measure_vna_bode",
    "measure_broadband_coherence",
    "measure_thd_sfdr",
    "compute_spectral_waterfall",
    "probe_precision_diff",
    "probe_step_refinement",
    "extract_mso_digital_lanes",
    "build_four_panel_boundary_flow",
    "build_workbench_bundle",
    "render_workbench_html",
    "save_workbench_html",
    "audit_partial_resonance",
    "analyze_compartment_resonance",
    "audit_geometry_permutation",
    "render_long_capture",
    "observe",
    "Observation",
    "scramble_phase",
    "magnitude_only",
    "global_rotate",
    "coherent_downsample",
    "LAG_SIGN_CONVENTION",
    "DIAGNOSIS_THRESHOLDS",
    "probe_complex_lag_alignment",
    "audit_multihop_wave_relay",
    "CANONICAL_FUNNEL_STAGES",
    "PRE_EVAL_DROP_STAGES",
    "audit_selection_funnel",
    "audit_boundary_codec",
]

# ---------------------------------------------------------------------------------------------
# ADDITIVE AUDIT INSTRUMENTS (resonance_layer.py)
# Appended by a later audit. No existing instrument is imported, wrapped or modified here.
# Provides the three measurements the base scope lacked: partial resonance, compartment
# resonance (per-compartment frequency profile) and causal kernel-geometry permutation.
# ---------------------------------------------------------------------------------------------
from .api import Observation as Observation

# Composition layer: one call runs every instrument and writes an openable bundle.
from .api import observe as observe  # noqa: E402
from .boundary_codec_layer import (  # noqa: E402
    audit_boundary_codec as audit_boundary_codec,
)
from .capture_layer import coherent_downsample as coherent_downsample

# Long-capture renderer (capture_layer.py) — additive, no existing instrument touched.
from .capture_layer import render_long_capture as render_long_capture  # noqa: E402

# Experimental controls: stimuli that make a phase claim falsifiable.
from .controls import (  # noqa: E402
    global_rotate as global_rotate,
)
from .controls import (
    magnitude_only as magnitude_only,
)
from .controls import (
    scramble_phase as scramble_phase,
)
from .relay_layer import (  # noqa: E402
    DIAGNOSIS_THRESHOLDS as DIAGNOSIS_THRESHOLDS,
)
from .relay_layer import (
    LAG_SIGN_CONVENTION as LAG_SIGN_CONVENTION,
)
from .relay_layer import (
    audit_multihop_wave_relay as audit_multihop_wave_relay,
)
from .relay_layer import (
    probe_complex_lag_alignment as probe_complex_lag_alignment,
)
from .resonance_layer import (  # noqa: E402
    analyze_compartment_resonance as analyze_compartment_resonance,
)
from .resonance_layer import (
    audit_geometry_permutation as audit_geometry_permutation,
)
from .resonance_layer import (
    audit_partial_resonance as audit_partial_resonance,
)
from .selection_layer import (  # noqa: E402
    CANONICAL_FUNNEL_STAGES as CANONICAL_FUNNEL_STAGES,
)
from .selection_layer import (
    PRE_EVAL_DROP_STAGES as PRE_EVAL_DROP_STAGES,
)
from .selection_layer import (
    audit_selection_funnel as audit_selection_funnel,
)
