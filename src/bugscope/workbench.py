"""Self-contained, offline, zero-CDN interactive HTML/SVG/Canvas Oscilloscope Workbench.

Renders any combination of Stage 1 and Stage 2 `bugscope` measurements (4-panel boundary flow,
VNA Bode / group delay / coherence, THD/SFDR spectrum, spectral waterfall with magnitude-masked
phase toggle, MSO digital logic lanes, computational schematic, and opt-in precision/refinement
probes) into a single archivable HTML file with zero external network dependencies.
"""

from __future__ import annotations

import html as _html
import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

from bugscope.contracts import (
    SCHEMATIC_NON_GEOMETRIC_NOTE,
    ComputationalSchematic,
    sanitize_for_strict_json,
)

_SECTION_KEYS = (
    "four_panel_flow",
    "vna_bode",
    "broadband_coherence",
    "thd_sfdr",
    "spectral_waterfall",
    "mso_lanes",
    "relay_alignment",
    "selection_funnel",
    "boundary_codec",
    "architecture_analysis",
    "precision_diff",
    "step_refinement",
    "captures",
    "metrics",
)


def _normalize_section(obj: Any) -> Any:
    if isinstance(obj, ComputationalSchematic):
        return obj.to_dict()
    if isinstance(obj, Mapping):
        out: Dict[str, Any] = {}
        for k, v in obj.items():
            if isinstance(v, ComputationalSchematic):
                out[str(k)] = v.to_dict()
            else:
                out[str(k)] = v
        return out
    return obj


def build_workbench_bundle(
    *,
    title: str = "bugscope — Architecture-Independent Oscilloscope Workbench",
    four_panel_flow: Optional[Mapping[str, Any]] = None,
    vna_bode: Optional[Mapping[str, Any]] = None,
    broadband_coherence: Optional[Mapping[str, Any]] = None,
    thd_sfdr: Optional[Mapping[str, Any]] = None,
    spectral_waterfall: Optional[Mapping[str, Any]] = None,
    mso_lanes: Optional[Mapping[str, Any]] = None,
    relay_alignment: Optional[Mapping[str, Any]] = None,
    selection_funnel: Optional[Mapping[str, Any]] = None,
    boundary_codec: Optional[Mapping[str, Any]] = None,
    architecture_analysis: Optional[Mapping[str, Any]] = None,
    precision_diff: Optional[Mapping[str, Any]] = None,
    step_refinement: Optional[Mapping[str, Any]] = None,
    captures: Optional[Mapping[str, Any]] = None,
    metrics: Optional[Mapping[str, Any]] = None,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble a strictly sanitized workbench payload declaring ACTIVE vs OMITTED sections."""
    sections: Dict[str, Any] = {
        "four_panel_flow": _normalize_section(four_panel_flow) if four_panel_flow is not None else None,
        "vna_bode": _normalize_section(vna_bode) if vna_bode is not None else None,
        "broadband_coherence": _normalize_section(broadband_coherence) if broadband_coherence is not None else None,
        "thd_sfdr": _normalize_section(thd_sfdr) if thd_sfdr is not None else None,
        "spectral_waterfall": _normalize_section(spectral_waterfall) if spectral_waterfall is not None else None,
        "mso_lanes": _normalize_section(mso_lanes) if mso_lanes is not None else None,
        "relay_alignment": _normalize_section(relay_alignment) if relay_alignment is not None else None,
        "selection_funnel": _normalize_section(selection_funnel) if selection_funnel is not None else None,
        "boundary_codec": _normalize_section(boundary_codec) if boundary_codec is not None else None,
        "architecture_analysis": _normalize_section(architecture_analysis) if architecture_analysis is not None else None,
        "precision_diff": _normalize_section(precision_diff) if precision_diff is not None else None,
        "step_refinement": _normalize_section(step_refinement) if step_refinement is not None else None,
        "captures": _normalize_section(captures) if captures is not None else None,
        "metrics": _normalize_section(metrics) if metrics is not None else None,
    }
    active_sections: List[str] = [k for k in _SECTION_KEYS if sections[k] is not None]
    omitted_sections: List[str] = [k for k in _SECTION_KEYS if sections[k] is None]

    return sanitize_for_strict_json({
        "kind": "bugscope_workbench_bundle",
        "schema_version": "2.0",
        "title": str(title),
        "active_sections": active_sections,
        "omitted_sections": omitted_sections,
        "schematic_disclaimer": SCHEMATIC_NON_GEOMETRIC_NOTE,
        "metadata": dict(metadata) if metadata is not None else {},
        "sections": sections,
    })


def _safe_json_for_html_script(payload: Any) -> str:
    """Serialize strictly to RFC 8259 JSON and escape HTML/JS script-breakout characters."""
    clean = sanitize_for_strict_json(payload)
    raw = json.dumps(clean, allow_nan=False, separators=(",", ":"))
    return (
        raw.replace("&", "\\u0026")
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def render_workbench_html(
    bundle: Mapping[str, Any],
    *,
    title: Optional[str] = None,
) -> str:
    """Render a 100% offline, zero-CDN interactive HTML/SVG/Canvas oscilloscope workbench."""
    if bundle.get("kind") == "bugscope_workbench_bundle" and "sections" in bundle:
        normalized = dict(bundle)
        if title is not None:
            normalized["title"] = str(title)
    else:
        normalized = build_workbench_bundle(
            title=str(title or bundle.get("title") or "bugscope — Oscilloscope Workbench"),
            four_panel_flow=bundle.get("four_panel_flow"),
            vna_bode=bundle.get("vna_bode"),
            broadband_coherence=bundle.get("broadband_coherence"),
            thd_sfdr=bundle.get("thd_sfdr"),
            spectral_waterfall=bundle.get("spectral_waterfall"),
            mso_lanes=bundle.get("mso_lanes"),
            relay_alignment=bundle.get("relay_alignment"),
            selection_funnel=bundle.get("selection_funnel"),
            boundary_codec=bundle.get("boundary_codec"),
            architecture_analysis=bundle.get("architecture_analysis"),
            precision_diff=bundle.get("precision_diff"),
            step_refinement=bundle.get("step_refinement"),
            captures=bundle.get("captures"),
            metrics=bundle.get("metrics"),
            metadata=bundle.get("metadata"),
        )

    safe_title = _html.escape(str(normalized.get("title", "bugscope Workbench")), quote=True)
    safe_json = _safe_json_for_html_script(normalized)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{safe_title}</title>
<style>
:root {{
  --bg: #0b0f17;
  --panel: #121826;
  --panel-alt: #182032;
  --border: #26324a;
  --text: #e6edf7;
  --muted: #8ea0be;
  --accent: #38bdf8;
  --accent2: #a78bfa;
  --ok: #34d399;
  --warn: #fbbf24;
  --err: #f87171;
  --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --sans: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
}}
* {{ box-sizing: border-box; }}
body {{
  margin: 0;
  background: var(--bg);
  color: var(--text);
  font-family: var(--sans);
  line-height: 1.45;
}}
header {{
  padding: 16px 24px;
  border-bottom: 1px solid var(--border);
  background: var(--panel);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 12px;
}}
header h1 {{
  margin: 0;
  font-size: 1.15rem;
  font-weight: 650;
  letter-spacing: 0.01em;
}}
.badge-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
}}
.badge {{
  font-family: var(--mono);
  font-size: 0.72rem;
  padding: 2px 8px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--panel-alt);
  color: var(--muted);
}}
.badge.active {{ border-color: rgba(52, 211, 153, 0.5); color: var(--ok); }}
.badge.omitted {{ opacity: 0.65; }}
nav.tabs {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  padding: 10px 24px;
  border-bottom: 1px solid var(--border);
  background: #0e1420;
}}
nav.tabs button {{
  background: var(--panel);
  color: var(--muted);
  border: 1px solid var(--border);
  border-radius: 6px;
  padding: 5px 11px;
  font-size: 0.8rem;
  cursor: pointer;
}}
nav.tabs button.selected {{
  background: var(--accent);
  color: #08101c;
  border-color: var(--accent);
  font-weight: 600;
}}
main {{
  padding: 20px 24px 48px;
  max-width: 1440px;
  margin: 0 auto;
  display: grid;
  gap: 18px;
}}
.card {{
  background: var(--panel);
  border: 1px solid var(--border);
  border-radius: 10px;
  padding: 16px 18px;
}}
.card h2 {{
  margin: 0 0 10px;
  font-size: 1.0rem;
  color: var(--accent);
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 8px;
}}
.card h3 {{
  margin: 12px 0 6px;
  font-size: 0.86rem;
  color: var(--text);
}}
.grid-2 {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(360px, 1fr));
  gap: 14px;
}}
.kpi-row {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  margin-bottom: 12px;
}}
.kpi {{
  background: var(--panel-alt);
  border: 1px solid var(--border);
  border-radius: 8px;
  padding: 8px 12px;
  min-width: 130px;
}}
.kpi .label {{ font-size: 0.7rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
.kpi .val {{ font-family: var(--mono); font-size: 0.96rem; margin-top: 2px; color: var(--text); }}
.note {{
  font-size: 0.78rem;
  color: var(--muted);
  background: var(--panel-alt);
  border-left: 3px solid var(--accent2);
  padding: 8px 10px;
  border-radius: 4px;
  margin: 8px 0;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  font-family: var(--mono);
  font-size: 0.76rem;
}}
th, td {{
  border-bottom: 1px solid var(--border);
  padding: 5px 8px;
  text-align: left;
}}
th {{ color: var(--muted); font-weight: 600; }}
svg.plot {{
  width: 100%;
  height: auto;
  display: block;
  background: #0a0f18;
  border: 1px solid var(--border);
  border-radius: 6px;
}}
canvas.waterfall {{
  width: 100%;
  height: 240px;
  display: block;
  background: #0a0f18;
  border: 1px solid var(--border);
  border-radius: 6px;
  image-rendering: pixelated;
}}
.controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 8px;
  align-items: center;
  margin-bottom: 8px;
  font-size: 0.8rem;
}}
.controls button {{
  background: var(--panel-alt);
  color: var(--text);
  border: 1px solid var(--border);
  border-radius: 5px;
  padding: 4px 10px;
  cursor: pointer;
  font-size: 0.78rem;
}}
.controls button.active {{
  border-color: var(--accent);
  color: var(--accent);
}}
.readout {{
  font-family: var(--mono);
  font-size: 0.75rem;
  color: var(--muted);
}}
</style>
</head>
<body>
<header>
  <div>
    <h1>{safe_title}</h1>
    <div id="meta-line" class="readout">Offline standalone bugscope workbench (zero external dependencies)</div>
  </div>
  <div id="manifest-badges" class="badge-row"></div>
</header>
<nav id="tab-bar" class="tabs"></nav>
<main id="workbench-root"></main>

<script type="application/json" id="bugscope-bundle">{safe_json}</script>
<script>
(function() {{
  "use strict";
  const bundle = JSON.parse(document.getElementById("bugscope-bundle").textContent);
  const sections = bundle.sections || {{}};
  const root = document.getElementById("workbench-root");
  const badgesEl = document.getElementById("manifest-badges");
  const tabBar = document.getElementById("tab-bar");

  function fmt(v, digits) {{
    if (v === null || v === undefined) return "null";
    if (typeof v === "boolean") return v ? "true" : "false";
    if (typeof v === "number") {{
      if (!Number.isFinite(v)) return "null";
      if (Math.abs(v) !== 0 && (Math.abs(v) < 1e-3 || Math.abs(v) >= 1e5)) {{
        return v.toExponential(digits === undefined ? 3 : digits);
      }}
      return v.toFixed(digits === undefined ? 4 : digits);
    }}
    return String(v);
  }}

  function el(tag, attrs, children) {{
    const node = document.createElement(tag);
    if (attrs) {{
      for (const [k, v] of Object.entries(attrs)) {{
        if (k === "className") node.className = v;
        else if (k === "textContent") node.textContent = v;
        else node.setAttribute(k, String(v));
      }}
    }}
    if (children) {{
      for (const ch of children) {{
        if (ch !== null && ch !== undefined) node.appendChild(ch);
      }}
    }}
    return node;
  }}

  function svgEl(tag, attrs) {{
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    if (attrs) {{
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    }}
    return node;
  }}

  function kpi(label, val) {{
    return el("div", {{ className: "kpi" }}, [
      el("div", {{ className: "label", textContent: label }}),
      el("div", {{ className: "val", textContent: val }})
    ]);
  }}

  function lineChartSVG(xs, ys, opts) {{
    const W = 540, H = 200, padL = 52, padR = 16, padT = 18, padB = 28;
    const svg = svgEl("svg", {{ class: "plot", viewBox: "0 0 " + W + " " + H }});
    const color = (opts && opts.color) || "#38bdf8";
    const title = (opts && opts.title) || "";
    const maskedFlags = (opts && opts.validFlags) || null;

    const validPts = [];
    for (let i = 0; i < xs.length; i++) {{
      if (xs[i] !== null && ys[i] !== null && Number.isFinite(xs[i]) && Number.isFinite(ys[i])) {{
        validPts.push([xs[i], ys[i], i]);
      }}
    }}
    svg.appendChild(svgEl("text", {{ x: padL, y: 13, fill: "#8ea0be", "font-size": 10, "font-family": "monospace" }}));
    svg.lastChild.textContent = title;
    if (validPts.length === 0) {{
      const txt = svgEl("text", {{ x: W / 2, y: H / 2, fill: "#8ea0be", "text-anchor": "middle", "font-size": 11 }});
      txt.textContent = "No finite samples (all masked or null)";
      svg.appendChild(txt);
      return svg;
    }}

    let xMin = Infinity, xMax = -Infinity;
    for (let i = 0; i < xs.length; i++) {{
      const xv = xs[i];
      if (xv !== null && Number.isFinite(xv)) {{
        if (xv < xMin) xMin = xv;
        if (xv > xMax) xMax = xv;
      }}
    }}
    let yMin = Infinity, yMax = -Infinity;
    for (let i = 0; i < validPts.length; i++) {{
      const yv = validPts[i][1];
      if (yv < yMin) yMin = yv;
      if (yv > yMax) yMax = yv;
    }}
    if (opts && opts.yMin !== undefined) yMin = opts.yMin;
    if (opts && opts.yMax !== undefined) yMax = opts.yMax;

    const xSpan = xMax - xMin;
    const ySpan = yMax - yMin;
    const sx = (xSpan > 0 && Number.isFinite(xSpan))
      ? (v => padL + ((v - xMin) / xSpan) * (W - padL - padR))
      : (() => (padL + W - padR) / 2);
    const sy = (ySpan > 0 && Number.isFinite(ySpan))
      ? (v => (H - padB) - ((v - yMin) / ySpan) * (H - padT - padB))
      : (() => (padT + H - padB) / 2);

    for (let g = 0; g <= 4; g++) {{
      const gy = padT + (g / 4) * (H - padT - padB);
      const yv = (ySpan > 0 && Number.isFinite(ySpan)) ? (yMax - (g / 4) * ySpan) : yMin;
      svg.appendChild(svgEl("line", {{ x1: padL, y1: gy, x2: W - padR, y2: gy, stroke: "#1f2a40", "stroke-width": 1 }}));
      const lbl = svgEl("text", {{ x: padL - 5, y: gy + 3, fill: "#8ea0be", "text-anchor": "end", "font-size": 9, "font-family": "monospace" }});
      lbl.textContent = fmt(yv, 2);
      svg.appendChild(lbl);
    }}

    if (maskedFlags) {{
      for (let i = 0; i < xs.length; i++) {{
        if (!maskedFlags[i] && xs[i] !== null) {{
          const px = sx(xs[i]);
          svg.appendChild(svgEl("line", {{
            x1: px, y1: padT, x2: px, y2: H - padB,
            stroke: "rgba(248,113,113,0.18)", "stroke-width": 4
          }}));
        }}
      }}
    }}

    let dPath = "";
    let penDown = false;
    for (let i = 0; i < xs.length; i++) {{
      const ok = xs[i] !== null && ys[i] !== null && Number.isFinite(xs[i]) && Number.isFinite(ys[i]);
      if (!ok) {{ penDown = false; continue; }}
      dPath += (penDown ? "L" : "M") + sx(xs[i]).toFixed(1) + "," + sy(ys[i]).toFixed(1) + " ";
      penDown = true;
    }}
    if (dPath) {{
      svg.appendChild(svgEl("path", {{ d: dPath, fill: "none", stroke: color, "stroke-width": 1.8 }}));
    }}
    for (const [xv, yv] of validPts) {{
      if (validPts.length <= 64) {{
        svg.appendChild(svgEl("circle", {{ cx: sx(xv), cy: sy(yv), r: 2.3, fill: color }}));
      }}
    }}
    const xLbl0 = svgEl("text", {{ x: padL, y: H - 8, fill: "#8ea0be", "font-size": 9, "font-family": "monospace" }});
    xLbl0.textContent = fmt(xMin, 2);
    svg.appendChild(xLbl0);
    const xLbl1 = svgEl("text", {{ x: W - padR, y: H - 8, fill: "#8ea0be", "text-anchor": "end", "font-size": 9, "font-family": "monospace" }});
    xLbl1.textContent = fmt(xMax, 2);
    svg.appendChild(xLbl1);
    return svg;
  }}

  function msoDiagramSVG(msoData) {{
    const names = (msoData && msoData.lane_names) || [];
    const lanes = (msoData && msoData.lanes) || {{}};
    const rowH = 30, padL = 130, padR = 16, padT = 14, W = 720;
    const H = padT + Math.max(1, names.length) * rowH + 14;
    const svg = svgEl("svg", {{ class: "plot", viewBox: "0 0 " + W + " " + H }});
    if (names.length === 0) return svg;

    names.forEach((name, rIdx) => {{
      const lane = lanes[name];
      const states = (lane && lane.states) || [];
      const yBase = padT + rIdx * rowH;
      const yHi = yBase + 6, yLo = yBase + rowH - 8;
      const lbl = svgEl("text", {{ x: 8, y: yBase + 18, fill: "#e6edf7", "font-size": 10, "font-family": "monospace" }});
      lbl.textContent = name.slice(0, 18);
      svg.appendChild(lbl);
      const n = states.length;
      if (n === 0) return;
      const cellW = (W - padL - padR) / Math.max(1, n);
      let pathD = "";
      let prevY = null;
      for (let i = 0; i < n; i++) {{
        const st = states[i];
        const x0 = padL + i * cellW;
        const x1 = x0 + cellW;
        if (st === null) {{
          svg.appendChild(svgEl("rect", {{ x: x0, y: yHi, width: Math.max(2, cellW), height: yLo - yHi, fill: "rgba(248,113,113,0.4)" }}));
          prevY = null;
          continue;
        }}
        const y = st === 1 ? yHi : yLo;
        if (prevY === null) pathD += "M" + x0.toFixed(1) + "," + y.toFixed(1) + " ";
        else if (prevY !== y) pathD += "L" + x0.toFixed(1) + "," + y.toFixed(1) + " ";
        pathD += "L" + x1.toFixed(1) + "," + y.toFixed(1) + " ";
        prevY = y;
      }}
      if (pathD) {{
        const col = name.includes("fault") || name.includes("alarm") ? "#f87171" : "#34d399";
        svg.appendChild(svgEl("path", {{ d: pathD, fill: "none", stroke: col, "stroke-width": 1.8 }}));
      }}
    }});
    return svg;
  }}

  function renderFourPanel(data) {{
    const card = el("section", {{ className: "card", "data-section": "four_panel_flow" }});
    card.appendChild(el("h2", {{ textContent: "4-Panel Boundary Flow (" + data.n_stages + " stages)" }}));
    const grid = el("div", {{ className: "grid-2" }});

    const stages = (data.panel1_envelope_flow && data.panel1_envelope_flow.stages) || [];
    const seqs = stages.map((_, i) => i);
    const rmsDb = stages.map(s => s.rms_db);
    grid.appendChild(el("div", null, [
      el("h3", {{ textContent: "Panel 1: Envelope / RMS (dB)" }}),
      lineChartSVG(seqs, rmsDb, {{ title: "RMS dB vs stage index", color: "#38bdf8" }})
    ]));

    const trans = (data.panel2_boundary_transfer && data.panel2_boundary_transfer.transitions) || [];
    const tIdx = trans.map((_, i) => i);
    const relL2 = trans.map(t => t.rel_l2_change);
    grid.appendChild(el("div", null, [
      el("h3", {{ textContent: "Panel 2: Boundary Transfer (rel_l2_change)" }}),
      lineChartSVG(tIdx, relL2, {{ title: "Relative L2 change across transitions", color: "#a78bfa" }})
    ]));

    const spStages = (data.panel3_spectral_summary && data.panel3_spectral_summary.stages) || [];
    const spTbl = el("table", null, [
      el("thead", null, [el("tr", null, [
        el("th", {{ textContent: "Stage" }}),
        el("th", {{ textContent: "Dom Hz" }}),
        el("th", {{ textContent: "Centroid Hz" }}),
        el("th", {{ textContent: "Flatness" }}),
        el("th", {{ textContent: "Masked Phase (rad)" }})
      ])]),
      el("tbody", null, spStages.map(s => el("tr", null, [
        el("td", {{ textContent: s.name }}),
        el("td", {{ textContent: fmt(s.dominant_freq_hz, 3) }}),
        el("td", {{ textContent: fmt(s.spectral_centroid_hz, 3) }}),
        el("td", {{ textContent: fmt(s.spectral_flatness, 4) }}),
        el("td", {{ textContent: fmt(s.dominant_phase_rad, 3) }})
      ])))
    ]);
    grid.appendChild(el("div", null, [
      el("h3", {{ textContent: "Panel 3: Spectral & Magnitude-Masked Phase Summary" }}),
      spTbl
    ]));

    const healthMso = data.panel4_mso_digital_lanes && data.panel4_mso_digital_lanes.stage_health_lanes;
    grid.appendChild(el("div", null, [
      el("h3", {{ textContent: "Panel 4: MSO Digital Health Lanes" }}),
      msoDiagramSVG(healthMso)
    ]));

    card.appendChild(grid);
    return card;
  }}

  function renderVnaBode(data) {{
    const card = el("section", {{ className: "card", "data-section": "vna_bode" }});
    card.appendChild(el("h2", {{ textContent: "VNA Bode & Group Delay (fs=" + fmt(data.sample_rate, 1) + " Hz)" }}));
    card.appendChild(el("div", {{ className: "kpi-row" }}, [
      kpi("Points", String((data.frequencies_hz || []).length)),
      kpi("Peak |H|", fmt(data.peak_magnitude, 4)),
      kpi("Read-Only", fmt(data.read_only_ok)),
      kpi("All Finite", fmt(data.all_finite)),
      kpi("Coherent Bins", fmt(data.coherent_bins))
    ]));
    const grid = el("div", {{ className: "grid-2" }});
    const freqs = data.frequencies_hz || [];
    grid.appendChild(lineChartSVG(freqs, data.magnitude_db || [], {{ title: "Magnitude |H(f)| (dB)", color: "#38bdf8" }}));
    grid.appendChild(lineChartSVG(freqs, data.phase_deg || [], {{
      title: "Magnitude-Masked Phase (deg; red bands = masked)",
      color: "#a78bfa",
      validFlags: data.phase_valid || []
    }}));
    grid.appendChild(lineChartSVG(freqs, data.group_delay_samples || [], {{
      title: "Group Delay (samples, contiguous valid runs only)",
      color: "#34d399",
      validFlags: data.phase_valid || []
    }}));
    grid.appendChild(lineChartSVG(freqs, data.fundamental_fidelity || [], {{
      title: "Single-Tone Fundamental Fidelity [0, 1]",
      color: "#fbbf24",
      yMin: 0.0,
      yMax: 1.05
    }}));
    card.appendChild(grid);
    if (data.fidelity_note) {{
      card.appendChild(el("div", {{ className: "note", textContent: data.fidelity_note }}));
    }}
    return card;
  }}

  function renderCoherence(data) {{
    const card = el("section", {{ className: "card", "data-section": "broadband_coherence" }});
    card.appendChild(el("h2", {{ textContent: "Broadband Welch Coherence (segments=" + data.n_segments + ")" }}));
    const freqs = data.frequencies_hz || [];
    const grid = el("div", {{ className: "grid-2" }});
    grid.appendChild(lineChartSVG(freqs, data.coherence || [], {{
      title: "Magnitude-Squared Coherence gamma^2(f)",
      color: "#34d399",
      yMin: 0.0,
      yMax: 1.05
    }}));
    grid.appendChild(lineChartSVG(freqs, data.h1_magnitude_db || [], {{
      title: "H1 Transfer Estimate |H1(f)| (dB)",
      color: "#38bdf8"
    }}));
    card.appendChild(grid);
    return card;
  }}

  function renderThdSfdr(data) {{
    const card = el("section", {{ className: "card", "data-section": "thd_sfdr" }});
    card.appendChild(el("h2", {{ textContent: "THD / SINAD / ENOB / SFDR (window=" + data.window + ")" }}));
    card.appendChild(el("div", {{ className: "kpi-row" }}, [
      kpi("Fund Hz", fmt(data.fundamental_hz, 3)),
      kpi("THD (dB)", fmt(data.thd_db, 2)),
      kpi("THD+N (dB)", fmt(data.thd_plus_n_db, 2)),
      kpi("SINAD (dB)", fmt(data.sinad_db, 2)),
      kpi("ENOB (bits)", fmt(data.enob_bits, 2)),
      kpi("SFDR (dBc)", fmt(data.sfdr_dbc, 2))
    ]));
    card.appendChild(lineChartSVG(data.frequencies_hz || [], data.spectrum_dbc || [], {{
      title: "Spectrum Relative to Fundamental (dBc)",
      color: "#38bdf8"
    }}));
    return card;
  }}

  function renderWaterfall(data) {{
    const card = el("section", {{ className: "card", "data-section": "spectral_waterfall" }});
    card.appendChild(el("h2", {{ textContent: "Spectral Waterfall & Magnitude-Masked Phase" }}));
    const ctrl = el("div", {{ className: "controls" }});
    const btnPow = el("button", {{ className: "active", textContent: "Power (dB)" }});
    const btnPh = el("button", {{ textContent: "Masked Phase (rad)" }});
    const readout = el("span", {{ className: "readout", textContent: "Hover canvas for (t, f, value)" }});
    ctrl.appendChild(btnPow);
    ctrl.appendChild(btnPh);
    ctrl.appendChild(readout);
    card.appendChild(ctrl);

    const canvas = el("canvas", {{ className: "waterfall" }});
    card.appendChild(canvas);

    let mode = "power";
    function draw() {{
      const grid = mode === "power" ? (data.power_db || []) : (data.phase_masked_rad || []);
      const nT = grid.length;
      const nF = nT > 0 ? grid[0].length : 0;
      canvas.width = Math.max(1, nT);
      canvas.height = Math.max(1, nF);
      const ctx = canvas.getContext("2d");
      if (!ctx || nT === 0 || nF === 0) return;
      const img = ctx.createImageData(nT, nF);
      let vMin = Infinity, vMax = -Infinity;
      if (mode === "power") {{
        for (let t = 0; t < nT; t++) {{
          for (let f = 0; f < nF; f++) {{
            const v = grid[t][f];
            if (v !== null && Number.isFinite(v)) {{
              if (v < vMin) vMin = v;
              if (v > vMax) vMax = v;
            }}
          }}
        }}
        if (!Number.isFinite(vMin)) {{ vMin = -80; vMax = 0; }}
        vMin = Math.max(vMin, vMax - 80);
      }} else {{
        vMin = -Math.PI;
        vMax = Math.PI;
      }}
      const span = Math.max(1e-9, vMax - vMin);
      for (let t = 0; t < nT; t++) {{
        for (let f = 0; f < nF; f++) {{
          const v = grid[t][f];
          const py = (nF - 1 - f);
          const off = (py * nT + t) * 4;
          if (v === null || !Number.isFinite(v)) {{
            img.data[off] = 15; img.data[off + 1] = 20; img.data[off + 2] = 32; img.data[off + 3] = 255;
          }} else {{
            const u = Math.max(0, Math.min(1, (v - vMin) / span));
            if (mode === "power") {{
              img.data[off] = Math.round(255 * Math.min(1, Math.max(0, 1.5 * u - 0.3)));
              img.data[off + 1] = Math.round(255 * Math.sin(Math.PI * u));
              img.data[off + 2] = Math.round(255 * (1 - u * 0.7));
              img.data[off + 3] = 255;
            }} else {{
              const ang = u * 2 * Math.PI;
              img.data[off] = Math.round(127 + 120 * Math.cos(ang));
              img.data[off + 1] = Math.round(127 + 120 * Math.cos(ang - 2.094));
              img.data[off + 2] = Math.round(127 + 120 * Math.cos(ang + 2.094));
              img.data[off + 3] = 255;
            }}
          }}
        }}
      }}
      ctx.putImageData(img, 0, 0);
    }}
    btnPow.addEventListener("click", () => {{ mode = "power"; btnPow.className = "active"; btnPh.className = ""; draw(); }});
    btnPh.addEventListener("click", () => {{ mode = "phase"; btnPh.className = "active"; btnPow.className = ""; draw(); }});
    canvas.addEventListener("mousemove", ev => {{
      const rect = canvas.getBoundingClientRect();
      const grid = mode === "power" ? (data.power_db || []) : (data.phase_masked_rad || []);
      const nT = grid.length, nF = nT > 0 ? grid[0].length : 0;
      if (nT === 0 || nF === 0) return;
      const ti = Math.min(nT - 1, Math.max(0, Math.floor(((ev.clientX - rect.left) / rect.width) * nT)));
      const fi = Math.min(nF - 1, Math.max(0, nF - 1 - Math.floor(((ev.clientY - rect.top) / rect.height) * nF)));
      const tVal = (data.times_s || [])[ti];
      const fVal = (data.frequencies_hz || [])[fi];
      const cell = grid[ti][fi];
      readout.textContent = "t=" + fmt(tVal, 4) + "s, f=" + fmt(fVal, 2) + "Hz, " + mode + "=" + fmt(cell, 3);
    }});
    draw();
    return card;
  }}

  function renderMsoLanes(data) {{
    const card = el("section", {{ className: "card", "data-section": "mso_lanes" }});
    card.appendChild(el("h2", {{ textContent: "MSO Digital Logic Lanes" }}));
    card.appendChild(msoDiagramSVG(data));
    const names = data.lane_names || [];
    const tbl = el("table", null, [
      el("thead", null, [el("tr", null, [
        el("th", {{ textContent: "Lane" }}),
        el("th", {{ textContent: "Mode" }}),
        el("th", {{ textContent: "Duty" }}),
        el("th", {{ textContent: "Toggles" }}),
        el("th", {{ textContent: "Faults" }})
      ])]),
      el("tbody", null, names.map(nm => {{
        const ln = data.lanes[nm];
        return el("tr", null, [
          el("td", {{ textContent: nm }}),
          el("td", {{ textContent: ln.mode }}),
          el("td", {{ textContent: fmt(ln.duty_cycle, 4) }}),
          el("td", {{ textContent: String(ln.toggle_count) }}),
          el("td", {{ textContent: String(ln.fault_count) }})
        ]);
      }}))
    ]);
    card.appendChild(tbl);
    return card;
  }}

  function renderArchitecture(data) {{
    const card = el("section", {{ className: "card", "data-section": "architecture_analysis" }});
    card.appendChild(el("h2", {{ textContent: "Computational Schematic & Empirical Math" }}));
    card.appendChild(el("div", {{ className: "note", textContent: bundle.schematic_disclaimer || "" }}));
    const emp = data.runtime_math_profile || data.empirical || data;
    if (emp && typeof emp === "object" && "is_deterministic" in emp) {{
      card.appendChild(el("div", {{ className: "kpi-row" }}, [
        kpi("Deterministic", fmt(emp.is_deterministic)),
        kpi("Affine", fmt(emp.is_empirically_affine)),
        kpi("Homogeneous", fmt(emp.is_empirically_homogeneous)),
        kpi("Scale-Inv", fmt(emp.is_empirically_scale_invariant)),
        kpi("Local Gain", fmt(emp.local_perturbation_gain, 3))
      ]));
    }}
    const sch = data.schematic;
    if (sch && Array.isArray(sch.nodes)) {{
      card.appendChild(el("h3", {{ textContent: "Schematic Nodes (" + sch.nodes.length + ", completeness=" + (sch.graph_completeness || "unknown") + ")" }}));
      card.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [
          el("th", {{ textContent: "ID" }}),
          el("th", {{ textContent: "Label" }}),
          el("th", {{ textContent: "Kind" }})
        ])]),
        el("tbody", null, sch.nodes.slice(0, 64).map(nd => el("tr", null, [
          el("td", {{ textContent: nd.node_id || nd.id || "" }}),
          el("td", {{ textContent: nd.label || "" }}),
          el("td", {{ textContent: nd.op_kind || nd.kind || "" }})
        ])))
      ]));
    }}
    return card;
  }}

  function fmtVal(v) {{
    if (v === null || v === undefined) return "—";
    if (typeof v === "number") return Number.isInteger(v) ? String(v) : fmt(v, 6);
    return String(v);
  }}

  function renderCaptures(data) {{
    const card = el("section", {{ className: "card", "data-section": "captures" }});
    card.appendChild(el("h2", {{ textContent: "Long Captures" }}));
    const items = (data && data.items) || [];
    if (items.length === 0) {{
      card.appendChild(el("p", {{ className: "note", textContent: "no capture supplied" }}));
      return card;
    }}
    for (const it of items) {{
      const block = el("div", {{ className: "capture" }});
      block.appendChild(el("h3", {{ textContent: String(it.label || it.path || "capture") }}));
      if (it.path) {{
        const img = el("img", {{ src: String(it.path), alt: String(it.label || "capture") }});
        img.style.width = "100%";
        img.style.imageRendering = "pixelated";
        block.appendChild(img);
      }}
      const rows = [["frames", it.n_frames], ["columns", it.cols_raw],
                    ["rendered columns", it.cols_rendered], ["D", it.D],
                    ["masked fraction", it.masked_phase_frac],
                    ["phase valid cells", it.phase_valid_cells],
                    ["phase std (circular)", it.phase_std],
                    ["mag max", it.mag_max], ["mag p95", it.mag_p95]];
      block.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [el("th", {{ textContent: "key" }}), el("th", {{ textContent: "value" }})])]),
        el("tbody", null, rows.map(r => el("tr", null, [
          el("td", {{ textContent: r[0] }}), el("td", {{ textContent: fmtVal(r[1]) }})
        ])))
      ]));
      if (it.note) block.appendChild(el("p", {{ className: "note", textContent: String(it.note) }}));
      card.appendChild(block);
    }}
    return card;
  }}

  function renderMetrics(data) {{
    const card = el("section", {{ className: "card", "data-section": "metrics" }});
    card.appendChild(el("h2", {{ textContent: "Signal / Network / Encoder / Decoder" }}));
    const groups = (data && data.groups) || [];
    if (groups.length === 0) {{
      card.appendChild(el("p", {{ className: "note", textContent: "no metrics supplied" }}));
      return card;
    }}
    for (const g of groups) {{
      card.appendChild(el("h3", {{ textContent: String(g.title || "metrics") }}));
      const rows = g.rows || [];
      card.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [el("th", {{ textContent: "metric" }}), el("th", {{ textContent: "value" }})])]),
        el("tbody", null, rows.map(r => el("tr", null, [
          el("td", {{ textContent: String(r[0]) }}), el("td", {{ textContent: fmtVal(r[1]) }})
        ])))
      ]));
    }}
    return card;
  }}

  function renderRelayAlignment(data) {{
    const card = el("section", {{ className: "card", "data-section": "relay_alignment" }});
    card.appendChild(el("h2", {{ textContent: "Cross-Hop Complex Lag-Correlation & Window Alignment" }}));
    if (data.lag_convention) {{
      card.appendChild(el("div", {{ className: "note", textContent: String(data.lag_convention) }}));
    }}

    const isMulti = (data.kind === "bugscope_multihop_wave_relay_audit");
    const ov = isMulti ? (data.overall_summary || {{}}) : (data.summary || {{}});
    if (isMulti) {{
      card.appendChild(el("div", {{ className: "kpi-row" }}, [
        kpi("Hops", fmt(ov.n_hops, 0)),
        kpi("Min Zero-Lag Re", fmt(ov.min_consecutive_zero_lag_re, 4)),
        kpi("Min Best-Lag Re", fmt(ov.min_consecutive_best_inphase_re, 4)),
        kpi("Max Lag Gain", fmt(ov.max_consecutive_lag_shift_gain, 4)),
        kpi("Max |Lag*|", fmt(ov.max_abs_consecutive_best_lag, 0)),
        kpi("Truncated", fmt(ov.any_boundary_truncated)),
        kpi("Read-Only", fmt(data.read_only_ok))
      ]));
    }} else {{
      const z = ov.zero_lag || {{}};
      const b = (ov.best_inphase_full && ov.best_inphase_full.re_overlap !== null)
        ? ov.best_inphase_full
        : (ov.best_inphase_overlap || {{}});
      card.appendChild(el("div", {{ className: "kpi-row" }}, [
        kpi("Zero-Lag Re", fmt(z.re_overlap, 4)),
        kpi("Best Lag*", fmt(b.lag, 0)),
        kpi("Best Re (ov)", fmt(b.re_overlap, 4)),
        kpi("Best Re (full)", fmt(b.re_full, 4)),
        kpi("Truncated", fmt(ov.boundary_truncated_at_best_inphase)),
        kpi("Diagnosis", fmt(ov.primary_alignment_diagnosis)),
        kpi("Read-Only", fmt(data.read_only_ok))
      ]));
    }}

    if (isMulti && Array.isArray(data.hop_inventory)) {{
      card.appendChild(el("h3", {{ textContent: "Hop Inventory" }}));
      card.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [
          el("th", {{ textContent: "#" }}),
          el("th", {{ textContent: "Hop" }}),
          el("th", {{ textContent: "Shape" }}),
          el("th", {{ textContent: "T / T0" }}),
          el("th", {{ textContent: "L2 Norm" }}),
          el("th", {{ textContent: "Energy vs Hop0 (dB)" }}),
          el("th", {{ textContent: "Out-of-Support Frac" }})
        ])]),
        el("tbody", null, data.hop_inventory.map(h => el("tr", null, [
          el("td", {{ textContent: String(h.hop_index) }}),
          el("td", {{ textContent: String(h.name) }}),
          el("td", {{ textContent: JSON.stringify(h.shape) }}),
          el("td", {{ textContent: fmt(h.temporal_ratio_vs_hop0, 3) }}),
          el("td", {{ textContent: fmt(h.l2_norm, 4) }}),
          el("td", {{ textContent: fmt(h.energy_ratio_vs_hop0_db, 2) }}),
          el("td", {{ textContent: fmt(h.out_of_support_energy_frac, 4) }})
        ])))
      ]));
    }}

    function lagCurveSVG(tr) {{
      const W = 540, H = 200, padL = 52, padR = 16, padT = 20, padB = 28;
      const svg = svgEl("svg", {{ class: "plot", viewBox: "0 0 " + W + " " + H }});
      const c = tr.curves || {{}};
      const xs = c.lags || [];
      const s = tr.summary || {{}};
      const trLabel = tr.transition_label || ((tr.source_name || "source") + " -> " + (tr.target_name || "target"));
      const title = trLabel + " | diag=" + (s.primary_alignment_diagnosis || "unknown");
      const tEl = svgEl("text", {{ x: padL, y: 13, fill: "#8ea0be", "font-size": 10, "font-family": "monospace" }});
      tEl.textContent = title;
      svg.appendChild(tEl);

      let xmin = Infinity, xmax = -Infinity;
      for (let i = 0; i < xs.length; i++) {{
        const xv = xs[i];
        if (xv !== null && xv !== undefined && Number.isFinite(xv)) {{
          if (xv < xmin) xmin = xv;
          if (xv > xmax) xmax = xv;
        }}
      }}
      if (!Number.isFinite(xmin) || !Number.isFinite(xmax)) return svg;
      const sx = x => padL + (xmax === xmin ? 0.5 : (x - xmin) / (xmax - xmin)) * (W - padL - padR);
      const sy = y => H - padB - ((y - (-1.05)) / 2.10) * (H - padT - padB);

      svg.appendChild(svgEl("line", {{ x1: padL, y1: sy(0), x2: W - padR, y2: sy(0), stroke: "#26324a", "stroke-width": 1 }}));
      if (xmin <= 0 && xmax >= 0) {{
        svg.appendChild(svgEl("line", {{ x1: sx(0), y1: padT, x2: sx(0), y2: H - padB, stroke: "#475569", "stroke-dasharray": "4,3", "stroke-width": 1 }}));
      }}
      const bestPt = (s.best_inphase_full && s.best_inphase_full.re_overlap !== null)
        ? s.best_inphase_full
        : s.best_inphase_overlap;
      if (bestPt && bestPt.lag !== null && bestPt.lag !== undefined && Number.isFinite(bestPt.lag)) {{
        svg.appendChild(svgEl("line", {{ x1: sx(bestPt.lag), y1: padT, x2: sx(bestPt.lag), y2: H - padB, stroke: "#34d399", "stroke-dasharray": "3,3", "stroke-width": 1.2 }}));
      }}

      const series = [
        [c.abs_overlap || [], "#a78bfa", "1.4"],
        [c.re_full || [], "#fbbf24", "1.4"],
        [c.re_overlap || [], "#38bdf8", "2.0"]
      ];
      function flushSeg(seg, col, sw) {{
        if (seg.length > 1) {{
          svg.appendChild(svgEl("polyline", {{ points: seg.join(" "), fill: "none", stroke: col, "stroke-width": sw }}));
        }} else if (seg.length === 1) {{
          const parts = seg[0].split(",");
          svg.appendChild(svgEl("circle", {{ cx: parts[0], cy: parts[1], r: 3, fill: col }}));
        }}
      }}
      for (const [ys, col, sw] of series) {{
        let seg = [];
        for (let i = 0; i < xs.length; i++) {{
          const x = xs[i];
          const y = ys[i];
          if (x !== null && x !== undefined && Number.isFinite(x) && y !== null && y !== undefined && Number.isFinite(y)) {{
            seg.push(sx(x).toFixed(1) + "," + sy(y).toFixed(1));
          }} else if (seg.length > 0) {{
            flushSeg(seg, col, sw);
            seg = [];
          }}
        }}
        flushSeg(seg, col, sw);
      }}
      const leg = svgEl("text", {{ x: padL, y: H - 8, fill: "#8ea0be", "font-size": 9, "font-family": "monospace" }});
      leg.textContent = "lag [" + xmin + ".." + xmax + "] | cyan=re_overlap  violet=abs_overlap  amber=re_full  green=best_lag";
      svg.appendChild(leg);
      return svg;
    }}

    const transitions = isMulti ? (data.consecutive_transitions || []) : [data];
    card.appendChild(el("h3", {{ textContent: isMulti ? "Consecutive Hop Transitions" : "Transition Summary" }}));
    card.appendChild(el("table", null, [
      el("thead", null, [el("tr", null, [
        el("th", {{ textContent: "Transition" }}),
        el("th", {{ textContent: "Zero-Lag Re" }}),
        el("th", {{ textContent: "Best Lag*" }}),
        el("th", {{ textContent: "Best Re (ov)" }}),
        el("th", {{ textContent: "Best Re (full)" }}),
        el("th", {{ textContent: "Best |z| (ov)" }}),
        el("th", {{ textContent: "Phase (rad)" }}),
        el("th", {{ textContent: "Overlap" }}),
        el("th", {{ textContent: "Target Clipped" }}),
        el("th", {{ textContent: "Diagnosis" }})
      ])]),
      el("tbody", null, transitions.map(tr => {{
        const s = tr.summary || {{}};
        const z = s.zero_lag || {{}};
        const b = (s.best_inphase_full && s.best_inphase_full.re_overlap !== null)
          ? s.best_inphase_full
          : (s.best_inphase_overlap || {{}});
        const c = (s.best_coherent_full && s.best_coherent_full.abs_overlap !== null)
          ? s.best_coherent_full
          : (s.best_coherent_overlap || {{}});
        const ovStr = (b.overlap_len !== undefined && b.overlap_len !== null)
          ? (String(b.overlap_len) + " (" + fmt(b.overlap_frac_min, 2) + ")")
          : "null";
        const rowLabel = tr.transition_label || ((tr.source_name || "source") + " -> " + (tr.target_name || "target"));
        return el("tr", null, [
          el("td", {{ textContent: String(rowLabel) }}),
          el("td", {{ textContent: fmt(z.re_overlap, 4) }}),
          el("td", {{ textContent: fmt(b.lag, 0) }}),
          el("td", {{ textContent: fmt(b.re_overlap, 4) }}),
          el("td", {{ textContent: fmt(b.re_full, 4) }}),
          el("td", {{ textContent: fmt(c.abs_overlap, 4) }}),
          el("td", {{ textContent: fmt(b.phase_offset_rad, 3) }}),
          el("td", {{ textContent: ovStr }}),
          el("td", {{ textContent: fmt(s.target_energy_clipped_at_best_inphase, 3) }}),
          el("td", {{ textContent: String(s.primary_alignment_diagnosis || "") }})
        ]);
      }}))
    ]));

    const grid = el("div", {{ className: "grid-2" }});
    for (const tr of transitions) {{
      grid.appendChild(lagCurveSVG(tr));
    }}
    card.appendChild(grid);

    if (isMulti && Array.isArray(data.lag_closure_checks) && data.lag_closure_checks.length > 0) {{
      card.appendChild(el("h3", {{ textContent: "Additive Lag Closure Checks" }}));
      card.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [
          el("th", {{ textContent: "Path" }}),
          el("th", {{ textContent: "tau(0->k)" }}),
          el("th", {{ textContent: "tau(k->k+1)" }}),
          el("th", {{ textContent: "Predicted" }}),
          el("th", {{ textContent: "Observed" }}),
          el("th", {{ textContent: "Closure Err" }})
        ])]),
        el("tbody", null, data.lag_closure_checks.map(lc => el("tr", null, [
          el("td", {{ textContent: lc.anchor_hop + " -> " + lc.via_hop + " -> " + lc.target_hop }}),
          el("td", {{ textContent: fmt(lc.lag_anchor_to_via, 0) }}),
          el("td", {{ textContent: fmt(lc.lag_via_to_target, 0) }}),
          el("td", {{ textContent: fmt(lc.predicted_anchor_to_target_lag, 0) }}),
          el("td", {{ textContent: fmt(lc.observed_anchor_to_target_lag, 0) }}),
          el("td", {{ textContent: fmt(lc.closure_error_frames, 0) }})
        ])))
      ]));
    }}
    return card;
  }}

  function renderSelectionFunnel(data) {{
    const card = el("section", {{ className: "card", "data-section": "selection_funnel" }});
    card.appendChild(el("h2", {{ textContent: "Working-Memory & Hypothesis-Selection Funnel" }}));
    const s = data.summary || {{}};
    const fn = data.funnel || {{}};
    card.appendChild(el("div", {{ className: "kpi-row" }}, [
      kpi("Generated", fmt(s.generated, 0)),
      kpi("Evaluated", fmt(s.evaluated, 0)),
      kpi("Committed", fmt(s.committed, 0)),
      kpi("Pre-Eval Drop", s.pre_eval_drop_frac !== null && s.pre_eval_drop_frac !== undefined ? fmt(s.pre_eval_drop_frac * 100, 2) + "%" : "null"),
      kpi("Starvation", fmt(s.starvation_detected)),
      kpi("Bottleneck", fmt(s.dominant_bottleneck)),
      kpi("Max Byte Util", s.memory_max_byte_utilization !== null && s.memory_max_byte_utilization !== undefined ? fmt(s.memory_max_byte_utilization * 100, 1) + "%" : "null"),
      kpi("Null Zero Commits", fmt(s.null_clean_zero_commits))
    ]));

    // Horizontal SVG funnel bar chart
    const stages = Array.isArray(fn.stages) ? fn.stages : [];
    if (stages.length > 0) {{
      const W = 680, rowH = 22, padL = 110, padR = 95, padT = 16, padB = 12;
      const H = padT + stages.length * rowH + padB;
      const svg = svgEl("svg", {{ class: "plot", viewBox: "0 0 " + W + " " + H }});
      let maxCnt = 1;
      for (const st of stages) if (st.count > maxCnt) maxCnt = st.count;
      const barW = W - padL - padR;
      const dropSet = new Set(["trimmed", "evicted_cap", "expired_ttl", "deferred", "rejected"]);
      stages.forEach((st, idx) => {{
        const y = padT + idx * rowH;
        const lbl = svgEl("text", {{ x: padL - 8, y: y + 13, fill: "#8ea0be", "font-size": 10, "font-family": "monospace", "text-anchor": "end" }});
        lbl.textContent = String(st.stage);
        svg.appendChild(lbl);
        const w = maxCnt > 0 ? Math.max(0, (st.count / maxCnt) * barW) : 0;
        const fill = st.stage === "committed" ? "#34d399" : (dropSet.has(st.stage) ? "#f87171" : "#38bdf8");
        svg.appendChild(svgEl("rect", {{ x: padL, y: y + 3, width: w.toFixed(1), height: 14, rx: 3, fill: fill }}));
        const pct = st.frac_of_generated !== null && st.frac_of_generated !== undefined ? (" (" + (st.frac_of_generated * 100).toFixed(2) + "%)") : "";
        const val = svgEl("text", {{ x: padL + w + 6, y: y + 13, fill: "#e6edf7", "font-size": 10, "font-family": "monospace" }});
        val.textContent = String(st.count) + pct;
        svg.appendChild(val);
      }});
      card.appendChild(svg);
    }}

    // Memory occupancy trace if supplied
    const mem = data.memory;
    if (mem && mem.series && Array.isArray(mem.series.steps) && mem.series.steps.length > 0) {{
      card.appendChild(el("h3", {{ textContent: "Volatile Memory Byte Utilization (cap_exceeded=" + fmt(mem.cap_exceeded_count, 0) + ", sat_frac=" + fmt(mem.frac_steps_cap_saturated, 3) + ")" }}));
      card.appendChild(lineChartSVG(mem.series.steps, mem.series.byte_utilization || [], {{
        title: "used_bytes / cap_bytes vs step",
        color: "#fbbf24"
      }}));
    }}

    // Per-direction Observed vs Null score table
    const sc = data.scores;
    if (sc && sc.observed_vs_null) {{
      const rows = [];
      for (const [grp, mmap] of Object.entries(sc.observed_vs_null)) {{
        for (const [met, st] of Object.entries(mmap || {{}})) {{
          rows.push([grp, met, fmt(st.obs_mean, 4), fmt(st.null_mean, 4), fmt(st.mean_delta, 4), fmt(st.cohens_d, 3), fmt(st.auroc_obs_gt_null, 4)]);
        }}
      }}
      if (rows.length > 0) {{
        card.appendChild(el("h3", {{ textContent: "Observed vs. Null Score Separation" }}));
        card.appendChild(el("table", null, [
          el("thead", null, [el("tr", null, [
            el("th", {{ textContent: "Group" }}),
            el("th", {{ textContent: "Metric" }}),
            el("th", {{ textContent: "Obs Mean" }}),
            el("th", {{ textContent: "Null Mean" }}),
            el("th", {{ textContent: "Delta" }}),
            el("th", {{ textContent: "Cohen d" }}),
            el("th", {{ textContent: "AUROC" }})
          ])]),
          el("tbody", null, rows.map(r => el("tr", null, r.map(c => el("td", {{ textContent: c }})))))
        ]));
      }}
    }}
    return card;
  }}

  function renderBoundaryCodec(data) {{
    const card = el("section", {{ className: "card", "data-section": "boundary_codec" }});
    card.appendChild(el("h2", {{ textContent: "Encoder <-> Network <-> Decoder Boundary Codec Audit" }}));
    const s = data.summary || {{}};
    card.appendChild(el("div", {{ className: "kpi-row" }}, [
      kpi("RT Complex L2", fmt(s.roundtrip_complex_l2_rel, 4)),
      kpi("RT Mag L2", fmt(s.roundtrip_mag_l2_rel, 4)),
      kpi("RT Phase Share", fmt(s.roundtrip_phase_error_share, 3)),
      kpi("Pred Complex L2", fmt(s.predicted_complex_l2_rel, 4)),
      kpi("Pred Mag L2", fmt(s.predicted_mag_l2_rel, 4)),
      kpi("Pred SNR Loss (dB)", fmt(s.predicted_snr_loss_db, 2)),
      kpi("Dense Comp", s.dense_compression_ratio !== null && s.dense_compression_ratio !== undefined ? fmt(s.dense_compression_ratio, 2) + "x" : "null"),
      kpi("Active Comp", s.active_compression_ratio !== null && s.active_compression_ratio !== undefined ? fmt(s.active_compression_ratio, 2) + "x" : "null"),
      kpi("Read-Only", fmt(data.read_only_ok))
    ]));

    // Low / Mid / High band-group table
    const rt = data.roundtrip || {{}};
    const pr = data.predicted || null;
    const bgNames = Object.keys(rt.band_groups || {{}});
    if (bgNames.length > 0) {{
      card.appendChild(el("h3", {{ textContent: "Per-Region Band Error (Round-Trip vs. Predicted)" }}));
      card.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [
          el("th", {{ textContent: "Region" }}),
          el("th", {{ textContent: "Bands" }}),
          el("th", {{ textContent: "Signal Share" }}),
          el("th", {{ textContent: "RT Complex L2" }}),
          el("th", {{ textContent: "RT Mag L2" }}),
          el("th", {{ textContent: "RT Err Share" }}),
          el("th", {{ textContent: "Pred Complex L2" }}),
          el("th", {{ textContent: "Pred Err Share" }})
        ])]),
        el("tbody", null, bgNames.map(g => {{
          const rg = rt.band_groups[g] || {{}};
          const pg = (pr && pr.band_groups && pr.band_groups[g]) ? pr.band_groups[g] : {{}};
          return el("tr", null, [
            el("td", {{ textContent: g }}),
            el("td", {{ textContent: JSON.stringify(rg.band_range || []) }}),
            el("td", {{ textContent: fmt(rg.real_energy_share, 3) }}),
            el("td", {{ textContent: fmt(rg.complex_l2_rel, 4) }}),
            el("td", {{ textContent: fmt(rg.mag_l2_rel, 4) }}),
            el("td", {{ textContent: fmt(rg.error_energy_share, 3) }}),
            el("td", {{ textContent: fmt(pg.complex_l2_rel, 4) }}),
            el("td", {{ textContent: fmt(pg.error_energy_share, 3) }})
          ]);
        }}))
      ]));
    }}

    // Per-band error SVG curve
    const pbRt = rt.per_band || {{}};
    if (Array.isArray(pbRt.band_indices) && pbRt.band_indices.length > 0) {{
      const grid = el("div", {{ className: "grid-2" }});
      grid.appendChild(lineChartSVG(pbRt.band_indices, pbRt.complex_l2_rel || [], {{
        title: "Round-Trip per-band complex L2 rel",
        color: "#38bdf8"
      }}));
      if (pr && pr.per_band) {{
        grid.appendChild(lineChartSVG(pr.per_band.band_indices || pbRt.band_indices, pr.per_band.complex_l2_rel || [], {{
          title: "Predicted per-band complex L2 rel",
          color: "#a78bfa"
        }}));
      }}
      card.appendChild(grid);
    }}

    // Top-K worst bands table
    const usePredTop = Boolean(pr && Array.isArray(pr.top_k_worst_bands) && pr.top_k_worst_bands.length > 0);
    const topSrc = usePredTop ? pr.top_k_worst_bands : (rt.top_k_worst_bands || []);
    if (topSrc.length > 0) {{
      card.appendChild(el("h3", {{ textContent: (usePredTop ? "Top-K Worst Bands (Predicted)" : "Top-K Worst Bands (Round-Trip)") }}));
      card.appendChild(el("table", null, [
        el("thead", null, [el("tr", null, [
          el("th", {{ textContent: "Band" }}),
          el("th", {{ textContent: "Error Energy Share" }}),
          el("th", {{ textContent: "Signal Energy Share" }}),
          el("th", {{ textContent: "Complex L2 Rel" }}),
          el("th", {{ textContent: "Mag L2 Rel" }})
        ])]),
        el("tbody", null, topSrc.map(b => el("tr", null, [
          el("td", {{ textContent: String(b.band_index) }}),
          el("td", {{ textContent: fmt(b.error_energy_share, 4) }}),
          el("td", {{ textContent: fmt(b.real_energy_share, 4) }}),
          el("td", {{ textContent: fmt(b.complex_l2_rel, 4) }}),
          el("td", {{ textContent: fmt(b.mag_l2_rel, 4) }})
        ])))
      ]));
    }}
    return card;
  }}

  function renderOptInProbes(prec, ref) {{
    const card = el("section", {{ className: "card", "data-section": "opt_in_probes" }});
    card.appendChild(el("h2", {{ textContent: "Opt-In Numerical Precision & Step-Refinement Probes" }}));
    if (prec) {{
      card.appendChild(el("h3", {{ textContent: "Precision Diff (" + prec.low_dtype + " vs " + prec.high_dtype + ")" }}));
      card.appendChild(el("div", {{ className: "kpi-row" }}, [
        kpi("Rel L2 Diff", fmt(prec.rel_l2_diff, 4)),
        kpi("Max Abs Diff", fmt(prec.max_abs_diff, 4)),
        kpi("Cos Sim", fmt(prec.cos_sim, 6)),
        kpi("Read-Only", fmt(prec.read_only_ok))
      ]));
    }}
    if (ref) {{
      card.appendChild(el("h3", {{ textContent: "Step Refinement (r=" + ref.refinement_factor + ", levels=" + ref.n_levels + ")" }}));
      card.appendChild(el("div", {{ className: "kpi-row" }}, [
        kpi("Latest Order p", fmt(ref.latest_order_estimate, 3)),
        kpi("Monotonic", fmt(ref.is_monotonically_converging)),
        kpi("All Finite", fmt(ref.all_finite)),
        kpi("Read-Only", fmt(ref.read_only_ok))
      ]));
    }}
    return card;
  }}

  // Populate ACTIVE / OMITTED manifest badges
  for (const k of (bundle.active_sections || [])) {{
    badgesEl.appendChild(el("span", {{ className: "badge active", textContent: "ACTIVE:" + k }}));
  }}
  for (const k of (bundle.omitted_sections || [])) {{
    badgesEl.appendChild(el("span", {{ className: "badge omitted", textContent: "OMITTED:" + k }}));
  }}

  const cards = [];
  if (sections.four_panel_flow) cards.push(["four_panel_flow", "4-Panel Flow", renderFourPanel(sections.four_panel_flow)]);
  if (sections.vna_bode) cards.push(["vna_bode", "VNA Bode", renderVnaBode(sections.vna_bode)]);
  if (sections.broadband_coherence) cards.push(["broadband_coherence", "Coherence", renderCoherence(sections.broadband_coherence)]);
  if (sections.thd_sfdr) cards.push(["thd_sfdr", "THD / SFDR", renderThdSfdr(sections.thd_sfdr)]);
  if (sections.spectral_waterfall) cards.push(["spectral_waterfall", "Waterfall", renderWaterfall(sections.spectral_waterfall)]);
  if (sections.mso_lanes) cards.push(["mso_lanes", "MSO Lanes", renderMsoLanes(sections.mso_lanes)]);
  if (sections.relay_alignment) cards.push(["relay_alignment", "Relay Lag Alignment", renderRelayAlignment(sections.relay_alignment)]);
  if (sections.selection_funnel) cards.push(["selection_funnel", "Selection Funnel", renderSelectionFunnel(sections.selection_funnel)]);
  if (sections.boundary_codec) cards.push(["boundary_codec", "Boundary Codec", renderBoundaryCodec(sections.boundary_codec)]);
  if (sections.architecture_analysis) cards.push(["architecture_analysis", "Schematic", renderArchitecture(sections.architecture_analysis)]);
  if (sections.captures) cards.push(["captures", "Long Captures", renderCaptures(sections.captures)]);
  if (sections.metrics) cards.push(["metrics", "Signal / Network / Encoder / Decoder", renderMetrics(sections.metrics)]);
  if (sections.precision_diff || sections.step_refinement) {{
    cards.push(["opt_in_probes", "Opt-In Probes", renderOptInProbes(sections.precision_diff, sections.step_refinement)]);
  }}

  if (cards.length === 0) {{
    root.appendChild(el("section", {{ className: "card" }}, [
      el("h2", {{ textContent: "No Active Sections Provided" }}),
      el("div", {{ className: "note", textContent: "Pass at least one Stage 1 or Stage 2 measurement payload to build_workbench_bundle()." }})
    ]));
  }} else {{
    const allBtn = el("button", {{ className: "selected", textContent: "All (" + cards.length + ")" }});
    const tabBtns = [["all", allBtn]];
    tabBar.appendChild(allBtn);
    for (const [key, label, node] of cards) {{
      root.appendChild(node);
      const b = el("button", {{ textContent: label }});
      tabBar.appendChild(b);
      tabBtns.push([key, b]);
    }}
    function selectTab(target) {{
      for (const [k, b] of tabBtns) b.className = (k === target) ? "selected" : "";
      for (const [k, _, node] of cards) node.style.display = (target === "all" || target === k) ? "" : "none";
    }}
    for (const [k, b] of tabBtns) b.addEventListener("click", () => selectTab(k));
  }}
}})();
</script>
</body>
</html>
"""


def save_workbench_html(
    bundle: Mapping[str, Any],
    output_path: Union[str, Path],
    *,
    title: Optional[str] = None,
) -> Path:
    """Render and write the offline interactive HTML workbench to `output_path`."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    html_str = render_workbench_html(bundle, title=title)
    dest.write_text(html_str, encoding="utf-8")
    return dest
