"""Verify that `bugscope` is genuinely standalone and architecture-independent.

Mechanically proves:
  1. ZERO AST imports of undeclared external project packages anywhere in `src/bugscope/`.
  2. Clean subprocess execution with ONLY `src` on `PYTHONPATH` runs all core layers
     (packet stats, synthetic test signals, VNA/MSO, taps, and learning trajectories).
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PACKAGE_ROOT / "src" / "bugscope"

ALLOWED_THIRD_PARTY = {
    "bugscope",
    "imageio",
    "matplotlib",
    "networkx",
    "numpy",
    "scipy",
    "sklearn",
    "torch",
}
STDLIB_NAMES = set(getattr(sys, "stdlib_module_names", ()))


def test_only_declared_dependencies_imported_in_bugscope_ast() -> None:
    violations: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    if top not in STDLIB_NAMES and top not in ALLOWED_THIRD_PARTY:
                        violations.append(f"{py_file.name}: import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".")[0]
                if top not in STDLIB_NAMES and top not in ALLOWED_THIRD_PARTY:
                    violations.append(f"{py_file.name}: from {node.module} import ...")
    assert not violations, f"Undeclared imports found in bugscope:\n" + "\n".join(violations)


def test_clean_subprocess_runs_standalone() -> None:
    """Prove `bugscope` imports and runs in an isolated process with only `src` on PYTHONPATH."""
    script = r"""
import numpy as np
import bugscope
from bugscope import (
    LearningSnapshot,
    SignalBatch,
    inspect_learning_trajectory,
    inspect_signal_packets,
    run_oscilloscope,
)

rng = np.random.default_rng(7)
pkt = (rng.standard_normal((12, 8, 10)) + 1j * rng.standard_normal((12, 8, 10))).astype(np.complex64)
labels = np.array([0, 1, 2] * 4)

stats = inspect_signal_packets(pkt, labels=labels)
assert stats["is_complex"] is True
assert tuple(stats["shape"]) == (12, 8, 10)

w0 = rng.standard_normal((6, 8)).astype(np.float32)
w1 = w0 + 0.05 * rng.standard_normal((6, 8)).astype(np.float32)
snaps = [
    LearningSnapshot(step=0, label="init", parameter_groups={"W": w0}),
    LearningSnapshot(step=1, label="after", parameter_groups={"W": w1}),
]
traj = inspect_learning_trajectory(snaps)
assert traj["steps"] == [0, 1]
assert "W" in traj["parameter_trajectories"]

report = run_oscilloscope(
    signal_batches={"demo": SignalBatch(modality="demo", encoded=pkt, labels=labels)},
    learning_snapshots=snaps,
)
assert "demo" in report["layer1_signal"]["packets"]
assert "W" in report["layer3_learning"]["parameter_trajectories"]
print("ISOLATED_BUGSCOPE_OK")
"""
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("PYTHONPATH",)
    }
    env["PYTHONPATH"] = str(PACKAGE_ROOT / "src")
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(PACKAGE_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Isolated run failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert "ISOLATED_BUGSCOPE_OK" in proc.stdout
