"""Generic framework adapters shipped with `bugscope`."""

from bugscope.adapters.pytorch import (
    PyTorchEncoderAdapter,
    PyTorchNetworkAdapter,
    analyze_pytorch_schematic,
    capture_pytorch_gradients,
)

__all__ = [
    "PyTorchEncoderAdapter",
    "PyTorchNetworkAdapter",
    "analyze_pytorch_schematic",
    "capture_pytorch_gradients",
]
