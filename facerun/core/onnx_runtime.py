from __future__ import annotations

"""Optional ONNX Runtime session factory with safe CPU fallback."""

from pathlib import Path


def available_providers() -> list[str]:
    try:
        import onnxruntime as ort
        return list(ort.get_available_providers())
    except ImportError:
        return []


def create_session(model_path: str | Path, *, prefer_gpu: bool = True):
    """Create an ONNX session; CUDA is used only when its provider is installed."""
    import onnxruntime as ort

    available = ort.get_available_providers()
    providers = []
    if prefer_gpu and "CUDAExecutionProvider" in available:
        providers.append("CUDAExecutionProvider")
    if "CPUExecutionProvider" in available:
        providers.append("CPUExecutionProvider")
    if not providers:
        providers = available
    if not providers:
        raise RuntimeError("No ONNX Runtime execution provider is available")
    return ort.InferenceSession(str(model_path), providers=providers)
