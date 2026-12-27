"""Check what a call of the CUDA runtime returns."""

from typing import Any

from cuda.bindings import runtime as cuda


def checked(result: Any) -> Any:
    """Stop on a CUDA error; return what the call gives besides its status."""
    status, *values = result if isinstance(result, tuple) else (result,)
    if status != cuda.cudaError_t.cudaSuccess:
        raise RuntimeError(f"CUDA failed: {status.name}")
    return values[0] if values else None
