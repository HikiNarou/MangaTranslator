"""T4 GPU compatibility helpers for MangaTranslator.

=============================================================================
WHY THIS MODULE EXISTS
=============================================================================
Google Colab's free tier offers NVIDIA Tesla T4 GPUs (Turing architecture,
compute capability 7.5). T4 has two quirks that affect ML pipelines:

  1. **bfloat16 is emulated, not native.**
     `torch.cuda.is_bf16_supported()` returns True on T4 when CUDA 11+ is
     installed (PTX-based emulation), but performance is ~2-4× worse than
     float16. Native bf16 requires Ampere (sm_80+) or newer.

  2. **flash_attention_2 is unsupported.**
     `flash-attn` requires sm_80+ (Ampere). On T4 it either fails to import
     or fails at runtime with a CUDA error. The correct fallbacks are
     `sdpa` (PyTorch 2.0+ Scaled Dot-Product Attention) and `eager`
     (vanilla PyTorch attention).

This module centralises T4 detection and safe defaults so callers don't
have to repeat the capability check everywhere.

=============================================================================
T4-SUPPORTED MODEL FORMATS
=============================================================================
The MangaTranslator pipeline uses these local models on Colab T4:

  | Component        | Format           | T4-Supported Quants                  |
  |------------------|------------------|---------------------------------------|
  | FLUX.2 Klein 4B  | GGUF (sd.cpp)    | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0   |
  | FLUX.2 Klein 9B  | GGUF (sd.cpp)    | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0   |
  | FLUX.1 Kontext   | GGUF (sd.cpp)    | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0   |
  | T5-XXL encoder   | GGUF (sd.cpp)    | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0   |
  | Qwen3-4B/8B      | GGUF (sd.cpp)    | Q3_K_XL, Q4_K_XL, Q5_K_XL, Q6_K_XL   |
  | PaddleOCR-VL     | safetensors      | fp16 (loaded via transformers)       |
  | RT-DETRv2        | safetensors      | fp16 (loaded via transformers)       |
  | SAM 2.1 / SAM 3  | safetensors      | fp16 (loaded via transformers)       |
  | YOLO speech/OSB  | pt               | fp16 (loaded via ultralytics)        |
  | FLUX.1 Kontext   | SDNQ 4-bit       | SDNQ quant (cross-platform)          |
  | 2x-AnimeSharpV4  | pth              | fp32 (ESRGAN, small)                 |

All quants listed work on T4 with sd.cpp's CUDA backend. The `F16` (unquantised)
variant also works but is memory-heavy on T4's 16GB VRAM — recommend Q4_K_M or
Q5_K_M for FLUX 9B / Kontext.

=============================================================================
PUBLIC API
=============================================================================
  get_compute_capability()           -> Optional[tuple[int, int]]
  is_turing_gpu()                    -> bool
  is_t4_gpu()                        -> bool
  get_t4_safe_dtype(device=None)     -> torch.dtype
  get_t4_safe_attention_impls(device=None) -> tuple[str, ...]
  get_t4_supported_gguf_quants()     -> tuple[str, ...]
  enforce_t4_compat()                -> dict[str, Any]
  describe_t4_compat()               -> dict[str, Any]
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

try:
    import torch  # type: ignore
except Exception:  # pragma: no cover — torch is a hard dep in production
    torch = None  # type: ignore


# ============================================================================
# DETECTION
# ============================================================================


def get_compute_capability(device: Optional[Any] = None) -> Optional[Tuple[int, int]]:
    """Return the CUDA compute capability of the given device as ``(major, minor)``.

    Returns ``None`` if CUDA is unavailable or the device is not a CUDA device.
    """
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        if device is None:
            device = torch.device("cuda")
        elif hasattr(device, "type") and device.type != "cuda":
            return None
        idx = device.index if getattr(device, "index", None) is not None else 0
        return torch.cuda.get_device_capability(idx)
    except Exception:
        return None


def is_turing_gpu(device: Optional[Any] = None) -> bool:
    """Return True if the device is a Turing-architecture GPU (sm_75 family).

    Turing GPUs (T4, GTX 20-series, RTX 20-series) have compute capability
    7.x. They lack native bf16 and flash-attention-2 support.
    """
    cap = get_compute_capability(device)
    if cap is None:
        return False
    major, minor = cap
    return major == 7


def is_t4_gpu(device: Optional[Any] = None) -> bool:
    """Return True if the device is specifically an NVIDIA Tesla T4.

    Detection is by name (case-insensitive substring "T4") AND compute
    capability 7.5. This avoids false positives on Titan V (sm_70) and
    RTX 2080 (sm_75 but consumer, not Colab).
    """
    if not is_turing_gpu(device):
        return False
    cap = get_compute_capability(device)
    if cap is None or cap != (7, 5):
        return False
    try:
        if torch is None or not torch.cuda.is_available():
            return False
        idx = 0
        if device is not None and getattr(device, "index", None) is not None:
            idx = device.index
        name = torch.cuda.get_device_name(idx).lower()
        # Match "Tesla T4", "T4", "nvidia t4" — but not "RTX 4080" etc.
        return "t4" in name and "rtx" not in name
    except Exception:
        return False


# ============================================================================
# SAFE DEFAULTS
# ============================================================================


def get_t4_safe_dtype(device: Optional[Any] = None) -> Optional[Any]:
    """Return the optimal dtype for a T4 / Turing GPU.

    On T4: returns ``torch.float16`` (fp16) — bf16 is emulated and ~2-4× slower.
    On non-T4 devices: returns ``None`` (caller should use the default logic
    in ``core.device.get_best_dtype``).
    On non-CUDA: returns ``None``.
    """
    if torch is None:
        return None
    if is_turing_gpu(device):
        return torch.float16
    return None


def get_t4_safe_attention_impls(device: Optional[Any] = None) -> Tuple[str, ...]:
    """Return the tuple of attention implementations safe for T4.

    On T4 / Turing: returns ``("sdpa", "eager")`` — flash_attention_2 requires
    sm_80+ (Ampere) and will fail at runtime.
    On non-T4 CUDA: returns ``("flash_attention_2", "sdpa", "eager")`` (full
    fallback chain as before).
    On non-CUDA: returns ``("eager",)``.
    """
    if torch is None:
        return ("eager",)
    if not torch.cuda.is_available():
        return ("eager",)
    if is_turing_gpu(device):
        # flash_attention_2 requires Ampere (sm_80+). Skip on Turing (T4, RTX 20xx).
        return ("sdpa", "eager")
    return ("flash_attention_2", "sdpa", "eager")


def get_t4_supported_gguf_quants() -> Tuple[str, ...]:
    """Return the tuple of GGUF quantization formats verified to work on T4.

    All standard K-quants work on T4 via sd.cpp's CUDA backend. The exotic
    Q8_K_VARIANT-type quants are omitted because the project doesn't use them
    and some have known issues on Turing.
    """
    # Ordered from smallest (fastest) to largest (highest quality).
    return (
        "Q3_K_M",
        "Q3_K_S",
        "Q4_K_M",
        "Q4_K_S",
        "Q5_K_M",
        "Q5_K_S",
        "Q6_K",
        "Q8_0",
        "F16",
    )


def enforce_t4_compat() -> dict:
    """Return a dict of T4-specific overrides that callers should apply.

    Returns:
        Dict with keys:
          - ``device``: torch.device or None
          - ``dtype``: torch.float16 if T4 detected, else None
          - ``attention_impls``: tuple of attention impls to try
          - ``gguf_quants``: tuple of supported GGUF quants
          - ``is_t4``: bool
          - ``is_turing``: bool
          - ``compute_capability``: tuple or None
    """
    if torch is None:
        return {
            "device": None,
            "dtype": None,
            "attention_impls": ("eager",),
            "gguf_quants": get_t4_supported_gguf_quants(),
            "is_t4": False,
            "is_turing": False,
            "compute_capability": None,
        }
    try:
        device = torch.device("cuda") if torch.cuda.is_available() else None
    except Exception:
        device = None
    return {
        "device": device,
        "dtype": get_t4_safe_dtype(device),
        "attention_impls": get_t4_safe_attention_impls(device),
        "gguf_quants": get_t4_supported_gguf_quants(),
        "is_t4": is_t4_gpu(device),
        "is_turing": is_turing_gpu(device),
        "compute_capability": get_compute_capability(device),
    }


def describe_t4_compat() -> dict:
    """Return a human-readable description of the T4 compatibility status.

    Useful for diagnostics and the debug dump.
    """
    info = enforce_t4_compat()
    cap = info["compute_capability"]
    return {
        "is_t4": info["is_t4"],
        "is_turing": info["is_turing"],
        "compute_capability": f"{cap[0]}.{cap[1]}" if cap else "N/A",
        "dtype": "float16" if info["dtype"] is not None and "float16" in str(info["dtype"]) else "default",
        "attention_impls": list(info["attention_impls"]),
        "gguf_quants_supported": list(info["gguf_quants"]),
        "notes": (
            "T4 detected — forcing fp16 (bf16 is emulated on Turing, ~2-4× slower). "
            "Skipping flash_attention_2 (requires sm_80+)."
        )
        if info["is_t4"]
        else (
            "Turing GPU detected — forcing fp16, skipping flash_attention_2."
            if info["is_turing"]
            else "No T4/Turing GPU detected — using default dtype and attention impls."
        ),
    }


__all__ = [
    "get_compute_capability",
    "is_turing_gpu",
    "is_t4_gpu",
    "get_t4_safe_dtype",
    "get_t4_safe_attention_impls",
    "get_t4_supported_gguf_quants",
    "enforce_t4_compat",
    "describe_t4_compat",
]
