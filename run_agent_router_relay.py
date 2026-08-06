#!/usr/bin/env python3
"""Standalone runner for the AgentRouter relay server.

This script lets you run the relay server on a Home PC without installing
all of MangaTranslator's heavy ML dependencies (torch, transformers, etc.).
Only `requests` (and optionally `curl_cffi`) are needed.

Usage:
    python run_agent_router_relay.py \\
        --host 127.0.0.1 --port 8765 \\
        --token <secret> --encryption-key <passphrase>

Or with env vars:
    AGENTROUTER_RELAY_TOKEN=... \\
    AGENTROUTER_RELAY_ENCRYPTION_KEY=... \\
    python run_agent_router_relay.py

See docs/AGENTROUTER_RELAY_GUIDE.md for the full setup guide.
"""

from __future__ import annotations

import os
import sys
import types

# ----------------------------------------------------------------------------
# Minimal stubs for heavy optional deps.
#
# The relay server only needs `requests` (for upstream calls) and the stdlib.
# But `utils.endpoints.__init__` imports `anthropic`, which imports
# `core.config`, which triggers `core/__init__.py`, which imports
# `core.image.cleaning`, which imports `torch`, `cv2`, etc.
#
# Rather than installing all those packages just to run the relay, we stub
# them out. The relay server never actually calls into the heavy ML code —
# it only uses `utils.endpoints.agent_router`'s header builders, which
# don't touch torch.
# ----------------------------------------------------------------------------


def _install_stub(modname: str, attrs: dict | None = None) -> types.ModuleType:
    """Install a stub module if the real one isn't importable."""
    if modname in sys.modules:
        return sys.modules[modname]
    try:
        __import__(modname)
        return sys.modules[modname]
    except Exception:
        m = types.ModuleType(modname)
        if attrs:
            for k, v in attrs.items():
                setattr(m, k, v)
        sys.modules[modname] = m
        return m


def _install_torch_stub() -> None:
    """Install a torch stub sufficient for `core.device` to import cleanly."""
    m = _install_stub("torch")

    class _Device:
        def __init__(self, type_str: str = "cpu"):
            self.type = type_str
            self.index = None

        def __repr__(self) -> str:
            return f"device({self.type!r})"

    m.device = _Device  # type: ignore
    m.bfloat16 = "bfloat16"  # type: ignore
    m.float16 = "float16"  # type: ignore
    m.float32 = "float32"  # type: ignore
    m.dtype = type("dtype", (), {"__name__": "torch.dtype"})  # type: ignore
    m.Tensor = object  # type: ignore
    m.cuda = types.SimpleNamespace(  # type: ignore
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        empty_cache=lambda: None,
        get_device_name=lambda *a, **k: "cpu",
        get_device_capability=lambda *a, **k: None,
        memory_allocated=lambda *a, **k: 0,
        memory_reserved=lambda *a, **k: 0,
        synchronize=lambda: None,
    )
    m.xpu = types.SimpleNamespace(  # type: ignore
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        empty_cache=lambda: None,
        get_device_name=lambda *a, **k: "cpu",
        memory_allocated=lambda *a, **k: 0,
        memory_reserved=lambda *a, **k: 0,
        synchronize=lambda: None,
    )
    m.mps = types.SimpleNamespace(  # type: ignore
        is_available=lambda: False,
        empty_cache=lambda: None,
        current_allocated_memory=lambda *a, **k: 0,
        synchronize=lambda: None,
    )
    m.backends = types.SimpleNamespace(  # type: ignore
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    nn = types.ModuleType("torch.nn")
    nn.Module = object  # type: ignore
    m.nn = nn  # type: ignore


def _install_all_stubs() -> None:
    """Install all stubs needed for the relay server to import cleanly."""
    _install_torch_stub()
    _install_stub("cv2")
    _install_stub("numpy", {"ndarray": object, "array": lambda *a, **k: None})
    _install_stub("PIL", {"Image": types.SimpleNamespace(Image=object, open=lambda *a, **k: None)})
    _install_stub("PIL.Image", {"Image": object, "open": lambda *a, **k: None})
    _install_stub("skimage", {"transform": types.ModuleType("transform")})
    _install_stub("skimage.transform", {"resize": lambda *a, **k: None})
    _install_stub("transformers", {
        "RTDetrImageProcessor": object,
        "RTDetrV2ForObjectDetection": object,
        "Sam2Model": object,
        "Sam2Processor": object,
        "Sam3TrackerModel": object,
        "Sam3TrackerProcessor": object,
        "AutoModelForImageTextToText": object,
        "AutoProcessor": object,
    })
    _install_stub("diffusers", {})
    _spandrel = _install_stub("spandrel")
    _spandrel.ModelLoader = type("ModelLoader", (), {"load_from_file": classmethod(lambda cls, *a, **k: None)})  # type: ignore
    _spandrel.ModelDescriptor = object  # type: ignore
    _install_stub("safetensors", {})
    _install_stub("huggingface_hub", {
        "hf_hub_download": lambda *a, **k: None,
        "snapshot_download": lambda *a, **k: None,
    })
    _install_stub("ultralytics", {
        "YOLO": type("YOLO", (), {"__init__": lambda self, *a, **k: None}),
    })
    _install_stub("pythainlp", {})
    _install_stub("uharfbuzz", {
        "Font": type("Font", (), {"__init__": lambda self, *a, **k: None}),
        "Face": type("Face", (), {"__init__": lambda self, *a, **k: None}),
        "Buffer": type("Buffer", (), {"__init__": lambda self, *a, **k: None}),
        "GlyphInfo": type("GlyphInfo", (), {}),
        "GlyphPosition": type("GlyphPosition", (), {}),
        "HB_MEMORY_WRITABLE": 2,
    })
    _install_stub("fonttools", {
        "ttLib": type("ttLib", (), {"TTFont": type("TTFont", (), {"__init__": lambda self, *a, **k: None})}),
    })
    _install_stub("skia", {
        "Typeface": type("Typeface", (), {}),
        "Font": type("Font", (), {"__init__": lambda self, *a, **k: None}),
        "Canvas": type("Canvas", (), {"__init__": lambda self, *a, **k: None}),
        "Paint": type("Paint", (), {"__init__": lambda self, *a, **k: None}),
        "Image": type("Image", (), {}),
        "Surface": type("Surface", (), {"__init__": lambda self, *a, **k: None}),
        "Color": type("Color", (), {}),
        "ColorSpace": type("ColorSpace", (), {}),
        "AlphaType": type("AlphaType", (), {}),
        "ColorType": type("ColorType", (), {}),
        "Shader": type("Shader", (), {}),
        "Path": type("Path", (), {"__init__": lambda self, *a, **k: None}),
        "Rect": type("Rect", (), {"MakeLTRB": classmethod(lambda cls, *a, **k: None)}),
        "Matrix": type("Matrix", (), {}),
        "kLinearGradientShader": lambda *a, **k: None,
    })
    _install_stub("pyoxipng", {})
    _install_stub("oxipng", {"optimize": lambda *a, **k: None})
    _install_stub("sdnq", {})
    _install_stub("scipy", {})
    _install_stub("sklearn", {})


# ----------------------------------------------------------------------------
# Main entry point.
# ----------------------------------------------------------------------------


def main() -> None:
    # Install stubs BEFORE importing anything from utils/core, so the heavy
    # import chain in utils.endpoints.__init__ doesn't fail.
    _install_all_stubs()

    # Pre-load `core` to fully initialize its package __init__ before we
    # touch `utils.endpoints`. This avoids a circular import where
    # `utils.endpoints.__init__` → `anthropic` → `core.config` →
    # `core/__init__` → `core.pipeline` → `core.services.translation` →
    # `from utils.endpoints import ...` (which is still being initialized).
    try:
        import core  # noqa: F401
    except Exception:
        try:
            from core import config as _core_config  # noqa: F401
        except Exception:
            pass

    # Now we can safely import the relay server.
    from utils.endpoints.agent_router_relay_server import _main

    _main()


if __name__ == "__main__":
    main()
