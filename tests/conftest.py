"""Pytest configuration: stub heavy optional dependencies so test collection
works without torch/cv2/GPU."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock


def _make_torch_stub() -> types.ModuleType:
    """Build a torch stub sufficient for `core.device` to import cleanly."""
    m = types.ModuleType("torch")

    class _Device:
        def __init__(self, type_str: str = "cpu"):
            self.type = type_str

        def __repr__(self) -> str:
            return f"device({self.type!r})"

    m.device = _Device
    m.bfloat16 = "bfloat16"
    m.float16 = "float16"
    m.float32 = "float32"
    m.dtype = type("dtype", (), {"__name__": "torch.dtype"})
    m.Tensor = object

    cuda = types.SimpleNamespace(
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        empty_cache=lambda: None,
        get_device_name=lambda *a, **k: "cpu",
        memory_allocated=lambda *a, **k: 0,
        memory_reserved=lambda *a, **k: 0,
        synchronize=lambda: None,
    )
    m.cuda = cuda
    m.xpu = types.SimpleNamespace(
        is_available=lambda: False,
        is_bf16_supported=lambda: False,
        empty_cache=lambda: None,
        get_device_name=lambda *a, **k: "cpu",
        memory_allocated=lambda *a, **k: 0,
        memory_reserved=lambda *a, **k: 0,
        synchronize=lambda: None,
    )
    m.mps = types.SimpleNamespace(
        is_available=lambda: False,
        empty_cache=lambda: None,
        current_allocated_memory=lambda *a, **k: 0,
        synchronize=lambda: None,
    )

    backends = types.SimpleNamespace(
        mps=types.SimpleNamespace(is_available=lambda: False)
    )
    m.backends = backends

    m.Tensor = object
    nn = types.ModuleType("torch.nn")
    nn.Module = object
    m.nn = nn

    return m


def _ensure_stub(modname: str, attrs: dict | None = None) -> types.ModuleType:
    """Insert a stub module if the real one isn't importable."""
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


_ensure_stub("torch")
sys.modules["torch"] = _make_torch_stub()

_ensure_stub("cv2")
_ensure_stub("numpy", {"ndarray": object, "array": lambda *a, **k: None})
_ensure_stub("PIL", {"Image": types.SimpleNamespace(Image=object, open=lambda *a, **k: None)})
_ensure_stub("PIL.Image", {"Image": object, "open": lambda *a, **k: None})
_ensure_stub("skimage", {"transform": types.ModuleType("transform")})
_ensure_stub("skimage.transform", {"resize": lambda *a, **k: None})
_ensure_stub("transformers", {
    "RTDetrImageProcessor": object,
    "RTDetrV2ForObjectDetection": object,
    "Sam2Model": object,
    "Sam2Processor": object,
    "Sam3TrackerModel": object,
    "Sam3TrackerProcessor": object,
})
_ensure_stub("diffusers", {})
_spandrel = _ensure_stub("spandrel")
_spandrel.ModelLoader = type("ModelLoader", (), {"load_from_file": classmethod(lambda cls, *a, **k: None)})
_spandrel.ModelDescriptor = object
_ensure_stub("safetensors", {})
_ensure_stub("huggingface_hub", {
    "hf_hub_download": lambda *a, **k: None,
    "snapshot_download": lambda *a, **k: None,
})
_ensure_stub("ultralytics", {
    "YOLO": type("YOLO", (), {"__init__": lambda self, *a, **k: None}),
})
_ensure_stub("pythainlp", {})
_ensure_stub("uharfbuzz", {
    "Font": type("Font", (), {"__init__": lambda self, *a, **k: None}),
    "Face": type("Face", (), {"__init__": lambda self, *a, **k: None}),
    "Buffer": type("Buffer", (), {"__init__": lambda self, *a, **k: None}),
    "GlyphInfo": type("GlyphInfo", (), {}),
    "GlyphPosition": type("GlyphPosition", (), {}),
    "HB_MEMORY_WRITABLE": 2,
})
_ensure_stub("fonttools", {
    "ttLib": type("ttLib", (), {"TTFont": type("TTFont", (), {"__init__": lambda self, *a, **k: None})}),
})
_ensure_stub("skia", {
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
_ensure_stub("pyoxipng", {})
_ensure_stub("oxipng", {"optimize": lambda *a, **k: None})
_ensure_stub("sdnq", {})
# `scipy` must be stubbed as a *package* so that
# `from scipy.ndimage import distance_transform_edt`
# (core/image/inpainting.py) resolves. A plain ModuleType has no __path__,
# so the submodule import failed with
# "No module named 'scipy.ndimage'; 'scipy' is not a package".
_scipy = _ensure_stub("scipy", {})
if not hasattr(_scipy, "__path__"):
    _scipy.__path__ = []
_scipy_ndimage = _ensure_stub(
    "scipy.ndimage",
    {
        "distance_transform_edt": lambda *a, **k: None,
        "binary_dilation": lambda *a, **k: None,
        "binary_erosion": lambda *a, **k: None,
        "label": lambda *a, **k: (None, 0),
    },
)
_scipy.ndimage = _scipy_ndimage

_sklearn = _ensure_stub("sklearn", {})
if not hasattr(_sklearn, "__path__"):
    _sklearn.__path__ = []
_sklearn_cluster = _ensure_stub(
    "sklearn.cluster",
    {
        "KMeans": type(
            "KMeans",
            (),
            {
                "__init__": lambda self, *a, **k: None,
                "fit": lambda self, *a, **k: self,
                "fit_predict": lambda self, *a, **k: [],
                "predict": lambda self, *a, **k: [],
            },
        ),
        "DBSCAN": type(
            "DBSCAN",
            (),
            {
                "__init__": lambda self, *a, **k: None,
                "fit": lambda self, *a, **k: self,
                "fit_predict": lambda self, *a, **k: [],
            },
        ),
    },
)
_sklearn.cluster = _sklearn_cluster

# `gradio` is UI-only. The tests never render a UI, they only import modules
# that reference it at module scope.
_gradio = _ensure_stub(
    "gradio",
    {
        "Blocks": type("Blocks", (), {}),
        "update": lambda *a, **k: None,
        "Error": type("Error", (Exception,), {}),
        "Warning": lambda *a, **k: None,
        "Info": lambda *a, **k: None,
        "Progress": type("Progress", (), {}),
        "State": type("State", (), {}),
    },
)
if not hasattr(_gradio, "__path__"):
    _gradio.__path__ = []
_gradio_themes = _ensure_stub("gradio.themes", {"Soft": object, "Base": object})
_gradio.themes = _gradio_themes
if not hasattr(_gradio, "__file__"):
    # PEP 562 module-level __getattr__: resolve any other Gradio component
    # (Group, Row, Column, Tab, ...) to a permissive mock so UI modules can
    # be imported without the real dependency.
    _gradio.__getattr__ = lambda _name: MagicMock()

try:
    import core  # noqa: F401
except Exception:
    try:
        from core import config as _core_config  # noqa: F401
    except Exception:
        pass

import pytest  # noqa: E402


@pytest.fixture
def fresh_agent_router_sessions():
    """Reset AgentRouter per-thread sessions before each test."""
    from utils.endpoints import agent_router

    agent_router.reset_agent_router_session()
    yield
    agent_router.reset_agent_router_session()


@pytest.fixture
def fresh_relay_sessions():
    """Reset relay per-thread sessions before each test."""
    from utils.endpoints import agent_router_relay

    agent_router_relay.reset_relay_session()
    yield
    agent_router_relay.reset_relay_session()


@pytest.fixture
def relay_env_clean(monkeypatch):
    """Strip all AGENTROUTER_RELAY_* env vars before each test."""
    for k in (
        "AGENTROUTER_RELAY_URL",
        "AGENTROUTER_RELAY_TOKEN",
        "AGENTROUTER_RELAY_ENCRYPTION_KEY",
        "AGENTROUTER_RELAY_TIMEOUT",
        "AGENTROUTER_RELAY_TTFB_TIMEOUT",
        "AGENTROUTER_RELAY_DEBUG",
    ):
        monkeypatch.delenv(k, raising=False)
    yield


@pytest.fixture
def fresh_notion_sessions():
    """Reset Notion per-thread sessions before each test."""
    from utils.endpoints import notion

    notion.reset_notion_session()
    yield
    notion.reset_notion_session()
