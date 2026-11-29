<div align="center">

<img src="assets/icon.png" width="112" alt="MangaTranslator Logo" />

# MangaTranslator — Enhanced Edition

**End-to-end AI manga, manhwa, manhua, and comic translator — hardened for Cloudflare-fronted endpoints, adaptive GPU VRAM budgets, and remote deployments.**

[![Version](https://img.shields.io/badge/Version-1.28.3-0877d2?style=flat-square&labelColor=181717)](core/_version.py)
[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=181717)](pyproject.toml)
[![License](https://img.shields.io/github/license/HikiNarou/MangaTranslator?style=flat-square&labelColor=181717&color=2ea44f)](LICENSE)
[![Last Commit](https://img.shields.io/github/last-commit/HikiNarou/MangaTranslator?style=flat-square&labelColor=181717&color=8957e5)](https://github.com/HikiNarou/MangaTranslator/commits/main)
[![Upstream](https://img.shields.io/badge/Based%20on-meangrinch%2FMangaTranslator-555?style=flat-square&logo=github&labelColor=181717)](https://github.com/meangrinch/MangaTranslator)

[What's New in This Fork](#whats-new-in-this-fork) •
[Architecture](#cloudflare-bypass-v3-architecture) •
[Quick Start](#quick-start) •
[Usage](#usage) •
[Documentation](#documentation) •
[Attribution & License](#upstream-attribution--license)

</div>

---

## Overview

**MangaTranslator** automates the full manga translation pipeline in a single pass — detecting speech bubbles and outside-bubble (OSB) text, restoring artwork via diffusion or LaMa inpainting, extracting and translating text across 60+ languages with cloud or local LLMs, and typesetting clean localized lettering with custom font packs.

This repository is an actively maintained fork by **[HikiNarou](https://github.com/HikiNarou)** built on top of [meangrinch/MangaTranslator](https://github.com/meangrinch/MangaTranslator), focused on real-world production reliability: surviving Cloudflare WAF/Turnstile & origin timeouts on third-party LLM proxies, optimizing diffusion inpainting VRAM on consumer/cloud GPUs, and exposing turnkey remote/LAN Web UI hosting.

<div align="center">

| Original Page | Translated Output (One-Click) |
| :---: | :---: |
| <img src="docs/images/example_original.jpg" width="380" alt="Original manga page" /> | <img src="docs/images/example_translation.jpg" width="380" alt="Translated manga page" /> |

</div>

---

## What's New in This Fork

Summary of engineering additions and enhancements contributed on top of upstream:

| Area | Contribution | Key Modules |
| :--- | :--- | :--- |
| **Cloudflare Bypass V3** | Modular multi-layer transport (`auto` / `curl_cffi` / `stealth`) with JA3/JA4 TLS fingerprint impersonation, host-matched persistent `cf_clearance` / `__cf_bm` cookie & UA storage, proxy rotation, escalating block cooldowns, and Camoufox stealth-browser solving with in-browser `fetch()` fallback. Wired across Web UI, CLI, config, OpenRouter metadata, and OpenAI-Compatible model discovery. | [`utils/cf_bypass/`](utils/cf_bypass/__init__.py), [`utils/endpoints/_http.py`](utils/endpoints/_http.py), [`ui/layout.py`](ui/layout.py), [`ui/callbacks.py`](ui/callbacks.py) |
| **SSE Streaming & 524 Resilience** | Default-on SSE streaming (`"stream": true`) for OpenAI-Compatible providers to prevent Cloudflare HTTP `524` (~100s idle origin timeout) during long whole-page generations, transparent reassembly into standard `chat.completion` payloads, automatic HTTP `400` non-streaming fallback, and retry backoff covering `408` and Cloudflare `520–526`. | [`utils/sse_stream.py`](utils/sse_stream.py), [`utils/endpoints/openai_compatible.py`](utils/endpoints/openai_compatible.py), [`utils/endpoints/_http.py`](utils/endpoints/_http.py) |
| **Adaptive FLUX Klein Presets** | GPU-aware 3-state Low VRAM Mode (`auto` / `on` / `off`) for NVIDIA SDNQ FLUX.2 Klein (4B/9B) and FLUX.3 Image Klein: profiles T4-class (FP16/FP32) vs. A10-class+ (BF16 + INT8 matmul), pre-encodes & unloads the text encoder before loading the transformer/VAE, cascades safe fallbacks on OOM/NaN, and respects custom `PYTORCH_ALLOC_CONF`. | [`core/ml/osb_presets.py`](core/ml/osb_presets.py), [`core/device.py`](core/device.py), [`core/ml/model_manager.py`](core/ml/model_manager.py) |
| **Remote & LAN Web UI Launch** | Native launch flags in `app.py` for `--share` (public `gradio.live` tunnel for Google Colab & remote GPU hosts) and `--lan` (`0.0.0.0` binding for local network devices). | [`app.py`](app.py) |
| **Diagnostics & Test Suites** | Surfaces root-cause provider errors (`All bubbles failed. Last error: ...`) in batch logs and adds dedicated test suites for Cloudflare bypass, SSE stream reassembly, and adaptive OSB load planning. | [`core/pipeline.py`](core/pipeline.py), [`tests/test_cf_bypass.py`](tests/test_cf_bypass.py), [`tests/test_sse_streaming.py`](tests/test_sse_streaming.py), [`tests/test_osb_presets.py`](tests/test_osb_presets.py) |

---

## Cloudflare Bypass V3 Architecture

When `cf_bypass_enabled` is turned **off** (default), all requests pass straight through standard `requests` with zero overhead. When **enabled**, requests escalate only as far as required:

```mermaid
flowchart LR
    Req["LLM / Model Request"] --> Toggle{"CF Bypass Enabled?"}
    Toggle -- "Off" --> Plain["Standard HTTP + SSE Stream"]
    Toggle -- "On: auto / curl_cffi" --> L1["Layer 1: curl_cffi TLS Impersonation + Persistent cf_clearance"]
    L1 -- "WAF / Challenge" --> L2["Layer 2: Session, Profile & Proxy Rotation + Cooldown"]
    L2 -- "Still Challenged (auto)" --> L3["Layer 3: Camoufox Stealth Browser Solver"]
    L3 -- "Graft Clearance Cookie & UA" --> L1
    L3 -- "Last Resort" --> L4["Layer 4: In-Browser fetch()"]
    Toggle -- "On: stealth" --> L4
    Plain --> Out["SSE Reassembly & Response Parser"]
    L1 -- "200 OK" --> Out
    L4 -- "200 OK" --> Out
```

- **State persistence:** Host-scoped clearance cookies and pinned User-Agent profiles are saved atomically to `cf_bypass_state.json` under the local app config directory (`%LOCALAPPDATA%/MangaTranslator/` on Windows, `~/MangaTranslator/` on Linux/macOS) and reused across runs.
- **Modes:** `auto` (recommended layered escalation) · `curl_cffi` (fast TLS impersonation only, never spawns a browser) · `stealth` (routes every request through the live Camoufox browser).

---

## Core Capabilities

| Stage | Supported Technologies |
| :--- | :--- |
| **Interfaces & Batching** | Gradio Web UI (`app.py`, port `7676`), full CLI (`main.py`), single image, folder, and ZIP/CBZ archive processing with directory preservation |
| **Detection & Segmentation** | YOLOv8m & Manga109 speech bubble detectors, AnimeText YOLO, RT-DETR-v2 comic detector, SAM 2.1 / SAM 3, Koharu Text SAM-TS-L |
| **Inpainting / Cleaning** | Fibo 2.0 Edit Turbo, FLUX.3 Image Klein, Qwen-Image-2.1-Turbo, FLUX.2 Klein (4B / 9B), FLUX.1 Kontext (SDNQ / sd.cpp / Nunchaku), LaMa Manga, OpenCV, plus `--cleaning-only` mode |
| **OCR Engines** | Multimodal LLM OCR, plus local OCR options: `baberu-ocr`, `hayai-ocr-v2.5-nova`, `manga-ocr`, and `paddleocr-vl-1.6` |
| **LLM Providers (13)** | Google, OpenAI, Anthropic, SpaceXAI, Meta Model, DeepSeek, Z.ai, Moonshot AI, Xiaomi MiMo, QwenCloud, OpenCode, OpenRouter, and OpenAI-Compatible (local `llama.cpp`, vLLM, Azure, or reverse proxies) |
| **Typesetting & Upscaling** | Auto font sizing, hyphenation, vertical/tilted OSB rendering, custom `.ttf`/`.otf` font packs, cross-page terminology/glossary memory, and `2x-AnimeSharpV4` upscaling |

---

## Quick Start

### 1. Clone & Create Virtual Environment

Requires **Python 3.11+** and **Git**.

```bash
git clone https://github.com/HikiNarou/MangaTranslator.git
cd MangaTranslator
python -m venv venv

# Windows (PowerShell / CMD)
.\venv\Scripts\activate

# Linux / macOS
source venv/bin/activate
```

### 2. Install PyTorch & Dependencies

Install the PyTorch build matching your hardware (see [Installation Guide](docs/INSTALLATION.md) for ROCm, Intel XPU, macOS MPS, and optional Nunchaku wheels):

```bash
# Example: NVIDIA CUDA 13.0
pip install torch==2.14.1+cu130 torchvision==0.29.1+cu130 --extra-index-url https://download.pytorch.org/whl/cu130

# Install core dependencies (includes curl_cffi for Cloudflare TLS impersonation)
pip install -r requirements.txt
```

### 3. Install Optional Stealth Browser Layer (Camoufox)

Only needed if your LLM endpoint triggers interactive Cloudflare Turnstile / JS challenges that require a headless or rendered browser solver:

```bash
pip install ".[stealth]"
python -m camoufox fetch
```

> [!NOTE]
> Models download automatically into `models/` on first use. Pass `--hf-cache` to reuse your default Hugging Face cache directory instead. Outside-bubble (OSB) detection requires a Hugging Face token (`HF_TOKEN`) with access to [deepghs/AnimeText_yolo](https://huggingface.co/deepghs/AnimeText_yolo).

---

## Usage

### Web UI (`app.py`)

```bash
# Local Web UI (default: http://127.0.0.1:7676)
python app.py --open-browser

# Expose on local network (LAN)
python app.py --lan --port 7676

# Create a public gradio.live link (e.g., Google Colab / remote GPU host)
python app.py --share --hf-cache
```

Configure your LLM provider, API keys, **Cloudflare Bypass** (`Config → Translation`), and **Low VRAM Mode** (`auto` / `on` / `off` under `Config → OSB Text`) directly from the UI and click **Save Config**.

### Command Line (`main.py`)

```bash
# Standard page translation
python main.py --input "path/to/page.jpg" \
  --input-language "Japanese" --output-language "English" \
  --font-dir "fonts/Komika Hand" \
  --provider Google --google-api-key "<API_KEY>" \
  --osb-enable --osb-font-dir "fonts/Comicka" --osb-hf-token "<HF_TOKEN>"

# OpenAI-Compatible endpoint behind Cloudflare (auto bypass + SSE streaming)
python main.py --input "path/to/chapter.cbz" \
  --provider "OpenAI-Compatible" \
  --openai-compatible-url "https://example.com/v1" \
  --openai-compatible-api-key "<API_KEY>" \
  --cf-bypass --cf-bypass-mode auto --cf-bypass-timeout 90

# Cleaning-only mode (erase text without translating, useful for manual scanlation)
python main.py --input "path/to/page.jpg" --cleaning-only
```

> [!TIP]
> SSE streaming (`--openai-compatible-streaming`) is enabled by default for OpenAI-Compatible endpoints to avoid HTTP 524 timeouts. Use `--no-openai-compatible-streaming` if you need to force buffered requests.

---

## Project Structure

```text
MangaTranslator/
├── app.py                     # Gradio Web UI launcher (--port, --lan, --share, --hf-cache)
├── main.py                    # CLI entry point (translation, batching, CF bypass & OSB flags)
├── core/
│   ├── ml/osb_presets.py      # Adaptive NVIDIA T4/A10 FLUX Klein load & offload presets
│   ├── ml/model_manager.py    # Model lifecycle, SDNQ / sd.cpp / Nunchaku loading & fallbacks
│   ├── image/                 # Detection, segmentation, cleaning, inpainting, tilt & sorting
│   ├── services/              # LLM translation orchestration & prompt building
│   ├── text/                  # Font management, layout engine & rendering
│   └── pipeline.py            # End-to-end single-page & batch pipeline
├── utils/
│   ├── cf_bypass/             # Cloudflare Bypass V3 (detector, settings, state, transports, manager, stealth)
│   ├── endpoints/             # Provider HTTP clients & retry/SSE streaming plumbing
│   └── sse_stream.py          # Dependency-free SSE stream consumer & completion reassembler
├── ui/                        # Gradio layout, callbacks, settings persistence & view models
├── tests/                     # Pytest suite (CF bypass, SSE streaming, endpoints, presets, UI, core)
└── docs/                      # Detailed setup, configuration, CLI, hardware & troubleshooting guides
```

---

## Development & Testing

Install dev tools and run the test suite & linter:

```bash
pip install -e ".[dev]"

# Run targeted tests for fork features
pytest tests/test_cf_bypass.py tests/test_sse_streaming.py tests/test_osb_presets.py tests/test_endpoints.py

# Run full test suite
pytest

# Lint check
ruff check .
```

### Contributing

Contributions, bug reports, and pull requests are welcome:

1. Fork this repository and create a topic branch from `main` (e.g., `feat/...` or `fix/...`).
2. Follow [Conventional Commits](https://www.conventionalcommits.org/) (`feat(...)`, `fix(...)`, `docs(...)`, `test(...)`).
3. Ensure `pytest` and `ruff check .` pass without regressions, and never commit API keys, `.env`, `config.json`, or `cf_bypass_state.json`.
4. Open a pull request describing the motivation, changes, and verification steps.

---

## Documentation

| Guide | Description |
| :--- | :--- |
| [Hardware Requirements](docs/HARDWARE_REQUIREMENTS.md) | VRAM budgets, T4/A10 FLUX Klein presets, and backend recommendations |
| [Installation](docs/INSTALLATION.md) | Platform-specific PyTorch (CUDA, ROCm, XPU, MPS) and optional Nunchaku setup |
| [Configuration](docs/CONFIGURATION.md) | LLM providers, environment variables, Cloudflare Bypass, SSE streaming, OSB & fonts |
| [CLI Reference](docs/CLI.md) | Command-line examples and Cloudflare bypass flag reference |
| [Fonts](docs/FONTS.md) | Font pack layout and recommended comic/manga typefaces |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | Common GPU, HTTP 524, API, and pipeline fixes |

*Upstream README translations: [简体中文](docs/translations/zh/README.md) · [한국어](docs/translations/ko/README.md) · [日本語](docs/translations/ja/README.md)*

---

## Upstream Attribution & License

- **License:** [Apache-2.0](LICENSE)
- **Fork Maintainer:** [HikiNarou](https://github.com/HikiNarou)
- **Upstream Project:** [meangrinch/MangaTranslator](https://github.com/meangrinch/MangaTranslator) created by [grinnch](https://github.com/meangrinch) — if you enjoy the core MangaTranslator project, consider supporting the original author on [Ko-fi](https://ko-fi.com/grinnch).

<details>
<summary><b>ML Models, Transports & Libraries</b></summary>

- **Cloudflare Bypass & Stealth:** [curl_cffi](https://github.com/lexiforest/curl_cffi), [Camoufox](https://github.com/daijro/camoufox)
- **Detection & Segmentation:** [YOLOv8m Speech Bubble](https://huggingface.co/kitsumed/yolov8m_seg-speech-bubble), [Manga109 Segmentation Bubble](https://huggingface.co/huyvux3005/manga109-segmentation-bubble), [Manga109 YOLO](https://huggingface.co/deepghs/manga109_yolo), [AnimeText YOLO](https://huggingface.co/deepghs/AnimeText_yolo), [Comic Text & Bubble RT-DETR-v2](https://huggingface.co/ogkalu/comic-text-and-bubble-detector), [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large), [SAM 3](https://huggingface.co/facebook/sam3), [Koharu Text SAM-TS-L](https://huggingface.co/mayocream/koharu-text-sam-ts-l)
- **OCR:** [Baberu OCR](https://huggingface.co/genshiai-daichi/baberu-ocr), [Hayai OCR v2.5 Nova](https://huggingface.co/JustANormalTinkerer/hayai-ocr-v2.5-nova), [Manga OCR](https://github.com/kha-white/manga-ocr), [PaddleOCR-VL-1.6](https://huggingface.co/PaddlePaddle/PaddleOCR-VL-1.6)
- **Inpainting & Quantization:** [LaMa Manga](https://huggingface.co/mayocream/lama-manga), [FLUX.1 Kontext](https://huggingface.co/black-forest-labs/FLUX.1-Kontext-dev), [FLUX.2 Klein 4B](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B), [FLUX.2 Klein 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B), [FLUX.3 Image Klein](https://huggingface.co/black-forest-labs/flux-3-image-klein), [Fibo 2.0 Edit Turbo](https://huggingface.co/briaai/Fibo-2.0-edit-turbo), [Qwen-Image-2.1-Turbo](https://huggingface.co/Qwen/Qwen-Image-2.1-Turbo), [Nunchaku](https://github.com/nunchaku-ai/nunchaku), [stable-diffusion.cpp](https://github.com/leejet/stable-diffusion.cpp), SDNQ Quants ([Disty0](https://huggingface.co/Disty0), [OzzyGT](https://huggingface.co/OzzyGT), [SamuelTallet](https://huggingface.co/SamuelTallet)), [Unsloth Quants](https://huggingface.co/unsloth), INT8 ConvRot ([Comfy-Org](https://huggingface.co/Comfy-Org), [ml-resources](https://huggingface.co/ml-resources))
- **Upscaling:** [2x-AnimeSharpV4](https://huggingface.co/Kim2091/2x-AnimeSharpV4)

</details>
