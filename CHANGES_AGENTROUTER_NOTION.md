# MangaTranslator — AgentRouter + Notion AI Integration

This document describes the integration of two new LLM providers into
MangaTranslator v1.21.5:

1. **AgentRouter** — `https://agentrouter.org` — OpenAI-compatible gateway
   with WAF bypass.
2. **Notion AI** — `https://www.notion.so/api/v3/runInferenceTranscript` —
   cookie-based, 22-model dessert-codename router.

Both providers are integrated end-to-end:
- Endpoint modules with 10-layer architecture
- `core.config.TranslationConfig` credential fields
- `core.llm_defaults` sampling defaults
- `utils.model_metadata` helpers
- `core.services.translation` dispatch in `_call_llm_endpoint` +
  `_build_generation_config`
- `ui.settings_manager.PROVIDER_MODELS` + `DEFAULT_SETTINGS` +
  `CANONICAL_CONFIG_KEY_ORDER`
- `ui.ui_models.UITranslationProviderSettings` + `to_save_dict` +
  `from_dict` + `map_ui_to_backend_config`
- `ui.utils` (validation, reasoning-model detection, slider interactivity,
  success-message formatting)
- `ui.callbacks._build_ui_state_from_args` + `_validate_ui_state` +
  `handle_save_config_click` + `handle_reset_defaults_click`
- `ui.layout` — new Textbox UI components + inputs/outputs wiring
- `requirements.txt` — added `cloudscraper>=1.2.71`
- `tests/` — 210 test cases (86 AgentRouter + 71 Notion + 44 integration
  + 50 AgentRouter Relay + 27 T4-compat + 5 misc)

---

## NEW in this release — AgentRouter Relay + T4 GPU Compatibility

### AgentRouter Relay (Colab / data-center IP scope)

AgentRouter sits behind Aliyun WAF which **blocks all data-center ASNs**
(Google Cloud, AWS, Azure, etc.). Google Colab and Kaggle run on
data-center IPs, so direct AgentRouter requests from Colab fail with
HTTP 401 `unauthorized_client_error`.

The **AgentRouter Relay** routes requests through your **Home PC's
residential IP** via Cloudflare Tunnel:

```
Google Colab (data-center IP)
   ↓ HTTPS POST (HMAC-signed, AES-encrypted API key)
Cloudflare Tunnel (terminates TLS at CF edge)
   ↓ HTTP/1.1 to localhost:port on Home PC
Home PC Relay Server (residential IP)
   ↓ HTTPS to https://agentrouter.org/v1/... (10-layer bypass reused)
agentrouter.org (Aliyun WAF accepts residential IP)
```

#### Files added
- `utils/endpoints/agent_router_relay.py` — Client-side relay (Colab).
  Implements: HMAC-SHA256 auth + nonce replay protection + end-to-end
  API-key encryption (PBKDF2-HMAC-SHA256 + AES-256-CTR-like keystream +
  HMAC tag, encrypt-then-MAC) + SSE byte-passthrough + auto path-switch
  on `unauthorized_client_error` + transparent fallback to direct path.
- `utils/endpoints/agent_router_relay_server.py` — Server-side relay
  (Home PC, stdlib `http.server`-based, zero non-optional deps).
  Implements: HMAC verification + nonce LRU cache (10k entries, ±60s
  window) + API-key decryption + fresh `requests.Session` per request
  (R-08 connection isolation) + optional `curl_cffi` for Chrome-131 TLS
  fingerprint impersonation + optional residential-IP ASN enforcement
  (refuses to start on known data-center ASNs) + SSE streaming
  passthrough.
- `docs/AGENTROUTER_RELAY_GUIDE.md` — Comprehensive setup guide
  (Home PC + Colab side, troubleshooting, security model).
- `tests/test_agent_router_relay.py` — 50 tests covering all 13 layers
  (config, encryption, signature, auth headers, nonce cache, session
  mgmt, transparent delegation, error handling, success path, health
  check, credential validation, debug dump, end-to-end relay server).

#### Files modified
- `utils/endpoints/agent_router.py` — `call_agent_router_endpoint()`
  now checks `is_relay_enabled()` at the top and transparently
  delegates to `call_via_relay()`. When relay is disabled (env vars
  unset), the existing direct path is used unchanged.
- `utils/endpoints/__init__.py` — Exports relay symbols.
- `core/config.py` — Adds `agent_router_relay_url`,
  `agent_router_relay_token`, `agent_router_relay_encryption_key` fields
  + env fallbacks.
- `tests/conftest.py` — Adds `fresh_relay_sessions` and
  `relay_env_clean` fixtures.
- `requirements.txt` — Adds `cloudscraper>=1.2.71` (per the original
  CHANGES doc — was missing from the file).

#### Environment variables (Colab side)
| Variable | Required | Description |
|----------|----------|-------------|
| `AGENTROUTER_API_KEY` | Yes | `sk-...` from agentrouter.org. |
| `AGENTROUTER_RELAY_URL` | Yes | Cloudflare Tunnel URL pointing at Home PC. |
| `AGENTROUTER_RELAY_TOKEN` | Yes | HMAC shared secret (≥ 32 chars). |
| `AGENTROUTER_RELAY_ENCRYPTION_KEY` | Yes | API-key encryption passphrase (≥ 32 chars). |
| `AGENTROUTER_RELAY_TIMEOUT` | No | Total request timeout (default: 120s). |
| `AGENTROUTER_RELAY_TTFB_TIMEOUT` | No | TTFB timeout (default: 15s). |
| `AGENTROUTER_RELAY_DEBUG` | No | `1` for verbose JSON dump. |

#### CLI (Home PC side)
```bash
python -m utils.endpoints.agent_router_relay_server \
    --host 127.0.0.1 --port 8765 \
    --token <secret> --encryption-key <passphrase> \
    --debug
```

#### 10-layer bypass architecture
1. **HMAC-SHA256 request auth** — every request signed over
   (METHOD, PATH, TIMESTAMP, NONCE, BODY_SHA256). Shared secret never
   traverses the tunnel.
2. **Nonce replay protection** — LRU cache (10k entries, ±60s window).
   Stale entries garbage-collected on each insert.
3. **End-to-end API-key encryption** — PBKDF2-HMAC-SHA256 (210k
   iterations) → 32-byte enc_key + 32-byte hmac_key (domain-separated
   by salt suffix). Keystream = SHA256-CTR (HMAC-SHA256 in counter
   mode). Encrypt-then-MAC: tag = HMAC-SHA256(hmac_key, nonce || ct).
   Constant-time verification via `hmac.compare_digest`.
4. **TLS fingerprint impersonation** (optional, server-side) — if
   `curl_cffi` is installed, uses
   `curl_cffi.requests.Session(impersonate="chrome131")` so the TLS
   ClientHello looks like Chrome 131. Defeats JA3/JA4-based WAF
   fingerprinting.
5. **Header ordering** (server-side) — reuses the existing
   `_anthropic_path_headers()` / `_openai_path_headers()` from
   `utils.endpoints.agent_router`, preserving the Claude-Code wire
   image that the WAF whitelist accepts.
6. **Residential IP enforcement** (optional, server-side) — at startup
   the relay server pings `ipinfo.io/json` and refuses to start if the
   outbound IP belongs to a known data-center ASN (Google, AWS, Azure,
   DigitalOcean, Vultr, OVH, Hetzner, Oracle, Linode, Scaleway,
   Alibaba, Tencent). Override with `--no-require-residential-ip`.
7. **Per-request connection isolation** (R-08) — server creates a fresh
   `requests.Session` per request and closes it after — failed auth/CF
   challenges never poison the pool.
8. **SSE byte-passthrough** — relay forwards SSE chunks as they arrive
   (no buffering, chunked transfer-encoding). Client reuses the
   existing `_iter_sse_events()` parser (R-01 incremental UTF-8 +
   R-02 cross-chunk frame buffer).
9. **Auto path switching** (preserved) — on
   `unauthorized_client_error`, client retries on the Anthropic path
   (`/v1/messages?beta=true`) through the same relay. Same recovery
   loop as the direct path.
10. **Transparent fallback** — if `AGENTROUTER_RELAY_URL` is unset,
    `is_relay_enabled()` returns False and the existing direct path is
    used unchanged. Zero-config for non-Colab users.

### T4 GPU Compatibility

Google Colab's free tier offers NVIDIA Tesla T4 GPUs (Turing, sm_75).
T4 has two quirks that affect ML pipelines:

1. **bfloat16 is emulated (PTX), ~2-4× slower than fp16.**
   `torch.cuda.is_bf16_supported()` returns True on T4 (CUDA 11+), so
   the default `get_best_dtype()` would pick bf16 — bad on T4.
2. **flash_attention_2 requires sm_80+ (Ampere).** On T4 it fails at
   runtime with a CUDA error.

#### Files added
- `core/t4_compat.py` — T4 detection + safe defaults.
  Functions: `get_compute_capability()`, `is_turing_gpu()`,
  `is_t4_gpu()`, `get_t4_safe_dtype()`,
  `get_t4_safe_attention_impls()`, `get_t4_supported_gguf_quants()`,
  `enforce_t4_compat()`, `describe_t4_compat()`.
- `tests/test_t4_compat.py` — 27 tests covering detection, dtype
  selection, attention impl chain, with simulated T4 / Ampere fixtures.

#### Files modified
- `core/device.py` — `get_best_dtype()` now returns `torch.float16`
  on Turing GPUs (sm_7x) even if `is_bf16_supported()` returns True.
  Adds public `get_compute_capability()`, `is_turing_gpu()`,
  `is_t4_gpu()` helpers.
- `core/ml/model_manager.py` — `load_paddle_ocr_vl()` now uses
  `("sdpa", "eager")` attention impl chain on T4/Turing (skips
  `flash_attention_2` which requires sm_80+). Falls back to
  `("flash_attention_2", "sdpa", "eager")` on Ampere+.

#### T4-supported model formats
| Component | Format | T4-Supported Quants |
|-----------|--------|---------------------|
| FLUX.2 Klein 4B/9B | GGUF | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16 |
| FLUX.1 Kontext | GGUF | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16 |
| T5-XXL encoder | GGUF | Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16 |
| Qwen3-4B/8B | GGUF | Q3_K_XL, Q4_K_XL, Q5_K_XL, Q6_K_XL |
| PaddleOCR-VL | safetensors | fp16 |
| RT-DETRv2 | safetensors | fp16 |
| SAM 2.1 / SAM 3 | safetensors | fp16 |
| YOLO speech/OSB | pt | fp16 |
| FLUX.1 Kontext | SDNQ 4-bit | SDNQ quant (cross-platform) |
| 2x-AnimeSharpV4 | pth | fp32 (small) |

---

## 1. AgentRouter — Advanced WAF Bypass

### 1.1 The Bypass Architecture

AgentRouter sits behind Aliyun WAF + a client whitelist that rejects
generic OpenAI-SDK clients with HTTP 401 `unauthorized_client_error`. We
bypass this in **three complementary layers** (see
`utils/endpoints/agent_router.py`):

1. **Preventive spoofing on the OpenAI path** (Layer 1).
   We always send a Chrome-on-Linux `User-Agent`, `Accept-Language`,
   `origin: https://claude.ai`, and `referer: https://claude.ai/` so the
   WAF's first-line fingerprint check passes.

2. **Automatic Anthropic-path fallback** (Layer 1 + 7).
   If layer (1) still trips `unauthorized_client_error`, we transparently
   retry on the Anthropic Messages API path
   (`POST /v1/messages?beta=true`) with the *complete* Claude-Code wire
   image:
   ```
   User-Agent: claude-cli/2.1.158 (external, sdk-cli)
   anthropic-version: 2023-06-01
   anthropic-beta: claude-code-20250219,interleaved-thinking-2025-05-14,
                   effort-2025-11-24,redact-thinking-2026-02-12
   anthropic-dangerous-direct-browser-access: true
   x-app: cli
   X-Stainless-Lang: python
   X-Stainless-Package-Version: 0.52.0
   X-Stainless-OS: Linux
   X-Stainless-Arch: x64
   X-Stainless-Runtime: cpython
   X-Stainless-Runtime-Version: 3.12.0
   ```
   This is the wire image the official `claude-cli` uses, and the only
   form the WAF whitelist currently accepts for the Anthropic path.

3. **Connection isolation after any challenge** (Layer 2 + 7).
   On any 401/403/CF-marker response, the underlying `requests.Session`
   is dropped from the per-thread pool and rebuilt with a fresh TLS
   context. Per R-08.

The fallback is fully automatic and transparent: callers see a normal
`call_agent_router_endpoint()` return, while internally we may have
crossed wire formats. The model name is the same on both paths
(`claude-sonnet-4-5-20250929` etc.), so no name-translation is needed.

### 1.2 Environment Variables

| Variable | Required? | Description |
|----------|-----------|-------------|
| `AGENTROUTER_API_KEY` | **Yes** | `sk-...` from https://agentrouter.org/console/token |
| `AGENTROUTER_URL` | No | Override origin (e.g. mirror). Default: `https://agentrouter.org`. |
| `AGENTROUTER_BYPASS_MODE` | No | `auto` (default) / `openai` / `anthropic`. |
| `MANGATRANSLATOR_AGENTROUTER_DEBUG` | No | `1` to emit JSON debug dump (redacts Authorization). |

### 1.3 Supported Models

AgentRouter routes to ~22 upstream models (catalog in
`utils/endpoints.agent_router._DEFAULT_MODELS`). Users can override by
typing a custom model id in the UI dropdown (`allow_custom_value=True`).

Notable models: `claude-sonnet-4-5-20250929`, `claude-opus-4-6`,
`gpt-5`, `gpt-4o`, `glm-5.1`, `glm-4.6`, `glm-4.5-air` (free),
`deepseek-r1`, `deepseek-v3.2`, `gemini-2-0-pro`, `qwen3-coder-480b`,
`auto` (best-available router).

---

## 2. Notion AI — Cloudflare Bypass + 22-Model Codename Router

### 2.1 Architecture

Notion AI's internal `runInferenceTranscript` endpoint multiplexes to
22 upstream models via a dessert-codename router (e.g. `claude-opus5` →
`agave-flan`). See `utils/endpoints/notion.py` for the full 10-layer
architecture.

The Cloudflare bypass (Layer 1) prefers `cloudscraper` when available
and falls back to plain `requests` with a browser fingerprint
(`NOTION_DISABLE_CLOUDSCRAPER=1` to force-off).

### 2.2 Environment Variables

| Variable | Required? | Description |
|----------|-----------|-------------|
| `NOTION_TOKEN_V2` | **Yes** | Cookie `token_v2` from notion.so |
| `NOTION_SPACE_ID` | **Yes** | `x-notion-space-id` header value |
| `NOTION_USER_ID` | **Yes** | `x-notion-active-user-header` value |
| `NOTION_SPACE_VIEW_ID` | No | For context block |
| `NOTION_USER_NAME` | No | Default: `"user"` |
| `NOTION_USER_EMAIL` | No | For context block |
| `NOTION_URL` | No | Override origin (mirror). Default: `https://www.notion.so`. |
| `NOTION_CLIENT_VERSION` | No | Override `notion-client-version` header. |
| `NOTION_DISABLE_CLOUDSCRAPER` | No | `1` to force-off cloudscraper. |
| `NOTION_TZ` | No | Timezone for context block. Default: `Asia/Jakarta`. |
| `MANGATRANSLATOR_NOTION_DEBUG` | No | `1` for JSON debug dump (redacts Cookie). |

### 2.3 22-Model Registry

| Display Name | Codename | Family |
|--------------|----------|--------|
| `gpt-5.6-sol` | `orange-mousse` | OpenAI |
| `gpt-5.6-terra` | `orchid-muffin` | OpenAI |
| `gpt-5.6-luna` | `olive-jellyroll` | OpenAI |
| `gpt-5.4` | `oval-kumquat-medium` | OpenAI |
| `gpt-5.5` | `opal-quince-medium` | OpenAI |
| `gemini-3.5flash` | `vertex-gemini-3.5-flash` | Google |
| `gemini-3.1pro` | `galette-medium-thinking` | Google |
| `gemini-3flash` | `gingerbread` | Google |
| `claude-sonnet4.6` | `almond-croissant-low` | Anthropic |
| `claude-sonnet5` | `angel-cake-high` | Anthropic |
| `claude-opus4.6` | `avocado-froyo-medium` | Anthropic |
| `claude-opus4.7` | `apricot-sorbet-high` | Anthropic |
| `claude-opus4.8` | `ambrosia-tart-high` | Anthropic |
| `claude-opus5` | `agave-flan` | Anthropic |
| `claude-haiku4.5` | `anthropic-haiku-4.5` | Anthropic |
| `fable-5` | `acai-budino-high` | Anthropic |
| `kimi-2.7` | `fireworks-kimi-k2.7` | Moonshot |
| `deepseek-v4pro` | `baseten-deepseek-v4-pro` | DeepSeek |
| `glm-5.2` | `baseten-glm-5.2` | Z.ai |
| `grok-4.3` | `xigua-mochi-medium` | xAI |
| `spacexai-4.5` | `strawberry-whoopiepie` | xAI |
| `grok-build0.1` | `xinomavro-cake` | xAI |

Default: `claude-sonnet4.6` (fast + high quality).

### 2.4 Limitations

- **Text-only.** Notion's `runInferenceTranscript` does NOT accept
  images. Image parts are logged and ignored. **One-step VLM mode is
  not supported** — must use two-step (OCR + text-only translate).
- **Cookie expiry.** `token_v2` expires after 30–90 days. HTTP 401 →
  terminal error with re-extract instructions.
- **Quota.** Free plan: 1× trial 20 AI responses per workspace. Plus:
  $10/1000 credit. Business: $20/user/month, unlimited.

---

## 3. Anti-Bug Compliance

Both providers implement the full anti-bug compliance matrix from
`01-BUG-RELAY-AGENTROUTER-COLAB.md` and `02-BUG-LLM-PROVIDER-AGENTROUTER.md`:

| Bug ID | Compliance |
|--------|------------|
| R-01 | Incremental UTF-8 decoder with carry-over buffer. |
| R-02 | SSE/NDJSON frames parsed from one continuous buffer, not per-chunk. |
| R-03 | Never promote reasoning trace → answer. Empty content raises. |
| R-04 | No fake metadata: model + finish_reason/stop_reason forwarded as-is. |
| R-05 | Stream rewrite is opt-in via `stream` arg, not silent. |
| R-06 | Hierarchical timeouts: TTFB < total < caller timeout. |
| R-07 | No keepalive bytes mixed into body. |
| R-08 | Failed connections isolated (dropped, not pooled). |
| P-01 | Numbered-list parser accepts `.`, `:`, `)`, `-`, `*`, `**`, `—`. |
| P-02 | Line-by-line parsing; one bad line never absorbs the next. |
| P-03 | Missing items returned as `None` (or `""` after dispatch conversion), never as a marker string. |
| P-04 | Caller reconciles count and may retry only missing indices. |
| P-05 | Single-line numbered answers split correctly. |
| P-06 | Trailing code-fence remnants stripped from the final item. |
| P-07 | Sanitization is idempotent; doesn't fight the format contract. |
| P-08 | Reasoning content collected but NEVER substituted for the answer. |
| P-09 | No silent model substitution. Detected substitution is logged. |
| P-10 | Failure raises `TranslationError`, never returns `""`. |
| P-11 | One wall-clock budget covers all strategies. |
| P-12 | Single source of truth for the numbered-list parser. |

---

## 4. Test Coverage

`tests/` directory contains **201 test cases**:

- `tests/conftest.py` — stubs heavy deps (torch, cv2, skia, etc.) so the
  suite runs without GPU/torch.
- `tests/test_agent_router.py` — **86 tests** covering all 10 layers +
  integration.
- `tests/test_notion.py` — **71 tests** covering all 10 layers +
  integration.
- `tests/test_integration_agent_router_notion.py` — **44 tests** covering
  dispatch, generation config, parser dispatch, config integration, LLM
  defaults, model metadata, and UI integration.

Run with:
```bash
cd <project-root>
python -m pytest tests/ -v
```

Expected: **201 passed** in ~5 seconds.

---

## 5. Files Modified / Added

### Added
- `utils/endpoints/agent_router.py` — 10-layer AgentRouter endpoint module
- `utils/endpoints/notion.py` — 10-layer Notion AI endpoint module
- `tests/conftest.py` — pytest stubs for heavy deps
- `tests/test_agent_router.py` — 86 tests
- `tests/test_notion.py` — 71 tests
- `tests/test_integration_agent_router_notion.py` — 44 tests
- `CHANGES_AGENTROUTER_NOTION.md` — this document

### Modified
- `utils/endpoints/__init__.py` — register new endpoints
- `core/config.py` — `agent_router_api_key` + 6 Notion credential fields + env fallbacks
- `core/llm_defaults.py` — `"AgentRouter"` + `"Notion AI"` sampling defaults
- `core/services/translation.py` — dispatch branches + tolerant parser dispatch
- `utils/model_metadata.py` — `is_agent_router_reasoning_model`, `is_notion_reasoning_model`, `notion_model_family_flags`, `get_notion_max_tokens_cap`, `get_max_tokens_cap` branches
- `ui/settings_manager.py` — `PROVIDER_MODELS` + `DEFAULT_SETTINGS` + `CANONICAL_CONFIG_KEY_ORDER` + `preserved_keys`
- `ui/ui_models.py` — `UITranslationProviderSettings` + `to_save_dict` + `from_dict` + `map_ui_to_backend_config`
- `ui/utils.py` — `get_available_providers` + `validate_api_key` + `is_reasoning_model` + `get_reasoning_effort_config` + `get_sampling_slider_interactivity` + `get_temperature_max` + `update_translation_ui` + `format_thinking_status` + `get_enable_web_search_label_and_info`
- `ui/callbacks.py` — `_build_ui_state_from_args` + `_validate_ui_state` + `_format_single_success_message` + `_format_batch_success_message` + `handle_save_config_click` + `handle_reset_defaults_click`
- `ui/layout.py` — 7 new Textbox UI components + `save_config_inputs` + `reset_outputs` + `translate_inputs` + `batch_inputs` + `provider_selector.change` outputs
- `requirements.txt` — added `cloudscraper>=1.2.71`

---

## 6. Usage

### 6.1 AgentRouter

```bash
# Set via env var (or via the UI)
export AGENTROUTER_API_KEY="sk-..."
```

Or in Python:
```python
from core.config import TranslationConfig

cfg = TranslationConfig()
cfg.provider = "AgentRouter"
cfg.agent_router_api_key = "sk-..."
cfg.model_name = "claude-sonnet-4-5-20250929"
```

### 6.2 Notion AI

```bash
export NOTION_TOKEN_V2="your-token-v2"
export NOTION_SPACE_ID="your-space-id"
export NOTION_USER_ID="your-user-id"
# Optional:
export NOTION_SPACE_VIEW_ID="..."
export NOTION_USER_NAME="alice"
export NOTION_USER_EMAIL="alice@example.com"
```

Or in Python:
```python
from core.config import TranslationConfig

cfg = TranslationConfig()
cfg.provider = "Notion AI"
cfg.notion_token_v2 = "your-token-v2"
cfg.notion_space_id = "your-space-id"
cfg.notion_user_id = "your-user-id"
cfg.model_name = "claude-opus5"
```

### 6.3 Select in the UI

Pick **AgentRouter** or **Notion AI** from the Translation Provider
dropdown. Model dropdown shows the curated catalog (22 models for
Notion AI, ~22 for AgentRouter). The credential fields appear/hide
automatically based on the selected provider.
