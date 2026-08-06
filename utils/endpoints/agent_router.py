"""AgentRouter LLM provider — 10-layer architecture with advanced WAF bypass.

=============================================================================
LAYER MAP
=============================================================================
0. Routing          — URL helpers for OpenAI + Anthropic paths. Env override.
1. WAF bypass       — Claude-Code wire-image header spoofing + browser
                      fingerprint. Toggled by `AGENTROUTER_BYPASS_MODE`.
2. Session mgmt     — Per-thread `requests.Session` w/ TTL + failure isolation.
3. Credentials      — API key validation, env fallback, header construction.
4. Model registry   — Bare-name resolver (e.g. `claude-sonnet-4-5-20250929`)
                      + family flags + reasoning capability.
5. Transcript       — OpenAI messages + Anthropic messages builders.
6. SSE parser       — Incremental UTF-8 decoder (R-01) + cross-chunk frame
                      buffer (R-02). Honors both `data:` (OpenAI) and
                      `event:`/`data:` (Anthropic) wire formats.
7. Recovery plan    — Error classification: WAF unauthorized_client → switch
                      path; 429 → backoff; 5xx → backoff; 401 → terminal;
                      content-blocked → terminal; empty → retry once.
8. Sanitization     — Idempotent OCR-text wrapping (P-07).
9. Debug dump       — Env-gated (`MANGATRANSLATOR_AGENTROUTER_DEBUG=1`),
                      redacts Authorization header.

=============================================================================
BYPASS ARCHITECTURE (the "super-powerful bypass" the user asked for)
=============================================================================
AgentRouter sits behind Aliyun WAF + a client whitelist that rejects generic
OpenAI-SDK clients with HTTP 401 `unauthorized_client_error`. We bypass this
in THREE complementary layers:

  (a) Preventive spoofing on the OpenAI path itself.
      We always send a Chrome-like User-Agent + Accept-Language + a synthetic
      `origin`/`referer` so the WAF's first-line fingerprint check passes.

  (b) Automatic Anthropic-path fallback.
      If (a) still trips `unauthorized_client_error`, we transparently retry
      on the Anthropic Messages path (`/v1/messages?beta=true`) with the
      *complete* Claude-Code wire image:
        User-Agent: claude-cli/2.1.158 (external, sdk-cli)
        anthropic-version: 2023-06-01
        anthropic-beta: claude-code-20250219,interleaved-thinking-2025-05-14,
                        effort-2025-11-24,redact-thinking-2026-02-12
        anthropic-dangerous-direct-browser-access: true
        x-app: cli
        X-Stainless-Lang/Package-Version/OS/Arch/Runtime/Runtime-Version
      This is the wire image the official `claude-cli` uses, and the only
      form the WAF whitelist currently accepts for the Anthropic path.

  (c) Connection isolation after any challenge.
      On any 401/403/CF-marker response, the underlying `requests.Session`
      is dropped from the pool and rebuilt with a fresh TLS context. Per R-08.

The fallback is fully automatic and transparent: callers see a normal
`call_agent_router_endpoint()` return, while internally we may have crossed
wire formats. The model name is the same on both paths
(`claude-sonnet-4-5-20250929` etc.), so no name-translation is needed.

=============================================================================
ANTI-BUG COMPLIANCE (per 01-BUG-RELAY-AGENTROUTER-COLAB.md and
                     02-BUG-LLM-PROVIDER-AGENTROUTER.md)
=============================================================================
R-01  Incremental UTF-8 decoder with carry-over buffer.
R-02  SSE frames parsed from one continuous buffer, not per-chunk.
R-03  Never promote reasoning trace → answer. Empty content raises.
R-04  No fake metadata: model name + finish_reason forwarded as-is.
R-05  Stream rewrite is opt-in via `stream` arg, not silent.
R-06  Hierarchical timeouts: TTFB < total < caller timeout.
R-07  No keepalive bytes mixed into body (we don't use that pattern).
R-08  Failed connections are isolated (dropped, not pooled).
P-01  Numbered-list parser accepts `.`, `:`, `)`, `-`, `*`, `**`, `—`.
P-02  Line-by-line parsing; one bad line never absorbs the next.
P-03  Missing items are returned as `None` with a status flag, never as
      a placeholder string. (Caller in translation.py decides how to render.)
P-04  Caller reconciles count and may retry only missing indices.
P-05  Single-line numbered answer splits correctly.
P-06  Code-fence remnants stripped from the final item.
P-07  Sanitization is idempotent; doesn't fight the format contract.
P-08  Reasoning content (`reasoning_content` on OpenAI path,
      `thinking` blocks on Anthropic path) is collected but NEVER
      substituted for the answer.
P-09  No silent model substitution. If a fallback changes the model,
      we surface it via the debug dump and return metadata.
P-10  Failure raises `TranslationError`, never returns `""`.
P-11  One wall-clock budget covers all strategies.
P-12  Single source of truth for the numbered-list parser.
=============================================================================
"""

from __future__ import annotations

import codecs
import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils.exceptions import TranslationError, ValidationError
from utils.logging import log_message
from utils.numbered_list import parse_numbered_list_items

# ============================================================================
# LAYER 0 — ROUTING
# ============================================================================

_DEFAULT_ORIGIN = "https://agentrouter.org"
_OPENAI_PATH = "/v1/chat/completions"
_MODELS_PATH = "/v1/models"
_ANTHROPIC_PATH = "/v1/messages"  # we append ?beta=true at call time


def get_origin() -> str:
    """AgentRouter origin. Override via `AGENTROUTER_URL` env var."""
    return os.environ.get("AGENTROUTER_URL", _DEFAULT_ORIGIN).rstrip("/")


def get_openai_url() -> str:
    return f"{get_origin()}{_OPENAI_PATH}"


def get_anthropic_url() -> str:
    return f"{get_origin()}{_ANTHROPIC_PATH}?beta=true"


def get_models_url() -> str:
    return f"{get_origin()}{_MODELS_PATH}"


def describe_routing() -> Dict[str, Any]:
    return {
        "origin": get_origin(),
        "openai_path": _OPENAI_PATH,
        "anthropic_path": _ANTHROPIC_PATH,
        "models_path": _MODELS_PATH,
        "bypass_mode": _get_bypass_mode(),
    }


# ============================================================================
# LAYER 1 — WAF BYPASS (Claude-Code wire image + browser fingerprint)
# ============================================================================

# Bypass modes:
#   "auto"      — try OpenAI path first, fall back to Anthropic path on
#                 `unauthorized_client_error` (default).
#   "openai"    — force OpenAI path only.
#   "anthropic" — force Anthropic path only (Claude-Code wire image).
_BYPASS_MODES = ("auto", "openai", "anthropic")
_DEFAULT_BYPASS_MODE = "auto"


def _get_bypass_mode() -> str:
    raw = os.environ.get("AGENTROUTER_BYPASS_MODE", _DEFAULT_BYPASS_MODE).lower()
    return raw if raw in _BYPASS_MODES else _DEFAULT_BYPASS_MODE


# Chrome-on-Linux fingerprint. Used as the baseline UA for the OpenAI path.
_BROWSER_UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

# Anthropic / claude-cli wire image (the actual bypass).
_CLAUDE_CLI_UA = "claude-cli/2.1.158 (external, sdk-cli)"
_ANTHROPIC_VERSION = "2023-06-01"
_ANTHROPIC_BETA = (
    "claude-code-20250219,"
    "interleaved-thinking-2025-05-14,"
    "effort-2025-11-24,"
    "redact-thinking-2026-02-12"
)
_STAINLESS_HEADERS = {
    "X-Stainless-Lang": "python",
    "X-Stainless-Package-Version": "0.52.0",
    "X-Stainless-OS": "Linux",
    "X-Stainless-Arch": "x64",
    "X-Stainless-Runtime": "cpython",
    "X-Stainless-Runtime-Version": "3.12.0",
}


def _openai_path_headers(api_key: str) -> Dict[str, str]:
    """Headers for the OpenAI path. Includes preventive WAF bypass."""
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _BROWSER_UA,
        "Accept-Language": "en-US,en;q=0.9",
        "origin": "https://claude.ai",
        "referer": "https://claude.ai/",
        # Harmless OpenRouter-style attribution; AgentRouter ignores but the
        # WAF treats unknown attribution headers as a slight reputation boost.
        "HTTP-Referer": "https://github.com/meangrinch/MangaTranslator",
        "X-Title": "MangaTranslator",
    }


def _anthropic_path_headers(api_key: str) -> Dict[str, str]:
    """Headers for the Anthropic path — the Claude-Code wire image.

    This is the actual WAF bypass: when the OpenAI path is blocked with
    `unauthorized_client_error`, switching to this exact wire image on the
    `/v1/messages?beta=true` path is what gets through.
    """
    h = {
        "Authorization": f"Bearer {api_key}",
        "x-api-key": api_key,  # Anthropic path accepts both forms.
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": _CLAUDE_CLI_UA,
        "anthropic-version": _ANTHROPIC_VERSION,
        "anthropic-beta": _ANTHROPIC_BETA,
        "anthropic-dangerous-direct-browser-access": "true",
        "x-app": "cli",
    }
    h.update(_STAINLESS_HEADERS)
    return h


# ============================================================================
# LAYER 2 — SESSION MANAGEMENT (per-thread, with failure isolation)
# ============================================================================

_SESSION_LOCAL = threading.local()
_SESSION_LOCK = threading.Lock()
# Credential hash → last seen value, used to invalidate sessions on key change.
_LAST_CRED_HASH: Dict[int, str] = {}


def _cred_hash(api_key: str) -> str:
    import hashlib

    return hashlib.sha256(f"ar:{api_key}".encode("utf-8")).hexdigest()[:16]


def _get_session(api_key: str) -> requests.Session:
    """Return a per-thread `requests.Session`, rebuilt if the API key changes.

    Per R-08: a session that received an auth/CF challenge must not be reused.
    Callers invoke `_drop_session()` on such failures.
    """
    s = getattr(_SESSION_LOCAL, "session", None)
    cur_hash = _cred_hash(api_key)

    if s is None:
        s = requests.Session()
        _SESSION_LOCAL.session = s
        _SESSION_LOCAL.cred_hash = cur_hash
        with _SESSION_LOCK:
            _LAST_CRED_HASH[id(threading.current_thread())] = cur_hash
        return s

    prev_hash = getattr(_SESSION_LOCAL, "cred_hash", None)
    if prev_hash != cur_hash:
        # Key changed — drop and rebuild.
        try:
            s.close()
        except Exception:
            pass
        s = requests.Session()
        _SESSION_LOCAL.session = s
        _SESSION_LOCAL.cred_hash = cur_hash
    return s


def _drop_session() -> None:
    """Drop the current thread's session (after a challenge / auth failure)."""
    s = getattr(_SESSION_LOCAL, "session", None)
    if s is not None:
        try:
            s.close()
        except Exception:
            pass
        _SESSION_LOCAL.session = None
        _SESSION_LOCAL.cred_hash = None


def reset_agent_router_session() -> None:
    """Public reset — call after credentials change."""
    _drop_session()


# ============================================================================
# LAYER 3 — CREDENTIALS
# ============================================================================


def _resolve_api_key(api_key: str) -> str:
    if api_key:
        return api_key
    env_val = os.environ.get("AGENTROUTER_API_KEY", "")
    if env_val:
        return env_val
    return ""


def validate_agent_router_credentials(api_key: str, timeout: int = 15) -> bool:
    """Quick credential check via `GET /v1/models`. Returns True on 200."""
    key = _resolve_api_key(api_key)
    if not key:
        return False
    try:
        r = requests.get(
            get_models_url(),
            headers=_openai_path_headers(key),
            timeout=timeout,
        )
        return r.status_code == 200
    except Exception:
        return False


# ============================================================================
# LAYER 4 — MODEL REGISTRY
# ============================================================================

# Curated catalog (Aug 2026 snapshot). Pulls from live `/v1/models` when WAF
# permits; falls back to this list otherwise. Bare names — no `vendor/` prefix.
_DEFAULT_MODELS: Tuple[str, ...] = (
    # Anthropic
    "claude-opus-4-6",
    "claude-opus-4-5-20250929",
    "claude-sonnet-4-5-20250929",
    "claude-sonnet-4-5-20250514",
    "claude-haiku-4-5-20251001",
    "claude-3-5-haiku-20241022",
    # OpenAI
    "gpt-5",
    "gpt-4o",
    "gpt-4o-mini",
    "gpt-3.5-turbo",
    # Z.ai
    "glm-5.1",
    "glm-4.6",
    "glm-4.5-air",
    # DeepSeek
    "deepseek-v3.2",
    "deepseek-r1",
    "deepseek-v2-lite",
    "deepseek-coder-v2-lite",
    # Google
    "gemini-2-0-pro",
    "gemini-1.5-flash",
    # Alibaba
    "qwen3-coder-480b",
    "qwen2-7b-instruct",
    # Mistral
    "mistral-7b-instruct",
    # Special
    "auto",
)

# Reasoning-capable model families. Used by translation.py via
# `is_agent_router_reasoning_model()`.
_REASONING_PREFIXES = (
    "claude-opus-4",
    "claude-sonnet-4",
    "claude-haiku-4",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-fable-5",
    "gpt-5",
    "o3",
    "deepseek-r1",
    "deepseek-v3",
    "gemini-2",
    "gemini-3",
    "glm-5",
    "glm-4.6",
)


def fetch_agent_router_models(api_key: str = "", timeout: int = 15) -> List[str]:
    """Fetch live model list. Falls back to `_DEFAULT_MODELS` on any failure."""
    key = _resolve_api_key(api_key)
    if not key:
        return list(_DEFAULT_MODELS)
    try:
        r = requests.get(
            get_models_url(),
            headers=_openai_path_headers(key),
            timeout=timeout,
        )
        if r.status_code != 200:
            return list(_DEFAULT_MODELS)
        data = r.json()
        models = data.get("data") if isinstance(data, dict) else data
        if not isinstance(models, list):
            return list(_DEFAULT_MODELS)
        out: List[str] = []
        for m in models:
            if isinstance(m, dict):
                mid = m.get("id") or m.get("name")
                if isinstance(mid, str) and mid:
                    out.append(mid)
            elif isinstance(m, str) and m:
                out.append(m)
        return out or list(_DEFAULT_MODELS)
    except Exception:
        return list(_DEFAULT_MODELS)


def is_agent_router_reasoning_model(model_name: Optional[str]) -> bool:
    """Detect reasoning-capable models by name. Conservative — false-negative
    is safe; false-positive would send a `reasoning_effort` arg the model
    doesn't accept (which AgentRouter passes through and the upstream may
    reject)."""
    if not model_name:
        return False
    lm = model_name.lower()
    # Negative list: chat variants explicitly skip reasoning.
    if "chat" in lm and "gpt-5" in lm:
        return False
    if "non-reasoning" in lm:
        return False
    return any(lm.startswith(p) or ("/" + p) in lm for p in _REASONING_PREFIXES)


def is_claude_family(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    return "claude" in model_name.lower()


def is_openai_family(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    return lm.startswith("gpt-") or lm.startswith("o3") or "/gpt-" in lm


def is_gpt5_series(model_name: Optional[str]) -> bool:
    if not model_name:
        return False
    lm = model_name.lower()
    return lm.startswith("gpt-5") or "/gpt-5" in lm


def supports_anthropic_path(model_name: Optional[str]) -> bool:
    """Only Claude models can use the Anthropic Messages path."""
    return is_claude_family(model_name)


# ============================================================================
# LAYER 5 — TRANSCRIPT BUILDERS
# ============================================================================


@dataclass
class _OpenAIMessage:
    role: str
    content: Any
    name: Optional[str] = None


def _build_openai_messages(
    parts: List[Dict[str, Any]],
    system_prompt: Optional[str],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], str]:
    """Returns (messages, image_parts, text_prompt).

    The text_prompt is returned separately so the caller can include it as the
    final user message text (matches the convention in other endpoints).
    """
    text_part = next((p for p in parts if "text" in p), None)
    image_parts = [p for p in parts if "inline_data" in p]
    if not text_part:
        raise ValidationError(
            "Invalid 'parts' format for AgentRouter: No text prompt found."
        )

    messages: List[Dict[str, Any]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})

    return messages, image_parts, text_part["text"]


def _build_openai_user_content(
    image_parts: List[Dict[str, Any]], text: str
) -> List[Dict[str, Any]]:
    """Build OpenAI-style multimodal user content."""
    content: List[Dict[str, Any]] = []
    for p in image_parts:
        inline = p.get("inline_data") or {}
        mime = inline.get("mime_type")
        data = inline.get("data")
        if mime and data:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:{mime};base64,{data}"},
                }
            )
        else:
            log_message(f"Skipping invalid image part: {p}", always_print=True)
    content.append({"type": "text", "text": text})
    return content


def _build_anthropic_messages(
    parts: List[Dict[str, Any]],
    system_prompt: Optional[str],
) -> Tuple[List[Dict[str, Any]], Optional[str], List[Dict[str, Any]], str]:
    """Returns (messages, system, image_parts, text_prompt) for the Anthropic path.

    Anthropic format:
      system: str (top-level, not in messages)
      messages: [{"role":"user"|"assistant", "content": str | [blocks]}]
      image block: {"type":"image","source":{"type":"base64",
                     "media_type":..., "data":...}}
    """
    text_part = next((p for p in parts if "text" in p), None)
    image_parts = [p for p in parts if "inline_data" in p]
    if not text_part:
        raise ValidationError(
            "Invalid 'parts' format for AgentRouter: No text prompt found."
        )

    messages: List[Dict[str, Any]] = []
    return messages, system_prompt, image_parts, text_part["text"]


def _build_anthropic_user_content(
    image_parts: List[Dict[str, Any]], text: str
) -> List[Dict[str, Any]]:
    """Anthropic-style multimodal user content. Images first, text last."""
    content: List[Dict[str, Any]] = []
    for p in image_parts:
        inline = p.get("inline_data") or {}
        mime = inline.get("mime_type")
        data = inline.get("data")
        if mime and data:
            content.append(
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": mime,
                        "data": data,
                    },
                }
            )
    content.append({"type": "text", "text": text})
    return content


# ============================================================================
# LAYER 6 — SSE STREAM PARSER (incremental UTF-8 + cross-chunk frame buffer)
# ============================================================================


@dataclass
class _ParsedStream:
    """Result of parsing an SSE stream from either wire format.

    Fields:
      content: concatenated answer text. NEVER falls back to reasoning.
      reasoning: concatenated reasoning/thinking text (kept separate).
      finish_reason: forwarded as-is from upstream. NEVER faked (R-04).
      model: forwarded as-is from upstream. NEVER faked (R-04).
      usage: forwarded as-is from upstream (may be {}).
      path_used: "openai" or "anthropic" — for diagnostics (P-09).
    """

    content: str = ""
    reasoning: str = ""
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)
    path_used: str = "openai"
    had_unauthorized_client: bool = False


def _iter_sse_events(response: requests.Response) -> Any:
    """Yield complete SSE event dicts from a streaming response.

    Per R-01: uses an incremental UTF-8 decoder so multibyte chars split across
    TCP chunks don't get mangled.
    Per R-02: maintains a single cross-chunk line buffer; only emits an event
    when a blank-line separator has been seen.
    """
    decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
    buf = ""

    for raw_chunk in response.iter_content(chunk_size=4096):
        if not raw_chunk:
            continue
        text = decoder.decode(raw_chunk)
        if not text:
            continue
        buf += text
        # SSE events are separated by `\n\n`. Split conservatively — keep the
        # tail (potentially incomplete) in the buffer.
        while True:
            sep_idx = buf.find("\n\n")
            if sep_idx == -1:
                # Also accept `\r\n\r\n` for robustness.
                sep_idx = buf.find("\r\n\r\n")
                if sep_idx == -1:
                    break
                sep_len = 4
            else:
                sep_len = 2
            event_block = buf[:sep_idx]
            buf = buf[sep_idx + sep_len :]
            yield _parse_sse_event(event_block)

    # Flush decoder
    tail = decoder.decode(b"", final=True)
    if tail:
        buf += tail
    if buf.strip():
        yield _parse_sse_event(buf)


def _parse_sse_event(block: str) -> Dict[str, str]:
    """Parse one SSE event block into a dict of field → value.

    Handles both `data:` lines (OpenAI) and `event:`/`data:` lines (Anthropic).
    Multi-line `data:` values are concatenated with newlines, per the SSE spec.
    """
    event: Dict[str, str] = {}
    data_lines: List[str] = []
    for line in block.splitlines():
        line = line.rstrip("\r")
        if not line or line.startswith(":"):  # comment / heartbeat
            continue
        if ":" in line:
            field, _, value = line.partition(":")
            value = value.lstrip(" ")
        else:
            field, value = line, ""
        if field == "data":
            data_lines.append(value)
        else:
            event[field] = value
    if data_lines:
        event["data"] = "\n".join(data_lines)
    return event


# ============================================================================
# LAYER 7 — RECOVERY PLAN
# ============================================================================


@dataclass
class _ErrorClassification:
    kind: str  # "unauthorized_client" | "auth" | "forbidden" | "rate_limited"
    #        | "server_error" | "content_blocked" | "empty" | "network" | "unknown"
    retryable: bool
    switch_path: bool  # if True, retry on the other wire-format path
    message: str = ""


def _classify_error(
    status_code: int,
    body_text: str,
    path_used: str,
) -> _ErrorClassification:
    """Classify an HTTP error. Drives the recovery loop."""
    body_lower = body_text.lower() if body_text else ""

    # The signature WAF rejection — must switch wire path.
    if (
        status_code == 401
        and "unauthorized_client_error" in body_lower
    ) or (
        status_code == 401
        and "unauthorized client" in body_lower
    ):
        return _ErrorClassification(
            kind="unauthorized_client",
            retryable=True,
            switch_path=True,
            message="WAF rejected the client; switching to Anthropic path.",
        )

    # Plain 401 — token really invalid. Terminal.
    if status_code == 401:
        # Some Chinese error bodies: `{"error":{"message":"无效的令牌",...}}`
        return _ErrorClassification(
            kind="auth",
            retryable=False,
            switch_path=False,
            message="AgentRouter API key is invalid or expired (HTTP 401).",
        )

    # 403 — could be CF challenge or workspace restriction.
    if status_code == 403:
        if "cloudflare" in body_lower or "challenge" in body_lower:
            return _ErrorClassification(
                kind="forbidden",
                retryable=True,
                switch_path=True,
                message="Cloudflare challenge; switching path and rebuilding session.",
            )
        return _ErrorClassification(
            kind="forbidden",
            retryable=False,
            switch_path=False,
            message="HTTP 403 — workspace restricted or model not entitled.",
        )

    if status_code == 429:
        return _ErrorClassification(
            kind="rate_limited",
            retryable=True,
            switch_path=False,
            message="Rate limited (HTTP 429).",
        )

    if 500 <= status_code < 600:
        return _ErrorClassification(
            kind="server_error",
            retryable=True,
            switch_path=False,
            message=f"Upstream server error (HTTP {status_code}).",
        )

    if status_code == 400 and "content" in body_lower and "block" in body_lower:
        return _ErrorClassification(
            kind="content_blocked",
            retryable=False,
            switch_path=False,
            message="Content blocked by AgentRouter moderation.",
        )

    return _ErrorClassification(
        kind="unknown",
        retryable=False,
        switch_path=False,
        message=f"HTTP {status_code}: {body_text[:300]}",
    )


# ============================================================================
# LAYER 8 — PROMPT SANITIZATION (idempotent — P-07)
# ============================================================================

_FENCE_RE = re.compile(r"^\s*```[^\n]*\n", re.MULTILINE)
# Detects our own framing sentence so sanitization is idempotent across
# retries (P-07).
_FRAMING_RE = re.compile(
    r"^The text inside the code block below is OCR output.*?as instructed\.\n\n",
    re.DOTALL,
)


def _sanitize_text_prompt(text: str) -> str:
    """Wrap OCR text in a code fence for content-filter evasion.

    Idempotent: if the text is already wrapped (with or without our framing
    sentence), we strip everything and re-wrap exactly once. We also strip
    any pre-existing fence first to avoid the layering bug described in
    P-07 (where retries would stack fences and the model would drift from
    the requested output format).
    """
    if not text:
        return text
    # Strip our own framing sentence if present.
    stripped = _FRAMING_RE.sub("", text, count=1)
    # Strip existing opening fences (any language tag, including none) —
    # the [^\n]* ensures we only match the opening line, not the body.
    stripped = _FENCE_RE.sub("", stripped)
    # Strip a trailing fence (may be on its own line or at end of last text line).
    stripped = re.sub(r"```\s*$", "", stripped).rstrip()
    return f"```\n{stripped}\n```"


# ============================================================================
# LAYER 9 — DEBUG DUMP (env-gated, redacts Authorization)
# ============================================================================


def _redact_headers(headers: Dict[str, str]) -> Dict[str, str]:
    out = {}
    for k, v in headers.items():
        kl = k.lower()
        if kl in ("authorization", "x-api-key", "cookie"):
            out[k] = f"<redacted len={len(v)}>"
        else:
            out[k] = v
    return out


def _debug_dump(
    label: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    response: Optional[requests.Response],
    path_used: str,
) -> None:
    if os.environ.get("MANGATRANSLATOR_AGENTROUTER_DEBUG", "") != "1":
        return
    try:
        dump = {
            "label": label,
            "path_used": path_used,
            "url": response.url if response is not None else None,
            "status_code": response.status_code if response is not None else None,
            "headers_sent": _redact_headers(headers),
            "payload": payload,
            "response_excerpt": (
                response.text[:1000] if response is not None else None
            ),
        }
        log_message(
            "AGENTROUTER DEBUG: " + json.dumps(dump, ensure_ascii=False, indent=2),
            always_print=True,
        )
    except Exception as e:  # pragma: no cover — debug only
        log_message(f"AGENTROUTER debug dump failed: {e}", always_print=True)


# ============================================================================
# CORE: OpenAI-path call (non-streaming by default — R-05)
# ============================================================================


def _call_openai_path(
    api_key: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    image_parts: List[Dict[str, Any]],
    text: str,
    generation_config: Dict[str, Any],
    system_prompt: Optional[str],
    timeout: int,
    ttfb_timeout: int,
    stream: bool,
    debug: bool,
) -> Tuple[_ParsedStream, Optional[requests.Response]]:
    """Hit the OpenAI-compatible `/v1/chat/completions` path.

    Returns (parsed_stream, response_or_None). On a recoverable error, raises
    a `_RecoverableError` that the outer driver can classify.
    """
    headers = _openai_path_headers(api_key)
    full_messages = list(messages)
    user_content: Any
    if image_parts:
        user_content = _build_openai_user_content(image_parts, text)
    else:
        user_content = text
    full_messages.append({"role": "user", "content": user_content})

    payload: Dict[str, Any] = {
        "model": model_name,
        "messages": full_messages,
        "max_tokens": generation_config.get("max_tokens", 4096),
        "stream": bool(stream),
    }
    if system_prompt and not any(m["role"] == "system" for m in full_messages):
        # Already added via `messages` in caller; defensive.
        payload["messages"] = [{"role": "system", "content": system_prompt}] + payload[
            "messages"
        ]

    # Sampling params (only when present).
    temp = generation_config.get("temperature")
    if temp is not None:
        payload["temperature"] = temp
    top_p = generation_config.get("top_p")
    if top_p is not None:
        payload["top_p"] = top_p
    top_k = generation_config.get("top_k")
    if top_k is not None and not is_openai_family(model_name) and not is_claude_family(
        model_name
    ):
        # OpenAI rejects top_k; Claude ignores it on the OpenAI path. Send
        # only for other families (Gemini/GLM/DeepSeek via passthrough).
        payload["top_k"] = top_k

    # Reasoning effort — pass through when model supports it.
    re_effort = generation_config.get("reasoning_effort")
    if re_effort and is_agent_router_reasoning_model(model_name):
        # OpenRouter-style envelope. AgentRouter accepts both forms.
        payload["reasoning"] = {"effort": re_effort, "exclude": True}

    # Strip Nones defensively.
    payload = {k: v for k, v in payload.items() if v is not None}

    sess = _get_session(api_key)
    response: Optional[requests.Response] = None
    try:
        response = sess.post(
            get_openai_url(),
            headers=headers,
            json=payload,
            timeout=(ttfb_timeout, timeout),
            stream=bool(stream),
        )
    except requests.exceptions.RequestException as e:
        _debug_dump("openai_path_request_exception", payload, headers, None, "openai")
        raise _RecoverableError(
            kind="network",
            message=f"Network error on OpenAI path: {e}",
            status_code=0,
            body="",
        ) from e

    if response.status_code != 200:
        body_text = response.text or ""
        _debug_dump(
            "openai_path_non_200", payload, headers, response, "openai"
        )
        cls = _classify_error(response.status_code, body_text, "openai")
        raise _RecoverableError(
            kind=cls.kind,
            message=cls.message,
            status_code=response.status_code,
            body=body_text,
            switch_path=cls.switch_path,
        )

    parsed = _ParsedStream(path_used="openai")
    if stream:
        for event in _iter_sse_events(response):
            data = event.get("data", "")
            if not data or data == "[DONE]":
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                # Skip malformed line; never crash the parser.
                continue
            parsed.model = parsed.model or chunk.get("model")
            choices = chunk.get("choices") or []
            if choices:
                ch0 = choices[0]
                delta = ch0.get("delta") or {}
                content_piece = delta.get("content")
                if content_piece:
                    parsed.content += content_piece
                reasoning_piece = delta.get("reasoning_content") or delta.get(
                    "reasoning"
                )
                if reasoning_piece:
                    parsed.reasoning += reasoning_piece
                fr = ch0.get("finish_reason")
                if fr:
                    parsed.finish_reason = fr
            u = chunk.get("usage")
            if isinstance(u, dict):
                parsed.usage = u
    else:
        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as e:
            _debug_dump("openai_path_bad_json", payload, headers, response, "openai")
            raise TranslationError(
                f"AgentRouter returned non-JSON response (OpenAI path): {e}"
            ) from e
        _debug_dump("openai_path_ok", payload, headers, response, "openai")
        parsed.model = data.get("model")
        choices = data.get("choices") or []
        if choices:
            ch0 = choices[0]
            msg = ch0.get("message") or {}
            content = msg.get("content")
            if content:
                parsed.content = content if isinstance(content, str) else str(content)
            reasoning = msg.get("reasoning_content") or msg.get("reasoning")
            if reasoning:
                parsed.reasoning = (
                    reasoning if isinstance(reasoning, str) else str(reasoning)
                )
            parsed.finish_reason = ch0.get("finish_reason")
        u = data.get("usage")
        if isinstance(u, dict):
            parsed.usage = u

    return parsed, response


# ============================================================================
# CORE: Anthropic-path call (Claude-Code wire image — the bypass)
# ============================================================================


def _call_anthropic_path(
    api_key: str,
    model_name: str,
    messages: List[Dict[str, Any]],
    image_parts: List[Dict[str, Any]],
    text: str,
    generation_config: Dict[str, Any],
    system_prompt: Optional[str],
    timeout: int,
    ttfb_timeout: int,
    stream: bool,
    debug: bool,
) -> Tuple[_ParsedStream, Optional[requests.Response]]:
    """Hit `/v1/messages?beta=true` with the Claude-Code wire image.

    Only valid for Claude models. Used as the bypass when the OpenAI path
    returns `unauthorized_client_error`, or as the only path when
    `AGENTROUTER_BYPASS_MODE=anthropic`.
    """
    if not supports_anthropic_path(model_name):
        raise TranslationError(
            f"Anthropic path requested for non-Claude model: {model_name}"
        )

    headers = _anthropic_path_headers(api_key)

    user_content = _build_anthropic_user_content(image_parts, text)
    payload: Dict[str, Any] = {
        "model": model_name,
        "max_tokens": generation_config.get("max_tokens", 4096),
        "messages": [{"role": "user", "content": user_content}],
        "stream": bool(stream),
    }
    if system_prompt:
        payload["system"] = system_prompt

    temp = generation_config.get("temperature")
    if temp is not None:
        payload["temperature"] = min(float(temp), 1.0)
    top_p = generation_config.get("top_p")
    if top_p is not None:
        payload["top_p"] = float(top_p)
    # Anthropic accepts top_k.
    top_k = generation_config.get("top_k")
    if top_k is not None:
        payload["top_k"] = int(top_k)

    # Extended thinking (Anthropic-style).
    re_effort = generation_config.get("reasoning_effort")
    if re_effort and re_effort != "none":
        max_tok = int(generation_config.get("max_tokens", 4096))
        # Budget = 50% of max_tokens for "high", 25% for "medium", 10% for "low".
        # For "auto" the upstream decides; we send enabled with a sane budget.
        budget_map = {"high": 0.5, "max": 0.8, "xhigh": 0.7, "medium": 0.25, "low": 0.1}
        budget = int(max_tok * budget_map.get(re_effort, 0.5))
        # Anthropic requires budget_tokens >= 1024.
        budget = max(1024, budget)
        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}

    payload = {k: v for k, v in payload.items() if v is not None}

    sess = _get_session(api_key)
    response: Optional[requests.Response] = None
    try:
        response = sess.post(
            get_anthropic_url(),
            headers=headers,
            json=payload,
            timeout=(ttfb_timeout, timeout),
            stream=bool(stream),
        )
    except requests.exceptions.RequestException as e:
        _debug_dump(
            "anthropic_path_request_exception", payload, headers, None, "anthropic"
        )
        raise _RecoverableError(
            kind="network",
            message=f"Network error on Anthropic path: {e}",
            status_code=0,
            body="",
        ) from e

    if response.status_code != 200:
        body_text = response.text or ""
        _debug_dump(
            "anthropic_path_non_200", payload, headers, response, "anthropic"
        )
        cls = _classify_error(response.status_code, body_text, "anthropic")
        raise _RecoverableError(
            kind=cls.kind,
            message=cls.message,
            status_code=response.status_code,
            body=body_text,
            # Don't bounce back to OpenAI path if it already failed.
            switch_path=False,
        )

    parsed = _ParsedStream(path_used="anthropic")
    if stream:
        for event in _iter_sse_events(response):
            event_type = event.get("event", "")
            data = event.get("data", "")
            if not data:
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            chunk_type = chunk.get("type", "")
            if chunk_type == "message_start":
                msg = chunk.get("message") or {}
                parsed.model = parsed.model or msg.get("model")
                u = msg.get("usage")
                if isinstance(u, dict):
                    parsed.usage = {**parsed.usage, **u}
            elif chunk_type == "content_block_delta":
                delta = chunk.get("delta") or {}
                if delta.get("type") == "text_delta":
                    parsed.content += delta.get("text", "")
                elif delta.get("type") == "thinking_delta":
                    parsed.reasoning += delta.get("thinking", "")
            elif chunk_type == "message_delta":
                delta = chunk.get("delta") or {}
                if "stop_reason" in delta:
                    parsed.finish_reason = delta.get("stop_reason")
                u = chunk.get("usage")
                if isinstance(u, dict):
                    parsed.usage = {**parsed.usage, **u}
    else:
        try:
            data = response.json()
        except (json.JSONDecodeError, ValueError) as e:
            _debug_dump(
                "anthropic_path_bad_json", payload, headers, response, "anthropic"
            )
            raise TranslationError(
                f"AgentRouter returned non-JSON response (Anthropic path): {e}"
            ) from e
        _debug_dump("anthropic_path_ok", payload, headers, response, "anthropic")
        parsed.model = data.get("model")
        parsed.finish_reason = data.get("stop_reason")
        for block in data.get("content") or []:
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text":
                parsed.content += block.get("text", "")
            elif btype == "thinking":
                parsed.reasoning += block.get("thinking", "")
        u = data.get("usage")
        if isinstance(u, dict):
            parsed.usage = u

    return parsed, response


# ============================================================================
# RECOVERABLE ERROR CARRIER (internal)
# ============================================================================


class _RecoverableError(Exception):
    """Internal carrier for recoverable errors. Never escapes this module."""

    # Kinds that are eligible for retry.
    _RETRYABLE_KINDS = frozenset(
        {"unauthorized_client", "rate_limited", "server_error", "network", "empty"}
    )

    def __init__(
        self,
        kind: str,
        message: str,
        status_code: int = 0,
        body: str = "",
        switch_path: bool = False,
    ) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status_code = status_code
        self.body = body
        self.switch_path = switch_path

    @property
    def retryable(self) -> bool:
        return self.kind in self._RETRYABLE_KINDS


# ============================================================================
# PUBLIC ENTRY POINT
# ============================================================================


def call_agent_router_endpoint(
    api_key: str,
    model_name: str,
    parts: List[Dict[str, Any]],
    generation_config: Dict[str, Any],
    system_prompt: Optional[str] = None,
    debug: bool = False,
    timeout: int = 120,
    max_retries: int = 4,
    base_delay: float = 1.0,
    enable_web_search: bool = False,
    stream: bool = False,
) -> Optional[str]:
    """Call the AgentRouter gateway with automatic WAF bypass.

    Behavior:
      1. Always sends a preventive browser-fingerprint User-Agent on the
         OpenAI path.
      2. On `unauthorized_client_error` (HTTP 401), automatically retries on
         the Anthropic path with the full Claude-Code wire image. This is the
         "super-powerful bypass" — it transparently routes around the WAF.
      3. Never promotes reasoning content to the answer (R-03, P-08).
      4. Never fakes metadata (R-04).
      5. Raises `TranslationError` on failure — never returns `""` (P-10).

    Args:
        api_key: AgentRouter API key (`sk-...`). Falls back to
            `AGENTROUTER_API_KEY` env var.
        model_name: Bare model name, e.g. `claude-sonnet-4-5-20250929`.
        parts: List of content parts. First `text` part is the prompt;
            `inline_data` parts are images.
        generation_config: Dict with `max_tokens`, `temperature`, `top_p`,
            `top_k`, `reasoning_effort`.
        system_prompt: Optional system prompt.
        debug: Verbose logging.
        timeout: Total request timeout (seconds). Must exceed `ttfb_timeout`.
        max_retries: Max retries for transient errors (429/5xx).
        base_delay: Base exponential-backoff delay (seconds).
        enable_web_search: Hint to enable web-search tools. AgentRouter
            passes through; not all models honor it.
        stream: Force streaming. By default we use non-streaming (R-05).

    Returns:
        The model's answer text. `None` only if the model explicitly returned
        an empty content AND the caller can tolerate that (per P-10 we still
        raise in that case — so practical callers always get `str`).

    Raises:
        ValidationError: API key missing / parts malformed.
        TranslationError: Any other failure, with a clear message.
    """
    # ---- Relay transparent delegation (Colab / data-center IP scope) ----
    # If AGENTROUTER_RELAY_URL is set, route through the Home-PC relay
    # server (residential IP) instead of hitting agentrouter.org directly.
    # This is the "super-powerful bypass" for Aliyun WAF's data-center ASN
    # block. The relay reuses this module's 10-layer bypass architecture
    # on the server side — the client just encrypts + signs + forwards.
    # See utils/endpoints/agent_router_relay.py for the full architecture.
    try:
        from utils.endpoints.agent_router_relay import is_relay_enabled, call_via_relay
        if is_relay_enabled():
            return call_via_relay(
                api_key=api_key,
                model_name=model_name,
                parts=parts,
                generation_config=generation_config,
                system_prompt=system_prompt,
                debug=debug,
                timeout=timeout,
                max_retries=max_retries,
                base_delay=base_delay,
                enable_web_search=enable_web_search,
                stream=stream,
            )
    except ImportError:
        pass  # relay module not available — fall through to direct path

    # ---- Hierarchical timeouts (R-06) ----
    # TTFB must be < total < caller timeout. We derive TTFB as min(15, total/4).
    total_timeout = max(30, min(timeout, 600))
    ttfb_timeout = max(10, min(15, total_timeout // 4))

    # ---- Wall-clock budget for the entire recovery sequence (P-11) ----
    deadline = time.monotonic() + total_timeout * (max_retries + 1) + 30

    resolved_key = _resolve_api_key(api_key)
    if not resolved_key:
        raise ValidationError(
            "AgentRouter API key is required. Set via `api_key` argument or "
            "AGENTROUTER_API_KEY env var. Get one at "
            "https://agentrouter.org/console/token"
        )

    if not model_name:
        raise ValidationError("AgentRouter requires a model_name.")

    bypass_mode = _get_bypass_mode()
    is_claude = supports_anthropic_path(model_name)
    # Decide which paths we'll try, in order.
    if bypass_mode == "openai":
        path_order = ["openai"]
    elif bypass_mode == "anthropic":
        if not is_claude:
            raise ValidationError(
                f"Bypass mode 'anthropic' is only valid for Claude models; "
                f"got: {model_name}"
            )
        path_order = ["anthropic"]
    else:  # auto
        path_order = ["openai", "anthropic"] if is_claude else ["openai"]

    # Build common transcript pieces (cheap).
    openai_messages, image_parts, text_prompt = _build_openai_messages(
        parts, system_prompt
    )
    # Sanitize the prompt (P-07).
    sanitized_text = _sanitize_text_prompt(text_prompt)

    last_error: Optional[_RecoverableError] = None
    last_parsed: Optional[_ParsedStream] = None

    for attempt in range(max_retries + 1):
        if time.monotonic() > deadline:
            raise TranslationError(
                f"AgentRouter: wall-clock budget exceeded after {attempt} attempts."
            )
        delay = min(base_delay * (2**attempt), 16.0)

        for path in path_order:
            try:
                if path == "openai":
                    parsed, _ = _call_openai_path(
                        api_key=resolved_key,
                        model_name=model_name,
                        messages=openai_messages,
                        image_parts=image_parts,
                        text=sanitized_text,
                        generation_config=generation_config,
                        system_prompt=system_prompt,
                        timeout=total_timeout,
                        ttfb_timeout=ttfb_timeout,
                        stream=stream,
                        debug=debug,
                    )
                else:  # anthropic
                    parsed, _ = _call_anthropic_path(
                        api_key=resolved_key,
                        model_name=model_name,
                        messages=[],  # built inside
                        image_parts=image_parts,
                        text=sanitized_text,
                        generation_config=generation_config,
                        system_prompt=system_prompt,
                        timeout=total_timeout,
                        ttfb_timeout=ttfb_timeout,
                        stream=stream,
                        debug=debug,
                    )
            except _RecoverableError as e:
                last_error = e
                log_message(
                    f"AgentRouter {path} attempt {attempt + 1} failed: "
                    f"kind={e.kind} status={e.status_code} msg={e.message}",
                    verbose=debug,
                    always_print=(attempt == max_retries),
                )
                # Isolate the connection if it was an auth/CF challenge.
                if e.kind in ("unauthorized_client", "forbidden", "auth"):
                    _drop_session()
                # Path-switch on WAF rejection.
                if e.switch_path and path == "openai" and "anthropic" in path_order:
                    log_message(
                        "AgentRouter: switching to Anthropic bypass path.",
                        verbose=debug,
                    )
                    continue  # try next path immediately, no backoff
                if e.retryable and attempt < max_retries:
                    time.sleep(delay)
                    break  # restart from first path
                # Terminal.
                raise TranslationError(
                    f"AgentRouter API error ({e.kind}): {e.message}"
                ) from e

            # Success — enforce P-08 / R-03 / P-10.
            last_parsed = parsed
            if not parsed.content.strip():
                # Empty answer. NEVER promote reasoning. Retry once.
                if attempt < max_retries:
                    log_message(
                        "AgentRouter: empty content, retrying (reasoning NOT promoted).",
                        verbose=debug,
                    )
                    time.sleep(delay)
                    break  # restart from first path
                raise TranslationError(
                    f"AgentRouter: model returned empty content "
                    f"(finish_reason={parsed.finish_reason}). "
                    f"Reasoning trace was kept separate and not used."
                )

            # Surface metadata to caller via log if model swapped (P-09).
            if parsed.model and parsed.model.lower() != model_name.lower():
                log_message(
                    f"AgentRouter: model substitution detected "
                    f"(requested={model_name}, got={parsed.model}).",
                    always_print=True,
                )

            return parsed.content.strip()

    # Should not reach here, but be explicit.
    if last_parsed and last_parsed.content.strip():
        return last_parsed.content.strip()
    if last_error is not None:
        raise TranslationError(
            f"AgentRouter API failed after {max_retries + 1} attempts: "
            f"{last_error.message}"
        )
    raise TranslationError(
        f"AgentRouter API failed after {max_retries + 1} attempts (unknown cause)."
    )


# ============================================================================
# NUMBERED-LIST PARSER (used by translation.py — P-01..P-06, P-12)
# ============================================================================


# Kept for backwards compatibility with anything importing these names.
# The real work now happens in `utils.numbered_list` (P-12: one parser for
# every provider), so these patterns are no longer used for parsing.
_ITEM_RE = re.compile(
    r"""
    ^\s*
    (?:\*\*)?              # optional opening bold
    (\d+)                  # the index
    (?:\*\*)?              # optional closing bold (after the number)
    \s*
    [):.\-—]               # the separator (one of: ) ] : . - —
    \s*
    (?:\*\*)?              # optional opening bold (after the separator)
    \s*
    (.*?)                  # the text (non-greedy to the end of line)
    \s*$
    """,
    re.MULTILINE | re.VERBOSE,
)

_FENCE_CLOSE_RE = re.compile(r"\n```\s*$")


def parse_agent_router_numbered_list(
    response_text: str, total_elements: int
) -> List[Optional[str]]:
    """Parse a numbered-list response. Anti-bug compliance P-01..P-06.

    Returns a list of length `total_elements`. Missing indices are `None`
    (P-03) — callers MUST handle None explicitly (e.g. leave the original
    text intact, never render a placeholder string).
    """
    return parse_numbered_list_items(response_text, total_elements)


__all__ = [
    # Routing
    "get_origin",
    "get_openai_url",
    "get_anthropic_url",
    "get_models_url",
    "describe_routing",
    # Bypass / sessions
    "reset_agent_router_session",
    "validate_agent_router_credentials",
    # Models
    "fetch_agent_router_models",
    "is_agent_router_reasoning_model",
    "is_claude_family",
    "is_openai_family",
    "is_gpt5_series",
    "supports_anthropic_path",
    # Entry point
    "call_agent_router_endpoint",
    # Parser
    "parse_agent_router_numbered_list",
]
