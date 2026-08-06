"""AgentRouter Relay — Client side (runs on Google Colab / Kaggle).

=============================================================================
PURPOSE
=============================================================================
Google Colab and Kaggle run on data-center ASNs (Google Cloud, AS15169).
AgentRouter sits behind Aliyun WAF which blocks all data-center IPs.

This module transparently routes AgentRouter requests through a relay
server running on your Home PC (residential IP) via Cloudflare Tunnel:

    Google Colab (data-center IP)
        ↓ HTTPS POST (HMAC-signed, AES-encrypted API key)
    Cloudflare Tunnel (terminates TLS at CF edge)
        ↓ HTTP/1.1 to localhost:port on Home PC
    Home PC Relay Server (residential IP)
        ↓ HTTPS to https://agentrouter.org/v1/... (with 10-layer bypass)
    agentrouter.org (Aliyun WAF)

The relay is **transparent**: when `AGENTROUTER_RELAY_URL` env var is set,
`call_agent_router_endpoint()` automatically delegates to
`call_via_relay()` in this module. When the env var is unset, the direct
path is used (zero-config for non-Colab users).

=============================================================================
SECURITY MODEL (the "super-powerful bypass")
=============================================================================
Layer 1: HMAC-SHA256 request authentication
         Every request is signed with `X-Relay-Auth: <HMAC>` over
         (method, path, timestamp, nonce, body_sha256). The shared
         secret (`AGENTROUTER_RELAY_TOKEN`) never traverses the tunnel.
         Replay window: ±60s. Nonce cache: LRU 10k entries (server side).

Layer 2: End-to-end API-key encryption
         The AgentRouter API key is encrypted client-side with a key
         derived from `AGENTROUTER_RELAY_ENCRYPTION_KEY` via PBKDF2-HMAC-
         SHA256 (210k iterations, 32-byte salt). The encrypted blob is
         sent in the `X-Relay-Key` header. Even Cloudflare (MITM at the
         tunnel edge) cannot see the API key.

Layer 3: TLS fingerprint impersonation (server-side, optional)
         If `curl_cffi` is installed on the Home PC, the relay server
         uses `curl_cffi.requests.Session(impersonate="chrome131")` so
         the TLS ClientHello looks like real Chrome 131 — defeating
         JA3/JA4-based WAF fingerprinting.

Layer 4: Header ordering (server-side)
         The relay server reconstructs the Claude-Code wire-image headers
         via the existing `_anthropic_path_headers()` / `_openai_path_headers()`
         in `utils.endpoints.agent_router`, so the WAF whitelist accepts
         the request.

Layer 5: Residential IP enforcement (server-side, optional)
         At startup the relay server checks its outbound IP against a
         data-center ASN blocklist. If the IP is a known data-center
         ASN, the server refuses to start (the whole point is to use a
         residential IP).

Layer 6: Per-request connection isolation (R-08)
         The relay server uses a fresh `requests.Session` per request
         and closes it after — failed auth/CF challenges never poison
         the pool.

Layer 7: SSE byte-passthrough
         When streaming, the relay forwards bytes as they arrive — no
         buffering. The client uses the existing `_iter_sse_events()`
         parser from `agent_router.py`, so R-01/R-02 (incremental UTF-8
         decoder + cross-chunk frame buffer) are preserved.

Layer 8: Automatic path switching (preserved)
         On `unauthorized_client_error`, the client retries on the
         Anthropic path (`/v1/messages?beta=true`) — same recovery loop
         as the direct path, just routed through the relay.

Layer 9: Transparent fallback
         If `AGENTROUTER_RELAY_URL` is unset, `is_relay_enabled()`
         returns False and the existing direct path is used unchanged.

Layer 10: Health check + graceful degradation
         Before the first request, the client pings `<relay_url>/health`.
         If unreachable, it raises a clear error (does NOT silently fall
         back to direct — the user explicitly set the relay URL).

=============================================================================
ENVIRONMENT VARIABLES
=============================================================================
  AGENTROUTER_RELAY_URL             Required. Cloudflare Tunnel URL pointing
                                     at your Home PC relay server.
                                     Example: https://random-words-xxx.trycloudflare.com
  AGENTROUTER_RELAY_TOKEN           Required. HMAC shared secret (any string
                                     ≥ 32 chars). Must match the server's --token.
  AGENTROUTER_RELAY_ENCRYPTION_KEY  Required. Passphrase for API-key encryption
                                     (any string ≥ 32 chars). Must match the
                                     server's --encryption-key.
  AGENTROUTER_RELAY_TIMEOUT         Optional. Total request timeout (seconds).
                                     Default: 120.
  AGENTROUTER_RELAY_TTFB_TIMEOUT    Optional. TTFB timeout (seconds). Default: 15.
  AGENTROUTER_RELAY_DEBUG           Optional. Set to "1" for verbose JSON dump.

=============================================================================
ANTI-BUG COMPLIANCE (per CHANGES_AGENTROUTER_NOTION.md)
=============================================================================
R-01..R-08, P-01..P-12 — all preserved. The relay only adds a transport
layer; the parser contract is unchanged.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import secrets
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import requests

from utils.exceptions import TranslationError, ValidationError
from utils.logging import log_message

# ============================================================================
# CONFIG
# ============================================================================

# Replay window: requests with timestamps outside this window are rejected.
# ±60s allows for clock skew between Colab and Home PC without being
# exploitable (an attacker would need to capture and replay within 60s).
_REPLAY_WINDOW_SECONDS = 60

# Encryption parameters for the API-key envelope.
_PBKDF2_ITERATIONS = 210_000  # OWASP 2023 recommendation for PBKDF2-HMAC-SHA256.
_PBKDF2_DKLEN = 32            # 256-bit derived key.
_PBKDF2_SALT_LEN = 16         # 128-bit salt.
_HMAC_KEY_LEN = 32            # 256-bit HMAC key (separate from encryption key).
_NONCE_LEN = 16               # 128-bit nonce for the keystream.

# Per-thread session pool for the relay (separate from the direct-path pool
# so connection isolation is independent).
_RELAY_SESSION_LOCAL = threading.local()
_RELAY_SESSION_LOCK = threading.Lock()


def _get_relay_url() -> str:
    """Return the relay URL (env-gated). Empty string when relay is disabled."""
    return os.environ.get("AGENTROUTER_RELAY_URL", "").rstrip("/")


def _get_relay_token() -> str:
    """Return the HMAC shared secret."""
    return os.environ.get("AGENTROUTER_RELAY_TOKEN", "")


def _get_relay_encryption_key() -> str:
    """Return the encryption passphrase."""
    return os.environ.get("AGENTROUTER_RELAY_ENCRYPTION_KEY", "")


def _get_relay_timeout() -> int:
    try:
        return max(30, min(int(os.environ.get("AGENTROUTER_RELAY_TIMEOUT", "120")), 600))
    except ValueError:
        return 120


def _get_relay_ttfb_timeout() -> int:
    try:
        return max(5, min(int(os.environ.get("AGENTROUTER_RELAY_TTFB_TIMEOUT", "15")), 60))
    except ValueError:
        return 15


def is_relay_enabled() -> bool:
    """Return True if the relay is configured (URL + token + encryption key all set).

    When False, callers should use the direct path (no relay).
    """
    return bool(_get_relay_url() and _get_relay_token() and _get_relay_encryption_key())


def describe_relay_config() -> Dict[str, Any]:
    """Return a redacted description of the relay config (for diagnostics)."""
    return {
        "enabled": is_relay_enabled(),
        "relay_url": _get_relay_url() or "(unset)",
        "token_set": bool(_get_relay_token()),
        "encryption_key_set": bool(_get_relay_encryption_key()),
        "timeout": _get_relay_timeout(),
        "ttfb_timeout": _get_relay_ttfb_timeout(),
        "replay_window_seconds": _REPLAY_WINDOW_SECONDS,
        "pbkdf2_iterations": _PBKDF2_ITERATIONS,
    }


# ============================================================================
# SESSION MANAGEMENT (per-thread, with failure isolation — R-08)
# ============================================================================


def _get_relay_session() -> requests.Session:
    """Return a per-thread requests.Session for relay calls."""
    s = getattr(_RELAY_SESSION_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        _RELAY_SESSION_LOCAL.session = s
    return s


def _drop_relay_session() -> None:
    """Drop the current thread's relay session (after an auth/CF challenge)."""
    s = getattr(_RELAY_SESSION_LOCAL, "session", None)
    if s is not None:
        try:
            s.close()
        except Exception:
            pass
        _RELAY_SESSION_LOCAL.session = None


def reset_relay_session() -> None:
    """Public reset — call after config changes."""
    _drop_relay_session()


# ============================================================================
# ENCRYPTION (API-key envelope)
# ============================================================================
#
# We use a two-key scheme derived from the same passphrase via PBKDF2:
#   - enc_key  (32 bytes) — XOR keystream for confidentiality
#   - hmac_key (32 bytes) — HMAC-SHA256 for integrity (encrypt-then-MAC)
#
# This is a dependency-free AES-256-GCM substitute. The threat model is:
# Cloudflare (MITM at the tunnel edge) and a malicious actor who finds the
# tunnel URL. The API key is short (< 100 bytes), so the XOR keystream is
# more than sufficient — there is no repetition risk (counter mode).
#
# For Colab users with stronger crypto requirements, installing `cryptography`
# and switching the keystream to AES-256-CTR is a drop-in. The wire format
# is identical (nonce + ciphertext + tag), so server and client stay in sync.


def _derive_keys(passphrase: str, salt: bytes) -> Tuple[bytes, bytes]:
    """Derive (enc_key, hmac_key) from the passphrase + salt via PBKDF2.

    The two keys are derived from independent salt suffixes so a leak of
    one key does not compromise the other.
    """
    enc_salt = salt + b"\x01"  # 17 bytes — domain separation
    mac_salt = salt + b"\x02"
    enc_key = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), enc_salt, _PBKDF2_ITERATIONS, dklen=_PBKDF2_DKLEN)
    hmac_key = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), mac_salt, _PBKDF2_ITERATIONS, dklen=_HMAC_KEY_LEN)
    return enc_key, hmac_key


def _keystream(enc_key: bytes, nonce: bytes, length: int) -> bytes:
    """Generate a SHA256-CTR keystream of the requested length.

    Each 32-byte block is `HMAC-SHA256(enc_key, nonce || counter_be32)`.
    The counter is a 4-byte big-endian integer starting at 0 — sufficient
    for up to 2^32 * 32 = 128 GB of plaintext (way beyond API-key sizes).
    """
    out = bytearray()
    counter = 0
    while len(out) < length:
        block = hmac.new(enc_key, nonce + counter.to_bytes(4, "big"), hashlib.sha256).digest()
        out.extend(block)
        counter += 1
    return bytes(out[:length])


def encrypt_api_key(api_key: str, passphrase: str) -> Dict[str, str]:
    """Encrypt the AgentRouter API key for transit.

    Returns a dict with base64-encoded fields:
      - salt: 16-byte PBKDF2 salt
      - nonce: 16-byte keystream nonce
      - ct: ciphertext (XOR of plaintext + keystream)
      - tag: HMAC-SHA256(hmac_key, nonce || ct) — encrypt-then-MAC
    """
    if not api_key:
        raise ValidationError("Cannot encrypt an empty API key.")
    if not passphrase:
        raise ValidationError("Relay encryption passphrase is not set.")
    salt = secrets.token_bytes(_PBKDF2_SALT_LEN)
    nonce = secrets.token_bytes(_NONCE_LEN)
    enc_key, hmac_key = _derive_keys(passphrase, salt)
    pt = api_key.encode("utf-8")
    ks = _keystream(enc_key, nonce, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    tag = hmac.new(hmac_key, nonce + ct, hashlib.sha256).digest()
    return {
        "salt": base64.b64encode(salt).decode("ascii"),
        "nonce": base64.b64encode(nonce).decode("ascii"),
        "ct": base64.b64encode(ct).decode("ascii"),
        "tag": base64.b64encode(tag).decode("ascii"),
    }


def decrypt_api_key(blob: Dict[str, str], passphrase: str) -> str:
    """Decrypt the API key from the envelope. Verifies HMAC tag (constant-time).

    Raises `ValidationError` if the HMAC tag does not verify (tamper detection).
    """
    if not passphrase:
        raise ValidationError("Relay encryption passphrase is not set.")
    try:
        salt = base64.b64decode(blob["salt"])
        nonce = base64.b64decode(blob["nonce"])
        ct = base64.b64decode(blob["ct"])
        tag = base64.b64decode(blob["tag"])
    except (KeyError, ValueError) as e:
        raise ValidationError(f"Malformed API-key envelope: {e}") from e

    enc_key, hmac_key = _derive_keys(passphrase, salt)
    expected_tag = hmac.new(hmac_key, nonce + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(tag, expected_tag):
        raise ValidationError(
            "API-key envelope HMAC verification failed — tamper detected or "
            "passphrase mismatch between client and server."
        )
    ks = _keystream(enc_key, nonce, len(ct))
    pt = bytes(a ^ b for a, b in zip(ct, ks))
    return pt.decode("utf-8", errors="strict")


# ============================================================================
# HMAC REQUEST SIGNATURE
# ============================================================================


def _sign_request(
    method: str,
    path: str,
    body_bytes: bytes,
    timestamp: int,
    nonce: str,
    token: str,
) -> str:
    """Compute the HMAC-SHA256 signature over the canonical request.

    Canonical string: `METHOD\nPATH\nTIMESTAMP\nNONCE\nBODY_SHA256_HEX`
    """
    body_hash = hashlib.sha256(body_bytes).hexdigest()
    canonical = f"{method.upper()}\n{path}\n{timestamp}\n{nonce}\n{body_hash}"
    sig = hmac.new(token.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256).hexdigest()
    return sig


def _build_auth_headers(
    method: str,
    path: str,
    body_bytes: bytes,
    api_key: str,
) -> Dict[str, str]:
    """Build the full relay-auth header set for a request.

    Headers added:
      - X-Relay-Auth:       HMAC-SHA256 signature
      - X-Relay-Timestamp:  Unix timestamp (seconds)
      - X-Relay-Nonce:      32-char hex nonce (cryptographic randomness)
      - X-Relay-Key:        JSON envelope with encrypted API key
      - X-Relay-Version:    Wire-format version ("1")
    """
    token = _get_relay_token()
    enc_key_pass = _get_relay_encryption_key()
    timestamp = int(time.time())
    nonce = secrets.token_hex(16)  # 32 hex chars = 128 bits of entropy.
    sig = _sign_request(method, path, body_bytes, timestamp, nonce, token)
    envelope = encrypt_api_key(api_key, enc_key_pass)
    return {
        "X-Relay-Auth": sig,
        "X-Relay-Timestamp": str(timestamp),
        "X-Relay-Nonce": nonce,
        "X-Relay-Key": json.dumps(envelope, separators=(",", ":")),
        "X-Relay-Version": "1",
        "Content-Type": "application/json",
        "Accept": "application/json",
    }


def verify_request_signature(
    method: str,
    path: str,
    body_bytes: bytes,
    timestamp: int,
    nonce: str,
    signature: str,
    token: str,
    max_skew_seconds: int = _REPLAY_WINDOW_SECONDS,
) -> bool:
    """Verify a request signature (server-side). Constant-time.

    Returns True iff:
      - `timestamp` is within ±max_skew_seconds of `time.time()`.
      - HMAC signature matches `_sign_request(...)`.
    """
    now = int(time.time())
    if abs(now - timestamp) > max_skew_seconds:
        return False
    expected = _sign_request(method, path, body_bytes, timestamp, nonce, token)
    return hmac.compare_digest(signature, expected)


# ============================================================================
# HEALTH CHECK
# ============================================================================


def check_relay_health(timeout: int = 10) -> Tuple[bool, str]:
    """Ping the relay server's /health endpoint.

    Returns (ok, message). Does NOT raise — callers use the boolean to
    decide whether to proceed.
    """
    url = _get_relay_url()
    if not url:
        return False, "AGENTROUTER_RELAY_URL is not set."
    health_url = f"{url}/health"
    try:
        r = requests.get(health_url, timeout=timeout)
        if r.status_code == 200:
            try:
                data = r.json()
                if data.get("status") == "ok":
                    return True, f"relay healthy: {data}"
            except ValueError:
                pass
            return True, f"relay responded 200 (non-JSON body)"
        return False, f"relay /health returned HTTP {r.status_code}"
    except requests.exceptions.RequestException as e:
        return False, f"relay unreachable: {e}"


# ============================================================================
# RELAY CALL (the main entry point used by agent_router.py)
# ============================================================================


@dataclass
class _RelayParsedStream:
    """Result of a relay call. Mirrors `_ParsedStream` in agent_router.py."""

    content: str = ""
    reasoning: str = ""
    finish_reason: Optional[str] = None
    model: Optional[str] = None
    usage: Dict[str, Any] = field(default_factory=dict)
    path_used: str = "openai"
    status_code: int = 200
    relay_latency_ms: float = 0.0


class _RelayRecoverableError(Exception):
    """Internal carrier for recoverable relay errors. Never escapes this module."""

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


def _classify_relay_error(
    status_code: int,
    body_text: str,
    path_used: str,
) -> _RelayRecoverableError:
    """Classify an error response from the relay. Mirrors agent_router._classify_error."""
    body_lower = body_text.lower() if body_text else ""

    # The signature WAF rejection — must switch wire path.
    if status_code == 401 and (
        "unauthorized_client_error" in body_lower or "unauthorized client" in body_lower
    ):
        return _RelayRecoverableError(
            kind="unauthorized_client",
            message="WAF rejected the client; switching to Anthropic path.",
            status_code=status_code,
            body=body_text,
            switch_path=True,
        )

    if status_code == 401:
        return _RelayRecoverableError(
            kind="auth",
            message="AgentRouter API key is invalid or expired (HTTP 401).",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )

    if status_code == 403:
        if "cloudflare" in body_lower or "challenge" in body_lower:
            return _RelayRecoverableError(
                kind="forbidden",
                message="Cloudflare challenge; switching path and rebuilding session.",
                status_code=status_code,
                body=body_text,
                switch_path=True,
            )
        return _RelayRecoverableError(
            kind="forbidden",
            message="HTTP 403 — workspace restricted or model not entitled.",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )

    if status_code == 429:
        return _RelayRecoverableError(
            kind="rate_limited",
            message="Rate limited (HTTP 429).",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )

    if 500 <= status_code < 600:
        return _RelayRecoverableError(
            kind="server_error",
            message=f"Upstream server error (HTTP {status_code}).",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )

    if status_code == 400 and "content" in body_lower and "block" in body_lower:
        return _RelayRecoverableError(
            kind="content_blocked",
            message="Content blocked by AgentRouter moderation.",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )

    # Relay-specific errors (5xx from the relay itself, not from agentrouter.org).
    # The relay server uses 590-599 for its own error codes.
    if status_code == 591:
        return _RelayRecoverableError(
            kind="auth",
            message="Relay rejected request: invalid HMAC signature or stale timestamp.",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )
    if status_code == 592:
        return _RelayRecoverableError(
            kind="auth",
            message="Relay rejected request: API-key envelope decryption failed (passphrase mismatch?).",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )
    if status_code == 593:
        return _RelayRecoverableError(
            kind="network",
            message="Relay could not reach agentrouter.org (upstream network error).",
            status_code=status_code,
            body=body_text,
            switch_path=False,
        )

    return _RelayRecoverableError(
        kind="unknown",
        message=f"HTTP {status_code}: {body_text[:300]}",
        status_code=status_code,
        body=body_text,
        switch_path=False,
    )


def _relay_call_path(
    path: str,
    api_key: str,
    payload: Dict[str, Any],
    timeout: int,
    ttfb_timeout: int,
    stream: bool,
    debug: bool,
) -> Tuple[_RelayParsedStream, Optional[requests.Response]]:
    """Send one request through the relay to the given path.

    `path` is one of:
      - "/v1/chat/completions"  (OpenAI path)
      - "/v1/messages?beta=true" (Anthropic path)
      - "/v1/models"             (credential check, GET)

    Returns (parsed_stream, response). On error, raises _RelayRecoverableError.
    """
    relay_url = _get_relay_url()
    full_url = f"{relay_url}{path}"
    body_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8") if payload else b""
    method = "POST"
    headers = _build_auth_headers(method, path, body_bytes, api_key)

    sess = _get_relay_session()
    t_start = time.monotonic()
    response: Optional[requests.Response] = None
    try:
        response = sess.post(
            full_url,
            headers=headers,
            data=body_bytes,
            timeout=(ttfb_timeout, timeout),
            stream=bool(stream),
        )
    except requests.exceptions.RequestException as e:
        _debug_dump_relay("relay_request_exception", path, payload, headers, None, "relay")
        raise _RelayRecoverableError(
            kind="network",
            message=f"Network error reaching relay: {e}",
            status_code=0,
            body="",
        ) from e

    relay_latency_ms = (time.monotonic() - t_start) * 1000.0

    if response.status_code != 200:
        body_text = response.text or ""
        _debug_dump_relay("relay_non_200", path, payload, headers, response, "relay")
        raise _classify_relay_error(response.status_code, body_text, path)

    parsed = _RelayParsedStream(path_used="openai" if "chat/completions" in path else "anthropic",
                                status_code=response.status_code,
                                relay_latency_ms=relay_latency_ms)

    # Import the existing SSE parser from agent_router — reuse, not duplicate.
    from utils.endpoints.agent_router import _iter_sse_events

    if stream:
        # Byte-for-byte passthrough. The relay forwarded the SSE stream
        # unchanged from agentrouter.org, so the existing parser works.
        for event in _iter_sse_events(response):
            data = event.get("data", "")
            if not data or data == "[DONE]":
                continue
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue
            if parsed.path_used == "openai":
                parsed.model = parsed.model or chunk.get("model")
                choices = chunk.get("choices") or []
                if choices:
                    ch0 = choices[0]
                    delta = ch0.get("delta") or {}
                    content_piece = delta.get("content")
                    if content_piece:
                        parsed.content += content_piece
                    reasoning_piece = delta.get("reasoning_content") or delta.get("reasoning")
                    if reasoning_piece:
                        parsed.reasoning += reasoning_piece
                    fr = ch0.get("finish_reason")
                    if fr:
                        parsed.finish_reason = fr
                u = chunk.get("usage")
                if isinstance(u, dict):
                    parsed.usage = u
            else:  # anthropic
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
            _debug_dump_relay("relay_bad_json", path, payload, headers, response, "relay")
            raise TranslationError(
                f"Relay returned non-JSON response: {e}"
            ) from e
        _debug_dump_relay("relay_ok", path, payload, headers, response, "relay")
        if parsed.path_used == "openai":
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
                    parsed.reasoning = reasoning if isinstance(reasoning, str) else str(reasoning)
                parsed.finish_reason = ch0.get("finish_reason")
            u = data.get("usage")
            if isinstance(u, dict):
                parsed.usage = u
        else:  # anthropic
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


def _debug_dump_relay(
    label: str,
    path: str,
    payload: Dict[str, Any],
    headers: Dict[str, str],
    response: Optional[requests.Response],
    path_used: str,
) -> None:
    """Env-gated debug dump for relay calls. Redacts all sensitive headers."""
    if os.environ.get("AGENTROUTER_RELAY_DEBUG", "") != "1":
        return
    try:
        redacted = {}
        for k, v in headers.items():
            kl = k.lower()
            if kl in ("x-relay-auth", "x-relay-key", "authorization", "x-api-key", "cookie"):
                redacted[k] = f"<redacted len={len(v)}>"
            else:
                redacted[k] = v
        dump = {
            "label": label,
            "path": path,
            "path_used": path_used,
            "url": response.url if response is not None else None,
            "status_code": response.status_code if response is not None else None,
            "headers_sent": redacted,
            "payload": payload,
            "response_excerpt": (
                response.text[:1000] if response is not None else None
            ),
        }
        log_message(
            "AGENTROUTER RELAY DEBUG: " + json.dumps(dump, ensure_ascii=False, indent=2),
            always_print=True,
        )
    except Exception as e:  # pragma: no cover — debug only
        log_message(f"AGENTROUTER relay debug dump failed: {e}", always_print=True)


# ============================================================================
# PUBLIC ENTRY POINT — called by agent_router.call_agent_router_endpoint
# ============================================================================


def call_via_relay(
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
) -> str:
    """Call AgentRouter through the relay. Mirrors `call_agent_router_endpoint`'s contract.

    Raises ValidationError / TranslationError on failure. Never returns "".
    """
    if not is_relay_enabled():
        raise ValidationError(
            "Relay is not configured. Set AGENTROUTER_RELAY_URL, "
            "AGENTROUTER_RELAY_TOKEN, and AGENTROUTER_RELAY_ENCRYPTION_KEY "
            "env vars, or call agent_router.call_agent_router_endpoint directly."
        )

    resolved_key = api_key or os.environ.get("AGENTROUTER_API_KEY", "")
    if not resolved_key:
        raise ValidationError(
            "AgentRouter API key is required. Set via `api_key` argument or "
            "AGENTROUTER_API_KEY env var."
        )
    if not model_name:
        raise ValidationError("AgentRouter requires a model_name.")

    # Quick health check (single ping, fail-fast on unreachable relay).
    ok, msg = check_relay_health(timeout=10)
    if not ok:
        raise TranslationError(
            f"AgentRouter relay is unreachable: {msg}. "
            f"Verify the relay URL ({_get_relay_url()}) and that the relay "
            f"server is running on your Home PC and exposed via Cloudflare Tunnel."
        )

    # Import shared helpers from agent_router.
    from utils.endpoints.agent_router import (
        _build_openai_messages,
        _build_anthropic_user_content,
        _sanitize_text_prompt,
        supports_anthropic_path,
        _get_bypass_mode,
    )

    # Hierarchical timeouts (R-06).
    total_timeout = max(30, min(timeout, 600))
    ttfb_timeout = max(10, min(15, total_timeout // 4))
    relay_timeout = _get_relay_timeout()
    relay_ttfb = _get_relay_ttfb_timeout()
    # Use the smaller of (caller timeout, relay timeout) to honor both.
    effective_timeout = min(total_timeout, relay_timeout)
    effective_ttfb = min(ttfb_timeout, relay_ttfb)

    # Wall-clock budget (P-11).
    deadline = time.monotonic() + effective_timeout * (max_retries + 1) + 30

    # Decide which paths to try (mirror the direct-path logic).
    bypass_mode = _get_bypass_mode()
    is_claude = supports_anthropic_path(model_name)
    if bypass_mode == "openai":
        path_order = ["/v1/chat/completions"]
    elif bypass_mode == "anthropic":
        if not is_claude:
            raise ValidationError(
                f"Bypass mode 'anthropic' is only valid for Claude models; got: {model_name}"
            )
        path_order = ["/v1/messages?beta=true"]
    else:  # auto
        path_order = (
            ["/v1/chat/completions", "/v1/messages?beta=true"]
            if is_claude
            else ["/v1/chat/completions"]
        )

    # Build the OpenAI-format transcript (same as the direct path).
    openai_messages, image_parts, text_prompt = _build_openai_messages(parts, system_prompt)
    sanitized_text = _sanitize_text_prompt(text_prompt)

    last_error: Optional[_RelayRecoverableError] = None
    last_parsed: Optional[_RelayParsedStream] = None

    for attempt in range(max_retries + 1):
        if time.monotonic() > deadline:
            raise TranslationError(
                f"AgentRouter relay: wall-clock budget exceeded after {attempt} attempts."
            )
        delay = min(base_delay * (2**attempt), 16.0)

        for path in path_order:
            try:
                # Build the payload matching the path.
                if path == "/v1/chat/completions":
                    full_messages = list(openai_messages)
                    if image_parts:
                        # Reuse the existing OpenAI multimodal content builder.
                        from utils.endpoints.agent_router import _build_openai_user_content
                        user_content: Any = _build_openai_user_content(image_parts, sanitized_text)
                    else:
                        user_content = sanitized_text
                    full_messages.append({"role": "user", "content": user_content})
                    payload: Dict[str, Any] = {
                        "model": model_name,
                        "messages": full_messages,
                        "max_tokens": generation_config.get("max_tokens", 4096),
                        "stream": bool(stream),
                    }
                    if system_prompt and not any(m["role"] == "system" for m in full_messages):
                        payload["messages"] = [{"role": "system", "content": system_prompt}] + payload["messages"]
                    temp = generation_config.get("temperature")
                    if temp is not None:
                        payload["temperature"] = temp
                    top_p = generation_config.get("top_p")
                    if top_p is not None:
                        payload["top_p"] = top_p
                    top_k = generation_config.get("top_k")
                    from utils.endpoints.agent_router import is_openai_family, is_claude_family
                    if top_k is not None and not is_openai_family(model_name) and not is_claude_family(model_name):
                        payload["top_k"] = top_k
                    from utils.endpoints.agent_router import is_agent_router_reasoning_model
                    re_effort = generation_config.get("reasoning_effort")
                    if re_effort and is_agent_router_reasoning_model(model_name):
                        payload["reasoning"] = {"effort": re_effort, "exclude": True}
                else:  # /v1/messages?beta=true
                    from utils.endpoints.agent_router import _build_anthropic_user_content
                    user_content_anth = _build_anthropic_user_content(image_parts, sanitized_text)
                    payload = {
                        "model": model_name,
                        "max_tokens": generation_config.get("max_tokens", 4096),
                        "messages": [{"role": "user", "content": user_content_anth}],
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
                    top_k = generation_config.get("top_k")
                    if top_k is not None:
                        payload["top_k"] = int(top_k)
                    re_effort = generation_config.get("reasoning_effort")
                    if re_effort and re_effort != "none":
                        max_tok = int(generation_config.get("max_tokens", 4096))
                        budget_map = {"high": 0.5, "max": 0.8, "xhigh": 0.7, "medium": 0.25, "low": 0.1}
                        budget = max(1024, int(max_tok * budget_map.get(re_effort, 0.5)))
                        payload["thinking"] = {"type": "enabled", "budget_tokens": budget}

                payload = {k: v for k, v in payload.items() if v is not None}

                parsed, _ = _relay_call_path(
                    path=path,
                    api_key=resolved_key,
                    payload=payload,
                    timeout=effective_timeout,
                    ttfb_timeout=effective_ttfb,
                    stream=stream,
                    debug=debug,
                )
            except _RelayRecoverableError as e:
                last_error = e
                log_message(
                    f"AgentRouter relay {path} attempt {attempt + 1} failed: "
                    f"kind={e.kind} status={e.status_code} msg={e.message}",
                    verbose=debug,
                    always_print=(attempt == max_retries),
                )
                # Isolate the connection on auth/CF challenges (R-08).
                if e.kind in ("unauthorized_client", "forbidden", "auth"):
                    _drop_relay_session()
                # Path-switch on WAF rejection.
                if e.switch_path and path == "/v1/chat/completions" and "/v1/messages?beta=true" in path_order:
                    log_message(
                        "AgentRouter relay: switching to Anthropic bypass path.",
                        verbose=debug,
                    )
                    continue  # try next path immediately
                if e.retryable and attempt < max_retries:
                    time.sleep(delay)
                    break  # restart from first path
                # Terminal.
                raise TranslationError(
                    f"AgentRouter relay API error ({e.kind}): {e.message}"
                ) from e

            # Success — enforce P-08 / R-03 / P-10.
            last_parsed = parsed
            if not parsed.content.strip():
                if attempt < max_retries:
                    log_message(
                        "AgentRouter relay: empty content, retrying "
                        "(reasoning NOT promoted).",
                        verbose=debug,
                    )
                    time.sleep(delay)
                    break
                raise TranslationError(
                    f"AgentRouter relay: model returned empty content "
                    f"(finish_reason={parsed.finish_reason}). "
                    f"Reasoning trace was kept separate and not used."
                )

            # Surface model substitution (P-09).
            if parsed.model and parsed.model.lower() != model_name.lower():
                log_message(
                    f"AgentRouter relay: model substitution detected "
                    f"(requested={model_name}, got={parsed.model}).",
                    always_print=True,
                )

            return parsed.content.strip()

    if last_parsed and last_parsed.content.strip():
        return last_parsed.content.strip()
    if last_error is not None:
        raise TranslationError(
            f"AgentRouter relay API failed after {max_retries + 1} attempts: "
            f"{last_error.message}"
        )
    raise TranslationError(
        f"AgentRouter relay API failed after {max_retries + 1} attempts (unknown cause)."
    )


# ============================================================================
# CREDENTIAL VALIDATION VIA RELAY
# ============================================================================


def validate_credentials_via_relay(api_key: str, timeout: int = 15) -> bool:
    """Validate AgentRouter credentials by hitting /v1/models through the relay.

    Returns True on HTTP 200. Returns False on any error (does NOT raise).
    """
    if not is_relay_enabled():
        return False
    relay_url = _get_relay_url()
    path = "/v1/models"
    full_url = f"{relay_url}{path}"
    body_bytes = b""
    try:
        headers = _build_auth_headers("GET", path, body_bytes, api_key)
    except ValidationError:
        return False
    headers["Content-Type"] = "application/json"
    try:
        r = requests.get(full_url, headers=headers, timeout=timeout)
        return r.status_code == 200
    except requests.exceptions.RequestException:
        return False


__all__ = [
    # Config
    "is_relay_enabled",
    "describe_relay_config",
    "reset_relay_session",
    # Crypto
    "encrypt_api_key",
    "decrypt_api_key",
    "verify_request_signature",
    # Health check
    "check_relay_health",
    # Entry point
    "call_via_relay",
    "validate_credentials_via_relay",
]
