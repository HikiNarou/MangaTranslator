"""AgentRouter Relay Server — Server side (runs on your Home PC).

=============================================================================
PURPOSE
=============================================================================
This is the Home-PC side of the AgentRouter relay. It receives encrypted,
HMAC-signed requests from the Colab client (via Cloudflare Tunnel) and
forwards them to https://agentrouter.org using your residential IP.

The server is implemented with the Python stdlib (`http.server` +
`socketserver.ThreadingMixIn`) so it has ZERO non-optional dependencies.
If `curl_cffi` is installed, it's used for TLS-fingerprint impersonation
(makes the TLS ClientHello look like Chrome 131 — defeats JA3/JA4-based
WAF fingerprinting). Otherwise, plain `requests` is used.

=============================================================================
USAGE
=============================================================================
Run on your Home PC:

    python -m utils.endpoints.agent_router_relay_server \\
        --host 0.0.0.0 \\
        --port 8765 \\
        --token "your-shared-secret-at-least-32-chars-long" \\
        --encryption-key "your-encryption-passphrase-at-least-32-chars"

Then expose via Cloudflare Tunnel (no ingress port needed on your router):

    cloudflared tunnel --url http://localhost:8765

Cloudflare prints a quick-tunnel URL like:
    https://random-words-xxx.trycloudflare.com

Set that URL plus the same `--token` and `--encryption-key` as env vars
in your Colab notebook:

    import os
    os.environ["AGENTROUTER_RELAY_URL"] = "https://random-words-xxx.trycloudflare.com"
    os.environ["AGENTROUTER_RELAY_TOKEN"] = "your-shared-secret-at-least-32-chars-long"
    os.environ["AGENTROUTER_RELAY_ENCRYPTION_KEY"] = "your-encryption-passphrase-at-least-32-chars"
    os.environ["AGENTROUTER_API_KEY"] = "sk-..."  # your agentrouter.org key

Then MangaTranslator's AgentRouter provider will automatically route
through the relay.

=============================================================================
SECURITY
=============================================================================
- HMAC-SHA256 over (METHOD, PATH, TIMESTAMP, NONCE, BODY_SHA256).
  ±60s replay window. Nonce cache (LRU 10k entries).
- API key encrypted with PBKDF2-HMAC-SHA256-derived key + SHA256-CTR
  keystream + HMAC-SHA256 tag (encrypt-then-MAC).
- Optional: residential-IP enforcement (refuses to start if outbound IP
  is a known data-center ASN).
- Optional: curl_cffi for TLS fingerprint impersonation (Chrome 131).

=============================================================================
ENDPOINTS
=============================================================================
  GET  /health              → {"status": "ok", ...}
  GET  /v1/models           → forward to agentrouter.org (credential check)
  POST /v1/chat/completions → forward to agentrouter.org OpenAI path
  POST /v1/messages         → forward to agentrouter.org Anthropic path
                               (the ?beta=true query is added internally)
  POST /shutdown            → graceful shutdown (requires HMAC auth)
"""

from __future__ import annotations

import argparse
import hashlib
import hmac
import http.server
import json
import os
import socketserver
import sys
import threading
import time
import urllib.request
from collections import OrderedDict
from typing import Any, Dict, Optional, Tuple

# Import the shared crypto + signature helpers from the client module.
# This guarantees client and server use the exact same wire format.
from utils.endpoints.agent_router_relay import (
    _REPLAY_WINDOW_SECONDS,
    decrypt_api_key,
    verify_request_signature,
)
from utils.exceptions import TranslationError, ValidationError
from utils.logging import log_message

# ============================================================================
# NONCE CACHE (LRU, thread-safe)
# ============================================================================


class _NonceCache:
    """Bounded LRU cache for replay-protection nonces.

    Thread-safe. Stores up to `capacity` nonces; oldest evicted first.
    A nonce that's been seen within the replay window is rejected.
    """

    def __init__(self, capacity: int = 10_000) -> None:
        self._capacity = capacity
        self._lock = threading.Lock()
        self._store: "OrderedDict[str, int]" = OrderedDict()

    def check_and_add(self, nonce: str, timestamp: int) -> bool:
        """Return True if `nonce` is fresh (and add it). False if seen before."""
        if not nonce:
            return False
        with self._lock:
            now = int(time.time())
            # Garbage-collect stale entries (older than 2× replay window).
            stale_cutoff = now - 2 * _REPLAY_WINDOW_SECONDS
            stale_keys = [k for k, ts in self._store.items() if ts < stale_cutoff]
            for k in stale_keys:
                self._store.pop(k, None)
            if nonce in self._store:
                return False
            self._store[nonce] = timestamp
            while len(self._store) > self._capacity:
                self._store.popitem(last=False)
            return True


_NONCE_CACHE = _NonceCache()


# ============================================================================
# TLS FINGERPRINT IMPERSONATION (optional, via curl_cffi)
# ============================================================================


def _curl_cffi_available() -> bool:
    """Detect `curl_cffi` availability. Result cached on first call."""
    try:
        import curl_cffi  # type: ignore  # noqa: F401
        return True
    except Exception:
        return False


def _make_upstream_session() -> Any:
    """Return a fresh upstream session (per-request, R-08 connection isolation).

    - If `curl_cffi` is available, returns `curl_cffi.requests.Session(impersonate="chrome131")`.
    - Else, returns a plain `requests.Session()` with no connection pooling.
    """
    if _curl_cffi_available():
        try:
            from curl_cffi import requests as cc_requests  # type: ignore
            return cc_requests.Session(impersonate="chrome131")
        except Exception as e:
            log_message(
                f"relay: curl_cffi init failed ({e}); falling back to requests.",
                always_print=True,
            )
    import requests
    s = requests.Session()
    return s


# ============================================================================
# UPSTREAM FORWARDING (reuses agent_router.py's header builders)
# ============================================================================


def _forward_to_upstream(
    method: str,
    path: str,
    api_key: str,
    body_bytes: bytes,
    stream: bool,
    timeout: int,
    ttfb_timeout: int,
) -> Tuple[int, Dict[str, str], Any, bool]:
    """Forward an authenticated request to agentrouter.org.

    Returns (status_code, headers, response_or_stream_iter, used_curl_cffi).

    The headers are built fresh per-request by calling the existing
    `_openai_path_headers()` or `_anthropic_path_headers()` from
    `agent_router.py`. This reuses the 10-layer WAF-bypass architecture
    (Claude-Code wire image, browser fingerprint, etc.) — the same code
    that works on direct calls now runs on the Home PC.
    """
    from utils.endpoints.agent_router import (
        _openai_path_headers,
        _anthropic_path_headers,
        get_origin,
    )

    is_anthropic = path.startswith("/v1/messages")
    is_models = path == "/v1/models"

    if is_anthropic:
        url = f"{get_origin()}/v1/messages?beta=true"
        headers = _anthropic_path_headers(api_key)
    elif is_models:
        url = f"{get_origin()}/v1/models"
        headers = _openai_path_headers(api_key)
        headers["Accept"] = "application/json"
    else:  # /v1/chat/completions
        url = f"{get_origin()}/v1/chat/completions"
        headers = _openai_path_headers(api_key)

    sess = _make_upstream_session()
    used_cc = _curl_cffi_available()
    try:
        if method == "GET":
            r = sess.get(url, headers=headers, timeout=(ttfb_timeout, timeout))
        else:
            r = sess.post(
                url,
                headers=headers,
                data=body_bytes if body_bytes else None,
                timeout=(ttfb_timeout, timeout),
                stream=bool(stream),
            )
        return r.status_code, dict(r.headers), r, used_cc
    finally:
        # We don't close `r` here for streaming responses — the handler will
        # iterate it and close it. For non-stream, the handler reads .text/.json
        # and we close below.
        pass


# ============================================================================
# RESIDENTIAL-IP ENFORCEMENT (optional)
# ============================================================================


# A small, conservative blocklist of well-known data-center ASNs.
# If our outbound IP belongs to one of these, the relay refuses to start
# (the whole point is to use a residential IP).
_DATACENTER_ASNS = {
    # Google Cloud
    "AS15169", "AS396982", "AS36040",
    # Amazon AWS
    "AS16509", "AS14618",
    # Microsoft Azure
    "AS8075", "AS8068",
    # DigitalOcean
    "AS14061",
    # Vultr / Choopa
    "AS20473", "AS63949",
    # OVH
    "AS16276",
    # Hetzner
    "AS24940",
    # Oracle Cloud
    "AS31898",
    # Linode
    "AS63949",
    # Scaleway
    "AS12876",
    # Alibaba Cloud
    "AS37963",
    # Tencent Cloud
    "AS45090", "AS133478",
    # Colab's own ASes (Google)
    "AS396982",
}


def _check_outbound_ip() -> Tuple[str, Optional[str], bool]:
    """Return (ip, asn, is_datacenter). Best-effort; never raises.

    Uses the free ipinfo.io API (no key required for low-volume lookups).
    """
    try:
        req = urllib.request.Request(
            "https://ipinfo.io/json",
            headers={"User-Agent": "MangaTranslator-Relay/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        ip = data.get("ip", "?")
        org = data.get("org", "")  # e.g. "AS7922 Comcast Cable Communications, LLC"
        asn = ""
        if org.startswith("AS"):
            # Take the ASxxxx token.
            asn = org.split()[0] if " " in org else org
        is_dc = asn in _DATACENTER_ASNS
        return ip, asn, is_dc
    except Exception as e:
        log_message(
            f"relay: could not verify outbound IP ({e}); skipping residential-IP check.",
            always_print=True,
        )
        return "?", None, False


# ============================================================================
# HTTP SERVER
# ============================================================================


class _RelayHandler(http.server.BaseHTTPRequestHandler):
    """Per-request handler. One thread per request (ThreadingHTTPServer)."""

    # Class-level config (set by run_relay_server()).
    _TOKEN: str = ""
    _ENC_KEY: str = ""
    _UPSTREAM_TIMEOUT: int = 120
    _UPSTREAM_TTFB: int = 15
    _DEBUG: bool = False
    _REQUIRE_RESIDENTIAL: bool = True
    _SERVER_VERSION = "MangaTranslatorRelay/1.0"

    # Override log_message to use the project's log_message helper.
    def log_message(self, format: str, *args: Any) -> None:
        msg = format % args
        log_message(f"relay: {msg}", always_print=self._DEBUG)

    # ---- Helpers ----

    def _send_json(self, status: int, body: Dict[str, Any], extra_headers: Optional[Dict[str, str]] = None) -> None:
        body_bytes = json.dumps(body, separators=(",", ":")).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body_bytes)))
        self.send_header("X-Relay-Server", self._SERVER_VERSION)
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        try:
            self.wfile.write(body_bytes)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _send_relay_error(self, status: int, code: str, message: str) -> None:
        """Send a relay-specific error (590-599 range)."""
        self._send_json(status, {"error": {"type": code, "message": message}})

    def _read_body(self) -> bytes:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return b""
        return self.rfile.read(length)

    def _verify_auth(self, method: str, path: str, body_bytes: bytes) -> Tuple[bool, str, Optional[str]]:
        """Verify the HMAC signature. Returns (ok, error_message, decrypted_api_key).

        On success, decrypted_api_key is set. On failure, it's None.
        """
        sig = self.headers.get("X-Relay-Auth", "")
        ts_str = self.headers.get("X-Relay-Timestamp", "")
        nonce = self.headers.get("X-Relay-Nonce", "")
        key_envelope_str = self.headers.get("X-Relay-Key", "")

        if not sig or not ts_str or not nonce or not key_envelope_str:
            return False, "Missing relay auth headers.", None

        try:
            timestamp = int(ts_str)
        except ValueError:
            return False, "Invalid X-Relay-Timestamp.", None

        # Verify signature.
        if not verify_request_signature(
            method=method,
            path=path,
            body_bytes=body_bytes,
            timestamp=timestamp,
            nonce=nonce,
            signature=sig,
            token=self._TOKEN,
        ):
            return False, "Invalid HMAC signature or stale timestamp.", None

        # Nonce replay check.
        if not _NONCE_CACHE.check_and_add(nonce, timestamp):
            return False, "Nonce already seen (replay detected).", None

        # Decrypt API key.
        try:
            envelope = json.loads(key_envelope_str)
            api_key = decrypt_api_key(envelope, self._ENC_KEY)
        except ValidationError as e:
            return False, f"API-key decryption failed: {e}", None
        except json.JSONDecodeError as e:
            return False, f"Malformed X-Relay-Key JSON: {e}", None

        return True, "", api_key

    def _strip_query(self, path: str) -> str:
        """Strip the query string for signature-path matching."""
        return path.split("?", 1)[0]

    # ---- Routes ----

    def do_GET(self) -> None:  # noqa: N802 (BaseHTTPRequestHandler convention)
        path = self._strip_query(self.path)

        if path == "/health":
            self._send_json(200, {
                "status": "ok",
                "server": self._SERVER_VERSION,
                "nonce_cache_size": len(_NONCE_CACHE._store),
                "curl_cffi": _curl_cffi_available(),
                "timestamp": int(time.time()),
            })
            return

        if path == "/v1/models":
            # Auth-required credential check.
            body_bytes = b""  # GET has no body
            ok, err, api_key = self._verify_auth("GET", path, body_bytes)
            if not ok:
                self._send_relay_error(591, "relay_auth_error", err)
                return
            try:
                status, headers, r, used_cc = _forward_to_upstream(
                    method="GET",
                    path=path,
                    api_key=api_key or "",
                    body_bytes=body_bytes,
                    stream=False,
                    timeout=30,
                    ttfb_timeout=15,
                )
            except Exception as e:
                self._send_relay_error(593, "relay_upstream_error", f"Upstream error: {e}")
                return
            try:
                body = r.read() if hasattr(r, "read") else (r.content if hasattr(r, "content") else b"")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("X-Relay-Upstream", "agentrouter.org")
                self.send_header("X-Relay-CurlCffi", "1" if used_cc else "0")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
            finally:
                try:
                    if hasattr(r, "close"):
                        r.close()
                except Exception:
                    pass
            return

        # Unknown path.
        self._send_json(404, {"error": {"type": "not_found", "message": f"Unknown path: {path}"}})

    def do_POST(self) -> None:  # noqa: N802
        path = self._strip_query(self.path)

        if path == "/shutdown":
            # Auth-required graceful shutdown.
            body_bytes = self._read_body()
            ok, err, _ = self._verify_auth("POST", path, body_bytes)
            if not ok:
                self._send_relay_error(591, "relay_auth_error", err)
                return
            self._send_json(200, {"status": "shutting_down"})
            # Schedule shutdown in 0.5s (after response is flushed).
            def _shutdown() -> None:
                time.sleep(0.5)
                try:
                    self.server.shutdown()  # type: ignore[attr-defined]
                except Exception:
                    pass
            threading.Thread(target=_shutdown, daemon=True).start()
            return

        if path not in ("/v1/chat/completions", "/v1/messages"):
            self._send_json(404, {"error": {"type": "not_found", "message": f"Unknown path: {path}"}})
            return

        # Forward to upstream.
        body_bytes = self._read_body()
        ok, err, api_key = self._verify_auth("POST", path, body_bytes)
        if not ok:
            self._send_relay_error(591, "relay_auth_error", err)
            return
        if not api_key:
            self._send_relay_error(592, "relay_decryption_error", "Decrypted API key is empty.")
            return

        # Parse body to determine stream flag.
        stream = False
        try:
            payload = json.loads(body_bytes) if body_bytes else {}
            stream = bool(payload.get("stream", False))
        except json.JSONDecodeError:
            # Malformed JSON — forward as-is; upstream will return 400.
            pass

        try:
            status, headers, r, used_cc = _forward_to_upstream(
                method="POST",
                path=path,
                api_key=api_key,
                body_bytes=body_bytes,
                stream=stream,
                timeout=self._UPSTREAM_TIMEOUT,
                ttfb_timeout=self._UPSTREAM_TTFB,
            )
        except Exception as e:
            self._send_relay_error(593, "relay_upstream_error", f"Upstream error: {e}")
            return

        # Forward status + headers + body to client.
        try:
            self.send_response(status)
            # Forward content-type; drop hop-by-hop headers.
            ct = headers.get("Content-Type") or headers.get("content-type") or ("text/event-stream" if stream else "application/json")
            self.send_header("Content-Type", ct)
            self.send_header("X-Relay-Upstream", "agentrouter.org")
            self.send_header("X-Relay-CurlCffi", "1" if used_cc else "0")
            if stream:
                # Don't set Content-Length for streaming; use chunked.
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                try:
                    for chunk in r.iter_content(chunk_size=4096):
                        if not chunk:
                            continue
                        # Write as HTTP chunk: hex_len\r\n + data + \r\n
                        self.wfile.write(f"{len(chunk):X}\r\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\r\n")
                        try:
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError):
                            break
                    # Terminating chunk
                    self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    pass
            else:
                # Non-stream: read full body and forward.
                body = r.read() if hasattr(r, "read") else (r.content if hasattr(r, "content") else b"")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError):
                    pass
        finally:
            try:
                if hasattr(r, "close"):
                    r.close()
            except Exception:
                pass


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    """Threaded HTTP server. Daemon threads so shutdown is fast."""
    daemon_threads = True
    allow_reuse_address = True


# ============================================================================
# MAIN
# ============================================================================


def run_relay_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    token: str = "",
    encryption_key: str = "",
    upstream_timeout: int = 120,
    upstream_ttfb: int = 15,
    require_residential_ip: bool = True,
    debug: bool = False,
) -> None:
    """Start the relay server (blocking).

    Args:
        host: Bind address. Use "127.0.0.1" for Cloudflare Tunnel (recommended);
              use "0.0.0.0" only if behind a reverse proxy or firewall.
        port: Bind port.
        token: HMAC shared secret (≥ 32 chars). Must match the client.
        encryption_key: Passphrase for API-key encryption (≥ 32 chars).
        upstream_timeout: Total upstream timeout (seconds).
        upstream_ttfb: Upstream TTFB timeout (seconds).
        require_residential_ip: If True, refuse to start if outbound IP is
                                 a known data-center ASN.
        debug: Verbose logging.
    """
    if not token or len(token) < 32:
        raise ValidationError(
            "--token must be at least 32 characters. Generate one with: "
            "python -c \"import secrets; print(secrets.token_urlsafe(32))\""
        )
    if not encryption_key or len(encryption_key) < 32:
        raise ValidationError(
            "--encryption-key must be at least 32 characters. Generate one with: "
            "python -c \"import secrets; print(secrets.token_urlsafe(32))\""
        )

    _RelayHandler._TOKEN = token
    _RelayHandler._ENC_KEY = encryption_key
    _RelayHandler._UPSTREAM_TIMEOUT = upstream_timeout
    _RelayHandler._UPSTREAM_TTFB = upstream_ttfb
    _RelayHandler._DEBUG = debug
    _RelayHandler._REQUIRE_RESIDENTIAL = require_residential_ip

    # Residential-IP enforcement (best-effort).
    if require_residential_ip:
        ip, asn, is_dc = _check_outbound_ip()
        if is_dc:
            raise RuntimeError(
                f"Outbound IP {ip} is on a known data-center ASN ({asn}). "
                f"The relay's whole purpose is to use a residential IP — "
                f"refusing to start. Run this server on your Home PC, not on "
                f"a cloud VM. To override, pass --no-require-residential-ip."
            )
        log_message(
            f"relay: outbound IP {ip} (ASN {asn or 'unknown'}) — residential check passed.",
            always_print=True,
        )

    log_message(
        f"relay: starting on http://{host}:{port} "
        f"(curl_cffi={'yes' if _curl_cffi_available() else 'no'}, "
        f"upstream_timeout={upstream_timeout}s, ttfb={upstream_ttfb}s)",
        always_print=True,
    )
    log_message(
        f"relay: expose via Cloudflare Tunnel:\n"
        f"  cloudflared tunnel --url http://{host}:{port}",
        always_print=True,
    )

    server = _ThreadingHTTPServer((host, port), _RelayHandler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log_message("\nrelay: shutting down (KeyboardInterrupt).", always_print=True)
    finally:
        server.server_close()


def _main() -> None:
    """CLI entry point. Run with: python -m utils.endpoints.agent_router_relay_server"""
    p = argparse.ArgumentParser(
        prog="agent_router_relay_server",
        description="AgentRouter relay server (Home PC side).",
    )
    p.add_argument("--host", default=os.environ.get("AGENTROUTER_RELAY_BIND_HOST", "127.0.0.1"),
                   help="Bind address (default: 127.0.0.1; use 0.0.0.0 only behind a firewall)")
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("AGENTROUTER_RELAY_BIND_PORT", "8765")),
                   help="Bind port (default: 8765)")
    p.add_argument("--token", default=os.environ.get("AGENTROUTER_RELAY_TOKEN", ""),
                   help="HMAC shared secret (>=32 chars). Or set AGENTROUTER_RELAY_TOKEN env var.")
    p.add_argument("--encryption-key", default=os.environ.get("AGENTROUTER_RELAY_ENCRYPTION_KEY", ""),
                   help="API-key encryption passphrase (>=32 chars). Or set AGENTROUTER_RELAY_ENCRYPTION_KEY env var.")
    p.add_argument("--upstream-timeout", type=int, default=120,
                   help="Total upstream timeout (seconds, default: 120)")
    p.add_argument("--upstream-ttfb", type=int, default=15,
                   help="Upstream TTFB timeout (seconds, default: 15)")
    p.add_argument("--no-require-residential-ip", action="store_true",
                   help="Skip the residential-IP enforcement check.")
    p.add_argument("--debug", action="store_true",
                   help="Verbose logging.")
    args = p.parse_args()

    try:
        run_relay_server(
            host=args.host,
            port=args.port,
            token=args.token,
            encryption_key=args.encryption_key,
            upstream_timeout=args.upstream_timeout,
            upstream_ttfb=args.upstream_ttfb,
            require_residential_ip=not args.no_require_residential_ip,
            debug=args.debug,
        )
    except (ValidationError, RuntimeError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    _main()
