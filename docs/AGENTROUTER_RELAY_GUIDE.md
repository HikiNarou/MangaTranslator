# AgentRouter Relay — Colab / Kaggle Setup Guide

This guide walks you through setting up the **AgentRouter Relay** for
MangaTranslator when running on **Google Colab** or **Kaggle** (data-center
IPs that Aliyun WAF blocks).

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│ Google Colab / Kaggle                                            │
│ (T4 GPU, data-center IP — ASN AS15169 Google)                   │
│                                                                 │
│  MangaTranslator                                                │
│    └─ call_agent_router_endpoint()                              │
│         └─ agent_router_relay.call_via_relay()  ◄── transparent │
│              │                                                  │
│              │  1. Encrypt API key (AES-256-CTR + HMAC)         │
│              │  2. Sign request (HMAC-SHA256 + nonce + ts)      │
│              │  3. POST to relay URL                            │
│              ▼                                                  │
└─────────────────┬───────────────────────────────────────────────┘
                  │
                  │ HTTPS (terminated at Cloudflare edge)
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│ Cloudflare Tunnel (trycloudflare.com)                           │
│                                                                 │
│  Quick tunnel — no ingress port needed on your home router.     │
│  URL like: https://random-words-1234.trycloudflare.com          │
└─────────────────┬───────────────────────────────────────────────┘
                  │
                  │ HTTP/1.1 to localhost:8765
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│ Home PC Relay Server (this Python module)                       │
│ (residential IP — your ISP's ASN)                               │
│                                                                 │
│  python -m utils.endpoints.agent_router_relay_server ...        │
│    1. Verify HMAC signature (±60s window, nonce cache)          │
│    2. Decrypt API key                                           │
│    3. Build Claude-Code wire-image headers                      │
│       (reuses utils/endpoints/agent_router.py 10-layer bypass)  │
│    4. Forward to https://agentrouter.org/v1/...                 │
│       Optional: curl_cffi for Chrome-131 TLS impersonation      │
│    5. Stream response back to Colab                             │
└─────────────────┬───────────────────────────────────────────────┘
                  │
                  │ HTTPS (your residential IP is the source)
                  │
┌─────────────────▼───────────────────────────────────────────────┐
│ agentrouter.org (Aliyun WAF + client whitelist)                 │
│                                                                 │
│  ✓ Residential IP → WAF accepts                                 │
│  ✓ Claude-Code wire image → client whitelist accepts            │
│  ✗ Direct Colab IP → WAF blocks (HTTP 401 unauthorized_client)  │
└─────────────────────────────────────────────────────────────────┘
```

## Why this works

Aliyun WAF (in front of agentrouter.org) blocks all requests from
data-center ASNs. Google Colab runs on AS15169 (Google Cloud), so direct
requests from Colab get 401'd.

The relay routes the request through your **Home PC's residential IP**,
which Aliyun WAF accepts. The Colab client never sees the API key in
plaintext on the public internet — even Cloudflare (which terminates TLS
at their edge) only sees encrypted blobs.

## Setup — Home PC side (run once)

### 1. Install MangaTranslator

```bash
git clone https://github.com/meangrinch/MangaTranslator.git
cd MangaTranslator
pip install -r requirements.txt

# Optional but strongly recommended — TLS fingerprint impersonation:
pip install curl_cffi
# Makes the TLS ClientHello look like Chrome 131, defeating JA3/JA4
# fingerprinting by Aliyun WAF.
```

### 2. Generate secrets

```bash
# HMAC shared secret (≥ 32 chars)
python -c "import secrets; print(secrets.token_urlsafe(32))"
# Example output: aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU1vW3xY5zA7

# Encryption passphrase (≥ 32 chars)
python -c "import secrets; print(secrets.token_urlsafe(32))"
# Example output: Z9yX7wV5uT3sR1qP9oN7mL5kJ3iH1gF9eD7cB5a
```

Save both — you'll need them on both sides.

### 3. Start the relay server

```bash
python -m utils.endpoints.agent_router_relay_server \
    --host 127.0.0.1 \
    --port 8765 \
    --token "aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU1vW3xY5zA7" \
    --encryption-key "Z9yX7wV5uT3sR1qP9oN7mL5kJ3iH1gF9eD7cB5a" \
    --debug
```

You should see:
```
relay: outbound IP 1.2.3.4 (ASN AS7922 Comcast) — residential check passed.
relay: starting on http://127.0.0.1:8765 (curl_cffi=yes, upstream_timeout=120s, ttfb=15s)
relay: expose via Cloudflare Tunnel:
  cloudflared tunnel --url http://127.0.0.1:8765
```

If you see `refuses to start: data-center ASN detected`, you're running
this on a cloud VM. Run it on your actual home PC instead, or pass
`--no-require-residential-ip` to override (not recommended — defeats the
purpose).

### 4. Expose via Cloudflare Tunnel

Install `cloudflared` (one-time):

```bash
# Linux/macOS:
brew install cloudflared   # macOS
# or download from https://github.com/cloudflare/cloudflared/releases

# Windows:
choco install cloudflared
```

Start a quick tunnel:

```bash
cloudflared tunnel --url http://127.0.0.1:8765
```

Cloudflare prints a URL like:
```
https://random-words-1234.trycloudflare.com
```

Copy this URL — you'll set it as `AGENTROUTER_RELAY_URL` in Colab.

> **Quick tunnels** are free, ephemeral (URL changes on restart), and
> perfect for Colab sessions. For a stable URL, set up a named tunnel
> with `cloudflared tunnel create` (requires a Cloudflare account).

### 5. Keep both running

The relay server and `cloudflared` must keep running while you use
MangaTranslator in Colab. Run them in separate terminals (or as a
service / `tmux` sessions).

## Setup — Colab side (per notebook)

In your Colab notebook, before running MangaTranslator:

```python
import os

# Your AgentRouter API key
os.environ["AGENTROUTER_API_KEY"] = "sk-..."  # from https://agentrouter.org/console/token

# Relay config (from the Home PC setup above)
os.environ["AGENTROUTER_RELAY_URL"] = "https://random-words-1234.trycloudflare.com"
os.environ["AGENTROUTER_RELAY_TOKEN"] = "aB3dE5fG7hI9jK1lM3nO5pQ7rS9tU1vW3xY5zA7"
os.environ["AGENTROUTER_RELAY_ENCRYPTION_KEY"] = "Z9yX7wV5uT3sR1qP9oN7mL5kJ3iH1gF9eD7cB5a"

# Optional: verbose logging
# os.environ["AGENTROUTER_RELAY_DEBUG"] = "1"
```

Then use MangaTranslator normally — the AgentRouter provider will
automatically route through your relay. No code changes needed.

## Verification

Quick health check in Colab:

```python
from utils.endpoints.agent_router_relay import check_relay_health, is_relay_enabled

print("Relay enabled:", is_relay_enabled())
ok, msg = check_relay_health()
print("Relay health:", ok, msg)
```

Expected output:
```
Relay enabled: True
Relay health: True relay healthy: {'status': 'ok', 'server': 'MangaTranslatorRelay/1.0', ...}
```

## T4 GPU Compatibility

The relay setup also enables **T4 GPU compatibility patches** in
MangaTranslator automatically:

| Component | Default | T4 / Turing (sm_7x) |
|-----------|---------|---------------------|
| `dtype` (CUDA) | bfloat16 if supported, else float16 | **float16** (bf16 emulated on T4, ~2-4× slower) |
| Attention impl chain | `flash_attention_2` → `sdpa` → `eager` | **`sdpa` → `eager`** (flash-attn requires sm_80+) |
| GGUF quants | All standard K-quants | All standard K-quants (Q3_K_M, Q4_K_M, Q5_K_M, Q6_K, Q8_0, F16) |

Detection is automatic — `core/device.is_t4_gpu()` checks
`torch.cuda.get_device_capability() == (7, 5)` AND
`"t4" in torch.cuda.get_device_name().lower()`.

To verify in Colab:

```python
from core.t4_compat import describe_t4_compat
print(describe_t4_compat())
```

Expected on Colab T4:
```python
{
    'is_t4': True,
    'is_turing': True,
    'compute_capability': '7.5',
    'dtype': 'float16',
    'attention_impls': ['sdpa', 'eager'],
    'notes': 'T4 detected — forcing fp16 (bf16 is emulated on Turing, ~2-4× slower). Skipping flash_attention_2 (requires sm_80+).',
}
```

## Security Model

The relay implements a 10-layer bypass architecture:

| Layer | What it does | Where |
|-------|--------------|-------|
| 1. HMAC-SHA256 auth | Signs every request with shared secret | Client + Server |
| 2. Nonce replay protection | LRU cache (10k entries, ±60s window) | Server |
| 3. End-to-end API-key encryption | PBKDF2-HMAC-SHA256 + AES-256-CTR-like + HMAC tag | Client + Server |
| 4. TLS fingerprint impersonation | Chrome-131 JA3/JA4 via `curl_cffi` (optional) | Server |
| 5. Header ordering | Claude-Code wire image (existing 10-layer bypass) | Server |
| 6. Residential IP enforcement | Refuses to start on data-center ASN (optional) | Server |
| 7. Per-request connection isolation | Fresh `requests.Session` per request (R-08) | Server |
| 8. SSE byte-passthrough | No buffering; relay forwards chunks as they arrive | Server |
| 9. Auto path switching | OpenAI path → Anthropic path on `unauthorized_client_error` | Client |
| 10. Transparent fallback | If relay URL unset, direct path is used unchanged | Client |

### Threat model

- **Cloudflare (MITM at tunnel edge)** — sees only encrypted blobs and
  HMAC signatures. Cannot recover the AgentRouter API key.
- **Random attacker who finds the tunnel URL** — cannot use the relay
  without the HMAC shared secret. Nonce cache prevents replay.
- **ISP-level surveillance on Home PC outbound** — the API key travels
  in plaintext from Home PC to agentrouter.org over HTTPS (standard
  TLS). The ISP can see the destination (`agentrouter.org`) but not the
  payload. This is the same exposure as any direct usage from a Home PC.
- **Aliyun WAF** — sees the request coming from your residential IP with
  a Chrome-like TLS fingerprint and Claude-Code wire image. Accepts.

## Troubleshooting

### "Relay is unreachable" in Colab

1. Verify the relay server is running on your Home PC (`python -m ...`).
2. Verify `cloudflared` is running and printing the tunnel URL.
3. Verify `AGENTROUTER_RELAY_URL` matches the `cloudflared` URL exactly.
4. Quick tunnels can take 10-20s to register — retry after a minute.

### "HTTP 591: relay_auth_error"

- The `--token` on the server doesn't match `AGENTROUTER_RELAY_TOKEN` in
  Colab. Re-copy the token from step 2.
- Clock skew > 60s between Colab and Home PC. Sync time on both.

### "HTTP 592: relay_decryption_error"

- The `--encryption-key` on the server doesn't match
  `AGENTROUTER_RELAY_ENCRYPTION_KEY` in Colab. Re-copy.

### "refuses to start: data-center ASN detected"

You're running the relay server on a cloud VM (AWS/GCP/Azure/etc).
Either:
- Run it on your actual home PC (recommended), OR
- Pass `--no-require-residential-ip` (but then Aliyun WAF will likely
  block the request — defeating the purpose of the relay).

### Still getting `unauthorized_client_error` from agentrouter.org

The relay is working but agentrouter.org is still rejecting the request.
Likely causes:
1. Your Home PC IP is also on a data-center ASN (some ISPs assign
   data-center IPs to residential customers). Check with
   `curl https://ipinfo.io/json` — if the `org` field says AWS/GCP/Azure,
   you need a different network.
2. The API key is invalid. Verify at
   https://agentrouter.org/console/token.
3. The model name is wrong. Use `auto` or one of the curated models in
   `agent_router._DEFAULT_MODELS`.

### curl_cffi not available

Install it on the Home PC:
```bash
pip install curl_cffi
```
Then restart the relay server. The startup log will show
`curl_cffi=yes` instead of `curl_cffi=no`. Without curl_cffi, the relay
falls back to plain `requests` — works in most cases but is more
detectable by advanced WAF fingerprinting.

## CLI reference

### Relay server

```
python -m utils.endpoints.agent_router_relay_server \
    --host 127.0.0.1 \
    --port 8765 \
    --token <secret> \
    --encryption-key <passphrase> \
    [--upstream-timeout 120] \
    [--upstream-ttfb 15] \
    [--no-require-residential-ip] \
    [--debug]
```

All args also accept env vars (`AGENTROUTER_RELAY_TOKEN`,
`AGENTROUTER_RELAY_ENCRYPTION_KEY`, etc.).

### Relay client (Colab)

No CLI — just set env vars and use MangaTranslator normally. The
relevant env vars:

| Variable | Required | Description |
|----------|----------|-------------|
| `AGENTROUTER_API_KEY` | Yes | Your `sk-...` API key from agentrouter.org. |
| `AGENTROUTER_RELAY_URL` | Yes | Cloudflare Tunnel URL pointing at your Home PC. |
| `AGENTROUTER_RELAY_TOKEN` | Yes | HMAC shared secret (matches `--token`). |
| `AGENTROUTER_RELAY_ENCRYPTION_KEY` | Yes | API-key encryption passphrase (matches `--encryption-key`). |
| `AGENTROUTER_RELAY_TIMEOUT` | No | Total request timeout (default: 120s). |
| `AGENTROUTER_RELAY_TTFB_TIMEOUT` | No | TTFB timeout (default: 15s). |
| `AGENTROUTER_RELAY_DEBUG` | No | `1` for verbose JSON dump. |
| `AGENTROUTER_BYPASS_MODE` | No | `auto` (default) / `openai` / `anthropic`. |
| `AGENTROUTER_URL` | No | Override origin (e.g. mirror). Default: `https://agentrouter.org`. |

## Files

| File | Purpose |
|------|---------|
| `utils/endpoints/agent_router_relay.py` | Client-side relay (runs on Colab). |
| `utils/endpoints/agent_router_relay_server.py` | Server-side relay (runs on Home PC). |
| `utils/endpoints/agent_router.py` | Existing 10-layer WAF bypass — reused by the server. |
| `core/t4_compat.py` | T4 GPU compatibility helpers. |
| `core/device.py` | Patched with T4-aware dtype selection. |
| `core/ml/model_manager.py` | Patched with T4-safe attention impl chain. |
| `core/config.py` | Adds 3 relay config fields + env fallbacks. |
| `tests/test_agent_router_relay.py` | 50+ tests for the relay (crypto, auth, SSE, end-to-end). |
| `tests/test_t4_compat.py` | 27 tests for T4 detection & dtype selection. |

## Compliance

Implements all anti-bug rules from
`CHANGES_AGENTROUTER_NOTION.md` (R-01..R-08, P-01..P-12). The relay
only adds a transport layer — the parser contract is unchanged.
