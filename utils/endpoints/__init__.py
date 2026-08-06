from .agent_router import (
    call_agent_router_endpoint,
    describe_routing as describe_agent_router_routing,
    fetch_agent_router_models,
    is_agent_router_reasoning_model,
    parse_agent_router_numbered_list,
    reset_agent_router_session,
    validate_agent_router_credentials,
)
from .agent_router_relay import (
    call_via_relay as call_agent_router_via_relay,
    check_relay_health,
    decrypt_api_key as relay_decrypt_api_key,
    describe_relay_config,
    encrypt_api_key as relay_encrypt_api_key,
    is_relay_enabled,
    reset_relay_session,
    validate_credentials_via_relay,
    verify_request_signature as relay_verify_request_signature,
)
from .anthropic import call_anthropic_endpoint
from .deepseek import call_deepseek_endpoint
from .google import call_gemini_endpoint
from .mimo import call_mimo_endpoint
from .moonshot import call_moonshot_endpoint
from .notion import (
    call_notion_endpoint,
    describe_notion_routing,
    fetch_notion_models,
    get_notion_codename,
    is_notion_reasoning_model,
    is_supported_notion_model,
    reset_notion_session,
    validate_notion_credentials,
)
from .openai import call_openai_endpoint
from .openai_compatible import call_openai_compatible_endpoint
from .openrouter import call_openrouter_endpoint, openrouter_is_reasoning_model
from .spacexai import call_xai_endpoint
from .zai import call_zai_endpoint

__all__ = [
    # Existing providers
    "call_gemini_endpoint",
    "call_openai_endpoint",
    "call_anthropic_endpoint",
    "call_xai_endpoint",
    "call_deepseek_endpoint",
    "call_mimo_endpoint",
    "call_moonshot_endpoint",
    "call_openrouter_endpoint",
    "call_openai_compatible_endpoint",
    "call_zai_endpoint",
    "openrouter_is_reasoning_model",
    # AgentRouter
    "call_agent_router_endpoint",
    "fetch_agent_router_models",
    "is_agent_router_reasoning_model",
    "parse_agent_router_numbered_list",
    "reset_agent_router_session",
    "validate_agent_router_credentials",
    "describe_agent_router_routing",
    # AgentRouter Relay (Colab → Cloudflare Tunnel → Home PC → agentrouter.org)
    "call_agent_router_via_relay",
    "check_relay_health",
    "describe_relay_config",
    "is_relay_enabled",
    "relay_decrypt_api_key",
    "relay_encrypt_api_key",
    "relay_verify_request_signature",
    "reset_relay_session",
    "validate_credentials_via_relay",
    # Notion AI
    "call_notion_endpoint",
    "fetch_notion_models",
    "is_notion_reasoning_model",
    "is_supported_notion_model",
    "get_notion_codename",
    "reset_notion_session",
    "validate_notion_credentials",
    "describe_notion_routing",
]
