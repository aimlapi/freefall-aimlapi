"""AI/ML API: one key for many models through an OpenAI-compatible API, e.g.
aimlapi:openai/gpt-6-luna or aimlapi:anthropic/claude-haiku-5.5.

Any id from https://api.aimlapi.com/v1/models with type
`openai/chat-completions` works; the planner needs one that reads images.

The key is sent only to https://api.aimlapi.com. A [base_urls] aimlapi (or
FREEFALL_AIMLAPI_BASE_URL) override that points elsewhere fails before any
request, so the key and the screen never reach another host.
"""

from __future__ import annotations

from urllib.parse import urlsplit

from .base import ProviderError
from .openai_compatible import OpenAICompatibleProvider

BASE_URL = "https://api.aimlapi.com/v1"
KEY_HOST = "api.aimlapi.com"


def is_aimlapi_host(url: str) -> bool:
    """True only for https on exactly api.aimlapi.com (default port)."""
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        return False
    return parts.scheme == "https" and (parts.hostname or "") == KEY_HOST and port in (None, 443)


class AimlapiProvider(OpenAICompatibleProvider):
    vendor = "aimlapi"

    def headers(self) -> dict[str, str]:
        if not self._key:
            raise ProviderError("no AI/ML API key (set AIML_API_KEY or AIMLAPI_API_KEY)")
        if not is_aimlapi_host(self.base_url):
            # Never hand the key to a host that is not AI/ML API.
            raise ProviderError(
                f"the AI/ML API key is sent only to {BASE_URL}, not {self.base_url} "
                "(use openai-compatible:<model> for another server)"
            )
        return super().headers()


def create(model: str, config) -> AimlapiProvider:
    return AimlapiProvider(model, config.api_key("aimlapi"), config.base_url("aimlapi") or BASE_URL)
