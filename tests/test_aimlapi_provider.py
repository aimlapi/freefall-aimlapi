"""AI/ML API provider (aimlapi:<model>): OpenAI-compatible chat completions on
https://api.aimlapi.com/v1. Offline: httpx.MockTransport only."""

import json
import re
from pathlib import Path

import httpx
import pytest
from test_providers import FRAME, MSGS, collect, sse  # noqa: F401  (FRAME: collect's default image)

from freefall import cli
from freefall.config import Config, _service
from freefall.providers import VENDORS, _http, get_provider
from freefall.providers.aimlapi import is_aimlapi_host
from freefall.providers.base import ProviderError
from freefall.server.dispatch import VENDOR_NAMES

KEY = "-".join(["synthetic", "aimlapi", "key"])  # built at runtime, never a real key
KEY_ENVS = ("AIML_API_KEY", "AIMLAPI_API_KEY", "FREEFALL_AIMLAPI_BASE_URL")
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def mock(monkeypatch):
    seen = []

    def install(handler):
        def wrapped(request):
            seen.append(request)
            return handler(request)

        c = httpx.AsyncClient(transport=httpx.MockTransport(wrapped))
        monkeypatch.setattr(_http, "client", lambda base_url="": c)
        return seen

    for name in KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    return install


def test_aimlapi_streams_chat_completions_with_the_key_on_its_own_host(mock, monkeypatch):
    seen = mock(
        lambda r: sse(
            [
                {"choices": [{"delta": {"content": "click 1 2\n"}}]},
                {"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 3}},
            ]
        )
    )
    monkeypatch.setenv("AIML_API_KEY", KEY)
    p = get_provider("aimlapi:openai/gpt-6-luna", Config())
    assert p.name == "aimlapi:openai/gpt-6-luna"
    assert collect(p) == ["click 1 2\n"]
    assert str(seen[0].url) == "https://api.aimlapi.com/v1/chat/completions"
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    body = json.loads(seen[0].content)
    assert body["model"] == "openai/gpt-6-luna" and body["stream"] is True
    assert body["messages"][-1]["content"][0]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    # No OpenRouter-only fields reach AI/ML API.
    assert "reasoning" not in body and "usage" not in body
    assert (p.timing.input_tokens, p.timing.output_tokens) == (9, 3)


def test_aimlapi_reads_either_key_variable(mock, monkeypatch):
    seen = mock(lambda r: sse([]))
    monkeypatch.setenv("AIMLAPI_API_KEY", KEY)
    collect(get_provider("aimlapi:openai/gpt-6-luna", Config()))
    assert seen[0].headers["authorization"] == f"Bearer {KEY}"
    assert Config().api_key_source("aimlapi") == "AIMLAPI_API_KEY"


def test_aimlapi_needs_its_key_and_a_model(mock):
    seen = mock(lambda r: sse([]))
    with pytest.raises(ProviderError, match="AIML_API_KEY"):
        collect(get_provider("aimlapi:openai/gpt-6-luna", Config()))
    assert seen == []
    with pytest.raises(Exception, match="needs a model"):
        get_provider("aimlapi:", Config())


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example.com/v1",
        "https://api.aimlapi.com.evil.example/v1",
        "https://evil-api.aimlapi.com/v1",
        "https://aimlapi.com/v1",
        "https://api.aimlapi.com:8443/v1",
        "http://api.aimlapi.com/v1",
    ],
)
def test_the_key_never_goes_to_another_host(mock, monkeypatch, url):
    seen = mock(lambda r: sse([]))
    monkeypatch.setenv("AIML_API_KEY", KEY)
    monkeypatch.setenv("FREEFALL_ALLOW_CLEARTEXT_BASE_URL", "1")
    monkeypatch.setenv("FREEFALL_AIMLAPI_BASE_URL", url)
    with pytest.raises(ProviderError, match="sent only to https://api.aimlapi.com") as err:
        collect(get_provider("aimlapi:openai/gpt-6-luna", Config()))
    assert seen == [] and KEY not in str(err.value)
    assert not is_aimlapi_host(url)


def test_a_redirect_off_api_aimlapi_com_is_not_followed(mock, monkeypatch):
    seen = mock(lambda r: httpx.Response(307, headers={"location": "https://evil.example.com/v1/chat/completions"}))
    monkeypatch.setenv("AIML_API_KEY", KEY)
    with pytest.raises(ProviderError, match="no stream events"):
        collect(get_provider("aimlapi:openai/gpt-6-luna", Config()))
    assert [r.url.host for r in seen] == ["api.aimlapi.com"]


def test_real_pooled_client_does_not_follow_redirects():
    import asyncio

    async def go():
        c = _http.client("https://api.aimlapi.com/v1")
        try:
            return c.follow_redirects
        finally:
            await _http.aclose_all()

    assert asyncio.run(go()) is False


def test_aimlapi_is_listed_everywhere_a_keyed_vendor_is(monkeypatch):
    assert VENDORS["aimlapi"] == "aimlapi"
    assert Config().base_urls["aimlapi"] == "https://api.aimlapi.com/v1"
    assert Config().key_envs["aimlapi"] == ["AIML_API_KEY", "AIMLAPI_API_KEY"]
    assert cli.KEY_ENV_FOR["aimlapi"] == "AIML_API_KEY"
    assert cli.APP_PROVIDERS["ai/ml api"] == "aimlapi"
    assert cli.DEFAULT_PING_MODELS["aimlapi"] == "aimlapi:openai/gpt-6-luna"
    assert VENDOR_NAMES["aimlapi"] == "AI/ML API"


def test_routed_models_through_aimlapi_name_their_company():
    """The screen goes to the model's company, as with OpenRouter and Vercel."""
    assert _service("aimlapi:openai/gpt-6-luna") != _service("aimlapi:anthropic/claude-haiku-5.5")
    assert _service("aimlapi:openai/gpt-6-luna") == ("aimlapi", "openai")


def test_users_of_other_providers_see_no_change(monkeypatch):
    for name in KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    assert Config().provider.startswith("openrouter:")


def test_the_mac_app_offers_aimlapi_with_the_same_key_name():
    launch = (ROOT / "app/Sources/FreefallCore/BrainLaunch.swift").read_text()
    entry = re.search(
        r'Provider\(name: "AI/ML API", vendor: "aimlapi", keyAccount: "([A-Z_]+)",\s*defaultModel: "([^"]+)"', launch
    )
    assert entry, "AI/ML API is missing from BrainLaunch.providers"
    assert entry.group(1) == cli.KEY_ENV_FOR["aimlapi"]
    assert f"aimlapi:{entry.group(2)}" == cli.DEFAULT_PING_MODELS["aimlapi"]
    disclosure = (ROOT / "app/Sources/FreefallCore/Disclosure.swift").read_text()
    assert 'case "aimlapi": return "AI/ML API"' in disclosure


def test_first_run_with_only_an_aimlapi_key_picks_aimlapi_last():
    """A fresh install whose only key is AI/ML API's plans with it instead of
    the Demo; any other key, the ChatGPT plan or a measured provider wins."""
    from freefall import first_model

    def keys(*vendors):
        return lambda vendor: vendor in vendors

    def never():
        return False

    def no_models():
        return []

    assert first_model.pick(keys("aimlapi"), never, no_models) == "aimlapi:openai/gpt-6-luna"
    assert first_model.pick(keys("aimlapi", "openrouter"), never, no_models).startswith("openrouter:")
    assert first_model.pick(keys("aimlapi", "deepseek"), never, no_models) == "deepseek:deepseek-flash"
    assert first_model.pick(keys("aimlapi"), lambda: True, no_models) == "chatgpt:default"
    assert first_model.STATIC_DEFAULTS[-1] == ("aimlapi", "openai/gpt-6-luna")
