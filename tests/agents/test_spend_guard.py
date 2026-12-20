"""AT_ZERO_SPEND=1 must stop every externally billed call before it is sent."""
import io
import json
import urllib.request

import pytest

import vision
from agents.tools import search_tools, spend_guard
from agents.tools.llm_tools import LLMClient


@pytest.fixture
def no_network(monkeypatch):
    """Block at the socket layer, so the real urlopen (and the guard) stay in place."""
    import http.client
    sent = []

    def refuse(self, *a, **k):
        sent.append(self.host)
        raise AssertionError(f"network call attempted: {self.host}")

    monkeypatch.setattr(http.client.HTTPConnection, "connect", refuse)
    monkeypatch.setattr(http.client.HTTPSConnection, "connect", refuse)
    return sent


@pytest.fixture
def paid_keys(monkeypatch):
    for k, v in {"AT_LLM_PROVIDER": "openai", "AT_LLM_API_KEY": "fake",
                 "AT_LLM_BASE_URL": "https://api.groq.com/openai",
                 "AT_LLM_MODEL": "openai/gpt-oss-20b",
                 "AT_VISION_PROVIDER": "openai", "AT_VISION_API_KEY": "fake",
                 "AT_VISION_BASE_URL": "https://generativelanguage.googleapis.com",
                 "ANTHROPIC_API_KEY": "fake", "AT_FALLBACK_API_KEY": "fake",
                 "AT_PREFER_CLAUDE": "on"}.items():
        monkeypatch.setenv(k, v)


def test_off_by_default(monkeypatch):
    monkeypatch.delenv("AT_ZERO_SPEND", raising=False)
    spend_guard.check("https://api.anthropic.com/v1/messages", "model")


@pytest.mark.parametrize("url", ["https://api.anthropic.com/v1/messages",
                                 "https://api.groq.com/openai/v1/chat",
                                 "https://generativelanguage.googleapis.com/x"])
def test_remote_hosts_blocked(monkeypatch, url):
    monkeypatch.setenv("AT_ZERO_SPEND", "1")
    with pytest.raises(spend_guard.ZeroSpendBlocked) as e:
        spend_guard.check(url, "model")
    assert isinstance(e.value, OSError)       # call sites already handle it


@pytest.mark.parametrize("url", ["http://localhost:11434/v1/chat/completions",
                                 "http://127.0.0.1:8080/v1", "http://[::1]:1/x",
                                 "http://ollama.localhost/v1"])
def test_local_models_allowed(monkeypatch, url):
    monkeypatch.setenv("AT_ZERO_SPEND", "1")
    spend_guard.check(url, "model")


def test_llm_and_claude_fallback_never_reach_the_network(
        monkeypatch, paid_keys, no_network):
    monkeypatch.setenv("AT_ZERO_SPEND", "1")
    llm = LLMClient()
    for prefer in (None, "claude"):
        reply = llm.complete("hi", prefer=prefer)
        assert not reply.ok and "AT_ZERO_SPEND" in reply.error
        reply = llm.complete("look", images=["AAAA"], prefer=prefer)
        assert not reply.ok
    assert no_network == []


def test_local_open_model_still_answers(monkeypatch):
    monkeypatch.setenv("AT_ZERO_SPEND", "1")
    for k, v in {"AT_LLM_PROVIDER": "openai", "AT_LLM_API_KEY": "local",
                 "AT_LLM_BASE_URL": "http://localhost:11434",
                 "AT_LLM_MODEL": "qwen3:8b"}.items():
        monkeypatch.setenv(k, v)
    for k in ("ANTHROPIC_API_KEY", "AT_FALLBACK_API_KEY", "AT_LLM_FALLBACK_MODELS"):
        monkeypatch.delenv(k, raising=False)
    seen = []

    class Resp(io.BytesIO):
        def __enter__(self): return self
        def __exit__(self, *a): return False

    def fake(req, *a, **k):
        seen.append(req.full_url)
        return Resp(json.dumps({"choices": [{"message": {"content": "{\"ok\":1}"}}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake)
    reply = LLMClient().complete("hi")
    assert reply.ok and seen == ["http://localhost:11434/v1/chat/completions"]


def test_legacy_vision_and_search_blocked(monkeypatch, paid_keys, no_network):
    monkeypatch.setenv("AT_ZERO_SPEND", "1")
    with pytest.raises(spend_guard.ZeroSpendBlocked):
        vision._post("/v1/chat/completions", {})
    with pytest.raises(spend_guard.ZeroSpendBlocked):
        search_tools.SearchClient()._get_json("https://api.search.example/q", {})
    assert no_network == []
