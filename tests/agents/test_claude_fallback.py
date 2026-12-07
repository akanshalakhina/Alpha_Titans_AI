"""
Claude answers when the configured provider cannot.

Groq and Gemini fail in ordinary ways - a spent daily quota, a 503 for
"high demand", a vision provider down for the whole run. Before, every one
of those sent the agent straight to its deterministic path. With a Claude
key set, the same prompt (images included) is asked of Claude once first,
and the reply says so in `meta["fallback_from"]`.
"""
import io
import urllib.error

import pytest

from agents.tools import llm_tools as L


def _http_error(code, msg):
    body = io.BytesIO(('{"error": {"code": %d, "message": "%s"}}'
                       % (code, msg)).encode())
    return urllib.error.HTTPError("https://example.test", code, msg, {},
                                  body)


@pytest.fixture
def net(monkeypatch):
    """A fake network: the primary fails as told, Claude answers."""
    monkeypatch.setenv("AT_LLM_API_KEY", "groq-key")
    monkeypatch.setenv("AT_LLM_PROVIDER", "openai")
    monkeypatch.setenv("AT_LLM_MODEL", "openai/gpt-oss-20b")
    monkeypatch.setenv("AT_FALLBACK_API_KEY", "claude-key")
    monkeypatch.setenv("AT_LLM_RETRIES", "0")
    calls = []

    def fake_http(self, prompt, max_tokens, images, alt, effort, json_mode,
                  profile=None):
        who = profile["model"] if profile else "primary"
        calls.append((who, bool(images)))
        if profile is None and fake_http.primary_error:
            raise fake_http.primary_error
        return L.LLMReply(text='{"ok": true}', tokens_in=10, tokens_out=5,
                          meta={"provider": "anthropic" if profile
                                else "openai"})
    fake_http.primary_error = None
    monkeypatch.setattr(L.LLMClient, "_http", fake_http)
    c = L.LLMClient()
    c.calls, c.fake = calls, fake_http
    return c


def test_a_working_provider_never_calls_claude(net):
    r = net.complete("write", 100)
    assert r.ok and net.calls == [("primary", False)]
    assert "fallback_from" not in r.meta


def test_a_failed_text_call_is_answered_by_claude(net):
    net.fake.primary_error = _http_error(500, "boom")
    r = net.complete("write", 100)
    assert r.ok
    assert net.calls == [("primary", False), (L.FALLBACK_MODEL, False)]
    assert "500" in r.meta["fallback_from"]


def test_images_reach_claude_too(net):
    net.fake.primary_error = _http_error(503, "Service Unavailable")
    r = net.complete("look", 100, images=["img"])
    assert r.ok and net.calls[-1] == (L.FALLBACK_MODEL, True)


def test_vision_down_for_the_run_goes_straight_to_claude(net):
    net.fake.primary_error = _http_error(503, "Service Unavailable")
    net.complete("look", 100, images=["img"])
    net.calls.clear()
    r = net.complete("look again", 100, images=["img"])
    assert r.ok and net.calls == [(L.FALLBACK_MODEL, True)], \
        "the provider known to be down was asked again"
    assert r.meta["fallback_from"].startswith("vision skipped")


def test_claude_failing_too_leaves_an_error_for_the_deterministic_path(
        net, monkeypatch):
    net.fake.primary_error = _http_error(500, "boom")
    real = L.LLMClient._http

    def both_down(self, *a, profile=None, **k):
        if profile is not None:
            raise _http_error(529, "overloaded")
        return real(self, *a, **k)
    monkeypatch.setattr(L.LLMClient, "_http", both_down)
    r = net.complete("write", 100)
    assert not r.ok and "Claude fallback" in r.error


def test_no_key_means_no_fallback(net, monkeypatch):
    monkeypatch.delenv("AT_FALLBACK_API_KEY")
    net.fake.primary_error = _http_error(500, "boom")
    r = net.complete("write", 100)
    assert not r.ok and net.calls == [("primary", False)]


def test_it_can_be_switched_off(net, monkeypatch):
    monkeypatch.setenv("AT_FALLBACK", "0")
    net.fake.primary_error = _http_error(500, "boom")
    assert not net.complete("write", 100).ok


def test_claude_alone_is_enough_to_reason(net, monkeypatch):
    monkeypatch.delenv("AT_LLM_API_KEY")
    c = L.LLMClient()
    assert c.available() and c.describe()["model"] == L.FALLBACK_MODEL
    assert c.complete("write", 100).ok


def test_the_request_claude_gets(monkeypatch):
    """Thinking is always on and spends the output budget, so a small cap
    is raised; effort is low; images go as Anthropic image blocks."""
    monkeypatch.setenv("AT_LLM_API_KEY", "groq-key")
    monkeypatch.setenv("AT_LLM_PROVIDER", "openai")
    sent = {}

    class _Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return (b'{"content": [{"type": "thinking", "thinking": ""},'
                    b'{"type": "text", "text": "{}"}],'
                    b'"usage": {"input_tokens": 1000000, "output_tokens": 0},'
                    b'"stop_reason": "end_turn"}')

    def fake_open(req, timeout):
        import json
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        sent["key"] = req.headers.get("X-api-key")
        return _Resp()
    monkeypatch.setattr(L.urllib.request, "urlopen", fake_open)
    fb = {"key": "claude-key", "provider": "anthropic",
          "model": "claude-opus-5-5", "base_url": "https://api.anthropic.com"}
    r = L.LLMClient()._http("p", 700, ["IMG"], profile=fb)
    b = sent["body"]
    assert sent["url"].endswith("/v1/messages") and sent["key"] == "claude-key"
    assert b["model"] == "claude-opus-5-5"
    assert b["max_tokens"] == L.FALLBACK_MIN_TOKENS
    assert b["output_config"] == {"effort": "low"}
    assert b["messages"][0]["content"][0]["type"] == "image"
    assert r.text == "{}" and r.usd == 4.0            # $4 per M input
