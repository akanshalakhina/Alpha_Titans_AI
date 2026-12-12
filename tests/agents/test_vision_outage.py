"""
A vision provider that is down stays down for the rest of a run.

Seen on a real production: Gemini answered 503 "high demand" for the whole
run, and every vision step - Vision, five shot checks, the Thumbnail, the
Visual Reviewer - waited out its own retries before falling back. The
Editing Director alone spent over ten minutes learning the same thing five
times. LLMClient now remembers, for AT_VISION_COOLDOWN_S, that vision is
down, and later vision calls fall straight back. Text calls never do.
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
def client(monkeypatch):
    monkeypatch.setenv("AT_LLM_API_KEY", "test-key")
    calls = []

    def fake_http(self, prompt, max_tokens, images, alt, effort, json_mode):
        calls.append(bool(images))
        if images and fake_http.vision_error:
            raise fake_http.vision_error
        return L.LLMReply(text='{"ok": true}', tokens_in=10, tokens_out=5)
    fake_http.vision_error = _http_error(503, "Service Unavailable")
    monkeypatch.setattr(L.LLMClient, "_http", fake_http)
    c = L.LLMClient()
    c.calls, c.fake = calls, fake_http
    return c


def test_after_one_refusal_later_vision_calls_skip_the_wait(client):
    first = client.complete("look", 100, images=["img"], retries=0)
    assert first.error and "503" in first.error
    assert client.calls == [True]

    again = client.complete("look again", 100, images=["img"], retries=0)
    assert again.error.startswith("vision skipped")
    assert "503" in again.error
    assert client.calls == [True], "the provider was asked again"


def test_text_calls_are_never_skipped(client):
    client.complete("look", 100, images=["img"], retries=0)
    text = client.complete("write", 100, retries=0)
    assert text.ok and client.calls == [True, False]


def test_after_the_cooldown_one_call_tries_again(client, monkeypatch):
    client.complete("look", 100, images=["img"], retries=0)
    monkeypatch.setenv("AT_VISION_COOLDOWN_S", "0")
    client.fake.vision_error = None                 # the provider is back
    back = client.complete("look", 100, images=["img"], retries=0)
    assert back.ok and client.calls == [True, True]


def test_a_bad_request_does_not_trip_it(client):
    client.fake.vision_error = _http_error(400, "Bad Request")
    client.complete("look", 100, images=["img"], retries=0, json_mode=False)
    client.fake.vision_error = None
    ok = client.complete("look", 100, images=["img"], retries=0)
    assert ok.ok, "a malformed request is not an outage"


def test_each_production_starts_with_vision_assumed_up(client):
    client.complete("look", 100, images=["img"], retries=0)
    assert L.LLMClient()._vision_down is None


def test_the_call_after_the_cooldown_is_one_quick_try(client, monkeypatch):
    # On the VM every item of a package came after the cooldown, and each
    # one waited out the full retries again (~2 min) to learn the provider
    # was still down. The probe is a single attempt.
    monkeypatch.setattr(L, "_retry_after", lambda exc, attempt: 0.0)
    client.complete("look", 100, images=["img"], retries=3)
    assert client.calls == [True] * 4               # the first call retries
    monkeypatch.setenv("AT_VISION_COOLDOWN_S", "0")
    probe = client.complete("look", 100, images=["img"], retries=3)
    assert probe.error and "503" in probe.error
    assert client.calls == [True] * 5, "the probe retried"
    assert client._vision_down is not None, "a failed probe re-trips it"


def test_while_the_probe_is_out_other_vision_calls_still_skip(client,
                                                               monkeypatch):
    client.complete("look", 100, images=["img"], retries=0)
    monkeypatch.setenv("AT_VISION_COOLDOWN_S", "0")
    skip, probe = client._vision_skip()
    assert skip is None and probe
    other, other_probe = client._vision_skip()
    assert other and other.startswith("vision skipped") and not other_probe
    client._vision_observe(L.LLMReply(text='{"ok": true}'), probe=True)
    assert client._vision_down is None and not client._vision_probing
