"""The quality agents ask Claude first; the configured provider is the fallback."""

from __future__ import annotations

import pytest

from agents.tools import llm_tools as L
from agents.tools.llm_tools import LLMClient, LLMReply, prefer_for


@pytest.fixture
def calls(monkeypatch):
    """Record which profile each live call went to; no network."""
    seen: list[str] = []
    answers: dict[str, LLMReply] = {}

    def live(self, prompt, max_tokens, images, retries, effort, json_mode,
             profile=None):
        who = "claude" if profile else "primary"
        seen.append(who)
        return answers.get(who, LLMReply(text='{"ok": 1}', usd=0.01))

    monkeypatch.setattr(LLMClient, "_complete_live", live)
    monkeypatch.setattr(L, "api_key", lambda: "primary-key")
    monkeypatch.setattr(L, "claude_fallback", lambda: {
        "key": "k", "provider": "anthropic", "model": "claude-opus-5-5",
        "base_url": "https://api.anthropic.com"})
    monkeypatch.setattr(LLMClient, "_vision_skip", lambda self: (None, False))
    monkeypatch.setattr(LLMClient, "_vision_observe",
                        lambda self, reply, probe=False: None)
    return seen, answers


def test_the_quality_agents_prefer_claude_by_default(monkeypatch):
    monkeypatch.delenv("AT_PREFER_CLAUDE", raising=False)
    for a in ("vision", "visual_review", "editing_director", "story",
              "title", "thumbnail"):
        assert prefer_for(a) == "claude", a
    # 27 Dec: every planning agent asks Claude first; clip_analysis and
    # rendering make no model call that decides the video
    for a in ("music", "animation", "transition", "voiceover", "research"):
        assert prefer_for(a) == "claude", a
    assert prefer_for("rendering") is None


def test_claude_first_agents_think_more_than_the_fallback(monkeypatch):
    from agents.tools import llm_tools as L
    monkeypatch.delenv("AT_PREFERRED_EFFORT", raising=False)
    assert L.preferred_effort() == "medium"
    monkeypatch.setenv("AT_PREFERRED_EFFORT", "high")
    assert L.preferred_effort() == "high"
    monkeypatch.setenv("AT_PREFERRED_EFFORT", "silly")
    assert L.preferred_effort() == "medium"


@pytest.mark.parametrize("setting,agent,want", [
    ("off", "vision", None),
    ("all", "music", "claude"),
    ("title, thumbnail", "thumbnail", "claude"),
    ("title, thumbnail", "vision", None),
])
def test_the_setting_overrides_the_default(monkeypatch, setting, agent, want):
    monkeypatch.setenv("AT_PREFER_CLAUDE", setting)
    assert prefer_for(agent) == want


def test_a_preferring_call_goes_to_claude_only(calls):
    seen, _ = calls
    raw, reply = LLMClient().complete_json("p", prefer="claude")
    assert seen == ["claude"]
    assert raw == {"ok": 1} and reply.meta.get("preferred") == "claude"


def test_when_claude_fails_the_primary_answers_and_both_costs_count(calls):
    seen, answers = calls
    answers["claude"] = LLMReply(text="", error="HTTP 529", usd=0.02)
    raw, reply = LLMClient().complete_json("p", prefer="claude",
                                           images=["aGk="])
    assert seen == ["claude", "primary"]
    assert raw == {"ok": 1}
    assert reply.usd == pytest.approx(0.03)


def test_without_prefer_the_primary_goes_first(calls):
    seen, _ = calls
    LLMClient().complete_json("p")
    assert seen == ["primary"]


def test_with_no_claude_key_prefer_changes_nothing(calls, monkeypatch):
    seen, _ = calls
    monkeypatch.setattr(L, "claude_fallback", lambda: None)
    LLMClient().complete_json("p", prefer="claude")
    assert seen == ["primary"]
