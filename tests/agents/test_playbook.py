"""The research playbook, as the agents read it.

What must hold:
* the committed playbook loads, and its numbers are sane;
* AT_PLAYBOOK=off, a missing file or a broken file all mean "no playbook"
  - the agents then behave exactly as before;
* guidance is filtered by format: a Short never gets the long-video rule,
  a long video never gets the Short rules;
* the guidance says it is a default, not an order;
* the Title prompt carries the title advice inside the prompt body;
* the Critic scores a Short's length from the rendered file, only for
  vertical videos, and only with a playbook;
* the agents never import the research package.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))

from agents import playbook as PB                     # noqa: E402
from agents.critic import CriticAgent                 # noqa: E402
from agents.title import TitleAgent                   # noqa: E402


@pytest.fixture(autouse=True)
def default_playbook(monkeypatch):
    monkeypatch.delenv("AT_PLAYBOOK", raising=False)
    PB._load.cache_clear()
    yield
    PB._load.cache_clear()


def write(tmp_path, data) -> str:
    p = tmp_path / "pb.json"
    p.write_text(json.dumps(data) if not isinstance(data, str) else data,
                 encoding="utf-8")
    return str(p)


# ------------------------------------------------------------------ loading

def test_the_committed_playbook_loads():
    pb = PB.load()
    assert pb is not None
    assert 15 <= pb.short_target_s <= 30 and pb.short_max_s == 60
    assert len(pb.channels) == 7
    ids = {r["id"] for r in pb.rules}
    assert {"short_length", "short_payoff", "short_title",
            "long_form"} <= ids


@pytest.mark.parametrize("value", ["off", "0", "false", "none"])
def test_it_can_be_switched_off(monkeypatch, value):
    monkeypatch.setenv("AT_PLAYBOOK", value)
    monkeypatch.setenv("AT_CHANNEL_INSIGHTS", value)   # its own switch
    assert PB.load() is None
    assert PB.section("title") == ""


@pytest.mark.parametrize("content", [
    "not json",
    {"short": {"target_s": 30}},                     # no max
    {"short": {"target_s": 90, "max_s": 60}},        # target over max
    {"short": {"target_s": 2, "max_s": 60}},         # absurd target
])
def test_a_broken_file_means_no_playbook(monkeypatch, tmp_path, content):
    monkeypatch.setenv("AT_PLAYBOOK", write(tmp_path, content))
    assert PB.load() is None


def test_a_missing_file_means_no_playbook(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_PLAYBOOK", str(tmp_path / "nope.json"))
    assert PB.load() is None


# ----------------------------------------------------------------- guidance

def test_a_short_never_gets_the_long_rule_and_vice_versa():
    short = PB.section("story", vertical=True)
    long_ = PB.section("story", vertical=False)
    assert "Short" in short and "complete build" not in short
    assert "complete build" in long_ and "seconds and never" not in long_


def test_guidance_says_it_is_a_default():
    text = PB.section("content_strategy", vertical=True)
    assert "DEFAULTS, NOT ORDERS" in text
    assert "never invent a moment" in text


def test_a_role_with_no_rules_gets_nothing():
    assert PB.section("music") == ""


def test_the_title_prompt_carries_the_advice_in_its_body():
    agent = object.__new__(TitleAgent)
    advice = PB.section("title", vertical=True)
    prompt = agent._build_prompt("LEGO builds", None, None, [], None,
                                 advice=advice)
    assert "Never ALL CAPS" in prompt
    # the reply format stays the last thing the model reads
    assert prompt.rstrip().endswith("}")
    assert prompt.index("Never ALL CAPS") < prompt.index("Reply with ONLY")


# ------------------------------------------------------------------- critic

def plan(w, h, total):
    return NS(canvas=(w, h), total_duration=total)


def render(duration):
    return NS(technical=NS(duration=duration))


def test_a_short_within_the_limit_scores_full():
    c = CriticAgent._short_length(plan(1080, 1920, 30), render(29.6))
    assert c.dimension == "short_length" and c.score == 100.0
    assert "29.6s long" in c.evidence


def test_a_long_short_loses_points_from_the_rendered_length():
    c = CriticAgent._short_length(plan(1080, 1920, 30), render(70.0))
    assert c.score == 50.0 and c.severity == "medium"
    assert c.routes_to == "editing_director"


def test_horizontal_videos_are_not_judged_as_shorts():
    assert CriticAgent._short_length(plan(1920, 1080, 120), render(120)) \
        is None


def test_no_playbook_no_length_check(monkeypatch):
    monkeypatch.setenv("AT_PLAYBOOK", "off")
    assert CriticAgent._short_length(plan(1080, 1920, 90), render(90)) \
        is None


# ---------------------------------------------------------------- boundary

def test_agents_read_the_file_and_never_import_research():
    for f in (ROOT / "server").rglob("*.py"):
        text = f.read_text(encoding="utf-8", errors="ignore")
        assert "import research" not in text, f
        assert "from research" not in text, f
