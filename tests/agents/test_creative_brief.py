"""The Creative Director's brief: gathered from what the run decided."""

from __future__ import annotations

import json
from types import SimpleNamespace

from agents import creative_brief as CB
from agents.artifacts import (Animation, ContentStrategy, EditPlan, Hook,
                              Segment, Story, StoryBeat)


class Store:
    def __init__(self, **by_kind):
        self.by_kind = by_kind

    def get(self, job_id, kind, cls):
        p = self.by_kind.get(kind)
        return SimpleNamespace(payload=p) if p is not None else None


def _store(monkeypatch, store):
    import agents.store as S
    monkeypatch.setattr(S, "shared_store", lambda **kw: store)


def full_store():
    return Store(
        ContentStrategy=ContentStrategy(
            central_topic="a LEGO crane with a working winch",
            core_angle="the winch lifts its own weight",
            audience="young builders", pacing="moderate",
            engagement_strategy="hold the finished crane back until the end",
            hook=Hook(description="the crane lifting a brick")),
        Story=Story(
            logline="From a pile of bricks to a crane that lifts",
            hook="the crane mid-lift", payoff="the full crane turns",
            beats=[StoryBeat(index=1, role="hook", clip_id="a",
                             narrative="crane mid-lift"),
                   StoryBeat(index=2, role="setup", clip_id="a",
                             narrative="loose bricks on the desk"),
                   StoryBeat(index=3, role="turn", clip_id="b",
                             narrative="the gear slips"),
                   StoryBeat(index=4, role="payoff", clip_id="b",
                             narrative="the crane lifts")]),
        Animation=Animation(visual_style="clean, close and bright"),
        EditPlan=EditPlan(
            segments=[Segment(index=1, clip_id="a", start=1.0, end=4.0,
                              duration=3.0, orientation="vertical",
                              caption="Lift!", reason="the hook")],
            total_duration=3.0, target_seconds=30.0, canvas=(1080, 1920)))


def test_the_brief_follows_the_pdf_storyline(monkeypatch, tmp_path):
    _store(monkeypatch, full_store())
    out = CB.write_brief("job-1", tmp_path)
    text = out.read_text(encoding="utf-8")
    b = json.loads((tmp_path / CB.BRIEF_JSON).read_text())
    seq = {s["sequence"]: s for s in b["sequence"]}
    assert list(seq) == ["Opening", "Introduction", "Building", "Challenge",
                         "Final reveal", "Ending"]
    assert seq["Opening"]["ours"] == "crane mid-lift"
    assert seq["Challenge"]["ours"] == "the gear slips"
    assert seq["Final reveal"]["ours"] == "the crane lifts"
    assert "Subscribe" in seq["Ending"]["ours"]       # the end card
    assert b["what_is_built"] == "a LEGO crane with a working winch"
    assert b["visual_style"] == "clean, close and bright"
    assert b["missing"] == []
    assert "## Editing blueprint" in text and "| 1 | a | 1.0 | 4.0 | Lift!" in text


def test_a_run_without_the_agents_says_so_instead_of_inventing(monkeypatch,
                                                                tmp_path):
    _store(monkeypatch, Store())
    text = CB.write_brief("job-2", tmp_path).read_text(encoding="utf-8")
    assert "Not produced by this run: ContentStrategy, Story, Animation, "\
           "EditPlan" in text
    assert "_not produced by this run_" in text


def test_without_beats_the_storyline_uses_the_story_outline(monkeypatch,
                                                            tmp_path):
    # Seen on the VM: Gemini was down, Story came back with no beats but a
    # full written outline, and the brief's storyline was all "-".
    _store(monkeypatch, Store(Story=Story(
        logline="A wordless LEGO build", story_type="degraded",
        hook="a brief segment of the build", setup="more parts are added",
        progression="the key element goes in", payoff="the model is revealed",
        ending="a final look at the finished build", beats=[])))
    out = CB.write_brief("job-3", tmp_path)
    b = json.loads((tmp_path / CB.BRIEF_JSON).read_text())
    seq = {s["sequence"]: s for s in b["sequence"]}
    assert seq["Opening"]["ours"].startswith("a brief segment of the build")
    assert "story outline, not tied to a shot" in seq["Building"]["ours"]
    assert seq["Final reveal"]["ours"].startswith("the model is revealed")
    assert seq["Challenge"]["ours"] is None          # nothing to stand in
    assert seq["Ending"]["ours"].startswith("a final look")
    assert "Subscribe" in seq["Ending"]["ours"]       # the end card stays
    assert b["format"].startswith("build story, outline only")
    assert "| Opening | a glimpse of the finished model | a brief segment" \
        in out.read_text(encoding="utf-8")
