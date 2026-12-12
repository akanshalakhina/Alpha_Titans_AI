"""
"Make it look like an earlier video" - agents/reference.py.

The operator picks one of their own finished productions. Its LOOK is read
back from the store and applied to new clips; its CONTENT is not:

  * hard: music mood, pacing (from the average cut), length - filled only
    into settings left on "auto" - and the transitions, which the
    Transition agent copies in the reference's own order
  * guidance: visual style and pacing feel to Animation, voice to Voiceover
"""
from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from agents import api as A
from agents import reference as R
from agents.artifacts import JobSettings
from agents.tools.llm_tools import LLMClient, LLMReply

import test_transition as t_trans
import test_voiceover as t_vo

REF = "pastjob01"


class _Store:
    """The shared store, as reference.py reads it: plain payloads by kind."""

    def __init__(self, jobs: dict):
        self._jobs = jobs

    def get_raw(self, job_id, kind, revision=None):
        p = self._jobs.get(job_id, {}).get(kind)
        return {"payload": p} if p is not None else None

    def jobs(self):
        return list(self._jobs)


PAST = {
    "EditPlan": {"segments": [{"duration": 3.0}, {"duration": 3.0},
                              {"duration": 2.4}],
                 "total_duration": 8.0,
                 "xfade_list": ["smoothleft", "wipeup"]},
    "RenderResult": {"technical": {"duration": 8.2}},
    "Music": {"mood": "energetic"},
    "Animation": {"visual_style": "bright and punchy",
                  "pacing_feel": "quick",
                  "directions": [{"caption_intent": "key_phrase"},
                                 {"caption_intent": "none"}]},
    "Voiceover": {"voice": "warm", "segments": [{"text": "x"}]},
    "Title": {"text": "A Past Video"},
}


@pytest.fixture
def store():
    return _Store({REF: PAST,
                   "planonly": {"EditPlan": PAST["EditPlan"]}})


# ------------------------------------------------------ reading a look

def test_the_look_of_a_finished_production_is_read_back(store):
    look = R.look_for(store, REF)
    assert look.mood == "energetic"
    assert look.xfades == ["smoothleft", "wipeup"]
    assert look.cuts == 3 and look.mean_cut_s == 2.8
    assert look.pacing == "fast"                  # under 3s a cut
    assert look.total_s == 8.2                    # the rendered length
    assert look.voice == "warm" and look.caption_share == 0.5
    g = look.guidance()
    assert "bright and punchy" in g and "Do not copy what it shows" in g


@pytest.mark.parametrize("job", ["planonly", "nope", "", "../etc", "a b"])
def test_only_a_finished_production_can_be_copied(store, job):
    assert R.look_for(store, job) is None


def test_only_settings_left_on_auto_are_filled(store):
    look = R.look_for(store, REF)
    got = R.apply(JobSettings(), look)
    assert (got.music, got.pacing, got.target_seconds) == \
        ("energetic", "fast", 8.2)
    mine = R.apply(JobSettings(music="calm", pacing="relaxed",
                               target_seconds=30), look)
    assert (mine.music, mine.pacing, mine.target_seconds) == \
        ("calm", "relaxed", 30)


def test_the_picker_lists_only_copyable_productions(store):
    assert [r["job_id"] for r in R.listing(store)] == [REF]


def test_a_reference_id_is_validated():
    with pytest.raises(Exception):
        JobSettings(reference_job="../../etc/passwd")
    assert JobSettings(reference_job=REF).reference_job == REF


# ----------------------------------------------------- the transitions

def test_the_transitions_are_copied_in_the_reference_order(trans_ctx,
                                                           tracer_span,
                                                           store,
                                                           monkeypatch):
    ctx, _cs = trans_ctx
    monkeypatch.setattr(R, "for_job", lambda c: R.look_for(store, REF))
    asked = []
    ctx.llm = t_trans.trans_llm(t_trans.GOOD, record=asked)

    art = t_trans.run(ctx, tracer_span, t_trans.a_story(n=4))

    p = art.payload
    assert p.transition_type == "reference" and not art.degraded
    assert p.xfade_sequence == ["smoothleft", "wipeup", "smoothleft"]
    assert asked == [], "the model was asked for transitions it cannot set"
    assert REF in art.decisions[0].why


def test_without_a_reference_transitions_are_chosen_as_before(trans_ctx,
                                                              tracer_span):
    ctx, _cs = trans_ctx
    ctx.llm = t_trans.trans_llm(t_trans.GOOD)
    art = t_trans.run(ctx, tracer_span, t_trans.a_story())
    assert art.payload.transition_type == "reasoned"


@pytest.fixture
def trans_ctx(director_ctx):
    ctx, clip_set = director_ctx
    ctx.job = ctx.job.model_copy(update={
        "settings": ctx.job.settings.model_copy(
            update={"domain": "model engineering"})})
    return ctx, clip_set


# ------------------------------------------------------- the guidance

def test_the_look_reaches_the_narration_prompt(director_ctx, tracer_span,
                                               store, monkeypatch):
    ctx, _cs = director_ctx
    monkeypatch.setattr(R, "for_job", lambda c: R.look_for(store, REF))
    asked = []
    ctx.llm = t_vo.vo_llm(t_vo.GOOD, record=asked)
    t_vo.run(ctx, tracer_span, t_vo.a_story(), t_vo.a_strategy())
    assert "A PAST VIDEO TO MATCH IN LOOK" in asked[0]
    assert "voice: warm" in asked[0]


# --------------------------------------------------------- the route

@pytest.fixture
def client(tmp_path, monkeypatch, store):
    from agents import runner
    src = tmp_path / "uploads" / "newjob"
    src.mkdir(parents=True)
    (src / "01_clip.mp4").write_bytes(b"x")
    monkeypatch.setattr(runner, "job_paths",
                        lambda j, *a, **k: (src, tmp_path / "outputs" / j))
    monkeypatch.setattr(A, "shared_store", lambda *a, **k: store)
    app = FastAPI()
    app.include_router(A.router)
    A._RUNNING.pop("newjob", None)
    return TestClient(app)


@pytest.mark.parametrize("ref,why", [("newjob", "look like itself"),
                                     ("nope", "not a finished production")])
def test_a_bad_reference_is_refused_before_anything_starts(client, ref, why):
    r = client.post("/api/v2/jobs/newjob/produce", json={"reference_job": ref})
    assert r.status_code == 422 and why in r.json()["detail"]


def test_the_options_offer_the_productions_that_can_be_copied(client):
    refs = client.get("/api/v2/produce/options").json()["references"]
    assert [x["job_id"] for x in refs] == [REF]
    assert refs[0]["mood"] == "energetic" and refs[0]["pacing"] == "fast"


def test_with_no_story_the_edit_still_uses_the_reference_transitions(
        director_ctx, tracer_span, store, monkeypatch):
    """With no story there are no junctions for the Transition agent to
    fill (seen when the vision model was down all run) - the reference's
    transitions must still reach the render."""
    import test_editing_director as t_ed
    from conftest import llm_returning_plan
    ctx, clip_set = director_ctx
    monkeypatch.setattr(R, "for_job", lambda c: R.look_for(store, REF))
    ctx.llm = llm_returning_plan(
        [{"clip_id": "02_lively.mp4", "target_seconds": 4.0, "reason": "a"},
         {"clip_id": "01_calm.mp4", "target_seconds": 4.0, "reason": "b"}])
    art = t_ed.run(ctx, clip_set, tracer_span)
    assert art.payload.xfade_list == ["smoothleft", "wipeup"]


def test_no_cut_runs_much_longer_than_the_reference_cuts(director_ctx,
                                                        tracer_span, store,
                                                        monkeypatch):
    """Seen on a real run: copying a video of five ~4s cuts, the model
    grouped beats into a 5s and a 12s cut - one transition, nothing like
    the reference. Its cut length is part of its look, so it is a cap."""
    import test_editing_director as t_ed
    from conftest import llm_returning_plan
    ctx, clip_set = director_ctx
    monkeypatch.setattr(R, "for_job", lambda c: R.look_for(store, REF))
    ctx.llm = llm_returning_plan(
        [{"clip_id": "02_lively.mp4", "target_seconds": 6.0, "reason": "a"},
         {"clip_id": "01_calm.mp4", "target_seconds": 6.0, "reason": "b"}])
    art = t_ed.run(ctx, clip_set, tracer_span)
    cap = max(2.5, 2.8 * 1.5)                         # the reference: 2.8s
    assert all(s.duration <= cap + 0.01 for s in art.payload.segments), \
        [s.duration for s in art.payload.segments]


def _plan_of_long_cuts(director_ctx, tracer_span):
    import test_editing_director as t_ed
    from conftest import llm_returning_plan
    ctx, clip_set = director_ctx
    ctx.llm = llm_returning_plan(
        [{"clip_id": "02_lively.mp4", "target_seconds": 5.5, "reason": "a"},
         {"clip_id": "01_calm.mp4", "target_seconds": 5.5, "reason": "b"}])
    return t_ed.run(ctx, clip_set, tracer_span)


def test_without_a_reference_the_reel_cap_applies(director_ctx, tracer_span,
                                                  monkeypatch):
    """No earlier video to match: cuts still stop at REEL_CUT_CAP, because
    the LEGO Shorts with the most views cut every one to three seconds."""
    from agents.editing_director import REEL_CUT_CAP
    monkeypatch.delenv("AT_MAX_CUT", raising=False)
    art = _plan_of_long_cuts(director_ctx, tracer_span)
    assert max(s.duration for s in art.payload.segments) <= REEL_CUT_CAP + 0.01


def test_the_reel_cap_can_be_switched_off(director_ctx, tracer_span,
                                          monkeypatch):
    monkeypatch.setenv("AT_MAX_CUT", "0")
    art = _plan_of_long_cuts(director_ctx, tracer_span)
    assert max(s.duration for s in art.payload.segments) > 4.3
