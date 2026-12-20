"""Regression checks using local FFmpeg and injected model responses only."""
import base64
import io
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from PIL import Image

from agents import creative_hook, visual_review as vr
from agents.artifacts import EditPlan, Segment, ShotReview, VisualReview, InterestingMoment
from agents.critic import CriticAgent
from agents.editing_director import EditingDirectorAgent
from agents.tools import temporal
from agents.vision_agent import VisionAgent
from conftest import make_clip_analysis


def make_plan():
    return EditPlan(
        segments=[Segment(index=i+1, clip_id="build.mp4", start=i, end=i+1,
                          duration=1, orientation="horizontal") for i in range(5)],
        canvas=(1280,720), target_seconds=60, total_duration=5)


@pytest.mark.parametrize("bad", [True, 0.5, float("nan"), float("inf"), {}, []])
def test_vision_invalid_offsets(bad):
    clip = make_clip_analysis("build.mp4", duration=6)
    data = {"chosen_window":bad, "interesting_moments":[
        {"at": v, "what":"panel"} for v in [-1, True, 6, 10**400, 2, 2]]}
    cleaned = VisionAgent()._clean(clip, data, [])
    assert cleaned.chosen_window is None
    assert [m.at for m in cleaned.interesting_moments] == [2]
    assert not VisionAgent()._clean(clip, {"interesting_moments": 42}, []).interesting_moments


def test_cross_clip_duplicate_ids_do_not_hide_a_missing_clip():
    agent = VisionAgent()
    ctx = Mock()
    bad = {"order": ["a", "a"], "hook": [], "duplicates": [[{}, "a"]]}
    ctx.llm.complete_json.return_value = bad, NS(ok=True,tokens_in=0,tokens_out=0,usd=0)
    clips = [agent._clean(make_clip_analysis(n), {}, []) for n in ("a","b")]
    result, _ = agent._analyse_across(ctx, Mock(), clips, "build")
    assert result["ordering_signal"] == []
    assert result["hook_clip"] is None and not result["duplicates"]


def placement():
    strip = temporal.Strip(tuple(i/2 for i in range(12)), b"frames")
    event = temporal.event_from(dict(part="plate", pickup=2, contact=4, release=6,
                                     result=8, joined=True), strip, 6)
    return event, strip


def test_placement_preserves_pickup_but_not_a_conflicting_result():
    model = Mock()
    original = placement()
    for panel in (8, 12):
        model.complete_json.return_value = {"verified":[dict(contact=4, release=6, result=panel)]}, None
        verified, _ = temporal.verify_placements(model, Mock(), [original], 6)
        if panel == 8:
            assert verified[0].sequence.pickup == 0.5
            assert verified[0].sequence.start <= 0.5
        else:
            assert not verified


def test_corrupt_panel_times_fail_closed():
    strip = temporal.Strip((0, 1, 1, 2), b"frames")
    assert temporal.event_from(dict(part="hub",pickup=1,contact=2),strip,5) is None


def test_shorten_padding_not_evidence():
    event, _ = placement()
    clip = make_clip_analysis("build.mp4", duration=6)
    start, end, *_ = temporal.action_window(clip,event,[(4.3,6)],6,want=5.5)
    assert start <= event.sequence.pickup < event.sequence.result < end <= 4.3
    assert temporal.action_window(clip,event,[(3,6)],6,want=5.5) is None


@pytest.mark.parametrize("ref", [0, 42])
def test_no_unrelated_motion_substitution(ref):
    clip = make_clip_analysis("build.mp4",duration=30)
    clips = NS(by_id=lambda key:clip, target_seconds=60, canvas=(1920,1080))
    beats = [NS(index=i+1, clip_id=clip.clip_id, role=role, narrative="build",
                moment_ref=ref if i else None) for i,role in enumerate(("hook","develop"))]
    proposal = {"segments":[dict(clip_id=clip.clip_id,target_seconds=3) for b in beats]}
    moments = [InterestingMoment(at=15,what="wheel")]
    vision = NS(for_clip=lambda name:NS(interesting_moments=moments))
    rejected = {"replace_windows":[dict(clip_id=clip.clip_id,start=8,end=22)]}
    result, notes = EditingDirectorAgent()._segments_from_proposal(
        Mock(),clips,proposal,rejected,story=NS(beats=beats),vision=vision)
    assert [s.beat_index for s in result] == [1]
    assert any("Beat 2" in text for text in notes)


def test_repair_keeps_bookends_and_pass_threshold():
    plan = make_plan()
    items = [ShotReview(index=i+1, clip_id="build.mp4",start=i,end=i+1,at=i,
                        score=score,blocked=hidden) for i,(score,hidden) in enumerate(
                            [(9,0),(5,40),(7,0),(4,20),(9,0)])]
    visual = VisualReview(attempt=1,reviewed=True,shots=items,mean_score=6.8)
    critic = CriticAgent()
    critic._technical = lambda *_: []
    critic._creative = lambda *_: ([],{})
    critic.wrap = lambda ctx, payload, **kw:payload
    render = NS(video_path="not-read", beat_error_s=None)
    result, request = critic.execute(Mock(),Mock(),render,plan,Mock(),1,0,3,visual=visual)
    assert result.pass_threshold == 80 and result.overall_score == 68
    assert result.verdict == "REVISE"
    assert [window["start"] for window in request.constraints["replace_windows"]] == [3,1]
    assert creative_hook.targeted_request(request)
    duplicate = visual.model_copy(update={"shots":items+[items[0]]})
    result, request = critic.execute(Mock(),Mock(),render,plan,Mock(),1,0,3,visual=duplicate)
    assert result.verdict == "ESCALATE" and request is None


def test_crossfade_samples_straddle_actual_overlap():
    assert vr.rendered_join_times((1,3),(3.6,3)) == [3.48,3.56,3.8,4.04,4.12]
    assert vr.rendered_join_times((0,2),(2,2))[2] == 2
    with pytest.raises(ValueError):
        vr.rendered_join_times((0,2),(2.5,2))


@pytest.mark.parametrize("state", ["clean", "broken", "unclear", None])
def test_rendered_join_uses_real_pixels_and_same_call(state, monkeypatch, lively_clip):
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    monkeypatch.setenv("AT_RENDERED_JOIN_CHECK", "1")
    ctx = Mock()
    ctx.job.settings.transition_duration = 0.2
    def inspect(prompt, **kwargs):
        frames = [Image.open(io.BytesIO(base64.b64decode(s))) for s in kwargs["images"]]
        assert len(frames) == 5 and frames[1].height > frames[0].height * 2
        assert "join_in" in prompt
        rows = [dict(score=9,join_in="clean") for _ in frames]
        rows[2]["join_in"] = state
        return {"shots":rows}, None
    ctx.llm.complete_json.side_effect = inspect
    agent = vr.VisualReviewAgent()
    agent.wrap = lambda ctx,payload,**kw:payload
    result = agent.execute(ctx,Mock(),NS(video_path=str(lively_clip)),make_plan(),1)
    assert result.reviewed == (state in ("clean","broken"))
    assert result.weak == ([3] if state == "broken" else [])
    assert ctx.llm.complete_json.call_count == 1
