"""A degraded plan must still be as long as the person asked for.

THE BUG THIS PINS
-----------------
`pipeline/build_video.py` gives each clip ONE window and caps it at
`MAX_SEG = 12.0`. With two clips that is 24 seconds, so every degraded run
answered a 30-second brief with 23.6s - and a 25-second brief with 23.6s
too, the same number, because the target never entered the arithmetic.

It is not a shortage of footage. The reasoned planner takes several
moments from one clip and hits the mark: 30s asked, 28.0s delivered over
six cuts; 35s asked, 33.0s over six. Only the fallback is one-window-
per-clip, and `MAX_SEG` lives in a protected file.

So the fallback now takes further windows from the same clips, stepping
over what it has already spent - the same `best_window_avoiding` the
reasoned path uses.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))

from agents.artifacts import (ClipAnalysis, ClipAnalysisSet,  # noqa: E402
                              ClipMotion, ClipTechnical,
                              ClipUsability, Segment)
from agents.tools import select_tools as ST                 # noqa: E402


def _seg(i, clip, start, end):
    return Segment(index=i, clip_id=clip, start=start, end=end,
                   duration=round(end - start, 2), score=1.0,
                   orientation="horizontal")


# Real ClipAnalysis objects: `best_window_avoiding` hands the clip to
# `build_video.best_window` through `to_planner_dict()`, so a stand-in
# would only prove the stand-in works.
def _clip(cid: str, dur: float, bias: float = 0.0) -> ClipAnalysis:
    n = int(dur * 10)
    return ClipAnalysis(
        clip_id=cid, path=f"/tmp/{cid}",
        technical=ClipTechnical(duration=dur, coded=(1920, 1080),
                                display=(1920, 1080), fps=30.0,
                                orientation="horizontal"),
        motion=ClipMotion(sample_fps=10.0, mean_ydif=3.0 + bias,
                          max_ydif=9.0, live_share=1.0, freeze_runs=[],
                          ydif_series=[1.0 + (i % 50) / 10.0
                                       for i in range(n)]),
        usability=ClipUsability(usable=True))


@pytest.fixture
def two_clips():
    """One long clip and one short, as in the footage this was found on."""
    return ClipAnalysisSet(
        clips=[_clip("long.mov", 60.0, bias=1.0), _clip("short.mov", 12.0)],
        orientation="horizontal", canvas=(1920, 1080), target_seconds=30.0)


# --------------------------------------------------------- the shortfall

def test_a_short_plan_is_lengthened_to_the_target(two_clips):
    plan = [_seg(1, "long.mov", 0.0, 12.0), _seg(2, "short.mov", 0.0, 12.0)]
    out, notes = ST.top_up_to_target(two_clips, plan, 30.0)

    total = sum(s.duration for s in out)
    assert total >= 30.0 - ST.TOP_UP_MIN, f"still only {total}s"
    assert len(out) > 2, "the extra length must come from extra cuts"
    assert notes and "added" in notes[0]


def test_the_added_moments_are_new_footage(two_clips):
    plan = [_seg(1, "long.mov", 0.0, 12.0), _seg(2, "short.mov", 0.0, 12.0)]
    out, _ = ST.top_up_to_target(two_clips, plan, 30.0)

    spans = {}
    for s in out:
        for a, b in spans.setdefault(s.clip_id, []):
            assert s.end <= a + 1e-6 or s.start >= b - 1e-6, \
                f"{s.clip_id} {s.start}-{s.end} repeats {a}-{b}"
        spans[s.clip_id].append((s.start, s.end))


def test_no_added_shot_is_longer_than_one_reads_as_a_cut(two_clips):
    plan = [_seg(1, "long.mov", 0.0, 12.0)]
    out, _ = ST.top_up_to_target(two_clips, plan, 40.0)
    for s in out[1:]:
        assert s.duration <= ST.TOP_UP_SHOT + 1e-6


def test_each_clips_moments_stay_in_the_order_they_happen(two_clips):
    plan = [_seg(1, "long.mov", 30.0, 42.0), _seg(2, "short.mov", 0.0, 6.0)]
    out, _ = ST.top_up_to_target(two_clips, plan, 34.0)
    # the opening shot is the hook and stays first (test_top_up_look.py);
    # every other moment keeps the order it happens in
    assert (out[0].clip_id, out[0].start) == ("long.mov", 30.0)
    for cid in {s.clip_id for s in out[1:]}:
        starts = [s.start for s in out[1:] if s.clip_id == cid]
        assert starts == sorted(starts), f"{cid} jumps backwards"


def test_the_clips_keep_the_order_the_planner_chose(two_clips):
    plan = [_seg(1, "short.mov", 0.0, 6.0), _seg(2, "long.mov", 0.0, 12.0)]
    out, _ = ST.top_up_to_target(two_clips, plan, 34.0)
    order, seen = [], set()
    for s in out:
        if s.clip_id not in seen:
            seen.add(s.clip_id)
            order.append(s.clip_id)
    assert order == ["short.mov", "long.mov"], "the hook must stay first"


def test_segments_are_renumbered_from_one(two_clips):
    plan = [_seg(1, "long.mov", 0.0, 12.0), _seg(2, "short.mov", 0.0, 12.0)]
    out, _ = ST.top_up_to_target(two_clips, plan, 30.0)
    assert [s.index for s in out] == list(range(1, len(out) + 1))


# ------------------------------------------------------- left well alone

def test_a_plan_already_long_enough_is_untouched(two_clips):
    plan = [_seg(1, "long.mov", 0.0, 12.0), _seg(2, "long.mov", 20.0, 38.0)]
    out, notes = ST.top_up_to_target(two_clips, plan, 30.0)
    assert out == plan and notes == []


def test_no_target_means_nothing_to_aim_at(two_clips):
    plan = [_seg(1, "long.mov", 0.0, 12.0)]
    assert ST.top_up_to_target(two_clips, plan, None) == (plan, [])


def test_an_empty_plan_is_not_invented_from_nothing(two_clips):
    assert ST.top_up_to_target(two_clips, [], 30.0) == ([], [])


def test_footage_that_cannot_reach_the_target_says_so(two_clips):
    """Two clips of 60s and 12s cannot make five minutes. The shortfall is
    reported rather than padded with repeated frames."""
    plan = [_seg(1, "long.mov", 0.0, 12.0), _seg(2, "short.mov", 0.0, 12.0)]
    out, notes = ST.top_up_to_target(two_clips, plan, 300.0)

    total = sum(s.duration for s in out)
    assert total < 300.0
    assert notes, "silence here would look like the target was met"
    spans = {}
    for s in out:
        for a, b in spans.setdefault(s.clip_id, []):
            assert s.end <= a + 1e-6 or s.start >= b - 1e-6, "padded with a repeat"
        spans[s.clip_id].append((s.start, s.end))


# ====================== the reasoned path needs the same guard
#
# `top_up_to_target` was written for the fallback planner, which gives
# each clip one window capped at 12s. Putting it on that branch alone
# missed the case that appeared the first time the director reasoned
# well on real footage: it chose three five-second moments - 14.2s
# against a 30-second target - and nothing said otherwise.
#
# Which moments are worth having is the model's judgement. How long the
# finished cut runs is the operator's setting.

def test_a_reasoned_plan_that_falls_short_is_topped_up(two_clips):
    """Three good moments are still not thirty seconds."""
    plan = [_seg(1, "long.mov", 10.0, 15.0), _seg(2, "long.mov", 40.0, 45.0),
            _seg(3, "short.mov", 0.0, 5.0)]
    out, notes = ST.top_up_to_target(two_clips, plan, 30.0)

    assert sum(s.duration for s in out) >= 30.0 - ST.TOP_UP_MIN
    assert len(out) > 3 and notes


def test_the_moments_the_model_chose_are_all_kept(two_clips):
    """Topping up adds; it never replaces the model's judgement."""
    plan = [_seg(1, "long.mov", 10.0, 15.0), _seg(2, "short.mov", 0.0, 5.0)]
    chosen = {(s.clip_id, s.start, s.end) for s in plan}
    out, _ = ST.top_up_to_target(two_clips, plan, 30.0)
    assert chosen <= {(s.clip_id, s.start, s.end) for s in out}


def test_the_director_tops_up_on_both_paths():
    """Pinning that the call sits after the branch, not inside one of
    them - the shape of the bug, not just its symptom."""
    import inspect
    from agents.editing_director import EditingDirectorAgent
    src = inspect.getsource(EditingDirectorAgent.execute)
    assert src.count("top_up_to_target") == 1, \
        "one call, covering the reasoned and fallback paths alike"
    after_branch = src.split("top_up_to_target")[0]
    assert after_branch.count("else:") >= 1, \
        "it must come after the if/else, not inside it"


def test_a_clip_the_director_left_out_stays_out(two_clips):
    """Excluding a clip is a judgement - weak footage, off the point,
    wrong for the story. Padding the length from it would overrule that
    silently, and hand back a longer video made partly of material the
    agent had rejected."""
    plan = [_seg(1, "long.mov", 0.0, 6.0)]
    out, _ = ST.top_up_to_target(two_clips, plan, 30.0)
    assert {s.clip_id for s in out} == {"long.mov"}, \
        "short.mov was not chosen and must not be reached for"


def test_a_shortfall_is_reported_rather_than_filled_from_rejected_footage():
    from agents.artifacts import ClipAnalysisSet
    cs = ClipAnalysisSet(
        clips=[_clip("short.mov", 8.0), _clip("unused.mov", 600.0)],
        orientation="horizontal", canvas=(1920, 1080), target_seconds=60.0)
    plan = [_seg(1, "short.mov", 0.0, 6.0)]
    out, notes = ST.top_up_to_target(cs, plan, 60.0)

    assert {s.clip_id for s in out} == {"short.mov"}
    assert sum(s.duration for s in out) < 60.0
    assert notes and "short of" in notes[0], \
        "saying so beats quietly using footage that was left out"


# Regression: a 60s build once became a 6.43s teaser during creative repair.
@pytest.fixture
def checked_build():
    clips = ClipAnalysisSet(
        clips=[_clip("long.mov", 160.0)], orientation="horizontal",
        canvas=(1920, 1080), target_seconds=60.0)
    anchors = [_seg(i, "long.mov", start, start + 5).model_copy(update={"beat_index": i})
               for i, start in enumerate(range(0, 160, 20), 1)]
    return clips, anchors


def test_long_recovery_counts_every_join_and_keeps_the_reviewed_story(checked_build):
    clips, anchors = checked_build
    viewed = []

    def verify(windows):
        viewed.extend(windows)
        return [s.model_copy(update={"score": 8.0}) for s in windows]

    result = ST.restore_duration(
        clips, anchors, target=60, xfade=0.4, cap=6, vision=None,
        avoid=[("long.mov", 25.0, 37.0)], verify=verify)
    seconds = ST.total_with_crossfades([s.duration for s in result], 0.4)
    assert seconds == pytest.approx(60, abs=ST.TOP_UP_MIN)
    assert ST.duration_issue(60, seconds) is None
    assert [s.index for s in result] == list(range(1, len(result)+1))
    assert [s.start for s in result if s.beat_index] == [s.start for s in anchors]
    assert (result[0].start, result[-1].end) == (anchors[0].start, anchors[-1].end)
    assert all(a.end <= b.start for a, b in zip(result, result[1:]))
    assert all(s.end <= 25 or s.start >= 37 for s in viewed)
    assert 0 < len(viewed) <= 32
    inspected = {(s.start, s.end) for s in viewed}
    for s in result:
        if not s.beat_index:
            assert (s.start, s.end) in inspected
            assert s.duration <= 6 and s.score == 8 and not s.caption
            assert "looked at:" in s.reason


def test_invalid_or_unseen_inserts_cannot_fill_the_brief(checked_build):
    clips, anchors = checked_build

    def invalid(windows):
        shot = windows[0]
        return [shot.model_copy(update=values) for values in (
            {"score": ST.STORY_MIN_LOOK - 0.1},
            {"score": 9.0, "end": shot.end + 1.0},
            {"score": 9.0, "clip_id": "other.mov"},
            {"score": 9.0, "index": len(windows) + 1})]

    for verify in (invalid, None, lambda windows: []):
        result = ST.restore_duration(clips, anchors, target=60, xfade=0.4,
                                     cap=6, vision=None, avoid=[], verify=verify)
        assert result == anchors
    assert ST.duration_issue(60, 6.43)
    assert ST.duration_issue(60, 63)
    assert ST.duration_issue(60, None)
    assert ST.duration_issue(60, float("nan"))
    assert ST.duration_issue(60, 58.0) is None
    assert ST.long_form(clips.canvas, 60)
    assert not ST.long_form((1080, 1920), 60)
    assert not ST.long_form(clips.canvas, 30)


def test_recovery_cannot_use_previous_inserts_to_multiply_its_budget(checked_build):
    clips, anchors = checked_build
    first_step = anchors[1].model_copy(update={"beat_index": None})
    last_step = anchors[2].model_copy(update={"beat_index": None})
    full = [anchors[0], first_step, last_step, anchors[-1]]
    result = ST.restore_duration(
        clips, full, target=60, xfade=0.4, cap=6, vision=None, avoid=[],
        verify=lambda _: pytest.fail("insert allowance already exhausted"))
    assert result == full
