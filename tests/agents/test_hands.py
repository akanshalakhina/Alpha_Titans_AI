"""Hands in build footage.

Hands BUILDING the model are what a build video is for (13 Dec: the cut that
showed him building it was the one that worked; counting every hand against
a shot left the same still view of the finished model, repeated). What
spoils a shot is the model being HIDDEN. These check the places that measure
it: the share of the model hidden counts against a candidate, still views
are offered only for finished-model beats, shots that hide the model are
dropped before rendering, and the review catches the rest - repeats too.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from agents import visual_review as VR
from agents.artifacts import EditPlan, Segment, ShotReview, VisualReview
from agents.critic import CriticAgent
from agents.tools import select_tools as ST
from agents.tools import shot_check as SC
from test_shot_check import Reply, Span, busy_clip


class HandSeer:
    """A vision model that answers with the scores and the share of the
    model hidden given."""

    def __init__(self, scores, blocked):
        self.scores, self.blocked, self.calls = scores, blocked, []

    def complete_json(self, prompt, max_tokens=300, images=None, **kw):
        self.calls.append((prompt, len(images or [])))
        answer = {"scores": self.scores}
        if self.blocked is not None:
            answer["blocked"] = self.blocked
        return answer, Reply()


def _frames(monkeypatch):
    monkeypatch.setattr(SC, "strip_jpeg", lambda *a, **k: b"\xff\xd8" + b"x" * 800)


def _motion(clip, a, b):
    rate = clip.motion.sample_fps
    values = clip.motion.ydif_series[int(a * rate):int(b * rate)]
    return sum(values) / len(values)


def _shot(i, beat=None):
    return Segment(index=i, clip_id="a.mp4", start=10.0 * i, end=10.0 * i + 4,
                   duration=4.0, orientation="horizontal", beat_index=beat)


def test_calm_windows_are_the_steady_moments():
    clip = busy_clip()
    busy = ST.top_windows(clip, 6.0, k=4)
    calm = ST.calm_windows(clip, 6.0, k=3, spread=6.0)
    assert len(calm) == 3
    assert (max(_motion(clip, a, b) for a, b, _ in calm)
            < min(_motion(clip, a, b) for a, b, _ in busy))
    starts = sorted(a for a, _, _ in calm)
    assert all(y - x >= 6.0 for x, y in zip(starts, starts[1:]))
    used = [(calm[0][0], calm[0][1])]
    for a, b, _ in ST.calm_windows(clip, 6.0, used, k=3):
        assert b <= used[0][0] or a >= used[0][1]
    assert ST.calm_windows(busy_clip(10.0), 20.0) == []


def test_a_candidate_hiding_the_model_loses_to_a_clear_one(monkeypatch):
    _frames(monkeypatch)
    monkeypatch.setattr(SC, "CANDIDATES", 4)
    monkeypatch.setattr(SC, "CALM_CANDIDATES", 0)
    clip, span = busy_clip(), Span()
    cands = ST.top_windows(clip, 6.0, k=4, spread=clip.technical.duration / 8)
    got = SC.choose(HandSeer([9, 8, 7, 6], [70, 50, 10, 5]), span, clip, 6.0,
                    [], "the gears", (1920, 1080), "fill")
    assert (got[0], got[1]) == (cands[2][0], cands[2][1])
    assert any("about 10%" in note for note in got[3])


def test_an_answer_without_the_hidden_share_ranks_as_before():
    scores, blocked, _ = SC.rank_detail(HandSeer([2, 9], None), [b"a", b"b"], "x")
    assert scores == [2.0, 9.0] and blocked is None
    scores, blocked, _ = SC.rank_detail(HandSeer([2, 9], [10, "x"]), [b"a", b"b"], "x")
    assert scores == [2.0, 9.0] and blocked is None
    assert SC.occlusion_adjusted(8.0, 35.0) == 7.0
    assert SC.occlusion_adjusted(8.0, 80.0) == 3.0
    assert SC.occlusion_adjusted(8.0, 15.0) == 8.0
    assert SC.occlusion_adjusted(8.0, None) == 8.0


def test_hands_building_a_visible_model_cost_nothing():
    """The prompt asks how much of the MODEL is hidden, and says hands at
    work are good; a candidate with the model in full view keeps its score."""
    seer = HandSeer([8, 6], [0, 70])
    scores, blocked, _ = SC.rank_detail(seer, [b"a", b"b"], "fitting the arm")
    assert scores == [8.0, 3.0] and blocked == [0.0, 70.0]
    prompt = seer.calls[0][0]
    assert "Hands assembling the model" in prompt and "MODEL" in prompt
    assert SC.occlusion_adjusted(8.0, SC.BLOCK_FREE) == 8.0


def test_a_steady_candidate_is_offered_and_can_win(monkeypatch):
    _frames(monkeypatch)
    monkeypatch.setattr(SC, "CANDIDATES", 2)
    monkeypatch.setattr(SC, "CALM_CANDIDATES", 2)
    clip = busy_clip()
    seer = HandSeer([6, 6, 9, 5], [55, 50, 0, 40])
    got = SC.choose(seer, Span(), clip, 6.0, [], "the finished model",
                    (1920, 1080), "fill", steady=True)
    assert seer.calls[0][1] == 4
    spread = clip.technical.duration / 4
    busy = [(a, b) for a, b, _ in ST.top_windows(clip, 6.0, k=2, spread=spread)]
    calm = ST.calm_windows(clip, 6.0, busy, k=2, spread=spread)
    assert (got[0], got[1]) == (calm[0][0], calm[0][1])
    assert _motion(clip, got[0], got[1]) < 2.0


def test_punch_in_keeps_the_whole_model_and_the_frame_shape(monkeypatch):
    assert SC.punch_in_crop((1920, 1080), (1920, 1080), [30, 20, 70, 80]) is None, \
        "off unless asked for"
    monkeypatch.setenv("AT_MAX_PUNCH_IN", "1.35")
    for box in ([30, 20, 70, 80], [0, 10, 40, 60], [60, 40, 100, 100]):
        crop = SC.punch_in_crop((1920, 1080), (1920, 1080), box)
        assert crop is not None, box
        w, h, x, y = crop
        assert w * 9 == h * 16 and w % 2 == 0 and h % 2 == 0
        assert 1920 / w <= 1.35 + 1e-9
        assert 0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080
        assert x <= box[0] * 19.2 and x + w >= box[2] * 19.2
        assert y <= box[1] * 10.8 and y + h >= box[3] * 10.8
    assert SC.punch_in_crop((1920, 1080), (1920, 1080), [5, 5, 95, 95]) is None
    assert SC.punch_in_crop((1920, 1080), (1080, 1920), [30, 20, 70, 80]) is None
    assert SC.punch_in_crop((1920, 1080), (1920, 1080), [30, 20, "x", 80]) is None


def test_a_build_step_is_not_offered_a_still_view(monkeypatch):
    """Only the opening, payoff and ending may be a still view: a build
    step is chosen from the moments where something happens."""
    _frames(monkeypatch)
    monkeypatch.setattr(SC, "CANDIDATES", 2)
    monkeypatch.setattr(SC, "CALM_CANDIDATES", 2)
    seer = HandSeer([6, 7], [0, 0])
    SC.choose(seer, Span(), busy_clip(), 6.0, [], "fitting the gear",
              (1920, 1080), "fill")
    assert seer.calls[0][1] == 2
    assert SC.SCREEN_CALM == 0, "length inserts are build moments too"


def test_preflight_drops_shots_that_hide_the_model_and_breaks_runs(monkeypatch):
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setenv("AT_MAX_PUNCH_IN", "1.35")
    monkeypatch.setattr(SC, "strip_jpeg", lambda *_: b"image")
    shots = [_shot(1, 1), _shot(2), _shot(3, 2), _shot(4), _shot(5, 3),
             _shot(6, 4), _shot(7, 5)]
    rows = [{"clear": True, "blocked": 0},
            {"clear": True, "blocked": 70},                        # insert
            {"clear": True, "blocked": 40, "box": [30, 20, 70, 80]},
            {"clear": True, "blocked": 38},                        # insert
            {"clear": True, "blocked": 45},
            {"clear": True, "blocked": 65},                        # a forearm
            {"clear": True, "blocked": 10, "result": True}]
    ctx = Mock()
    ctx.llm.complete_json.return_value = ({"shots": rows}, None)
    clips = Mock()
    clips.canvas = (1920, 1080)
    clips.by_id.return_value.technical.display = (1920, 1080)
    span = Span()
    kept = SC.review_selection(ctx, span, clips, shots, {})
    assert [s.index for s in kept] == [1, 3, 5, 7]
    assert kept[0].subject_crop is None
    assert kept[1].subject_crop is not None
    assert sum("dropped" in note for note in span.notes) == 3


def _review(rows, n=3, hook_text=""):
    segments = [_shot(i, i) for i in range(1, n + 1)]
    if hook_text:
        segments[0] = segments[0].model_copy(update={"caption": hook_text})
    edit = EditPlan(segments=segments, total_duration=4.0 * n,
                    target_seconds=4.0 * n, canvas=(1920, 1080),
                    hook_text=hook_text)
    ctx = Mock()
    ctx.job.settings.transition_duration = 0.0
    ctx.llm.complete_json.return_value = ({"shots": rows}, None)
    agent = VR.VisualReviewAgent()
    agent.wrap = lambda ctx, payload, **kw: payload
    return agent.execute(ctx, Mock(), SimpleNamespace(video_path="stub"), edit, 1), ctx


def test_the_review_marks_a_shot_hiding_the_model_as_weak(monkeypatch):
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    monkeypatch.setattr(SC, "strip_jpeg", lambda *_: b"frame")
    review, _ = _review([{"score": 9, "blocked": 5}, {"score": 7, "blocked": 70},
                         {"score": 8, "blocked": 30}])
    assert review.weak == [2]
    assert [s.blocked for s in review.shots] == [5.0, 70.0, 30.0]
    assert review.ratings["model_visible"] == round(max(0.0, 100.0 - 1.25 * 35.0), 1)
    assert "model hidden: #2" in review.summary


def test_the_review_re_cuts_a_repeated_picture_but_not_the_payoff(monkeypatch):
    """20 Jul: the same still view of the finished arm, seven times."""
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    monkeypatch.setattr(SC, "strip_jpeg", lambda *_: b"frame")
    review, _ = _review([{"score": 8, "blocked": 0},
                         {"score": 8, "blocked": 0, "repeat_of": 1},
                         {"score": 8, "blocked": 0},
                         {"score": 8, "blocked": 0, "repeat_of": 1}], n=4)
    assert review.weak == [2], "the last shot may return to the finished model"
    assert [s.repeat_of for s in review.shots] == [None, 1, None, 1]
    assert "repeats: #2" in review.summary
    # a repeat can only point back, never at itself or ahead
    rows = VR.parse({"shots": [{"score": 5, "repeat_of": 1},
                               {"score": 5, "repeat_of": 2},
                               {"score": 5, "repeat_of": True}]}, 3)
    assert [r["repeat_of"] for r in rows] == [None, None, None]


def test_the_reviewer_is_told_which_caption_is_the_hook_line(monkeypatch):
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    monkeypatch.setattr(SC, "strip_jpeg", lambda *_: b"frame")
    review, ctx = _review([{"score": 8, "caption_matches": True}, {"score": 8},
                           {"score": 8}], hook_text="Building a robot arm")
    prompt = ctx.llm.complete_json.call_args[0][0]
    assert "1. caption: hook line: Building a robot arm" in prompt
    assert review.shots[0].caption_ok is True


def test_the_critic_scores_how_much_of_the_model_shows():
    review = VisualReview(
        attempt=1, reviewed=True, mean_score=9.0, ratings={"model_visible": 50.0},
        shots=[ShotReview(index=1, clip_id="a.mp4", start=10, end=14, at=0,
                          score=9, blocked=40)])
    edit = EditPlan(segments=[_shot(1, 1)], total_duration=4.0,
                    target_seconds=4.0, canvas=(1920, 1080))
    critic = CriticAgent()
    critic._technical = lambda *_: []
    critic._creative = lambda *_: ([], {})
    critic.wrap = lambda ctx, payload, **kw: payload
    render = SimpleNamespace(video_path="stub", beat_error_s=None)
    result, _ = critic.execute(Mock(), Mock(), render, edit, Mock(), 1, 1, 1,
                               visual=review)
    scores = {c.dimension: c.score for c in result.creative}
    assert scores["model_visible"] == 50.0
    assert result.overall_score == round((90 * 20 + 50 * 10) / 30, 1)


def test_a_short_gets_a_steady_stretch_beside_the_liveliest():
    import pytest
    from agents import package as PK
    clip = PK.Path("day.mov")
    windows = PK.plan_windows([(clip, 600.0)], 3)         # 3 x 200s
    series = [2.0] * 1200
    for k in range(2 * 250, 2 * 330):                    # hands at work
        series[k] = 40.0
    for k in range(2 * 360, 2 * 390):                    # the model at rest
        series[k] = 0.5
    out, notes = PK.focus_windows([(clip, 600.0)], windows,
                                  motion=lambda p: series, focus=60.0, calm=0.33)
    lively, steady = out[1]
    assert 250 <= lively.start <= 290
    assert 360 <= steady.start and steady.end <= 390.6
    assert lively.end <= steady.start, "timeline order, no overlap"
    total = sum(p.end - p.start for p in out[1])
    assert total == pytest.approx(60.0, abs=1.1)
    assert notes[1]["calm_mean_motion"] < notes[1]["window_mean_motion"]
    for (lo, hi), w in zip(((0, 200), (200, 400), (400, 600)), out):
        assert all(lo <= p.start and p.end <= hi + 0.6 for p in w)


def test_an_earlier_best_attempt_is_the_file_that_ships(tmp_path):
    import json
    from agents.artifacts import RenderResult, RenderTechnical
    from agents.compat import _project_output
    last = tmp_path / "ALPHA_TITANS_vertical.mp4"
    last.write_bytes(b"attempt 2")
    (tmp_path / "output.json").write_text(json.dumps({
        "file": last.name, "path": str(last), "duration": 14.8,
        "music": "bright", "keep_audio": "none"}))
    best = tmp_path / "attempts" / "attempt_01.mp4"
    best.parent.mkdir()
    best.write_bytes(b"attempt 1")
    render = RenderResult(attempt=1, video_path=str(best),
                          technical=RenderTechnical(duration=11.2, width=1080,
                                                    height=1920))
    meta = _project_output(tmp_path, render, 2)
    assert meta["path"] == str(best) and meta["duration"] == 11.2
    assert meta["music"] == "bright" and meta["attempt"] == 1
    latest = render.model_copy(update={"attempt": 2})
    assert _project_output(tmp_path, latest, 2)["path"] == str(last)


def test_the_moment_vision_timed_is_ranked_with_the_rest(monkeypatch):
    _frames(monkeypatch)
    monkeypatch.setattr(SC, "CANDIDATES", 2)
    monkeypatch.setattr(SC, "CALM_CANDIDATES", 1)
    clip = busy_clip()
    seer = HandSeer([9, 6, 6, 5], [5, 50, 40, 10])
    got = SC.choose(seer, Span(), clip, 6.0, [], "the finished plane",
                    (1920, 1080), "fill", include=[(30.0, 36.0, 1.0)],
                    steady=True)
    assert seer.calls[0][1] == 4, "anchored + two busy + one steady"
    assert (got[0], got[1]) == (30.0, 36.0)
    assert any("chose #1" in note for note in got[3])
    # a window overlapping one already taken is never offered
    seer = HandSeer([5, 5, 5], [0, 0, 0])
    SC.choose(seer, Span(), clip, 6.0, [(29.0, 40.0)], "x", (1920, 1080),
              "fill", include=[(30.0, 36.0, 1.0)], steady=True)
    assert seer.calls[0][1] == 3


def test_a_negligible_punch_in_is_skipped(monkeypatch):
    monkeypatch.setenv("AT_MAX_PUNCH_IN", "1.35")
    assert SC.punch_in_crop((1920, 1080), (1920, 1080), [3, 3, 97, 90]) is None


def test_the_archive_is_used_only_when_asked_for(monkeypatch, tmp_path):
    from agents.tools import search_tools as S

    monkeypatch.delenv("AT_SEARCH_API_KEY", raising=False)
    monkeypatch.delenv("AT_SEARCH_PROVIDER", raising=False)
    plain = S.SearchClient()
    assert S.for_subject(plain, "LEGO robotics") is plain
    monkeypatch.setenv("AT_SEARCH_PROVIDER", "youtube_archive")
    chosen = S.for_subject(plain, "LEGO robotics")
    archive = Path(S.__file__).resolve().parents[3] / "data" / "research" / "research.db"
    assert isinstance(chosen, S.ArchiveSearch) == archive.is_file()


def test_the_steady_stretch_comes_from_the_clip_that_shows_the_result():
    from agents import package as PK
    build, result = PK.Path("build.mov"), PK.Path("result.mov")
    clips = [(build, 300.0), (result, 60.0)]
    windows = PK.plan_windows(clips, 1)
    series = {build: [2.0] * 600, result: [6.0] * 120}
    for k in range(200, 300):                              # hands at work
        series[build][k] = 40.0
    for k in range(400, 460):                              # stillest moment
        series[build][k] = 0.2
    out, notes = PK.focus_windows(clips, windows, motion=lambda p: series[p],
                                  focus=60.0, calm=0.33)
    pieces = out[0]
    assert [p.clip for p in pieces] == [str(build), str(result)]
    assert 100 <= pieces[0].start and pieces[0].end <= 150.6
    assert pieces[1].end - pieces[1].start >= 19.0


def test_a_clear_opening_is_not_re_cut_for_motion(monkeypatch):
    review = VisualReview(
        attempt=1, reviewed=True, mean_score=7.0,
        shots=[ShotReview(index=1, clip_id="a.mp4", start=10, end=14, at=0,
                          score=8, blocked=10),
               ShotReview(index=2, clip_id="a.mp4", start=20, end=24, at=4,
                          score=6, blocked=20)])
    edit = EditPlan(segments=[_shot(1, 1), _shot(2, 2)], total_duration=8.0,
                    target_seconds=8.0, canvas=(1920, 1080))
    critic = CriticAgent()
    critic._technical = lambda *_: []
    critic._creative = lambda *_: ([], {})
    critic.wrap = lambda ctx, payload, **kw: payload
    render = SimpleNamespace(video_path="stub", beat_error_s=None)
    result, request = critic.execute(Mock(), Mock(), render, edit, Mock(), 1, 0, 2,
                                     visual=review)
    assert result.verdict == "ESCALATE" and request is None
    assert "nothing is left to re-cut" in result.summary

    unclear = review.model_copy(update={"shots": [
        review.shots[0].model_copy(update={"score": 5.0, "blocked": 35.0}),
        review.shots[1]]})
    result, request = critic.execute(Mock(), Mock(), render, edit, Mock(), 1, 0, 2,
                                     visual=unclear)
    assert result.verdict == "REVISE"
    assert request.constraints["replace_windows"] == [
        {"clip_id": "a.mp4", "start": 10.0, "end": 14.0}]
    assert not any(k.startswith("opening_") for k in request.constraints)



def test_a_short_is_filled_to_its_length_with_clean_moments_only():
    from test_top_up_look import _set, _screen_by
    from test_visual_review import seg
    story = [seg(i, "a.mov", t, 4).model_copy(update={"beat_index": i})
             for i, t in enumerate([90, 20, 60], 1)]
    clean = lambda t: 9.0 if t >= 100 else 2.0           # only late moments are clear
    out, notes = ST.top_up_to_target(_set(27.0), story, 27.0,
                                     screen=_screen_by(clean), story_first=True)
    added = [s for s in out if s.beat_index is None]
    assert sum(s.duration for s in out) > 1.25 * 12.0, "not capped like a long video"
    assert added and all(s.start >= 100 for s in added), "only clean moments are added"
    assert [s.start for s in out if s.beat_index] == [90, 20, 60], "story order kept"


def test_obstruction_measures_the_connection_not_just_average_or_peak():
    assert SC.obstruction(20, [0, 0, 95, 0, 0]) == 20
    assert SC.obstruction(30, [0, 70, 80, 0, 0]) == 70
    assert SC.obstruction(15, [75, 0, 0, 0, 0], opening=True) == 75
    assert SC.obstruction(16, [0, 0, 0, 0, 80], closing=True) == 80
    assert SC.obstruction(65, [0] * 5) == 65
    for malformed in ([True] * 5, [95] * 4, [float("nan")] * 5, "80", None):
        assert SC.obstruction(35, malformed) == 35
        assert SC.obstruction(None, malformed) is None
    assert SC._scores({"scores": [float("nan")]}, 1) is None


def test_rendered_review_checks_hidden_bookends_and_keeps_visible_handwork(monkeypatch):
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    samples = []

    def pictured(path, times, canvas, fill):
        samples.append(times)
        return b"frame"

    monkeypatch.setattr(SC, "strip_jpeg", pictured)
    review, _ = _review([
        {"score": 9, "blocked": 16, "blocked_by_frame": [80, 0, 0, 0, 0]},
        {"score": 8, "blocked": 16, "blocked_by_frame": [0, 0, 80, 0, 0]},
        {"score": 9, "blocked": 16, "blocked_by_frame": [0, 0, 0, 0, 80]}])
    assert [len(seq) for seq in samples] == [5, 5, 5]
    assert [s.blocked for s in review.shots] == [80.0, 16.0, 80.0]
    assert review.weak == [1, 3]


def test_even_a_two_shot_draft_can_lose_a_hidden_shot(monkeypatch):
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    _frames(monkeypatch)
    ctx, clips = Mock(), Mock()
    clips.canvas = (1920, 1080)
    clips.by_id.return_value.technical.display = (1920, 1080)
    hidden = {"clear": True, "blocked": 35, "blocked_by_frame": [0, 85, 90, 0, 0]}
    shown = {"clear": True, "blocked": 10, "blocked_by_frame": [10] * 5}
    ctx.llm.complete_json.return_value = ({"shots": [hidden, shown]}, None)
    kept = SC.review_selection(ctx, Span(), clips, [_shot(1, 1), _shot(2, 2)], {})
    assert [s.index for s in kept] == [2]
    assert ctx.llm.complete_json.call_count == 1


def test_all_hidden_candidates_cannot_reenter_through_motion_fallback(monkeypatch):
    _frames(monkeypatch)
    monkeypatch.setattr(SC, "CANDIDATES", 2)
    monkeypatch.setenv("AT_BLOCK_LIMIT", "60")
    seer = HandSeer([9, 8], [70, 80])
    picked = SC.choose(seer, Span(), busy_clip(), 5.0, [], "gear",
                       (1080, 1920), "fill")
    assert picked is not None and picked[0] == picked[1]


def test_a_clear_tail_is_rescued_only_after_checking_the_exact_trim(monkeypatch):
    original = [_shot(i, i) for i in (1, 2, 3)]
    blocked = {"clear": True, "blocked": 80, "blocked_by_frame": [90, 85, 0, 0, 0]}
    seen = []
    measured = {"clear": True, "blocked": 5, "blocked_by_frame": [5] * 5,
                "clipped": False, "same_step": True, "progress": False}

    def check(ctx, span, clips, proposals, *, bookends):
        assert not bookends and len(proposals) == 1
        seen.append((proposals[0].start, proposals[0].end))
        return {0: dict(measured)}

    monkeypatch.setattr(SC, "inspect_windows", check)
    for same_step, progress in ((True, False), (False, True), (True, True)):
        measured.update(same_step=same_step, progress=progress)
        selected = list(original)
        rows = {1: dict(blocked)}
        SC._recover_obstructed(Mock(), Span(), Mock(), selected, rows)
        if same_step and progress:
            assert selected[1].start == 22 and selected[1].duration == 2
            assert rows[1]["blocked"] == 5
        else:
            assert selected == original and rows[1] == blocked
    assert seen == [(22, 24)] * 3


def test_inserts_require_visible_progress_and_complete_measurements(monkeypatch):
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    _frames(monkeypatch)
    ctx, clips = Mock(), Mock()
    clips.canvas = (1920, 1080)
    clips.by_id.return_value.technical.display = (1920, 1080)
    good = dict(clear=True, blocked=5, progress=True, clipped=False,
                visibility=8, blocked_by_frame=[5] * 5)
    rows = [good, dict(good, progress=False), dict(good, clipped=True),
            dict(good, visibility=5), dict(good, blocked_by_frame=None),
            dict(good, blocked_by_frame=[5, 60, 75, 5, 5])]
    ctx.llm.complete_json.return_value = ({"shots": rows}, None)
    result = SC.review_selection(ctx, Span(), clips, [_shot(i) for i in range(1, 7)],
                                 {"duration_insert": True})
    assert [(s.index, s.score) for s in result] == [(1, 8)]
