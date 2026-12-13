"""Regression cases from the July long edits. No live provider required."""
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from agents.critic import CriticAgent
from agents.tools import composer, select_tools, shot_check, verify_tools
from agents.tools.llm_tools import LLMClient, LLMReply
from agents.visual_review import VisualReviewAgent
from test_music_render import music_render_ctx, _render, a_music
from test_top_up_look import _set, _screen_by
from test_visual_review import seg, plan


def test_story_order_and_budget():
    story = [seg(i, "a.mov", t, 6) for i, t in enumerate([84, 30, 12, 66], 1)]
    extra, _ = select_tools.top_up_to_target(
        _set(300), story, 300, screen=_screen_by(lambda _: 9), story_first=True)
    assert sum(s.duration for s in extra) == 30
    assert [s.start for s in extra if not s.reason] == [84, 30, 12, 66]
    assert (extra[0].start, extra[-1].start) == (84, 66)
    no_review, _ = select_tools.top_up_to_target(
        _set(300), story, 300, screen=lambda *_: None, story_first=True)
    assert no_review == story


@pytest.mark.parametrize("partial", [True, False])
def test_review_all_batches_even_after_failure(monkeypatch, partial):
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *_: b"frame")
    edit = plan(*(seg(i) for i in range(1, 26)))
    calls = []

    def answer(prompt, **kwargs):
        n = len(kwargs["images"])
        calls.append(n)
        if partial and len(calls) == 2:
            raise TimeoutError
        return {"shots": [2 if n == 1 else 10] * n,
                "edit": {"pace": 8, "payoff": 6}}, LLMReply(text="ok")

    ctx = Mock()
    ctx.job.settings.transition_duration = 0.4
    ctx.llm.complete_json.side_effect = answer
    agent = VisualReviewAgent()
    agent.wrap = lambda ctx, payload, **kwargs: payload
    visual = agent.execute(ctx, Mock(), SimpleNamespace(video_path="stub"), edit, 1)
    assert calls == [12, 12, 1]
    assert visual.weak == [25]
    assert len(visual.shots) == (13 if partial else 25)
    assert ("pace" in visual.ratings) != partial
    assert visual.ratings["payoff"] == 60
    critic = CriticAgent()
    critic._technical = lambda *_: []
    critic._creative = lambda *_: ([], {})
    critic.wrap = agent.wrap
    render = SimpleNamespace(video_path="stub", beat_error_s=None)
    result, _ = critic.execute(ctx, Mock(), render, edit, Mock(), 1, 1, 1, visual=visual)
    assert result.verdict == "ESCALATE"
    assert ("Incomplete" in result.summary) == partial


def sample_song():
    return {"lead": "marimba", "bpm": 120, "parts": [
        {"shot": i, "energy": i + 2, "chords": [[48, 52, 55]],
         "melody": [60, 64, 67, 0, 72, 0, 67, 64], "kick": [0, 4],
         "snare": [2, 6]} for i in (1, 2)]}


def test_invalid_cues_are_not_played():
    with pytest.raises(ValueError):
        composer.validate(sample_song(), 1)
    invalid = sample_song()
    invalid["parts"][0]["melody"][0] = 155
    with pytest.raises(ValueError):
        composer.validate(invalid, 2)


@pytest.mark.slow
def test_midi_to_audible_master(music_render_ctx, monkeypatch):
    monkeypatch.setenv("AT_MUSIC_PROVIDER", "claude-midi")
    monkeypatch.delenv("AT_SOUNDFONT", raising=False)
    client = LLMClient(transport=lambda *args: LLMReply(text=json.dumps(sample_song())))
    monkeypatch.setattr(music_render_ctx.llm, "compose_json", client.compose_json)
    monkeypatch.setattr(music_render_ctx.llm, "available", lambda: True)
    art = _render(music_render_ctx, a_music())
    midi = Path(music_render_ctx.job.build_dir) / "_composition.mid"
    assert midi.read_bytes().startswith(b"MThd")
    assert art.payload.beat_error_s == 0
    assert verify_tools.loudness(art.payload.video_path) > -50


def test_no_licensed_stand_in_when_claude_cannot_score(monkeypatch, tmp_path):
    from agents.tools import render_tools as rt
    from agents.tools import music_library, score_tools
    from test_music_render import a_plan

    monkeypatch.setenv("AT_MUSIC_PROVIDER", "claude-midi")
    monkeypatch.setenv("AT_MUSIC_LIBRARY", "on")
    monkeypatch.setattr(music_library, "build", lambda *a, **k: pytest.fail("library used"))
    monkeypatch.setattr(score_tools, "compose", lambda *a, **k: (None, {"style": "code"}))
    monkeypatch.setattr(rt.extras_mod, "music_stage", lambda job, settings, emit: {"track": None})
    spec = rt.compile_render_spec("j", str(tmp_path), "s", a_plan(), music=a_music())
    out = rt.run_music("j", spec, music=a_music())
    assert out["score_plan"]["ai_attempt"]["provider"] == "claude-midi"
    monkeypatch.setattr(composer, "render", lambda *args: (None, {}))
    out = rt.run_music("j", spec, music=a_music(), composition=sample_song())
    assert out["score_plan"]["ai_attempt"]["error"]


def test_claude_score_uses_no_samples(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_SOUNDFONT", str(Path(__file__)))
    song = composer.validate(sample_song(), 2)
    output, info = composer.render(song, tmp_path, 2.0, [1.0], print)
    assert info["engine"] == "local synth"
    assert output.read_bytes().startswith(b"RIFF")


def test_hook_revision_promotes_story_shot_before_insert():
    from agents.editing_director import EditingDirectorAgent

    setup = seg(1, 'slow', 0, 4)
    filler = seg(2, 'fast', 0, 2).model_copy(
        update={'reason': 'added to reach the 10s asked for'})
    reveal = seg(3, 'fast', 2, 4)
    result = EditingDirectorAgent._move_to_front([setup, filler, reveal], 'fast')
    assert result == [reveal, setup, filler]


def test_captions_bind_to_a_beat_not_first_matching_clip():
    from agents.editing_director import EditingDirectorAgent

    rows = [seg(1).model_copy(update={"beat_index": 1}),
            seg(2).model_copy(update={"beat_index": 5})]
    caption = SimpleNamespace(lines=[SimpleNamespace(
        index=1, clip_id=rows[0].clip_id, beat_index=5, text="tail piece")])
    updated, placed, unused = EditingDirectorAgent._apply_captions(rows, caption)
    assert [s.caption for s in updated] == ["", "tail piece"]
    assert not unused and placed[0][0] == 2


def test_shots_keep_their_story_order():
    first = SimpleNamespace(index=1, clip_id="a")
    second = SimpleNamespace(index=2, clip_id="b")
    story = SimpleNamespace(beats=[first, second])
    rows = [{"beat_index": 2, "clip_id": "b"},
            {"beat_index": 1, "clip_id": "b"},
            {"beat_index": 1, "clip_id": "a"}]
    assert [beat.index for _, beat in shot_check.ordered_proposal(rows, story)] == [1, 2]


def test_reframe_stays_inside_source_and_preserves_subject():
    for box in [[0, 15, 24, 97], [53, 0, 99, 100], [29, 12, 80, 60]]:
        width, height, x, y = shot_check.safe_subject_crop((1920, 1080), (1080, 1920), box)
        assert x >= 0 and x + width <= 1920 and height == 1080 and y == 0
        assert x <= box[0] * 19.2 and x + width >= box[2] * 19.2
        assert width % 2 == 0 and x % 2 == 0
    for bad in [[0, 10, 100, 90], [50, 0, 10, 90], [0, 0, 30, 150], None]:
        assert shot_check.safe_subject_crop((1920, 1080), (1080, 1920), bad) is None


def test_wrong_label_gets_one_correction_then_manual_review():
    from agents.artifacts import ShotReview, VisualReview

    shot = seg(1, caption="Power on").model_copy(update={"beat_index": 3})
    review = VisualReview(attempt=1, reviewed=True, mean_score=9, shots=[
        ShotReview(index=1, clip_id=shot.clip_id, start=0, end=5, at=0,
                   caption=shot.caption, caption_ok=False, score=9)])
    critic = CriticAgent()
    critic._technical = lambda *_: []
    critic._creative = lambda *_: ([], {})
    critic.wrap = lambda ctx, payload, **kwargs: payload
    render = SimpleNamespace(video_path="stub", beat_error_s=None)
    for revision in [0, 1]:
        result, request = critic.execute(Mock(), Mock(), render, plan(shot), Mock(),
                                         1, revision, 1, visual=review)
        if not revision:
            assert result.verdict == "REVISE"
            assert request.constraints["suppress_caption_beats"] == [3]
            ctx = Mock()
            ctx.llm.available.return_value = False
            updated = shot_check.review_selection(ctx, Mock(), Mock(), [shot],
                                                  request.constraints)
            assert updated[0].caption == ""
        else:
            assert result.verdict == "ESCALATE" and request is None


def test_preflight_keeps_result_not_trailing_wrist(monkeypatch):
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *_: b"image")
    shots = [seg(i).model_copy(update={"beat_index": i}) for i in range(1, 4)]
    ctx = Mock()
    clips = Mock()
    clips.canvas = (1080, 1920)
    clips.by_id.return_value.technical.display = (1920, 1080)
    ctx.llm.complete_json.return_value = ({"shots": [
        {"clear": True, "result": False},
        {"clear": True, "result": True, "box": [32, 15, 63, 84]},
        {"clear": False, "result": False}]}, None)
    result = shot_check.review_selection(ctx, Mock(), clips, shots, {})
    assert len(result) == 2 and result[-1].subject_crop is not None


def test_archive_is_not_live_search(tmp_path):
    import sqlite3
    from agents.tools.search_tools import ArchiveSearch

    db = tmp_path / "research.db"
    with sqlite3.connect(db) as connection:
        connection.execute("CREATE TABLE raw_videos (video_id, title, published_at, fetched_at)")
        connection.execute("INSERT INTO raw_videos VALUES (?, ?, ?, ?)",
                           ("abcdefghijk", "LEGO Robot", "2025-04-02", 1000))
    client = ArchiveSearch(db.resolve())
    assert not client.describe()["live"]
    result = client.search("LEGO robotics")
    assert len(result.hits) == 1 and result.hits[0].source == "youtube_archive"
    assert result.hits[0].published_at == "2025-04-02"
    assert not client.search("unrelated").hits


def test_visible_noun_only_when_action_is_unconfirmed(monkeypatch):
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *_: b"image")
    shots = [seg(i, caption="Batteries in").model_copy(update={"beat_index": i})
             for i in range(1, 4)]
    ctx = Mock()
    clips = Mock()
    clips.canvas = (1920, 1080)
    clips.by_id.return_value.technical.display = (1920, 1080)
    ctx.llm.complete_json.return_value = ({"shots": [
        {"clear": True, "caption_ok": False, "visible_part": "batteries"},
        {"clear": True, "caption_ok": False, "visible_part": "motor"},
        {"clear": False, "caption_ok": False}]}, None)
    result = shot_check.review_selection(ctx, Mock(), clips, shots, {})
    assert [s.caption for s in result] == ["Batteries", ""]
