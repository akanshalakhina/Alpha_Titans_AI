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
    # a long story may grow to STORY_TOP_UP_FACTOR x its story shots (24s),
    # only with looked-at moments, and never past the asked-for length
    assert sum(s.duration for s in extra) == 24 * select_tools.STORY_TOP_UP_FACTOR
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


def test_clear_hook_does_not_hide_a_boring_edit():
    from agents.artifacts import ShotReview, VisualReview
    shots = [seg(i, start=i * 5) for i in range(1, 4)]
    edit = plan(*shots)
    review = VisualReview(
        attempt=1, reviewed=True, mean_score=7,
        ratings={"continuity": 50, "pace": 60, "progression": 60, "payoff": 60},
        shots=[ShotReview(index=s.index, clip_id=s.clip_id, start=s.start,
                          end=s.end, at=s.start, score=7, blocked=5) for s in shots])
    critic = CriticAgent()
    critic._technical = lambda *_: []
    critic._creative = lambda *_: ([], {})
    critic.wrap = lambda ctx, result, **kw: result
    render = SimpleNamespace(video_path="stub", beat_error_s=None)
    verdict, request = critic.execute(Mock(), Mock(), render, edit, Mock(),
                                       1, 0, 1, visual=review)
    assert verdict.verdict == "REVISE"
    assert request.constraints["skip_padding"]
    assert request.constraints["require_visible_result"]
    assert request.constraints["step_cap_s"] == 3
    assert "continuity" in request.constraints["edit_feedback"]
    assert "opening_must_be_liveliest" not in request.constraints
    exhausted, request = critic.execute(Mock(), Mock(), render, edit, Mock(),
                                         1, 1, 1, visual=review)
    assert exhausted.verdict == "ESCALATE" and request is None


def _pair():
    return {"setup": {"shot": 2, "upper": "A LEGO", "lower": "CAR?", "focus": 55},
            "reveal": {"shot": 3, "upper": "WITH A", "lower": "PROPELLER?!", "focus": 60}}


def _opening():
    return plan(*(seg(i, start=4 * i, dur=2.5) for i in range(1, 4)))


def test_visual_hook_selects_real_shots_and_rejects_unknown_ids(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setenv("AT_VISUAL_HOOK", "on")
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a: b"jpeg")
    ctx, span, clips = Mock(), Mock(), Mock()
    settings = ctx.job.settings
    settings.transition_duration = 0.4
    settings.force_opening_clip = None
    settings.captions = "auto"
    story = SimpleNamespace(beats=[1, 2, 3], logline="LEGO build")
    shots = _opening().segments
    reply = LLMReply(text="ok")
    ctx.llm.complete_json.return_value = (_pair(), reply)
    choice, _ = hook.design(ctx, span, clips, shots, story, {})
    assert choice.text == "A LEGO CAR? WITH A PROPELLER?!"
    for change in [{"shot": 77}, {"shot": 2}, {"focus": 101},
                   {"lower": "two\nlines"}, {"path": "x"}]:
        bad = _pair()
        bad["reveal"].update(change)
        ctx.llm.complete_json.return_value = (bad, reply)
        assert hook.design(ctx, span, clips, shots, story, {})[0] is None
    ctx.llm.complete_json.reset_mock()
    assert hook.design(ctx, span, clips, shots, story, {"drop_hook_text": True})[0] is None
    settings.captions = "off"
    assert hook.design(ctx, span, clips, shots, story, {})[0] is None
    ctx.llm.complete_json.assert_not_called()


def test_a_new_pair_invalidates_only_the_opening():
    from agents.artifacts import VisualHook
    from agents.tools.render_tools import compile_render_spec
    edit = _opening()
    before = compile_render_spec("j", "b", "s", edit)
    pair = VisualHook.model_validate(_pair())
    after = compile_render_spec("j", "b", "s", edit.model_copy(update={"visual_hook": pair}))
    assert after.visual_hook == pair
    assert before.segments[0].cache_key != after.segments[0].cache_key
    assert before.segments[1:] == after.segments[1:]


def test_creative_review_rejects_unsupported_two_panel_hook(monkeypatch):
    from agents.artifacts import VisualHook
    monkeypatch.setenv("AT_VISUAL_REVIEW", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *_: b"jpeg")
    pair = VisualHook.model_validate(_pair())
    edit = _opening().model_copy(update={"visual_hook": pair})
    ctx = Mock()
    ctx.job.settings.transition_duration = 0.4
    ctx.llm.complete_json.return_value = ({"shots": [
        {"score": 9, "caption_matches": False}, 9, 9]}, None)
    render = SimpleNamespace(video_path="stub", visual_hook_applied=True, beat_error_s=None)
    agent = VisualReviewAgent()
    agent.wrap = lambda ctx, payload, **kw: payload
    review = agent.execute(ctx, Mock(), render, edit, 1)
    assert review.shots[0].caption == pair.text
    critic = CriticAgent()
    critic._technical = lambda *_: []
    critic._creative = lambda *_: ([], {})
    critic.wrap = agent.wrap
    result, request = critic.execute(ctx, Mock(), render, edit, Mock(), 1, 0, 1, visual=review)
    assert result.verdict == "REVISE"
    assert request.constraints["drop_hook_text"] is True


def test_creative_director_ranks_only_visible_answers():
    from agents.creative_hook import select_idea
    clips = {s.index: s for s in _opening().segments}
    missing = dict(_pair(), answer_shot=99, evidence="Not in cut", clarity=10, contrast=10)
    weak = dict(_pair(), answer_shot=3, evidence="Same feature", clarity=4, contrast=10)
    supported = dict(_pair(), answer_shot=3, evidence="Propeller now visible", clarity=9, contrast=8)
    winner, ranked = select_idea({"ideas": [missing, weak, supported]}, clips)
    assert winner.reveal.shot == 3
    assert len(ranked) == 1 and ranked[0]["answer_shot"] == 3
    assert select_idea({"ideas": [missing, weak]}, clips)[0] is None
    wordy = {**supported, "setup": {**supported["setup"],
                                   "upper": "A BENT BLUE", "lower": "TAIL PIECE?"}}
    assert select_idea({"ideas": [wordy]}, clips)[0] is None


def test_do_not_use_the_same_still_for_payoff_and_ending():
    from agents.artifacts import StoryBeat
    from agents.story import StoryAgent
    beats = [StoryBeat(index=i, role=role, clip_id="plane", moment_ref=ref)
             for i, (role, ref) in enumerate([("hook", 0), ("develop", 1),
                                             ("payoff", 2), ("ending", 2)], 1)]
    notes = []
    got = StoryAgent._distinct_moments(beats, notes)
    assert [b.index for b in got] == [1, 2, 3]
    assert got[-1].role == "payoff" and notes


def test_a_dropped_scene_on_a_retained_clip_does_not_reach_title():
    from agents.title import TitleAgent
    beat = lambda i: SimpleNamespace(index=i, clip_id="plane.mov")
    story = SimpleNamespace(beats=[beat(1), beat(2), beat(3)])
    edit = SimpleNamespace(segments=[SimpleNamespace(clip_id="plane.mov", beat_index=i)
                                     for i in (1, None, 3)])
    assert [b.index for b in TitleAgent._visible_beats(story, edit)] == [1, 3]


def _story_card(**scores):
    return {"scores": dict({"hook": 9, "suspense": 9, "progression": 9,
                            "pace": 9, "payoff": 9}, **scores),
            "answer_shot": 3, "unsupported": False, "replace_shots": [],
            "reason": "A new mechanism appears in the last shot.",
            "rewrite": "Show how it connects."}


@pytest.mark.parametrize("dimension", ["hook", "suspense", "progression", "payoff", "pace"])
def test_strong_average_cannot_mask_a_weak_creative_dimension(dimension):
    from agents import creative_hook as director
    review = director.assess(_story_card(**{dimension: 4}), [1, 2, 3])
    assert review["decision"] == "REWRITE" and dimension in review["issues"]
    assert director.assess(_story_card(), [1, 2, 3])["decision"] == "PASS"


def test_creative_gate_requires_proof_and_valid_scores():
    from agents import creative_hook as director
    for change in [{"answer_shot": 99}, {"answer_shot": True}, {"replace_shots": [6]},
                   {"scores": {}}, {"reason": ""}]:
        assert director.assess({**_story_card(), **change}, [1, 2, 3])["decision"] == "HOLD"
    for change in [{"unsupported": True}, {"answer_shot": None}, {"replace_shots": [2]}]:
        assert director.assess({**_story_card(), **change}, [1, 2, 3])["decision"] == "REWRITE"
    for bad in [True, float('nan'), 11, -1]:
        assert director.assess(_story_card(hook=bad), [1, 2, 3])["decision"] == "HOLD"


def test_creative_review_pictures_both_actual_panels(monkeypatch):
    from agents import creative_hook as director
    from agents.artifacts import VisualHook
    ctx = Mock()
    ctx.llm.complete_json.return_value = (_story_card(), LLMReply(text="ok"))
    plan = _opening().model_copy(update={"visual_hook": VisualHook.model_validate(_pair())})
    samples = []

    def read_frames(path, times):
        samples.append(times)
        return b'frame'

    monkeypatch.setattr(shot_check, 'strip_jpeg', read_frames)
    result = director.review_draft(ctx, Mock(), Mock(), plan, None)
    assert result['decision'] == 'PASS'
    assert len(samples) == 4
    # The preview now owns separate frames before each body window.
    assert 0 <= samples[0][0] < samples[0][-1] < plan.segments[1].start
    assert 0 <= samples[1][0] < samples[1][-1] < plan.segments[2].start
    monkeypatch.setattr(shot_check, 'strip_jpeg', lambda *_: None)
    assert director.review_draft(ctx, Mock(), Mock(), plan, None)['decision'] == 'HOLD'


@pytest.mark.parametrize('case,route,rounds', [
    ('good','render',1), ('fixed','render',2), ('weak','review',2),
    ('unchanged','review',2), ('unavailable','hold',1), ('previous','previous',2)])
def test_pre_render_routing_is_bounded(monkeypatch, case, route, rounds):
    from agents import creative_hook as director, graph
    monkeypatch.setenv('AT_CREATIVE_REVIEW','on')
    runtime = Mock()
    monkeypatch.setattr(graph, 'runtime_for', lambda _: runtime)
    monkeypatch.setattr(graph, '_check_cancelled', lambda _: None)
    monkeypatch.setattr(graph, '_run_node', lambda *args: args[-1](Mock()))
    first = _opening()
    second = first.model_copy(update={'hook_text': 'Where does it fit?'})
    drafts = [first, first if case == 'unchanged' else second]
    asks = []

    def draft(self, ctx, span, **kwargs):
        asks.append(kwargs['revision_request'])
        return SimpleNamespace(artifact_id=f'draft-{len(asks)}', payload=drafts[len(asks)-1])

    def inspect(ctx, span, clips, plan, story):
        if case == 'unavailable':
            return director.hold('No model')
        if case == 'good' or case == 'fixed' and len(asks) == 2:
            return director.assess(_story_card(), [1,2,3])
        return director.assess({**_story_card(suspense=4), 'replace_shots':[2]}, [1,2,3])

    monkeypatch.setattr(graph.EditingDirectorAgent, 'execute', draft)
    monkeypatch.setattr(director, 'review_draft', inspect)
    state = {'job_id':'audit'}
    if case == 'previous':
        state['history'] = [{'edit_plan_id':'previous-plan'}]
    out = graph.node_editing_director(state)
    assert len(asks) == rounds
    # A held cut with a valid scored draft is rendered for private review
    # only; with no valid draft it goes straight to manual review.
    want = 'render' if route == 'review' else route
    assert graph.route_after_edit({**state, **out}) == want
    assert bool(out.get('creative_hold')) == (route == 'review')
    if route == 'review':
        assert graph.route_after_critic({**state, **out, 'verdict': 'PASS'}) == 'escalate'
    if rounds == 2:
        assert asks[1].constraints['replace_windows'][0]['start'] == first.segments[1].start
        assert 'suspense' in asks[1].constraints['edit_feedback']
    if case == 'previous':
        assert out['edit_plan_id'] == 'previous-plan'
    if route != 'render':
        assert out['status'] == 'escalated'
    assert 'attempt' not in out and 'revision_count' not in out


def test_creative_hold_skips_packaging_and_keeps_the_review(tmp_path, monkeypatch):
    from agents import package, runner
    monkeypatch.setattr(runner, "make_job", lambda *a, **kw: Mock())
    monkeypatch.setattr(runner, "save_settings", lambda job: None)
    monkeypatch.setattr(runner, "run_job", lambda *a, **kw: {
        "creative_reviews": [{"decision": "HOLD", "score": 48.5}],
        "history": [], "error": "Weak hook"})
    monkeypatch.setattr(package, "_package_item", lambda *a: pytest.fail("packaged a hold"))
    item = package.Item(kind="long", job_id="creative-hold-long")
    package._run_item(item, Mock(), Mock(), lambda _: None, tmp_path, 1)
    assert item.status == "skipped" and item.verdict == "HOLD"
    assert item.creative_reviews[0]["score"] == 48.5
    assert item.video is None and item.error == "Weak hook"


def test_rewrite_checks_the_subject_of_the_question():
    from agents.creative_hook import _shared_subject
    assert not _shared_subject("What will this car become?", "Hand holds a blue tail")
    assert _shared_subject("Where does this tail go?", "The blue tail is held up")
    assert _shared_subject("Where does this blue piece go?", "Red and blue piece on table")


def test_rewrite_never_offers_the_rejected_window():
    from agents.creative_hook import alternative_windows
    from test_top_up_look import _set
    edit = plan(*(seg(i, "a.mov", 10*i, 2.5) for i in range(1, 6)))
    rejected = {"replace_windows": [{"clip_id": "a.mov", "start": 20, "end": 23}]}
    pool = alternative_windows(edit, _set(120), rejected)
    assert any(fresh for shot, fresh in pool.values())
    assert all(shot.end <= 20 or shot.start >= 23 for shot, fresh in pool.values())
    assert len(pool) <= 16


def test_rewrite_validates_windows_and_can_try_next_choice():
    from agents.creative_hook import select_sequence
    choices = {i: (seg(i, 'day.mov', i*3, 2.5), False) for i in range(1,6)}
    def option(ids):
        return {"question": "Where does the tail go?", "answer": ids[-1], "bridge": ids[1],
                "clarity": 9, "progress": 8,
                "shots": [{"id": i, "action": f"tail stage {i}"} for i in ids]}
    raw = {"sequences": [option([1,2,3,5]), option([1,4,5])]}
    broken = option([1, 2, 3])
    broken["shots"][1]["action"] = "Hands turn a motor"
    assert select_sequence({"sequences": [broken]}, choices, {})[0] is None
    broken["bridge"] = 3
    assert select_sequence({"sequences": [broken]}, choices, {})[0] is None
    first, _ = select_sequence(raw, choices, {})
    assert first[1] == [1,2,3,5]
    second, _ = select_sequence(raw, choices, {}, excluded={tuple(first[1])})
    assert second[1] == [1,4,5]
    for invalid in ([1,2,2],[1,4,3],[1,2,98]):
        assert select_sequence({"sequences":[option(invalid)]}, choices, {})[0] is None
    choices[2] = (seg(2,'day.mov',4,2.5),True)
    assert select_sequence({"sequences":[option([1,2,5])]}, choices, {})[0] is None


def test_all_fresh_windows_still_require_framing_check(monkeypatch):
    monkeypatch.setenv('AT_SHOT_CHECK', '1')
    monkeypatch.setattr(shot_check, 'strip_jpeg', lambda *args: b'frame')
    ctx = Mock()
    ctx.llm.complete_json.return_value = ({'shots': [
        {'clear': True, 'clipped': True, 'blocked': 5},
        {'clear': True, 'clipped': False, 'blocked': 10},
        {'clear': True, 'clipped': False, 'blocked': 0, 'result': True}]}, None)
    media = Mock()
    media.canvas = (1920, 1080)
    media.by_id.return_value.technical.display = (1920, 1080)
    result = shot_check.review_selection(ctx, Mock(), media, _opening().segments,
                                          {'creative_revision': True})
    assert [s.index for s in result] == [2,3]



def test_opening_may_only_crop_a_nontarget_area():
    detail = {"part": "tail", "detail": [[15, 20, 42, 49]] * 3}
    assert shot_check.opening_detail_visible("Where does this tail go?", detail)
    assert not shot_check.opening_detail_visible("Where is the motor?", detail)
    detail["detail"][2] = [2, 20, 42, 49]
    assert not shot_check.opening_detail_visible("Where does this tail go?", detail)


def test_rewrite_reaches_the_connection_before_the_reveal():
    from agents.creative_hook import alternative_windows
    from test_top_up_look import _set

    edit = plan(*(seg(i, 'a.mov', start, 2.5)
                  for i, start in enumerate([0.0, 22.5, 33.5, 56.0], 1)))
    constraints = {"replace_windows": [
        {"clip_id": "a.mov", "start": 33.5, "end": 37.0}]}
    candidates = alternative_windows(edit, _set(120), constraints)
    fresh = [s for s, added in candidates.values() if added]
    assert any(s.start <= 28.5 and s.end >= 30 for s in fresh)
    assert any(s.start <= 51 and s.end >= 53 for s in fresh)
    assert all(s.end <= 33.5 or s.start >= 37.0 for s in fresh)
    assert len(candidates) <= 16


def test_revised_storyboard_does_not_repeat_discarded_claims(monkeypatch):
    from agents import creative_hook as director
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a: b"test")
    ctx = Mock()
    ctx.llm.complete_json.return_value = (_story_card(), LLMReply(text="valid"))
    old = SimpleNamespace(logline="An unconfirmed front ramp", payoff="ramp lifts")
    plan = _opening()
    scenes = list(plan.segments)
    scenes[-1] = scenes[-1].model_copy(update={"reason": "looked at: blue tail at rear"})
    revised = plan.model_copy(update={"segments": scenes, "hook_text": "Where does the tail fit?",
                                      "constraints_applied": ["creative_revision"]})
    director.review_draft(ctx, Mock(), Mock(), revised, old)
    prompt = ctx.llm.complete_json.call_args[0][0]
    assert "front ramp" not in prompt and "ramp lifts" not in prompt
    assert "blue tail at rear" in prompt and "Where does the tail fit?" in prompt


def test_question_about_the_whole_needs_a_shared_part_and_placement_action():
    from agents.creative_hook import _bridge_matches
    question = "What goes behind this airplane?"
    answer = "airplane with a tail"
    assert _bridge_matches(question, "hand slides tail toward the rear", answer)
    assert not _bridge_matches(question, "hand holds a tail", answer)
    assert not _bridge_matches(question, "hand pushes wheel to rear", answer)
    assert not _bridge_matches(question, "hand slides tail to the rear", "yellow car")


def _placement_fixture():
    event = SimpleNamespace(kind="attachment", part="plate", start=24.6, contact=25.0,
                            release=28.0, result=28.5, end=29.0)
    moment = SimpleNamespace(sequence=event, what="plate on car")
    vision = Mock()
    vision.for_clip.return_value.interesting_moments = [moment]
    edit = plan(seg(1, "a.mov", 24.5, 2.5), seg(2, "a.mov", 10, 3),
                seg(3, "a.mov", 6, 3))
    return edit, _set(30), vision, event


def test_placement_recut_keeps_the_release_and_excludes_rejected_intervals():
    from agents.creative_hook import _placement_options
    edit, clips, vision, event = _placement_fixture()
    pool = _placement_options(edit, clips, vision, [("a.mov", 19, 21)])
    assert 3 <= len(pool) <= 16
    assert all(s.end <= 19 or s.start >= 21 for s in pool)
    assert all(not s.caption and not s.detail_move and not s.subject_crop for s in pool)
    pivot, = [s for s in pool if s.start <= event.contact < s.end]
    assert pivot.start < event.contact < event.release < event.result < pivot.end
    assert pool[0].end <= pivot.start and pool[-1].start >= pivot.end
    assert not _placement_options(edit, clips, vision, [("a.mov", 27, 28)])
    event.release = None
    assert not _placement_options(edit, clips, vision, [])


@pytest.mark.parametrize("backward", [True, False])
def test_placement_recut_requires_chronology_and_visual_check(monkeypatch, backward):
    from agents import creative_hook as director
    edit, clips, vision, event = _placement_fixture()
    pool = director._placement_options(edit, clips, vision, [])
    pivot = next(i for i, shot in enumerate(pool, 1) if shot.start == event.start)
    rows = [{"object": "car", "action": "placing plate on car", "opener": True,
             "result": True} for _ in pool]
    idea = {"question": "What changes on this car?", "answer": len(pool),
            "bridge": pivot, "clarity": 8, "progress": 9,
            "shots": [{"id": i, "action": f"car step {i}"}
                      for i in ([2, 1, pivot, len(pool)] if backward else [1, pivot, len(pool)])]}
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *args: b"frame")
    ctx = Mock()
    ctx.job.settings.force_opening_clip = None
    ctx.llm.complete_json.side_effect = [({"shots": rows}, None),
                                        ({"sequences": [idea]}, None)]
    check = Mock(side_effect=lambda ctx, span, clips, shots, rules: shots)
    ctx.job.settings.captions = "on"
    ctx.job.settings.transition_duration = 0.2
    monkeypatch.setattr(shot_check, "review_selection", check)
    request = SimpleNamespace(constraints={"creative_revision": True})
    result = director.picture_rewrite(ctx, Mock(), edit, clips, request, vision)
    assert ctx.llm.complete_json.call_count == 2
    if backward:
        assert result is None
        check.assert_not_called()
    else:
        check.assert_called_once()
        assert [shot.index for shot in result.segments] == [1, 2, 3]
        assert result.segments[1].end >= event.result
        assert result.segments[-1].start >= result.segments[1].end


def _two_sources():
    from agents import creative_hook as director
    edit, clips, _, _ = _placement_fixture()
    second = clips.clips[0].model_copy(update={"clip_id": "b.mov"})
    clips = clips.model_copy(update={"clips": [clips.clips[0], second]})
    vision = Mock()
    vision.for_clip.return_value = None
    blocked = [("b.mov", 0, 3)]
    pool = director._multi_source_options(edit, clips, vision, blocked, None)
    return edit, clips, vision, pool


def test_cross_clip_budget_rejections_and_independent_timelines():
    from agents import creative_hook as director
    edit, clips, vision, pool = _two_sources()
    assert len(pool) <= 16
    assert {s.clip_id for s, _ in pool.values()} == {"a.mov", "b.mov"}
    assert all(s.start >= 3 for s, _ in pool.values() if s.clip_id == "b.mov")
    assert all(fresh and not s.caption and not s.subject_crop for s, fresh in pool.values())
    shots = {1: (seg(1, "a.mov", 50, 3), True),
             2: (seg(2, "b.mov", 1, 3), True),
             3: (seg(3, "a.mov", 45, 3), True)}
    assert director._forward_edit([1, 2], shots)
    assert not director._forward_edit([1, 2, 3], shots)
    assert not director._forward_edit([1, 2, 2], shots)
    assert not director._forward_edit([1, 9], shots)


@pytest.mark.parametrize("matches", [True, False, None])
def test_cross_clip_story_requires_visual_continuity(monkeypatch, matches):
    from agents import creative_hook as director
    edit, clips, vision, pool = _two_sources()
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *args: b"frame")
    monkeypatch.setattr(shot_check, "review_selection",
                        lambda ctx, span, clips, shots, rules: shots)
    monkeypatch.setattr(director, "_multi_source_options", lambda *args: pool)
    first = min(i for i, (s, _) in pool.items() if s.clip_id == "a.mov")
    middle = max(i for i, (s, _) in pool.items() if s.clip_id == "a.mov")
    last = max(pool)
    rows = [{"object": "car", "opener": i == first, "result": i == last,
             "action": "Press a wheel onto the axle" if i == middle else None} for i in pool]
    proposal = {"question": "What changes on this car?", "answer": last,
                "bridge": middle, "clarity": 8, "progress": 8,
                "shots": [{"id": first, "action": "Car base"},
                          {"id": middle, "action": "Press a wheel onto the axle"},
                          {"id": last, "action": "Car with four wheels"}]}
    witness = {"same_build": matches, "forward": True, "supported": True,
               "visible_bridge": True,
               "links": [{"from_strip": 2, "to_strip": 3, "changes": [],
                          "shared_features": ["offset hub mount", "split front axle"]}],
               "unexplained_changes": [],
               "evidence": "matching asymmetric hub and wheel mounts"}
    ctx = Mock()
    ctx.job.settings.force_opening_clip = "a.mov"
    ctx.job.settings.transition_duration = 0.2
    ctx.job.settings.captions = "on"
    ctx.llm.complete_json.side_effect = [({"shots": rows}, None),
                                        ({"sequences": [proposal]}, None),
                                        (witness, None)]
    request = SimpleNamespace(constraints={"creative_revision": True})
    result = director.picture_rewrite(ctx, Mock(), edit, clips, request, vision)
    assert ctx.llm.complete_json.call_count == 3
    if matches:
        assert [s.clip_id for s in result.segments] == ["a.mov", "a.mov", "b.mov"]
        assert result.segments[0].caption == proposal["question"]
    else:
        assert result is None


def test_cross_clip_alternate_when_writer_only_uses_one_recording():
    from agents import creative_hook as director
    available = {
        1: (seg(1, "a.mov", 50, 2), True),
        2: (seg(2, "b.mov", 0, 2), True),
        3: (seg(3, "b.mov", 10, 4).model_copy(update={"reason": "temporal: tail"}), True),
        4: (seg(4, "b.mov", 21, 2), True),
    }
    rows = [{"object": name} for name in ("car", "blue beam", "tail", "plane")]
    args = (available, rows, {1: "car"}, {3: "hand positions beam"}, [4])
    alternate = director._transformation_trial(*args, pinned=None)
    assert [row["id"] for row in alternate["shots"]] == [1, 2, 3, 4]
    assert alternate["bridge"] == 3
    assert director._transformation_trial(*args, pinned="b.mov") is None
    assert director._transformation_trial(available, rows, {1: "car"}, {}, [4], None) is None


def test_component_identity_requires_distinct_features_and_observed_changes():
    from agents.creative_hook import _component_links
    labels = [1, 2, 2, 1]
    link = {"from_strip": 4, "to_strip": 3,
            "shared_features": ["offset cable guide", "split axle frame"],
            "changes": [{"strip": 4, "observed": True, "detail": "hub cover replaced"}]}
    report = {"links": [link], "unexplained_changes": []}
    assert _component_links(report, labels, 3)
    assert not _component_links(report, [1, 2, 3, 1], 3)
    assert not _component_links({**report, "unexplained_changes": ["wheel swap"]}, labels, 3)
    for change in ({"from_strip": 2}, {"to_strip": 12}, {"changes": [None]},
                   {"changes": [{"strip": 5, "observed": True, "detail": "new hub"}]},
                   {"shared_features": ["same hub", "Same hub"]}):
        assert not _component_links({**report, "links": [{**link, **change}]}, labels, 3)


def test_intermediate_context_excludes_overlapping_and_backward_shots():
    from agents.creative_hook import _component_context
    available = {i: (seg(i, name, start, 3), True)
                 for i, (name, start) in enumerate([
                     ("a.mov", 4), ("a.mov", 7), ("a.mov", 6), ("a.mov", 0),
                     ("b.mov", 4), ("b.mov", 9), ("b.mov", 0)], 1)}
    assert _component_context([1, 5], available, available) == [2, 7]


@pytest.mark.parametrize("visible", [True, False])
def test_whole_model_question_requires_visible_part_change(monkeypatch, visible):
    from agents import creative_hook as director
    edit, clips, vision, _ = _two_sources()
    pool = {i: (seg(i, "b.mov", i * 5, 2), True) for i in (1, 2, 3)}
    pool[4] = (seg(4, "a.mov", 20, 2), True)
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *args: b"frame")
    monkeypatch.setattr(shot_check, "review_selection",
                        lambda ctx, span, clips, shots, rules: shots)
    monkeypatch.setattr(director, "_multi_source_options", lambda *args: pool)
    rows = [{"object": "plane", "opener": i == 1, "result": i == 3,
             "action": "position the tail" if i == 2 else None} for i in pool]
    proposal = {"question": "What is this plane missing?", "answer": 3,
                "bridge": 2, "clarity": 7, "progress": 8,
                "shots": [{"id": 1, "action": "Plane with no tail"},
                          {"id": 2, "action": "Add the tail"},
                          {"id": 3, "action": "Plane with the new tail"}]}
    witness = {"same_build": True, "forward": True, "supported": True,
               "visible_bridge": visible, "evidence": "tail moved behind plane"}
    ctx = Mock()
    ctx.job.settings.force_opening_clip = None
    ctx.job.settings.transition_duration = 0.2
    ctx.job.settings.captions = "on"
    ctx.llm.complete_json.side_effect = [({"shots": rows}, None),
                                        ({"sequences": [proposal]}, None), (witness, None)]
    request = SimpleNamespace(constraints={"creative_revision": True})
    result = director.picture_rewrite(ctx, Mock(), edit, clips, request, vision)
    assert (result is not None) is visible
    assert ctx.llm.complete_json.call_count == 3


def _repair_fixture():
    shots = [seg(i, "a.mov", start, 3) for i, start in enumerate([22, 50, 57], 1)]
    edit = plan(*shots).model_copy(update={"constraints_applied": ["creative_revision"]})
    report = {"decision": "REWRITE", "replace_shots": [2], "rewrite": "show contact"}
    observation = {
        "id": 1, "action": "place the beam", "before": 1, "contact": 3, "after": 5,
        "same_part": True, "clearer": True, "in_frame": True,
        "contact_visible": True, "result_visible": True,
    }
    return edit, report, observation


def test_local_repair_never_reuses_rejected_footage_or_bookends():
    from agents import creative_hook as director
    edit, report, _ = _repair_fixture()
    assert director.repair_target(edit, report) == 2
    for flags in ([1], [3], [], [2, 3], [True]):
        assert director.repair_target(edit, {**report, "replace_shots": flags}) is None
    choices = director._repair_windows(_set(30).clips[0], edit.segments, 2, [("a.mov", 28, 36)])
    assert 0 < len(choices) <= 14
    for shot in choices:
        assert 25 <= shot.start < shot.end <= 57
        assert shot.end <= 28 or shot.start >= 36
        assert shot.end <= 50 or shot.start >= 53
        assert not shot.caption and not shot.detail_move and not shot.subject_crop


@pytest.mark.parametrize("bad", [
    {"id": True}, {"id": 22}, {"before": 4}, {"contact": 5}, {"after": 7},
    {"same_part": False}, {"clearer": False}, {"in_frame": None},
    {"contact_visible": False}, {"result_visible": False},
])
def test_local_repair_requires_strict_improvement(bad):
    from agents import creative_hook as director
    edit, _, observed = _repair_fixture()
    assert director._clearer_action({**observed, **bad}, {1: edit.segments[1]}) is None


@pytest.mark.parametrize("framed", [True, False])
def test_local_repair_preserves_other_shots_and_checks_framing(monkeypatch, framed):
    from agents import creative_hook as director
    edit, report, observed = _repair_fixture()
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *args: b"strip")
    monkeypatch.setattr(shot_check, "review_selection",
                        lambda ctx, span, clips, shots, rules: shots if framed else shots[:1])
    ctx = Mock()
    ctx.llm.complete_json.return_value = (observed, None)
    ctx.job.settings.transition_duration = 0.2
    result = director.repair_assembly(ctx, Mock(), edit, _set(30),
                                      SimpleNamespace(constraints={}), report)
    if framed:
        assert result.segments[0] == edit.segments[0]
        assert result.segments[-1] == edit.segments[-1]
        assert result.segments[1].start != edit.segments[1].start
        assert result.segments[1].reason == "looked at: place the beam"
    else:
        assert result is None


def test_pivot_keeps_rejected_frames_out_and_preserves_source_order():
    from agents import creative_hook as director
    edit, _, _ = _repair_fixture()
    options = director._pivot_options(_set(30).clips[0], None, [("a.mov", 2.5, 5)], edit)
    assert 3 <= len(options) <= 14
    assert all(s.end <= 2.5 or s.start >= 5 for s, _ in options.values())
    assert all(not s.caption and not s.subject_crop for s, _ in options.values())


def test_pivot_rejects_a_reworded_plan_with_invalid_ids():
    from agents import creative_hook as director
    options = {i: (seg(i, "a.mov", i*3, 3), True) for i in (1, 2, 3)}
    proposal = {"question": "What will this plate become?", "shots": [1, 2, 3],
                "actions": ["A plate", "Stacking bricks", "A tail"], "build": 2}
    choice = director._pivot_choice(proposal, options, {}, "Old?")
    assert choice
    assert not director._pivot_choice(proposal, options, {}, proposal["question"])
    for invalid in ([2, 1, 3], [1, 2, 99], [1, 2, 2], [True, 2, 3]):
        assert not director._pivot_choice({**proposal, "shots": invalid}, options, {}, "Old?")
    trimmed = director._trim_pivot_start(choice, options)
    assert trimmed[1][0].start > options[1][0].start
    assert trimmed[1][0].end == trimmed[2][0].start
    assert trimmed[2][0].end == options[2][0].end


def test_wide_question_never_reuses_a_rejected_window():
    from agents import creative_hook as director
    edit, _, _ = _repair_fixture()
    setup = edit.segments[0].model_copy(update={"caption": "What is missing?"})
    edit = edit.model_copy(update={"segments": [setup, *edit.segments[1:]],
                                   "hook_text": setup.caption})
    options = {i: (seg(i, "a.mov", t, 2), True) for i, t in enumerate([0, 3, 6, 57], 1)}
    choice = (0, [1, 2, 3, 4], "New?", ["Plate", "Build", "Clue", "Tail"], 2)
    wide, available = director._wide_teaser(edit, choice, options, {})
    assert director._forward_edit(wide[1][1:], available)
    assert wide[2] == setup.caption
    blocked = {"replace_windows": [{"clip_id": "a.mov", "start": 22, "end": 25}]}
    assert director._wide_teaser(edit, choice, options, blocked) is None


def test_draft_review_samples_both_ends_of_an_action():
    from agents.creative_hook import review_times
    times = review_times(24.0, 2.0)
    assert len(times) == 5 and times == sorted(set(times))
    assert 24 < times[0] < 24.2 and 25.8 < times[-1] < 26
    assert len(review_times(0, 0.9)) == 3


def test_best_hold_is_preview_only_and_excludes_unproved_promises():
    from agents.creative_hook import best_review_draft
    best = {"plan_id": "stronger", "decision": "REWRITE", "answer_shot": 4,
            "score": 63.0, "issues": ["pace"]}
    weak = {**best, "plan_id": "later", "decision": "HOLD", "score": 58.0}
    unsupported = {**best, "score": 86, "issues": ["unsupported_promise"]}
    assert best_review_draft([best, weak, unsupported]) is best
    assert best["decision"] == "REWRITE" and weak["decision"] == "HOLD"
    assert best_review_draft([unsupported, {"decision": "HOLD"}]) is None


def test_multi_trim_requires_a_visible_final_answer():
    from agents import creative_hook as director
    edit = plan(*(seg(i, "a.mov", 3*i, 2.5) for i in range(1, 7)))
    edit = edit.model_copy(update={"constraints_applied": ["creative_revision"]})
    report = {"decision": "REWRITE", "answer_shot": 6, "replace_shots": [4, 2]}
    assert director.trim_targets(edit, report) == (2, 4)
    for flags in ([1, 3], [2, 6], [2, 2], [False, 2], [5], [2, 3, 4, 5]):
        assert not director.trim_targets(edit, {**report, "replace_shots": flags})
    assert not director.trim_targets(edit, {**report, "answer_shot": 4})
    assert not director.trim_targets(edit, {**report, "issues": ["unsupported_promise"]})


@pytest.mark.parametrize("verified", [True, False])
def test_multi_trim_checks_new_hook_and_continuity(monkeypatch, verified):
    from agents import creative_hook as director
    edit = plan(*(seg(i, "a.mov", 3*i, 2.5) for i in range(1, 7)))
    edit = edit.model_copy(update={"constraints_applied": ["creative_revision"]})
    report = {"decision": "REWRITE", "answer_shot": 6, "replace_shots": [2, 4]}
    ctx = Mock()
    ctx.job.settings.captions = "on"
    ctx.job.settings.force_opening_clip = None
    ctx.job.settings.transition_duration = 0.15
    proposal = {"object": "battery hub", "outcome": "robot car", "build": 5,
                "actions": ["Open battery hub", "Hub on chassis", "Attach wheel", "Robot car"]}
    ctx.llm.complete_json.return_value = (proposal, None)
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a: b"strip")
    monkeypatch.setattr(shot_check, "review_selection",
                        lambda ctx, span, clips, shots, rules: shots)
    monkeypatch.setattr(director, "_connected_build", lambda *a, **kw: verified)
    request = SimpleNamespace(constraints={"creative_revision": True})
    recut = director.trim_rejected(ctx, Mock(), edit, _set(30), request, report)
    if verified:
        assert [s.start for s in recut.segments] == [3, 9, 15, 18]
        assert [s.index for s in recut.segments] == [1, 2, 3, 4]
        assert recut.hook_text == "What can this battery hub become?"
    else:
        assert recut is None
    request.constraints["replace_windows"] = [{"clip_id": "a.mov", "start": 9, "end": 11}]
    assert director.trim_rejected(ctx, Mock(), edit, _set(30), request, report) is None


def test_internal_edit_lessons_are_scoped_deduplicated_and_not_audience_data(tmp_path):
    import sqlite3
    from agents import learning
    store = SimpleNamespace(db_path=tmp_path / "edits.db")
    with sqlite3.connect(store.db_path) as db:
        db.execute("CREATE TABLE artifacts (job_id, artifact_id, payload, trace_id, kind, "
                   "degraded, produced_at, revision)")
        db.execute("CREATE TABLE traces (job_id, trace_id, status, tool_calls)")
        for n, job, width, grade in [(1, "old", 1920, 9), (2, "old", 1920, 4),
                                     (3, "current", 1920, 8), (4, "short", 720, 9)]:
            edit = {"canvas": [width, 1080], "segments": [{}, {}]}
            reviewed = {"tool": "creative.review", "plan_id": str(n),
                        "scores": {"hook": grade, "unknown": 0},
                        "reason": "NEVER COPY RAW FEEDBACK"}
            db.execute("INSERT INTO artifacts VALUES (?, ?, ?, ?, 'EditPlan', 0, ?, ?)",
                       (job, str(n), json.dumps(edit), n, n, n))
            db.execute("INSERT INTO traces VALUES (?, ?, 'ok', ?)", (job, n, json.dumps([reviewed])))
    evidence = learning._edit_evidence(store, "current", "horizontal")
    assert evidence == {"old": {"hook": 40}}
    notes = learning.editorial_guidance(store, "current", "horizontal")
    assert "INTERNAL EDIT QA ONLY" in notes and "hook: 1 of 1" in notes
    assert "NEVER COPY" not in notes
    assert not learning.editorial_guidance(store, "current", "vertical")
    assert learning.MIN_HISTORY == 30


def test_internal_feedback_only_uses_matching_visual_reviews(tmp_path):
    import sqlite3
    from agents import learning
    store = SimpleNamespace(db_path=tmp_path / "edits.db")
    shots = [{"clip_id": "a", "start": i, "end": i+1} for i in range(2)]
    with sqlite3.connect(store.db_path) as db:
        db.execute("CREATE TABLE artifacts (job_id, artifact_id, payload, trace_id, kind, "
                   "degraded, produced_at, revision)")
        for job in ("ok", "wrong", "outage"):
            edit = {"canvas": [1920, 1080], "segments": shots}
            review = {"reviewed": job != "outage", "ratings": {"continuity": 40},
                      "shots": shots[::-1] if job == "wrong" else shots}
            for kind, value in [("EditPlan", edit), ("VisualReview", review)]:
                db.execute("INSERT INTO artifacts VALUES (?, 'id', ?, 1, ?, 0, 1, 0)",
                           (job, json.dumps(value), kind))
    assert learning._edit_evidence(store, "next", "horizontal") == {"ok": {"continuity": 40}}


def test_structural_rewrite_without_a_flagged_middle_can_pivot():
    from agents import creative_hook as director
    edit, _, _ = _repair_fixture()
    review = {"decision": "REWRITE", "issues": ["payoff"], "replace_shots": []}
    assert not director.repair_target(edit, review)
    assert director.pivot_required(edit, review)
    assert not director.pivot_required(edit, {**review, "decision": "HOLD"})
    assert not director.pivot_required(edit, {**review, "decision": "PASS"})


def test_retry_remembers_more_than_the_last_failed_question():
    from agents import creative_hook as director
    edit, _, _ = _repair_fixture()
    report = {"issues": ["hook"], "replace_shots": [], "reason": "weak opening", "rewrite": "new"}
    first = director.rewrite_request(edit.model_copy(update={"hook_text":"Which wheel turns?"}),
                                     report, None, 1)
    second = director.rewrite_request(edit.model_copy(update={"hook_text":"Why this gear?"}),
                                      report, first, 1)
    rules = second.constraints
    assert rules["discarded_teasers"] == ["Which wheel turns?", "Why this gear?"]
    options = {s.index: (s, True) for s in edit.segments}
    idea = {"question": "Which wheel turns?", "shots": [1, 2, 3], "build": 2,
            "actions": ["Front wheel", "Fit the gear", "Wheel rotates"]}
    assert not director._pivot_choice(idea, options, rules, "Why this gear?")


def test_reserved_hook_cannot_repeat_later_source_frames():
    from agents import creative_hook as director
    from agents.artifacts import VisualHook
    edit = _opening().model_copy(update={"visual_hook": VisualHook.model_validate(_pair())})
    entries = director._timeline(edit)
    assert director._conflict(entries) is None
    tag, source, start, end, _ = entries[1]
    assert director._conflict(entries, [(source, start, end)]) == tag
    assert director._conflict(entries + [("4", source, start, end, "")]) == "4"
    with pytest.raises(ValueError):
        director.window(seg(2, "a.mov", 0, 2.5), 1.2)


@pytest.mark.parametrize("failure", ["caption", "replay", "hidden", "story", "missing", "none"])
def test_exact_timeline_evidence_is_mandatory(monkeypatch, failure):
    from agents import creative_hook as director
    from agents.artifacts import VisualHook
    edit = _opening().model_copy(update={"visual_hook": VisualHook.model_validate(_pair())})
    tags = ["1A", "1B", "2", "3"]
    rows = [{"id": tag, "text_matches": True, "replay": False, "clear": True} for tag in tags]
    if failure == "caption":
        rows[1]["text_matches"] = False
    if failure == "replay":
        rows[3]["replay"] = True
    if failure == "hidden":
        rows[2]["clear"] = False
    if failure == "missing":
        rows.pop()
    ctx = Mock()
    ctx.llm.complete_json.return_value = ({"shots": rows, "coherent": failure != "story"}, None)
    clips = Mock()
    clips.by_id.return_value.technical.duration = 50.0
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *args: b"frames")
    result = director.evidence_gate(ctx, Mock(), clips, edit, {})
    if failure == "none":
        assert result is None
    else:
        assert result["decision"] == ("HOLD" if failure == "missing" else "REWRITE")
        assert result["score"] is None


@pytest.mark.parametrize("duration, held", [(14.497, False), (14.4, True)])
def test_evidence_gate_allows_plan_rounding_at_the_clip_end(monkeypatch, duration, held):
    # 17 Jul s1: a shot ending at 50.98 on a 50.978333s clip was held as
    # "Unverifiable source duration" although it is the clip's last frame.
    from agents import creative_hook as director
    edit = _opening()  # its last shot ends at 14.5
    rows = [{"id": tag, "text_matches": True, "replay": False, "clear": True}
            for tag in ["1", "2", "3"]]
    ctx = Mock()
    ctx.llm.complete_json.return_value = ({"shots": rows, "coherent": True}, None)
    clips = Mock()
    clips.by_id.return_value.technical.duration = duration
    asked = []
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda path, times, *a, **k: asked.extend(times) or b"frames")
    result = director.evidence_gate(ctx, Mock(), clips, edit, {})
    if held:
        assert result["decision"] == "HOLD"
        assert "Unverifiable source duration" in result["reason"]
    else:
        assert result is None
        assert max(asked) <= duration


def test_competition_accepts_only_anchored_nonoverlapping_cold_open():
    from agents import creative_hook as director
    options = {i: (seg(i, "a.mov", start, 2), True)
               for i, start in enumerate([12, 0, 4, 20], 1)}
    idea = {"question": "What is this plane missing?", "shots": [1, 2, 3, 4],
            "build": 2, "actions": ["Plane", "Attach blocks", "Lift tail", "Finished plane"]}
    assert director._pivot_choice(idea, options, {}, "", allow_teaser=True)
    options[3] = (seg(3, "a.mov", 11, 2), True)
    assert not director._pivot_choice(idea, options, {}, "", allow_teaser=True)


def test_thresholds_are_unchanged():
    from agents.creative_hook import REVIEW_MINIMUM
    from agents.critic import DEFAULT_PASS_THRESHOLD
    assert REVIEW_MINIMUM == 75
    assert DEFAULT_PASS_THRESHOLD == 80


def test_a_hold_without_a_valid_draft_goes_to_manual_review_and_learning():
    from agents import graph
    held = {"creative_reviews": [{"decision": "HOLD", "reason": "No setup"}]}
    assert graph.route_after_edit(held) == "hold"
    g = graph._wire(graph.StateGraph(graph.GraphState))
    branches = g.branches["editing_director"]
    ends = next(iter(branches.values())).ends
    assert ends["hold"] == "learning", "a hold is still recorded by Learning"


def test_a_rendered_review_draft_is_escalated_never_passed(tmp_path):
    from agents import graph
    state = {"job_id": "audit", "creative_hold": "Weak opening", "history": [],
             "verdict": "PASS", "error": None}
    assert graph.route_after_critic(state) == "escalate"
    out = graph.node_escalate(state)
    assert out["status"] == "escalated" and out["verdict"] == "ESCALATE"
    assert "Weak opening" in out["error"] and "private review" in out["error"]


def test_a_held_review_draft_is_delivered_for_review_only(tmp_path, monkeypatch):
    """The best valid draft is rendered and delivered, but stays HOLD and
    unapproved whatever the critic scored it: no sheet, no growth pack."""
    from agents import package, runner
    monkeypatch.setattr(runner, "make_job", lambda *a, **kw: Mock())
    monkeypatch.setattr(runner, "save_settings", lambda job: None)
    monkeypatch.setattr(runner, "job_paths", lambda j, *a: (tmp_path, tmp_path))
    monkeypatch.setattr(runner, "run_job", lambda *a, **kw: {
        "creative_reviews": [{"decision": "HOLD", "score": 70.0,
                              "review_only_plan": "plan-2"}],
        "creative_hold": "Weak opening", "status": "escalated",
        "history": [{"attempt": 1, "verdict": "PASS", "score": 84.0}]})

    def packaged(item, *a, **kw):
        item.video, item.thumbnail = "draft.mp4", "draft.jpg"
        item.verdict, item.score = "PASS", 84.0        # what the critic said
        item.status, item.error = "skipped", "Creative approval missing or below threshold"
    monkeypatch.setattr(package, "_package_item", packaged)
    item = package.Item(kind="long", job_id="creative-review-long")
    package._run_item(item, Mock(), Mock(), lambda _: None, tmp_path, 1)
    assert item.video == "draft.mp4"
    assert item.status == "skipped" and item.verdict == "HOLD"
    assert "not approved" in item.error and "Weak opening" in item.error
    assert item.sheet is None and item.growth is None


def test_release_gate_never_approves_a_held_cut():
    from agents import package
    item = package.Item(kind="long", job_id="x", verdict="PASS", score=90.0,
                        creative_reviews=[{"decision": "HOLD", "score": 90.0}])
    assert package._release_issue(item) == "Creative approval missing or below threshold"


# With review on: three candidate plans. A draft under half the target is
# held without a paid replan; one at half or more gets one replan.
@pytest.mark.parametrize("review_enabled,attempts,planned", [
    (True, 3, 6.43), (False, 1, 6.43), (True, 4, 40.0)])
def test_a_six_second_excerpt_is_not_a_long_video(monkeypatch, review_enabled, attempts,
                                                  planned):
    from agents import creative_hook as hook, graph
    clips = _set(60.0)
    source = SimpleNamespace(payload=clips, artifact_id="source")
    runtime = Mock()
    runtime.store.get.side_effect = lambda job, kind, model: source if kind == "ClipAnalysis" else None
    monkeypatch.setattr(graph, "runtime_for", lambda job: runtime)
    monkeypatch.setattr(graph, "_run_node", lambda *args: args[-1](Mock()))
    monkeypatch.setattr(graph, "_check_cancelled", lambda job: None)
    monkeypatch.setattr(hook, "review_enabled", lambda: review_enabled)
    monkeypatch.setattr(graph.EditingDirectorAgent, "_cut_cap", lambda *args: 6.0)
    monkeypatch.setattr(hook, "repair_long", lambda *args: None)
    for name in ("compete", "picture_rewrite", "adaptive_story", "review_draft"):
        monkeypatch.setattr(hook, name, Mock(side_effect=AssertionError(name)))
    excerpt = plan(seg(1, "a.mov", 0, 3.0), seg(2, "a.mov", 10, 3.83)).model_copy(
        update={"target_seconds": 60.0, "total_duration": planned})
    draft = Mock(return_value=SimpleNamespace(payload=excerpt, artifact_id="too-short"))
    monkeypatch.setattr(graph.EditingDirectorAgent, "execute", draft)
    out = graph.node_editing_director({"job_id": "long"})
    assert draft.call_count == attempts
    assert graph.route_after_edit(out) == "hold"
    record = out["creative_reviews"][-1]
    assert record["target_seconds"] == 60 and record["planned_seconds"] == planned
    assert record["duration_issue"] and not record.get("review_only_plan")
    assert not hook.best_review_draft([dict(record, score=95, answer_shot=2)])


def test_long_repair_keeps_approved_steps_excludes_the_rejected_interval(monkeypatch):
    from agents import creative_hook as hook
    from agents.artifacts import VisualHook
    clips = _set(60.0)
    shots = [seg(i, "a.mov", start, 5).model_copy(update={"beat_index": i})
             for i, start in enumerate(range(3, 114, 12), 1)]
    pair = VisualHook.model_validate(_pair())
    edit = plan(*shots).model_copy(update={"target_seconds": 60.0, "visual_hook": pair})
    report = dict(issues=["replace_shots"], replace_shots=[4], reason="blocked",
                  rewrite="show a visible step", decision="REWRITE")
    request = hook.rewrite_request(edit, report, None, 1)
    ctx = Mock()
    ctx.job.settings.transition_duration = 0.4
    monkeypatch.setenv("AT_SHOT_CHECK", "1")

    def screen(ctx, span, clips, candidates, rules):
        assert rules == {"duration_insert": True}
        return [s.model_copy(update={"score": 8}) for s in candidates]

    monkeypatch.setattr(shot_check, "review_selection", screen)
    recut = hook.repair_long(ctx, Mock(), edit, clips, request, report, None, 6.0)
    assert recut is not None
    assert select_tools.duration_issue(60.0, recut.total_duration) is None
    assert [s.beat_index for s in recut.segments if s.beat_index] == [1, 2, 3, 5, 6, 7, 8, 9, 10]
    assert all(s.end <= shots[3].start or s.start >= shots[3].end for s in recut.segments)
    for panel, beat in ((recut.visual_hook.setup, 2), (recut.visual_hook.reveal, 3)):
        assert recut.segments[panel.shot-1].beat_index == beat
    assert not hook._conflict(hook._timeline(recut), [])
    opening = hook.rewrite_request(edit, dict(report, replace_shots=[1]), None, 1)
    assert hook.repair_long(ctx, Mock(), edit, clips, opening, report, None, 6.0) is None


def test_opening_cards_use_their_own_checked_lead_ins(monkeypatch):
    from agents import creative_hook as hook
    from agents.artifacts import VisualHook
    from agents.tools.render_tools import compile_render_spec
    edit = _opening().model_copy(update={"canvas": (1080, 1920)})
    pair = VisualHook.model_validate(_pair())
    clips, ctx = Mock(), Mock()
    clips.canvas = edit.canvas
    clips.by_id.return_value.technical.display = (1920, 1080)
    ctx.job.settings.framing = "fill"
    good = dict(clear=True, clipped=False, blocked_by_frame=[0] * 5,
                blocked=0, margins_clear=True, box=[14, 20, 48, 85])
    rows = {0: good, 1: dict(good, box=[60, 5, 97, 80])}

    def check(ctx, span, clips, windows):
        assert [s.end for s in windows] == [8, 12]
        assert [s.duration for s in windows] == [1.0, 1.5]
        return rows

    monkeypatch.setattr(shot_check, "inspect_windows", check)
    chosen = hook.frame_panels(ctx, Mock(), clips, edit.segments, pair)
    assert chosen.setup_crop and chosen.reveal_crop and chosen.setup_crop != chosen.reveal_crop
    assert VisualHook.model_validate_json(chosen.model_dump_json()) == chosen
    observed = Mock(return_value=b"frame")
    monkeypatch.setattr(shot_check, "strip_jpeg", observed)
    cropped = edit.model_copy(update={"visual_hook": chosen})
    for tag, crop in (("1A", chosen.setup_crop), ("1B", chosen.reveal_crop)):
        hook._review_strip(cropped, tag, "source", [1])
        observed.assert_called_with("source", [1], crop=crop)
    base = compile_render_spec("j", "b", "s", edit.model_copy(update={"visual_hook": pair}))
    new = compile_render_spec("j", "b", "s", cropped)
    assert base.segments[0].cache_key != new.segments[0].cache_key
    assert base.segments[1:] == new.segments[1:]
    rows[1] = dict(good, blocked=43)
    assert hook.frame_panels(ctx, Mock(), clips, edit.segments, pair) is None
    ctx.job.settings.framing = "fit"
    assert hook.frame_panels(ctx, Mock(), clips, edit.segments, pair) is None
