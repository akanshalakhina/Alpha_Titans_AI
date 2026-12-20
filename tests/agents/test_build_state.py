"""Regression tests for build-state tracking and review attribution."""
import base64
from types import SimpleNamespace
from unittest.mock import Mock

from agents.artifacts import ActionSequence, InterestingMoment
from agents.tools import build_state as BS
from agents.tools import shot_check
from agents.tools.llm_tools import LLMReply
from test_story_quality import _story_card
from test_visual_review import plan, seg


def _attach(part, at):
    return InterestingMoment(at=at, what=f"{part}: fitted", sequence=ActionSequence(
        part=part, kind="attachment", start=at - 1, end=at + 3,
        contact=at, release=at + 1, result=at + 2))


def _vision(*moments, clip="a.mp4"):
    return SimpleNamespace(analysed_clips=[SimpleNamespace(
        clip_id=clip, interesting_moments=list(moments))])


VISION = _vision(_attach("chassis", 10), _attach("wheel", 20), _attach("motor", 30))


def test_steps_follow_recording_order_and_prompts_get_action_times():
    timeline = BS.steps(VISION)
    assert [s.part for s in timeline] == ["chassis", "wheel", "motor"]
    text = BS.moment_timing(VISION.analysed_clips[0].interesting_moments[1])
    assert "contact 20.0s" in text and "release 21.0s" in text and "in place 22.0s" in text


def test_build_state_regression_names_the_exact_shot():
    timeline = BS.steps(VISION)
    # motor (30s) then chassis (10s): going back to an earlier step
    backwards = plan(seg(1, start=29, dur=4), seg(2, start=9, dur=4))
    assert BS.check_plan(backwards, timeline) == [
        (2, 1, "goes back to chassis after shot 1 showed a later step")]
    forwards = plan(seg(1, start=9, dur=4), seg(2, start=19, dur=4), seg(3, start=29, dur=4))
    assert BS.check_plan(forwards, timeline) == []


def test_repeated_action_is_caught_and_a_result_first_teaser_is_allowed():
    vision = _vision(_attach("wheel", 10), _attach("wheel", 40), _attach("motor", 60))
    timeline = BS.steps(vision)
    twice = plan(seg(1, start=9, dur=4), seg(2, start=39, dur=4))
    assert BS.check_plan(twice, timeline)[0][0] == 2
    teaser = plan(seg(1, start=59, dur=4), seg(2, start=9, dur=4), seg(3, start=59.5, dur=3))
    problems = BS.check_plan(teaser, timeline, teaser_shots={1})
    assert all(shot != 2 for shot, _, _ in problems)


def test_continuity_failure_blames_the_named_join_not_the_batch_end():
    from agents.creative_hook import _checked_evidence
    rows = [{"id": t, "text_matches": True, "replay": False, "clear": True}
            for t in ("1", "2", "3", "4")]
    named = _checked_evidence({"shots": rows, "coherent": False,
                               "breaks": [{"after": "2", "before": "3", "why": "new model"}]},
                              ["1", "2", "3", "4"], {})
    assert named == [("3", "continuity break after 2 (new model)")]
    unnamed = _checked_evidence({"shots": rows, "coherent": False},
                                ["1", "2", "3", "4"], {})
    assert unnamed == [("join", "unverified build continuity")]
    # a join that is not adjacent is ignored, not guessed
    wrong = _checked_evidence({"shots": rows, "coherent": False,
                               "breaks": [{"after": "1", "before": "4"}]},
                              ["1", "2", "3", "4"], {})
    assert wrong == [("join", "unverified build continuity")]


def test_a_continuity_break_never_replaces_the_payoff(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a, **k: b"frames")
    edit = plan(seg(1, start=0, dur=3), seg(2, start=4, dur=3), seg(3, start=8, dur=3))
    clips = Mock()
    clips.by_id.return_value = SimpleNamespace(path="a.mp4",
                                               technical=SimpleNamespace(duration=60))
    rows = [{"id": t, "text_matches": True, "replay": False, "clear": True}
            for t in ("1", "2", "3")]
    ctx = Mock()
    ctx.llm.complete_json.return_value = (
        {"shots": rows, "coherent": False,
         "breaks": [{"after": "2", "before": "3", "why": "x"}]}, LLMReply(text="ok"))
    report = hook.evidence_gate(ctx, Mock(), clips, edit, {})
    assert report["replace_shots"] == []
    assert "continuity break after 2" in report["reason"]
    ctx.llm.complete_json.return_value = (
        {"shots": rows, "coherent": False,
         "breaks": [{"after": "1", "before": "2", "why": "x"}]}, LLMReply(text="ok"))
    assert hook.evidence_gate(ctx, Mock(), clips, edit, {})["replace_shots"] == [2]


def test_evidence_gate_reports_build_order_from_observed_steps(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a, **k: b"frames")
    edit = plan(seg(1, start=29, dur=4), seg(2, start=9, dur=4), seg(3, start=19, dur=4))
    clips = Mock()
    clips.by_id.return_value = SimpleNamespace(path="a.mp4",
                                               technical=SimpleNamespace(duration=60))
    rows = [{"id": t, "text_matches": True, "replay": False, "clear": True}
            for t in ("1", "2", "3")]
    ctx = Mock()
    ctx.llm.complete_json.return_value = ({"shots": rows, "coherent": True},
                                          LLMReply(text="ok"))
    report = hook.evidence_gate(ctx, Mock(), clips, edit, {}, vision=VISION)
    assert report["decision"] == "REWRITE" and 2 in report["replace_shots"]
    assert "build order" in report["reason"]


def test_evidence_gate_asks_once_more_after_wrong_ids(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a, **k: b"frames")
    edit = plan(seg(1, start=0, dur=3), seg(2, start=4, dur=3))
    clips = Mock()
    clips.by_id.return_value = SimpleNamespace(path="a.mp4",
                                               technical=SimpleNamespace(duration=60))
    good = [{"id": t, "text_matches": True, "replay": False, "clear": True} for t in ("1", "2")]
    ctx = Mock()
    ctx.llm.complete_json.side_effect = [
        ({"shots": good[:1], "coherent": True}, LLMReply(text="ok")),
        ({"shots": good, "coherent": True}, LLMReply(text="ok"))]
    assert hook.evidence_gate(ctx, Mock(), clips, edit, {}) is None
    assert ctx.llm.complete_json.call_count == 2


def test_review_keeps_both_opening_shots_and_the_ending():
    from agents.creative_hook import review_sample
    shots = list(range(1, 31))
    sample = review_sample(shots, 12)
    assert len(sample) <= 12
    assert sample[:2] == [1, 2] and sample[-2:] == [29, 30]
    assert review_sample(shots[:5], 12) == shots[:5]


def test_creative_review_asks_again_after_an_invalid_shot_id(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a, **k: b"frame")
    edit = plan(seg(1, start=0, dur=3), seg(2, start=4, dur=3), seg(3, start=8, dur=3))
    ctx = Mock()
    ctx.llm.complete_json.side_effect = [
        ({**_story_card(), "replace_shots": [9]}, LLMReply(text="ok")),
        (_story_card(), LLMReply(text="ok"))]
    result = hook.review_draft(ctx, Mock(), Mock(), edit, None)
    assert result["decision"] == "PASS"
    assert "Use only these shot IDs: 1, 2, 3" in ctx.llm.complete_json.call_args[0][0]
    # still invalid the second time: hold, never a guessed verdict
    ctx.llm.complete_json.side_effect = [
        ({**_story_card(), "replace_shots": [9]}, LLMReply(text="ok"))] * 2
    assert hook.review_draft(ctx, Mock(), Mock(), edit, None)["decision"] == "HOLD"


def test_json_retries_keep_the_preferred_reviewer():
    from agents.tools.llm_tools import LLMClient
    client = LLMClient.__new__(LLMClient)
    seen = []

    def complete(prompt, max_tokens, images=None, retries=None, effort=None, prefer=None):
        seen.append(prefer)
        return LLMReply(text="not json" if len(seen) == 1 else '{"ok": 1}')
    client.complete = complete
    parsed, _ = LLMClient.complete_json(client, "p", prefer="claude")
    assert parsed == {"ok": 1} and seen == ["claude", "claude"]


def test_footage_report_counts_only_observed_steps():
    report = BS.footage_report(VISION)
    assert report["complete_attachments"] == 3
    assert report["distinct_parts"] == ["chassis", "wheel", "motor"]
    assert report["motion_demonstrations"] == 0
    assert any("powered demonstration" in r for r in report["recommended_footage"])
    empty = BS.footage_report(_vision(InterestingMoment(at=3, what="table")))
    assert empty["observed_steps"] == 0 and empty["clips_without_steps"] == ["a.mp4"]


def test_a_revision_that_does_not_improve_stops_and_keeps_the_best():
    from agents import graph
    history = [{"score": 71.8}, {"score": 72.4}]
    best = graph._best_attempt(history)
    assert best["score"] == 72.4
    assert 72.4 <= max(s["score"] for s in history[:-1]) + graph.PLATEAU_GAIN
    # a real gain is not a plateau
    assert not 75.0 <= 71.8 + graph.PLATEAU_GAIN


def test_earlier_review_results_reach_the_editing_plan(monkeypatch):
    from agents import editing_director as ED
    monkeypatch.setattr(ED._LN, "editorial_guidance",
                        lambda store, job, orientation: f"QA NOTE {orientation}")
    monkeypatch.setattr(ED._LN, "guidance", lambda store: "")
    seen = {}

    def build_prompt(self, *args, **kwargs):
        seen["learned"] = args[11] if len(args) > 11 else kwargs.get("learned")
        seen["style"] = kwargs.get("style")
        return "prompt"
    monkeypatch.setattr(ED.EditingDirectorAgent, "_build_prompt", build_prompt)
    ctx = Mock()
    ctx.llm.complete_json.return_value = (None, LLMReply(text=""))
    clips = SimpleNamespace(orientation="horizontal")
    ED.EditingDirectorAgent()._ask_llm(ctx, Mock(), clips, [], {}, style="curiosity")
    assert seen == {"learned": "QA NOTE horizontal", "style": "curiosity"}


def test_three_styles_are_distinct_and_ranked_honestly():
    from agents import creative_hook as hook
    from agents.editing_director import EDITORIAL_STYLES
    assert set(EDITORIAL_STYLES) == set(hook.CANDIDATE_STYLES)
    assert len({text for text in EDITORIAL_STYLES.values()}) == 3
    reports = [
        {"candidate": "educational", "decision": "REWRITE", "score": 82},
        {"candidate": "transformation", "decision": "PASS", "score": 76},
        {"candidate": "curiosity", "decision": "HOLD", "score": None,
         "duration_issue": "too short"}]
    best = max(reports, key=hook.candidate_rank)
    assert best["candidate"] == "transformation"      # a pass beats a higher rewrite
    reports[1]["decision"] = "REWRITE"
    assert max(reports, key=hook.candidate_rank)["candidate"] == "educational"
    # a length failure never wins over a scored plan
    reports[2].update(decision="REWRITE", score=99)
    assert max(reports, key=hook.candidate_rank)["candidate"] == "educational"


def test_candidate_count_follows_the_setting(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setenv("AT_EDIT_CANDIDATES", "2")
    assert hook.candidate_styles() == ("educational", "transformation")
    monkeypatch.setenv("AT_EDIT_CANDIDATES", "9")
    assert hook.candidate_count() == 3
    monkeypatch.setenv("AT_EDIT_CANDIDATES", "x")
    assert hook.candidate_count() == 1


def test_only_window_fixes_are_repaired_in_place():
    from agents import creative_hook as hook
    req = SimpleNamespace(constraints={"replace_windows": [{"clip_id": "a", "start": 1, "end": 2}],
                                       "step_cap_s": 3})
    assert hook.targeted_request(req)
    req.constraints["opening_must_be_liveliest"] = True
    assert not hook.targeted_request(req)          # an opening change needs a new plan
    assert not hook.targeted_request(SimpleNamespace(constraints={"step_cap_s": 3}))


def _join_plan():
    return plan(seg(1, start=0, dur=3), seg(2, start=4, dur=3), seg(3, start=8, dur=3))


def _join_ctx(*answers):
    ctx = Mock()
    ctx.job.settings.transition_duration = 0.4
    ctx.llm.complete_json.side_effect = [(a, LLMReply(text="ok")) for a in answers]
    return ctx


def _join_clips():
    clips = Mock()
    clips.by_id.return_value = SimpleNamespace(path="a.mp4",
                                               technical=SimpleNamespace(duration=60))
    return clips


def test_each_join_is_checked_with_frames_either_side_of_the_cut(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setenv("AT_JOIN_CHECK", "on")
    asked = []

    def frames(path, times, *a, tile=256, **k):
        asked.append((tuple(round(t, 2) for t in times), tile))
        return b"x"
    monkeypatch.setattr(shot_check, "strip_jpeg", frames)
    monkeypatch.setattr(hook, "_side_by_side", lambda a, b: b"pair")
    ctx = _join_ctx({"joins": [{"id": "1>2", "continuous": True},
                               {"id": "2>3", "continuous": False, "why": "different model"}]})
    failures = hook.join_gate(ctx, Mock(), _join_clips(), _join_plan())
    assert failures == [("3", "continuity break after 2 (different model)")]
    # before the cut: the end of shot 1; after it: the start of shot 2
    assert asked[0][0][-1] < 3.0 <= asked[0][0][-1] + 0.05 and asked[1][0][0] >= 4.0
    assert all(tile == hook.JOIN_TILE for _, tile in asked)


def test_an_unclear_join_is_rechecked_at_high_resolution(monkeypatch):
    from agents import creative_hook as hook
    monkeypatch.setenv("AT_JOIN_CHECK", "on")
    tiles = []
    monkeypatch.setattr(shot_check, "strip_jpeg",
                        lambda path, times, *a, tile=256, **k: tiles.append(tile) or b"x")
    monkeypatch.setattr(hook, "_side_by_side", lambda a, b: b"pair")
    ctx = _join_ctx({"joins": [{"id": "1>2", "continuous": True},
                               {"id": "2>3", "unclear": True}]},
                    {"joins": [{"id": "2>3", "continuous": True, "unclear": False}]})
    assert hook.join_gate(ctx, Mock(), _join_clips(), _join_plan()) == []
    assert hook.JOIN_DETAIL_TILE in tiles
    # still unclear at high resolution: unverified, never a pass
    ctx = _join_ctx({"joins": [{"id": "1>2", "continuous": True},
                               {"id": "2>3", "unclear": True}]},
                    {"joins": [{"id": "2>3", "unclear": True}]})
    assert hook.join_gate(ctx, Mock(), _join_clips(), _join_plan()) == [
        ("3", "continuity break after 2 (unclear even at high resolution)")]


def test_the_teaser_lead_in_is_not_judged_as_a_build_join():
    from agents import creative_hook as hook
    from agents.artifacts import VisualHook
    from test_story_quality import _pair
    edit = _join_plan().model_copy(update={"visual_hook": VisualHook.model_validate(_pair())})
    tags = [(a[0], b[0]) for a, b in hook._join_pairs(edit)]
    assert all("1A" not in pair and "1B" not in pair for pair in tags)
    assert ("2", "3") in tags


def test_cache_keys_follow_the_answering_model(monkeypatch):
    from agents.tools import llm_tools
    for name in ("AT_PREFER_CLAUDE", "AT_VISION_MODEL", "AT_VISION_API_KEY", "AT_FALLBACK_EFFORT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    before = llm_tools.answer_identity("story")
    monkeypatch.setenv("AT_PREFER_CLAUDE", "off")
    assert llm_tools.answer_identity("story") != before
    monkeypatch.delenv("AT_PREFER_CLAUDE")
    monkeypatch.setenv("AT_FALLBACK_MODEL", "claude-other")
    assert llm_tools.answer_identity("story") != before


def test_render_parts_change_with_quality_and_renderer_version(monkeypatch):
    from agents.tools import render_tools
    from agents.tools.render_tools import compile_render_spec
    edit = _join_plan()
    base = compile_render_spec("j", "b", "s", edit)
    assert compile_render_spec("j", "b", "s", edit).segments == base.segments
    monkeypatch.setattr(render_tools, "RENDER_PARTS_VERSION", "next")
    assert compile_render_spec("j", "b", "s", edit).segments[0].cache_key != \
        base.segments[0].cache_key


def test_a_changed_prompt_is_a_new_story_cache_key():
    from agents import story
    assert story.PROMPT_VERSION.startswith("story-prompt-v6")


def test_review_calibration_scores_each_size_against_human_labels(monkeypatch, tmp_path):
    import csv
    from agents.tools import llm_tools, review_calibration as RC
    labels = tmp_path / "labels.csv"
    with open(labels, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "id", "clip_a", "end_a", "clip_b", "start_b", "human_label", "notes"])
        w.writerow(["join", "1>2", "a.mp4", 3, "a.mp4", 4, "break", ""])
        w.writerow(["join", "2>3", "a.mp4", 7, "a.mp4", 8, "", ""])      # unlabelled: skipped
    monkeypatch.setattr(shot_check, "strip_jpeg", lambda *a, tile=256, **k: b"t%d" % tile)
    monkeypatch.setattr("agents.creative_hook._side_by_side", lambda a, b: a)

    class Model:
        def available(self):
            return True

        def complete_json(self, prompt, images=None, **kw):
            small = base64.b64decode(images[0]) == b"t256"
            assert "break" not in prompt.split("Joins:")[-1]       # labels never shown
            row = {"id": "1>2", "unclear": True} if small else {"id": "1>2", "continuous": False}
            return {"joins": [row]}, LLMReply(text="ok")
    monkeypatch.setattr(llm_tools, "LLMClient", Model)
    report = RC.run(labels, tmp_path)["by_size"]
    assert report["old_144px"]["agreement"] == 0 and report["old_144px"]["unclear"] == 1
    assert report["join_270px"]["agreement"] == 1 and report["detail_540px"]["agreement"] == 1
