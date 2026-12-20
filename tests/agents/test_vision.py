"""
Vision Agent.

The LLM is injected throughout - no test needs an API key and none calls a
paid API. Everything else is real: real clips, real frame sampling, real
measured candidate windows.

The property most of these tests exist to defend: the model may choose WHICH
window matters, never WHERE it is. Timestamps come from the measurement pass.
"""

import json

import pytest

from agents.artifacts import (CandidateWindow, ClipAnalysisSet, VisionAnalysis,
                              VisionClip)
from agents.tools.llm_tools import LLMClient, LLMReply
from agents.vision_agent import VisionAgent


# ------------------------------------------------------------- helpers

def vision_llm(payload: dict | str, *, record: list | None = None,
               cross: dict | None = None) -> LLMClient:
    """A transport that answers the per-clip pass, then the cross-clip pass.

    Records what it was shown, so a test can assert the model actually
    received images and the measured window list.
    """
    calls = {"n": 0}

    def transport(prompt: str, max_tokens: int, images=None) -> LLMReply:
        calls["n"] += 1
        if record is not None:
            record.append({"prompt": prompt, "images": len(images or []),
                           "call": calls["n"]})
        is_cross = "Decide how they fit together" in prompt
        body = cross if (is_cross and cross is not None) else payload
        text = body if isinstance(body, str) else json.dumps(body)
        return LLMReply(text=text, tokens_in=300, tokens_out=120, usd=0.002)

    return LLMClient(transport=transport)


GOOD = {
    "summary": "hands kneading dough on a floured board",
    "subjects": ["hands", "dough", "board"],
    "actions": ["kneading", "folding"],
    "scene_description": "a home kitchen counter",
    "interesting_moments": [{"at": 2.0, "what": "the dough folds over"}],
    "hook_score": 72, "visual_quality": 80,
    "chosen_window": 0, "window_rationale": "the fold is clearest here",
    "confidence": 85, "notes": "",
}


def run(ctx, clip_set, tracer_span, revision=0):
    agent = VisionAgent()
    with tracer_span(ctx, "vision") as span:
        return agent.execute(ctx, span, clip_set=clip_set, revision=revision)


# ------------------------------------------------- 1. artifact schema

def test_vision_is_a_registered_artifact_kind():
    from agents.artifacts import Artifact
    art = Artifact[VisionAnalysis](
        job_id="j", kind="VisionAnalysis", produced_by="vision",
        payload=VisionAnalysis())
    assert art.kind == "VisionAnalysis"


def test_the_artifact_is_immutable_like_every_other():
    from pydantic import ValidationError
    v = VisionAnalysis(domain="cooking")
    with pytest.raises(ValidationError):
        v.domain = "travel"


def test_scores_are_range_checked_by_the_schema():
    from pydantic import ValidationError
    for bad in (-1, 101):
        with pytest.raises(ValidationError):
            VisionClip(clip_id="a.mp4", hook_score=bad)
        with pytest.raises(ValidationError):
            VisionClip(clip_id="a.mp4", confidence=bad)


def test_a_candidate_window_must_describe_a_real_range():
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        CandidateWindow(index=0, start=-1.0, end=4.0, duration=5.0,
                        mean_ydif=1.0, score=1.0)
    with pytest.raises(ValidationError):
        CandidateWindow(index=0, start=0.0, end=4.0, duration=0.0,
                        mean_ydif=1.0, score=1.0)


# ------------------------------------------- 2. a valid semantic response

def test_a_good_reply_is_used_and_the_artifact_is_live(director_ctx,
                                                       tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD, cross={"order": [], "hook": None,
                                      "duplicates": [], "story": "a story"})
    art = run(ctx, clip_set, tracer_span)

    assert art.kind == "VisionAnalysis"
    assert art.produced_by == "vision"
    assert art.payload.live is True
    assert art.payload.analysed_clips
    c = art.payload.analysed_clips[0]
    assert c.summary.startswith("hands kneading")
    assert c.subjects == ["hands", "dough", "board"]
    assert c.actions == ["kneading", "folding"]
    assert c.hook_score == 72 and c.visual_quality == 80
    assert art.cost.tokens_in > 0, "token usage must reach the artifact"


def test_the_model_is_actually_shown_frames(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    seen: list = []
    ctx.llm = vision_llm(GOOD, record=seen)
    run(ctx, clip_set, tracer_span)

    per_clip = [s for s in seen if s["images"] > 0]
    assert per_clip, "the model was never sent an image"
    assert all(s["images"] >= 1 for s in per_clip)
    # the cross-clip pass is text only - no point paying for images twice
    cross = [s for s in seen if "Decide how they fit together" in s["prompt"]]
    assert all(s["images"] == 0 for s in cross)


def test_the_prompt_is_domain_neutral(director_ctx, tracer_span):
    """It must work for cooking, travel, sport - anything."""
    ctx, clip_set = director_ctx
    ctx.job = ctx.job.model_copy(update={
        "settings": ctx.job.settings.model_copy(
            update={"domain": "a trail run in the Lake District"})})
    seen: list = []
    ctx.llm = vision_llm(GOOD, record=seen)
    run(ctx, clip_set, tracer_span)

    prompt = seen[0]["prompt"]
    assert "a trail run in the Lake District" in prompt
    assert "LEGO" not in prompt, "a domain assumption leaked into the prompt"


def test_an_unspecified_domain_says_so_rather_than_guessing(director_ctx,
                                                            tracer_span):
    ctx, clip_set = director_ctx
    assert ctx.job.settings.domain == ""
    seen: list = []
    ctx.llm = vision_llm(GOOD, record=seen)
    run(ctx, clip_set, tracer_span)
    assert "unspecified subject" in seen[0]["prompt"]
    assert "LEGO" not in seen[0]["prompt"]


# ------------------------------- 7. deterministic timestamp protection

def test_the_model_is_offered_measured_windows_to_choose_from(director_ctx,
                                                              tracer_span):
    ctx, clip_set = director_ctx
    seen: list = []
    ctx.llm = vision_llm(GOOD, record=seen)
    run(ctx, clip_set, tracer_span)
    prompt = seen[0]["prompt"]
    assert "MEASURED WINDOWS" in prompt
    assert "may NOT invent your" in prompt
    assert "[0]" in prompt, "no candidate window was offered"


def test_a_chosen_window_resolves_to_MEASURED_timestamps(director_ctx,
                                                         tracer_span):
    """The core safety property of this agent."""
    from agents.tools import select_tools as ST

    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    art = run(ctx, clip_set, tracer_span)

    for c in art.payload.analysed_clips:
        w = c.best_window()
        if w is None:
            continue
        clip = clip_set.by_id(c.clip_id)
        measured = ST.candidate_windows(clip)
        assert any(abs(m["start"] - w.start) < 1e-6
                   and abs(m["end"] - w.end) < 1e-6 for m in measured), (
            "the stored window is not one the measurement pass produced")
        assert 0 <= w.start < w.end <= clip.technical.duration + 0.01


def test_an_out_of_range_window_index_is_discarded(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm({**GOOD, "chosen_window": 99})
    art = run(ctx, clip_set, tracer_span)
    for c in art.payload.analysed_clips:
        assert c.chosen_window is None, "an invented index was accepted"
        # and it still falls back to the best MEASURED window
        assert c.best_window() is not None


@pytest.mark.parametrize("bad", ["two", None, -1, 3.7, {"a": 1}, [0]])
def test_a_non_index_window_choice_is_discarded(director_ctx, tracer_span,
                                                bad):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm({**GOOD, "chosen_window": bad})
    art = run(ctx, clip_set, tracer_span)
    for c in art.payload.analysed_clips:
        assert c.chosen_window in (None, 0, 1, 2, 3)


def test_moment_timestamps_are_clamped_to_the_real_duration(director_ctx,
                                                            tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm({**GOOD, "interesting_moments": [
        {"at": 99999, "what": "beyond the end"},
        {"at": -5, "what": "before the start"},
        {"at": "nonsense", "what": "unparseable"},
    ]})
    art = run(ctx, clip_set, tracer_span)
    for c in art.payload.analysed_clips:
        dur = clip_set.by_id(c.clip_id).technical.duration
        for m in c.interesting_moments:
            assert 0.0 <= m.at <= dur, f"{m.at} escapes the clip"


# --------------------------------- 3/4/5. malformed and hostile replies

@pytest.mark.parametrize("reply", [
    "not json at all", "{ broken", "[1,2,3]", "null", '"a string"',
])
def test_a_malformed_reply_marks_the_clip_unanalysed(director_ctx,
                                                     tracer_span, reply):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(reply)
    art = run(ctx, clip_set, tracer_span)
    assert art.payload.analysed_clips == []
    assert art.degraded is True
    assert art.payload.live is False, "a failed pass must not read as live"
    # the measured windows survive - downstream keeps the timing data
    for c in art.payload.clips.values():
        assert c.candidate_windows


def test_a_transport_failure_falls_back_cleanly(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = LLMClient(transport=lambda p, m, i=None:
                        LLMReply(text="", error="HTTPError: 503"))
    art = run(ctx, clip_set, tracer_span)
    assert art.degraded is True
    assert art.payload.live is False
    assert any("503" in (c.failure or "") for c in art.payload.clips.values())


def test_a_hallucinated_clip_id_in_the_cross_pass_is_dropped(director_ctx,
                                                             tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD, cross={
        "order": ["ghost.mp4", "phantom.mp4"],
        "hook": "ghost.mp4",
        "duplicates": [["ghost.mp4", "phantom.mp4"]],
        "story": "invented",
    })
    art = run(ctx, clip_set, tracer_span)
    known = set(art.payload.clips)
    assert art.payload.hook_clip in (None, *known)
    assert all(a in known and b in known for a, b in art.payload.duplicates)
    assert all(n in known for n in art.payload.ordering_signal)


def test_a_partial_ordering_is_rejected_outright(director_ctx, tracer_span):
    """Half an order is not an order."""
    ctx, clip_set = director_ctx
    first = next(iter(clip_set.usable_clips)).clip_id
    ctx.llm = vision_llm(GOOD, cross={"order": [first], "hook": None,
                                      "duplicates": [], "story": ""})
    art = run(ctx, clip_set, tracer_span)
    if len(art.payload.clips) > 1:
        assert art.payload.ordering_signal == []


def test_oversized_text_fields_are_truncated(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm({**GOOD, "summary": "x" * 5000,
                          "notes": "y" * 5000,
                          "subjects": ["z" * 500] * 50})
    art = run(ctx, clip_set, tracer_span)
    for c in art.payload.analysed_clips:
        assert len(c.summary) <= 200
        assert len(c.notes) <= 200
        assert len(c.subjects) <= 8
        assert all(len(s) <= 60 for s in c.subjects)


def test_model_output_never_becomes_a_path_or_command(director_ctx,
                                                      tracer_span):
    """Hostile strings must stay inert data."""
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm({**GOOD,
                          "summary": "; rm -rf / #",
                          "scene_description": "../../etc/passwd",
                          "subjects": ["$(whoami)", "`id`"],
                          "window_rationale": "drop table artifacts;--"})
    art = run(ctx, clip_set, tracer_span)
    for c in art.payload.analysed_clips:
        # stored verbatim as text, and nothing consumes it as anything else
        assert isinstance(c.summary, str)
        w = c.best_window()
        if w:
            assert isinstance(w.start, float) and isinstance(w.end, float)


# ------------------------------------------------- 6. fallback behaviour

def test_no_llm_produces_measurements_only_and_says_so(director_ctx,
                                                       tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = LLMClient()                       # no key, no transport
    assert ctx.llm.available() is False

    art = run(ctx, clip_set, tracer_span)
    assert art.payload.live is False
    assert art.degraded is True
    assert art.confidence == 0.0
    assert "measurements only" in art.fallback_used
    assert art.payload.analysed_clips == []
    # the useful half still lands
    for c in art.payload.clips.values():
        assert c.candidate_windows, "measured windows were lost"
    fb = [d for d in art.decisions if d.decided_by == "fallback"]
    assert fb and "not performed" in fb[0].chose


def test_the_fallback_still_gives_downstream_a_usable_window(director_ctx,
                                                             tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = LLMClient()
    art = run(ctx, clip_set, tracer_span)
    for c in art.payload.clips.values():
        w = c.best_window()
        assert w is not None and w.end > w.start


# ------------------------------------------------ 8. input-hash caching

def test_identical_inputs_reuse_the_artifact(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    first = run(ctx, clip_set, tracer_span)
    again = run(ctx, clip_set, tracer_span, revision=1)
    assert again.artifact_id == first.artifact_id, "vision re-ran needlessly"
    rows = ctx.tracer.for_job(ctx.job.job_id)
    assert any(r["status"] == "skipped" for r in rows)


def test_changing_the_domain_invalidates_the_cache(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    first = run(ctx, clip_set, tracer_span)
    ctx.job = ctx.job.model_copy(update={
        "settings": ctx.job.settings.model_copy(update={"domain": "baking"})})
    second = run(ctx, clip_set, tracer_span, revision=1)
    assert second.artifact_id != first.artifact_id
    assert second.inputs_hash != first.inputs_hash


def test_no_second_cache_mechanism_was_invented(director_ctx, tracer_span):
    """It must use the existing store.get_by_inputs path."""
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    art = run(ctx, clip_set, tracer_span)
    assert art.inputs_hash
    assert ctx.store.get_by_inputs(ctx.job.job_id, "VisionAnalysis",
                                   art.inputs_hash, VisionAnalysis) is not None


# ------------------------------------------ 9. trace and decision records

def test_the_trace_shows_the_deterministic_tools_that_ran(director_ctx,
                                                          tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    run(ctx, clip_set, tracer_span)
    rows = ctx.tracer.for_job(ctx.job.job_id)
    tools = {t["tool"] for r in rows for t in r["tool_calls"]}
    assert "select.candidate_windows" in tools, "windows were not measured"
    assert "probe.sample_frames" in tools, "frames were not sampled"
    assert "llm.complete_json" in tools


def test_decisions_are_recorded_and_attributed_to_the_model(director_ctx,
                                                            tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD, cross={"order": [], "hook": None,
                                      "duplicates": [],
                                      "story": "knead, rest, roll"})
    art = run(ctx, clip_set, tracer_span)
    assert art.decisions
    assert any(d.decided_by == "llm" for d in art.decisions)
    for d in art.decisions:
        assert d.what and d.why
        assert 0.0 <= d.confidence <= 1.0


def test_a_window_choice_is_recorded_as_a_decision(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    art = run(ctx, clip_set, tracer_span)
    picked = [d for d in art.decisions
              if d.what == "Strongest measured window per clip"]
    assert picked, "the window choice was not recorded"
    assert "cannot author a timestamp" in picked[0].why


def test_the_artifact_keeps_the_standard_envelope(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    art = run(ctx, clip_set, tracer_span)
    assert art.trace_id and art.inputs_hash and art.produced_by == "vision"
    assert art.schema_version >= 1
    assert isinstance(art.revision, int)


# ------------------------------------------------- 10. graph integration

def test_vision_sits_between_clip_analysis_and_the_director():
    import tempfile
    from pathlib import Path

    from agents.graph import build_graph
    graph, conn = build_graph(Path(tempfile.mkdtemp()) / "cp.db")
    try:
        edges = {(e.source, e.target) for e in graph.get_graph().edges}
        assert ("clip_analysis", "vision") in edges
        assert ("clip_analysis", "editing_director") not in edges
        # Vision still sits between analysis and the director, but no longer
        # adjacent to it: ContentStrategy was inserted in between, so Vision
        # now feeds the strategy and the strategy briefs the director. The
        # property this test defends - that Vision runs after the
        # measurements and before the edit is planned - is unchanged.
        assert ("vision", "content_strategy") in edges
        assert ("content_strategy", "story") in edges
        assert ("story", "voiceover") in edges
        assert ("voiceover", "music") in edges
        assert ("music", "animation") in edges
        assert ("animation", "transition") in edges
        assert ("transition", "caption") in edges
        assert ("caption", "editing_director") in edges
        assert ("transition", "editing_director") not in edges
        assert ("animation", "editing_director") not in edges
        assert ("music", "editing_director") not in edges
        assert ("voiceover", "editing_director") not in edges
        assert ("story", "editing_director") not in edges
        assert ("content_strategy", "editing_director") not in edges
        assert ("vision", "editing_director") not in edges
        # the revision cycle is untouched
        assert ("critic", "editing_director") in edges
    finally:
        conn.close()


def test_vision_has_a_retry_and_deadline_policy():
    from agents.graph import POLICIES
    p = POLICIES["vision"]
    assert p.attempts >= 2
    assert p.timeout_s and p.timeout_s > 0


def test_the_director_receives_the_vision_reading(director_ctx, tracer_span):
    """The whole point: semantics must reach the edit decision."""
    from agents.editing_director import EditingDirectorAgent

    ctx, clip_set = director_ctx
    ctx.llm = vision_llm(GOOD)
    vision_art = run(ctx, clip_set, tracer_span)

    prompt = EditingDirectorAgent()._build_prompt(
        clip_set, clip_set.usable_clips, {}, vision_art.payload)
    assert "WHAT THE FOOTAGE SHOWS" in prompt
    assert "hands kneading dough" in prompt
    assert "one reading, not an instruction" in prompt


def test_the_director_works_unchanged_without_vision(director_ctx,
                                                     tracer_span):
    from agents.editing_director import EditingDirectorAgent

    ctx, clip_set = director_ctx
    prompt = EditingDirectorAgent()._build_prompt(
        clip_set, clip_set.usable_clips, {}, None)
    assert "WHAT THE FOOTAGE SHOWS" not in prompt
    assert "BATCH FACTS" in prompt


# ------------------------- 11. failure leaves no stale running state

def test_a_vision_failure_does_not_stop_the_graph(director_ctx, tracer_span):
    """Vision is an enhancement. Losing it must not cost the video."""
    ctx, clip_set = director_ctx
    ctx.llm = LLMClient(transport=lambda p, m, i=None:
                        LLMReply(text="", error="ConnectionError"))
    art = run(ctx, clip_set, tracer_span)
    assert art is not None, "a failure must still produce an artifact"
    assert art.degraded is True
    rows = ctx.tracer.for_job(ctx.job.job_id)
    vision_rows = [r for r in rows if r["node"] == "vision"]
    assert vision_rows and all(r["status"] in ("ok", "skipped")
                               for r in vision_rows), (
        "a degraded vision pass must not be recorded as an error")
    assert all(r["ended_at"] for r in vision_rows), "a node was left open"


def test_an_exception_inside_vision_is_caught_by_the_graph_node(monkeypatch):
    """node_vision must swallow, log and continue - not propagate."""
    from agents import graph as G

    def boom(*a, **kw):
        raise RuntimeError("vision exploded")

    monkeypatch.setattr(G, "_run_node", boom)

    class FakeStore:
        def get(self, *a, **kw):
            class A:
                artifact_id = "art_x"
                payload = ClipAnalysisSet(clips=[], orientation="horizontal",
                                          canvas=(1920, 1080),
                                          target_seconds=10.0)
            return A()

    class FakeRT:
        store = FakeStore()
        log: list = []

    monkeypatch.setattr(G, "runtime_for", lambda _j: FakeRT())
    out = G.node_vision({"job_id": "j", "attempt": 1})
    assert out["vision_id"] is None
    assert "vision exploded" in out["vision_failed"]
    assert FakeRT.log, "the failure was not logged"


# ============================ a busy provider is not an unusable model
#
# Run 2cf39b516a5f, 16 Oct. Gemini answered every vision call with
#
#     HTTP 503 - "This model is currently experiencing high demand.
#                 Spikes in demand are usually temporary."
#
# six times per clip, through every retry. Correct behaviour from here
# on: no semantics, measurements kept, artifact degraded. The whole run
# cascaded off it - ContentStrategy had no footage to judge, Story wrote
# no beats, and the cut was assembled from motion alone.
#
# What was wrong was the WORDING. `fallback_used` said
#
#     measurements only (the model produced nothing usable)
#
# while the true cause sat one field away in `failures`. That phrasing
# describes a model that answered badly, and `store.is_transient` reads
# these strings to decide what may be cached - so a temporary outage was
# filed as a permanent fact about this job, and every later run of it
# would have been served the vision-less analysis from cache long after
# the provider recovered.
#
# "Spikes in demand are usually temporary" is the provider telling us to
# ask again. The artifact has to carry that sentence, not bury it.

from agents.store import is_transient                          # noqa: E402


def _refusing(status: int, reason: str, body: str = "") -> LLMClient:
    import urllib.error

    def transport(prompt, max_tokens, images=None):
        exc = urllib.error.HTTPError("https://v/x", status, reason, {}, None)
        return LLMReply(text="", error=f"HTTPError: {exc}{body}")

    return LLMClient(transport=transport)


def test_a_503_is_reported_as_a_busy_provider(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = _refusing(503, "Service Unavailable")

    art = run(ctx, clip_set, tracer_span)

    assert art.degraded is True
    assert art.payload.live is False
    assert "503" in art.fallback_used, art.fallback_used
    for c in art.payload.clips.values():
        assert c.candidate_windows, "the measured half must survive"


def test_a_busy_provider_is_not_cached_as_this_jobs_answer(director_ctx,
                                                            tracer_span):
    """The consequence that made the wording matter."""
    ctx, clip_set = director_ctx
    ctx.llm = _refusing(503, "Service Unavailable")
    art = run(ctx, clip_set, tracer_span)

    assert is_transient(art.fallback_used), (
        f"{art.fallback_used!r} must be re-asked once the provider "
        f"recovers, not served from cache for ever")


def test_a_rate_limit_is_treated_the_same_way(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = _refusing(429, "Too Many Requests")
    art = run(ctx, clip_set, tracer_span)
    assert is_transient(art.fallback_used), art.fallback_used


def test_a_model_that_answers_badly_is_still_this_jobs_answer(director_ctx,
                                                               tracer_span):
    """The distinction has to cut both ways, or everything becomes
    transient and nothing is ever cached. A model that returns prose on
    these frames will return prose on them again."""
    ctx, clip_set = director_ctx
    ctx.llm = vision_llm("I'm afraid I can't see the images.")

    art = run(ctx, clip_set, tracer_span)

    assert art.degraded is True
    assert not is_transient(art.fallback_used or ""), art.fallback_used


def test_no_llm_at_all_is_not_transient_either(director_ctx, tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = LLMClient()
    art = run(ctx, clip_set, tracer_span)
    assert not is_transient(art.fallback_used or ""), art.fallback_used


# ====================== learning the provider is down, once per run
#
# The same run, 2cf39b516a5f. The vision span took 268 SECONDS on two
# clips while the studio showed "Analyzing your footage" and nothing
# else, and the person shut the server down believing it had hung.
#
# Roughly 154s of that was futile. Gemini refused every call; the agent
# spent its six retries and 63s of backoff on the first clip learning
# that, then spent the same six retries and the same 63s on the second
# clip learning it again. The patience is deliberate and right - a clip
# refused here is a clip nothing downstream can ground a beat in - but
# it is patience with THIS CLIP. Nothing about the second clip was going
# to change a provider that is down.
#
# The daily-quota path already works this way: a model whose day is
# spent is not asked again, it is replaced. This is the same rule for
# the same reason, scoped to one run: the first clip pays full price for
# the finding, the rest are told.
#
# Deliberately narrow:
#   * only a TRANSPORT refusal trips it - a model that returns prose on
#     one clip may well describe the next one perfectly;
#   * the measured half of every clip still lands, as before;
#   * nothing is cached beyond this run.

def test_a_dead_provider_is_learned_once_not_once_per_clip(director_ctx,
                                                            tracer_span):
    ctx, clip_set = director_ctx
    ctx.llm = _refusing(503, "Service Unavailable")
    calls = []
    inner = ctx.llm._transport

    def counting(prompt, max_tokens, images=None):
        calls.append(1)
        return inner(prompt, max_tokens, images)

    ctx.llm._transport = counting
    n_clips = len(clip_set.usable_clips)
    assert n_clips >= 2, "this test needs more than one clip to say anything"

    run(ctx, clip_set, tracer_span)

    assert len(calls) < n_clips, (
        f"{len(calls)} call(s) for {n_clips} clips - the second clip paid "
        f"full price for a fact the first had already established")


def test_the_skipped_clips_still_carry_their_measurements(director_ctx,
                                                           tracer_span):
    """Giving up on semantics must not give up on the useful half."""
    ctx, clip_set = director_ctx
    ctx.llm = _refusing(503, "Service Unavailable")
    art = run(ctx, clip_set, tracer_span)

    assert len(art.payload.clips) == len(clip_set.usable_clips)
    for c in art.payload.clips.values():
        assert c.candidate_windows, f"{c.clip_id} lost its measured windows"


def test_a_skipped_clip_says_why_it_was_skipped(director_ctx, tracer_span):
    """Not "the model produced nothing" - it was never asked, and the
    reason it was never asked has to be in the artifact."""
    ctx, clip_set = director_ctx
    ctx.llm = _refusing(503, "Service Unavailable")
    art = run(ctx, clip_set, tracer_span)

    said = " ".join(f or "" for f in
                    (c.failure for c in art.payload.clips.values()))
    assert "503" in said or "provider" in said.lower(), said


def test_a_bad_answer_on_one_clip_does_not_skip_the_others(director_ctx,
                                                            tracer_span):
    """The sharp edge. A model that cannot describe a dark clip may
    describe a bright one perfectly, and must be given the chance."""
    ctx, clip_set = director_ctx
    calls = []
    good = json.dumps({"summary": "a motor turning", "subjects": ["motor"],
                       "actions": ["turning"], "hook_score": 70,
                       "visual_quality": 70, "confidence": 80,
                       "best_window": 1, "interesting_moments": []})

    def transport(prompt, max_tokens, images=None):
        calls.append(1)
        return LLMReply(text="I cannot tell what this is."
                        if len(calls) == 1 else good,
                        tokens_in=10, tokens_out=10)

    ctx.llm = LLMClient(transport=transport)
    n_clips = len(clip_set.usable_clips)

    run(ctx, clip_set, tracer_span)

    assert len(calls) >= n_clips, (
        "a model that answered badly once is still worth asking again")

# Dense timing for hands-on assembly. The LLM never supplies source times.

def _temporal_strip():
    from agents.tools.temporal import Strip
    return Strip(tuple(i / 2 for i in range(12)), b"frames")


def test_temporal_connection_requires_visible_release_and_later_proof():
    from agents.tools.temporal import event_from
    entry = {"part": "blue plate", "pickup": 2, "contact": 4,
             "release": 6, "result": 8, "joined": True}
    event = event_from(entry, _temporal_strip(), 6)
    assert event.at == 1.5 and event.sequence.kind == "attachment"
    assert event.sequence.release == 2.5 and event.sequence.result == 3.5
    for key in ("release", "result", "joined"):
        partial = event_from({**entry, key: None}, _temporal_strip(), 6)
        assert partial.sequence.kind == "contact"
        assert "not verified" in partial.what
    for invalid in (0, -1, 13, True, 4.5, 'four', 6, 7):
        assert event_from({**entry, "contact": invalid}, _temporal_strip(), 6) is None
    assert event_from(entry, _temporal_strip(), 2) is None


def test_temporal_manual_motion_is_not_motor_evidence():
    from agents.tools.temporal import event_from
    row = {"part": "yellow propeller", "motion": [3, 6], "drive": "hand"}
    result = event_from(row, _temporal_strip(), 6)
    assert result.sequence.kind == "manual_demo" and "by hand" in result.what
    assert event_from({**row, "motion": [6, 3]}, _temporal_strip(), 6) is None
    assert event_from({**row, "drive": "unclear"}, _temporal_strip(), 6) is None


def test_temporal_window_preserves_result_and_respects_rejections():
    from agents.tools.temporal import event_from, action_window
    from conftest import make_clip_analysis
    clip = make_clip_analysis('a.mov', duration=9)
    event = event_from({"part": "green plate", "contact": 2, "release": 6,
                        "result": 9, "joined": True}, _temporal_strip(), 9)
    a, b, score, notes = action_window(clip, event, [], 6)
    assert 0 <= a <= event.sequence.contact < event.sequence.result <= b <= 9
    assert action_window(clip, event, [(1, 2)], 6) is None
    assert action_window(clip, event, [], 3) is None


def test_long_form_window_widens_around_the_whole_action():
    # 17 Jul long video: every action came back as a 2.5-3.2s window although
    # the editor asked for 4.5-5.5s, so 12 beats could only make 22s.
    from agents.tools.temporal import Strip, event_from, action_window
    from conftest import make_clip_analysis
    clip = make_clip_analysis('a.mov', duration=60)
    strip = Strip(tuple(30 + i / 2 for i in range(12)), b"frames")
    event = event_from({"part": "blue brick", "contact": 2, "release": 4,
                        "result": 5, "joined": True}, strip, 60)
    seq = event.sequence
    short = action_window(clip, event, [], 6)
    a, b, _, _ = action_window(clip, event, [], 6, want=5.5)
    assert round(b - a, 2) == 5.5 > round(short[1] - short[0], 2)
    assert a <= seq.start and b >= seq.end            # action stays whole
    assert b - seq.end > seq.start - a                # more hold after it
    # never longer than the cap, never into used footage
    a, b, _, _ = action_window(clip, event, [], 4.0, want=5.5)
    assert round(b - a, 2) == 4.0
    used = [(seq.end + 0.5, seq.end + 10)]
    a, b, _, _ = action_window(clip, event, used, 6, want=5.5)
    assert b <= used[0][0] + 0.001 and a <= seq.start


def test_temporal_flat_or_empty_input_does_not_invent_activity():
    from agents.tools.temporal import centres
    assert centres([], [], 20, 3) == []
    assert centres([0, 1, 2], [0, 0, 0], 12, 3) == []
    times = [i/10 for i in range(1000)]
    scores = [8 if 15 < t < 17 or 70 < t < 72 else 0.2 for t in times]
    windows = centres(times, scores, 100, 2)
    assert len(windows) == 2 and 15 <= windows[0] <= 18 and 70 <= windows[1] <= 73


def test_temporal_decoder_measures_frames_before_downsampling(lively_clip):
    from agents.tools.temporal import scan
    strips, measured = scan(lively_clip, 6, 1)
    assert measured == 180
    assert len(strips) == 1 and len(strips[0].times) == 12
    assert strips[0].times[0] >= 0 and strips[0].times[-1] < 6
    assert strips[0].jpeg.startswith(b"\xff\xd8")


def test_temporal_missing_rows_are_not_misattributed():
    from agents.tools.temporal import label
    from unittest.mock import Mock
    model = Mock()
    model.complete_json.return_value = ({"events": [{"part": "hub", "pickup": 1}]}, None)
    events, reviewed, cost = label(model, Mock(), [_temporal_strip(), _temporal_strip()], 6)
    assert not events and not reviewed


def test_placement_needs_corroboration_for_same_time_range():
    from agents.tools.temporal import event_from, verify_placements
    from unittest.mock import Mock
    strip = _temporal_strip()
    first = event_from({"part": "yellow plate", "contact": 2, "release": 6,
                        "result": 9, "joined": True}, strip, 6)
    model = Mock()
    for response in (None, {"contact": 1, "release": 2, "result": 3},
                     {"contact": 2, "release": 6, "result": 6}):
        model.complete_json.return_value = ({"verified": [response]}, None)
        verified, _ = verify_placements(model, Mock(), [(first, strip)], 6)
        assert verified == []
    model.complete_json.return_value = ({"verified": [
        {"contact": 2, "release": 6, "result": 8}]}, None)
    verified, _ = verify_placements(model, Mock(), [(first, strip)], 6)
    assert len(verified) == 1 and verified[0].sequence.result == 3.5


def test_sequence_is_handed_to_editor_and_rewrite():
    from types import SimpleNamespace
    from unittest.mock import Mock
    from agents import creative_hook
    from agents.artifacts import VisionClip, ClipAnalysisSet
    from agents.editing_director import EditingDirectorAgent
    from agents.tools.temporal import event_from, merge
    from conftest import make_clip_analysis
    clip = make_clip_analysis("a.mov", duration=20)
    clips = ClipAnalysisSet(clips=[clip], canvas=(1280, 720), orientation="horizontal", target_seconds=15)
    moment = event_from({"part": "plate", "contact": 2, "release": 6,
                         "result": 8, "joined": True}, _temporal_strip(), 20)
    view = merge(VisionClip(clip_id=clip.clip_id), [moment], 600, 1)
    vision = SimpleNamespace(for_clip=lambda _: view)
    story = SimpleNamespace(beats=[
        SimpleNamespace(index=1, role="hook", narrative="opening", clip_id=clip.clip_id, moment_ref=None),
        SimpleNamespace(index=2, role="develop", narrative="placement", clip_id=clip.clip_id, moment_ref=0)])
    request = {"segments": [{"clip_id": clip.clip_id, "beat_index": n, "target_seconds": 3}
                            for n in (1,2)]}
    def screen(*args, **kw):
        return (10.0,13.0,5.0,[])
    shots, _ = EditingDirectorAgent()._segments_from_proposal(
        Mock(), clips, request, {}, screen=screen, vision=vision, story=story, cut_cap=6)
    assert len(shots) == 2
    assert shots[1].start <= moment.sequence.contact < moment.sequence.result <= shots[1].end
    options = creative_hook.alternative_windows(SimpleNamespace(segments=shots[:1]), clips,
                                                 {}, vision=vision)
    assert any(s.reason.startswith("temporal:") for s, fresh in options.values() if fresh)


def test_temporal_long_clip_decodes_only_the_strip_windows(monkeypatch):
    """A long clip reuses the clip-analysis motion series; ffmpeg sees only
    short windows around the chosen moments, never the whole clip."""
    import subprocess
    from types import SimpleNamespace
    from agents.tools import temporal
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(stdout=b"", stderr=b"")   # no frames: no strips
    monkeypatch.setattr(temporal.subprocess, "run", fake_run)
    fps, duration = 10.0, 3600.0
    series = [8.0 if int(i / fps) % 300 in range(40, 43) else 0.2
              for i in range(int(duration * fps))]
    strips, measured = temporal.scan("clip.mov", duration, 8, motion=(series, fps))
    assert measured == len(series) and strips == []
    assert 1 <= len(calls) <= 8
    spans = [float(c[c.index("-t") + 1]) for c in calls]
    assert all(abs(s - temporal.SPAN) < 1e-6 for s in spans)
    assert sum(spans) < 60   # versus 3600 s for a full decode


def test_temporal_windowed_strips_map_panels_to_clip_time(lively_clip, monkeypatch):
    from agents.tools import temporal
    monkeypatch.setattr(temporal, "WINDOWED_AFTER", 1.0)
    series = [0.2] * 30 + [9.0] * 10 + [0.2] * 20      # 10 samples/s over 6 s
    strips, measured = temporal.scan(lively_clip, 6, 1, motion=(series, 10.0))
    assert measured == 60
    assert len(strips) == 1 and len(strips[0].times) == 12
    assert 0 <= strips[0].times[0] < strips[0].times[-1] < 6
    assert strips[0].jpeg.startswith(b"\xff\xd8")


def test_temporal_without_a_usable_series_falls_back_to_a_full_scan(lively_clip, monkeypatch):
    from agents.tools import temporal
    monkeypatch.setattr(temporal, "WINDOWED_AFTER", 1.0)
    strips, measured = temporal.scan(lively_clip, 6, 1, motion=([1.0, 2.0], 10.0))
    assert measured == 180          # every decoded frame, as before
