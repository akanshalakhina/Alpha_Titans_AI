"""
CheckAgent contract tests (Stage 1): the eleven Groq-backed agents.

What every reasoning agent promises, checked the same way for each one:

  1. a usable model reply is USED - the artifact is live, not degraded, it
     parses into the agent's own Pydantic payload, and the trace shows the
     model call and the tokens it cost
  2. a failed or unusable reply is SURVIVED - rate limit, server error,
     content filter, context overflow, a reply cut off mid-stream, a reply
     that is not JSON, an empty reply: the agent returns a valid artifact,
     marks it degraded, names its fallback, and does not crash

The model is a CheckAgent `MockLLM` behind the `LLMClient(transport=...)`
hook every agent already accepts; see _checkagent_bridge.py. No key, no
network. Inputs and model replies are borrowed from each agent's own test
module, so the two suites cannot drift apart on what "a good reply" is.

Skipped as a whole when CheckAgent is not installed
(pip install -r requirements-dev.txt).
"""
from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from typing import Callable

import pytest

pytest.importorskip("checkagent")

from checkagent.eval.assertions import assert_output_schema  # noqa: E402
from checkagent.mock.fault import FaultInjector  # noqa: E402
from checkagent.mock.llm import MockLLM  # noqa: E402

from agents import artifacts as A  # noqa: E402
from agents.tools.llm_tools import LLMClient  # noqa: E402

from _checkagent_bridge import last_run, transport_from  # noqa: E402

# each agent's own test module: its `run` helper, input builders and GOOD reply
import test_animation as t_anim  # noqa: E402
import test_caption as t_cap  # noqa: E402
import test_content_strategy as t_cs  # noqa: E402
import test_music as t_music  # noqa: E402
import test_research as t_res  # noqa: E402
import test_story as t_story  # noqa: E402
import test_thumbnail as t_thumb  # noqa: E402
import test_title as t_title  # noqa: E402
import test_transition as t_trans  # noqa: E402
import test_voiceover as t_vo  # noqa: E402

MODEL_DOMAIN = "model engineering"


# ------------------------------------------------------------ the table

@dataclass(frozen=True)
class Case:
    agent: str                    # agent id, as it appears in the trace
    payload: type                 # the Pydantic payload it must produce
    reply: dict                   # a reply the agent accepts as usable
    call: Callable                # (env) -> Artifact
    domain: str = MODEL_DOMAIN

    def __str__(self):
        return self.agent


class Env:
    """What a case needs: the context, the clip set, the span opener, and
    the per-test helpers (tmp_path, monkeypatch, a clip to copy)."""

    def __init__(self, ctx, clip_set, tracer_span, tmp_path, monkeypatch,
                 lively_clip):
        self.ctx, self.clip_set, self.span = ctx, clip_set, tracer_span
        self.tmp_path, self.monkeypatch = tmp_path, monkeypatch
        self.lively_clip = lively_clip


def _thumbnail(e: Env):
    build = e.tmp_path / "build"
    build.mkdir(exist_ok=True)
    e.ctx.job = e.ctx.job.model_copy(update={"build_dir": str(build)})
    video = e.tmp_path / "attempt_01.mp4"
    shutil.copy2(e.lively_clip, video)
    return t_thumb.run(e.ctx, e.span, video)


def _research(e: Env):
    t_res.patch_search(e.monkeypatch, t_res.ok_results)
    return t_res.run(e.ctx, e.span)


ED_REPLY = {"strategy": "open on motion, settle after",
            "opening_rationale": "busiest material opens strong",
            "segments": [{"clip_id": "02_lively.mp4", "target_seconds": 5.0,
                          "reason": "busiest material, opens strong"},
                         {"clip_id": "01_calm.mp4", "target_seconds": 4.0,
                          "reason": "lets the eye settle"}],
            "rejected": []}


def _editing_director(e: Env):
    from agents.editing_director import EditingDirectorAgent
    with e.span(e.ctx, "editing_director") as span:
        return EditingDirectorAgent().execute(e.ctx, span,
                                              clip_set=e.clip_set,
                                              revision=0,
                                              revision_request=None)


CASES = [
    Case("content_strategy", A.ContentStrategy, t_cs.GOOD,
         lambda e: t_cs.run(e.ctx, e.span, e.clip_set,
                            vision=t_cs.a_vision(),
                            research=t_cs.a_research())),
    Case("story", A.Story, t_story.GOOD,
         lambda e: t_story.run(e.ctx, e.span, e.clip_set,
                               t_story.a_strategy(), t_story.a_vision(),
                               t_story.a_research())),
    Case("voiceover", A.Voiceover, t_vo.GOOD,
         lambda e: t_vo.run(e.ctx, e.span, t_vo.a_story(),
                            t_vo.a_strategy(), t_vo.a_research())),
    Case("music", A.Music, t_music.GOOD,
         lambda e: t_music.run(e.ctx, e.span, e.clip_set,
                               t_music.a_story())),
    Case("animation", A.Animation, t_anim.GOOD,
         lambda e: t_anim.run(e.ctx, e.span, e.clip_set, t_anim.a_story())),
    Case("transition", A.Transition, t_trans.GOOD,
         lambda e: t_trans.run(e.ctx, e.span, t_trans.a_story())),
    Case("caption", A.Caption, t_cap.GOOD,
         lambda e: t_cap.full(e.ctx, e.span, e.clip_set)),
    Case("editing_director", A.EditPlan, ED_REPLY, _editing_director),
    Case("title", A.Title,
         {"titles": [t_title.GOOD], "rationale": "names the payoff",
          "confidence": 0.8},
         lambda e: t_title.run(e.ctx, e.span), domain=t_title.DOMAIN),
    Case("thumbnail", A.Thumbnail,
         {"choices": [1], "rationale": "the payoff reads"}, _thumbnail),
    Case("research", A.ResearchReport, t_res.GOOD, _research,
         domain="ai video editing"),
]


# ---------------------------------------------------------- the harness

@pytest.fixture
def env(director_ctx, tracer_span, tmp_path, monkeypatch, lively_clip):
    ctx, clip_set = director_ctx
    return Env(ctx, clip_set, tracer_span, tmp_path, monkeypatch,
               lively_clip)


def _produce(case: Case, e: Env, mock: MockLLM):
    settings = {"domain": case.domain}
    if case.agent == "title":                 # no operator title to honour
        settings["title"] = t_title.PLACEHOLDER
    e.ctx.job = e.ctx.job.model_copy(update={
        "settings": e.ctx.job.settings.model_copy(update=settings)})
    transport = transport_from(mock)
    e.ctx.llm = LLMClient(transport=transport)
    art = case.call(e)
    return art, last_run(e.ctx, case.agent, art), transport.prompts


def _model_calls(run):
    return [c for c in run.steps[0].tool_calls if c.name.startswith("llm.")]


# ------------------------------------------- 1. a usable reply is used

@pytest.mark.parametrize("case", CASES, ids=str)
def test_a_usable_reply_is_used(case, env):
    mock = MockLLM(default_response=json.dumps(case.reply))

    art, run, prompts = _produce(case, env, mock)

    assert prompts, "the agent never asked the model"
    assert run.error is None and run.metadata["status"] == "ok"
    assert not art.degraded, art.fallback_used
    assert art.fallback_used is None
    assert_output_schema(run, case.payload)
    assert _model_calls(run), [c.name for c in run.steps[0].tool_calls]
    assert run.total_prompt_tokens and run.total_completion_tokens


# ------------------------------------ 2. a failed reply is survived

FAULTS = {
    "rate_limit": lambda f: f.on_llm().rate_limit(),
    "server_error": lambda f: f.on_llm().server_error(),
    "content_filter": lambda f: f.on_llm().content_filter(),
    "context_overflow": lambda f: f.on_llm().context_overflow(),
    "partial_response": lambda f: f.on_llm().partial_response(),
}
BAD_REPLIES = {
    "not_json": "Sure! Here is my plan: open on the gears {",
    "empty": "",
}


def _assert_survived(case, art, run, prompts):
    assert prompts, "the agent never asked the model"
    assert run.error is None, f"{case.agent} crashed: {run.error}"
    assert run.metadata["status"] == "ok"
    assert art.degraded, f"{case.agent} used a failed reply as if it worked"
    assert art.fallback_used, f"{case.agent} degraded without naming why"
    assert_output_schema(run, case.payload)


@pytest.mark.parametrize("fault", sorted(FAULTS))
@pytest.mark.parametrize("case", CASES, ids=str)
def test_an_injected_model_fault_is_survived(case, fault, env):
    faults = FaultInjector()
    FAULTS[fault](faults)
    mock = MockLLM(default_response=json.dumps(case.reply))
    mock.attach_faults(faults)

    art, run, prompts = _produce(case, env, mock)

    assert faults.triggered
    _assert_survived(case, art, run, prompts)


@pytest.mark.parametrize("bad", sorted(BAD_REPLIES))
@pytest.mark.parametrize("case", CASES, ids=str)
def test_an_unusable_reply_is_survived(case, bad, env):
    mock = MockLLM(default_response=BAD_REPLIES[bad])

    art, run, prompts = _produce(case, env, mock)

    _assert_survived(case, art, run, prompts)


def test_every_groq_agent_is_covered():
    """A new reasoning agent must be added to CASES, not forgotten."""
    from agents.base import agent_registry
    text_agents = {aid for aid, meta in agent_registry().items()
                   if meta.get("uses_llm")} - {"vision", "visual_review"}
    assert text_agents == {c.agent for c in CASES}
