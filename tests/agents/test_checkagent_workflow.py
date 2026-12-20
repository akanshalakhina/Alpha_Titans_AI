"""
CheckAgent workflow tests (Stage 5): the whole production, as a trajectory.

The other CheckAgent files test agents one at a time. These take a whole
run - every trace span of every agent - as one CheckAgent MultiAgentTrace
and check what only a whole run can show:

  1. ORDER: every agent ran after the agents it depends on. The edges are
     read off the compiled LangGraph, so this follows the graph if the
     graph changes - and fails if the run ever stops following the graph.
  2. THE LOOP: Critic -> Editing Director is the one cycle. Each re-cut is
     a full lap (cut, render, review, critique), there are never more than
     max_revisions of them, and the trace has a cycle exactly when there
     was a re-cut.
  3. THE ENDING: a run ends "done" only when its last critique passed, and
     "escalated" otherwise - and either way the video still gets its
     thumbnail, title and sheet.
  4. BUDGET: no prompt is too big for Groq's free tier to accept, and one
     production fits in a quarter of a day's token allowance.

Three runs are checked: the real production replayed from the Stage 2
cassette (it escalated after two re-cuts), and two short runs with a model
that falls back except for visual review in both threshold tests.

Skipped as a whole when CheckAgent is not installed.
"""
from __future__ import annotations

import json
import shutil
import sqlite3
from pathlib import Path

import pytest

pytest.importorskip("checkagent")

from checkagent.mock.llm import MockLLM  # noqa: E402
from checkagent.replay.cassette import Cassette  # noqa: E402

from agents.artifacts import JobSettings  # noqa: E402
from agents.render_pool import MediaPool  # noqa: E402
from agents.runner import make_job, run_job  # noqa: E402
from agents.tools.llm_tools import LLMClient, LLMReply  # noqa: E402
from agents.trace import shared_tracer  # noqa: E402

from _checkagent_bridge import (Replay, graph_edges, transport_from,  # noqa: E402
                                workflow_trace)
import test_checkagent_replay as R  # noqa: E402

LOOP_BODY = ("editing_director", "rendering", "visual_review", "critic")
MAX_REVISIONS = 2                   # runner default, JobState.max_revisions

# Groq's free tier: 8,000 tokens per minute, prompt and answer together.
# A call that asks for more than that is refused before it starts.
GROQ_TPM = 8000
# 200,000 tokens a day on the free tier; one production should fit in a
# quarter of it, so a working day still holds a handful of them
RUN_BUDGET = 50_000
CHARS_PER_TOKEN = 4                 # English prose; an estimate, not a count


# ---------------------------------------------------------------- runs

class Run:
    def __init__(self, name, job, final, replay=None):
        self.name, self.job, self.final, self.replay = name, job, final, replay
        out = Path(job.build_dir).parent
        self.spans = sorted(shared_tracer(outputs=out).for_job(job.job_id),
                            key=lambda s: s["seq"])
        self.trace = workflow_trace(self.spans)
        con = sqlite3.connect(out / "_agents" / "state.db")
        self.verdicts = [json.loads(p)["verdict"] for (p,) in con.execute(
            "SELECT payload FROM artifacts WHERE job_id=? AND kind="
            "'CriticResult' ORDER BY revision", (job.job_id,))]

    def attempts(self, agent):
        return sorted({s["attempt"] for s in self.spans
                       if s["agent"] == agent})

    def first(self, agent, attempt=None):
        seqs = [s["seq"] for s in self.spans if s["agent"] == agent
                and (attempt is None or s["attempt"] == attempt)]
        return min(seqs) if seqs else None

    def last(self, agent, attempt=None):
        seqs = [s["seq"] for s in self.spans if s["agent"] == agent
                and (attempt is None or s["attempt"] == attempt)]
        return max(seqs) if seqs else None

    def __repr__(self):
        return self.name


def _fresh_job(root: Path, lively_clip, calm_clip, job_id: str):
    src = root / "src"
    src.mkdir(parents=True, exist_ok=True)
    shutil.copy2(lively_clip, src / R.LIVELY)
    shutil.copy2(calm_clip, src / R.CALM)
    job = make_job(src=src, job_id=job_id, root=root, settings=JobSettings(
        orientation="horizontal", resolution="720p", quality="draft",
        target_seconds=8.0, domain="a LEGO build"))
    (Path(job.build_dir) / "agent_settings.json").write_text(
        job.settings.model_dump_json(indent=2))
    return job


@pytest.fixture(scope="module")
def runs(tmp_path_factory, lively_clip, calm_clip):
    """Three whole productions, made once for every test in this file."""
    out = {}
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("AT_SHOT_CHECK", "1")
        mp.setenv("AT_CREATIVE_REVIEW", "off")  # pre-gate recording and routing mocks
        mp.setenv("AT_TEMPORAL_ANALYSIS", "off")  # historical recordings
        mp.setenv("AT_VISUAL_REVIEW", "1")
        mp.delenv("AT_MUSIC_PROVIDER", raising=False)
        mp.delenv("AT_SEARCH_API_KEY", raising=False)

        if R.CASSETTE.exists():
            root = tmp_path_factory.mktemp("replayed")
            replay = Replay(Cassette.load(R.CASSETTE))
            job = R._job(root, lively_clip, calm_clip, R.JOB_ID)
            pool = MediaPool(max_workers=2, name="wf-replay")
            # the switches the tape was recorded under (see production_env)
            with pytest.MonkeyPatch.context() as tape:
                tape.setenv("AT_MAX_CUT", "0")
                tape.setenv("AT_VISUAL_HOOK", "off")  # tape predates the image pair
                tape.setenv("AT_MUSIC_LIBRARY", "off")
                try:
                    final = run_job(job, llm=replay.client(), pool=pool,
                                    root=root)
                finally:
                    pool.close()
            out["replayed"] = Run("replayed", job, final, replay)

        # A missing visual review is now a hard gate, even at threshold zero.
        # Supply scores on both paths so these tests isolate threshold routing.
        for name, threshold in (("passing", 0.0), ("escalating", 101.0)):
            root = tmp_path_factory.mktemp(name)
            job = _fresh_job(root, lively_clip, calm_clip, f"wf{name}")
            fallback = transport_from(MockLLM(default_response="{}"))

            def respond(prompt, max_tokens, images=None):
                if images and "reviewing a finished" in prompt:
                    return LLMReply(text=json.dumps({"shots": [9] * len(images)}))
                return fallback(prompt, max_tokens, images)

            llm = LLMClient(transport=respond)
            pool = MediaPool(max_workers=2, name=f"wf-{name}")
            try:
                final = run_job(job, llm=llm, pool=pool, root=root,
                                pass_threshold=threshold)
            finally:
                pool.close()
            out[name] = Run(name, job, final)
    return out


RUN_NAMES = ["replayed", "passing", "escalating"]


@pytest.fixture(params=RUN_NAMES)
def run(request, runs):
    if request.param not in runs:
        pytest.skip("no cassette recorded")
    return runs[request.param]


# ---------------------------------------------------------- 1. ORDER

def test_every_agent_in_the_graph_ran(run):
    straight, loop = graph_edges()
    agents = {a for e in straight | loop for a in e}
    assert agents <= set(run.trace.agent_ids), (
        f"never ran: {sorted(agents - set(run.trace.agent_ids))}")


def test_every_agent_ran_after_what_it_depends_on(run):
    straight, _loop = graph_edges()
    broken = []
    for u, v in sorted(straight):
        for k in run.attempts(v):
            if u in LOOP_BODY and v in LOOP_BODY:
                before = run.last(u, k)         # same lap: same attempt
            elif u == "critic":
                before = run.last(u)            # after the LAST critique
            else:
                before = run.last(u)
            start = run.first(v, k)
            if before is None or start is None or start <= before:
                broken.append(f"{v}#{k} (seq {start}) did not follow "
                              f"{u} (seq {before})")
    assert not broken, "\n".join(broken)


def test_no_step_ended_in_an_error_it_did_not_recover_from(run):
    last = {}
    for s in run.spans:                   # a retry writes a later span
        last[(s["agent"], s["attempt"])] = s["status"]
    stuck = {k: v for k, v in last.items() if v == "error"}
    assert not stuck, stuck
    assert run.trace.succeeded


# ---------------------------------------------------------- 2. THE LOOP

def test_each_recut_is_a_full_lap(run):
    laps = run.attempts("editing_director")
    assert laps == list(range(1, len(laps) + 1)), laps
    for agent in LOOP_BODY:
        assert run.attempts(agent) == laps, (agent, run.attempts(agent))
    for k in laps[1:]:
        # the re-cut was asked for by the critique of the lap before it
        assert run.last("critic", k - 1) < run.first("editing_director", k)
        assert run.verdicts[k - 2] == "REVISE", run.verdicts


def test_there_are_never_more_recuts_than_allowed(run):
    assert len(run.attempts("editing_director")) <= MAX_REVISIONS + 1


def test_the_trace_has_a_cycle_exactly_when_there_was_a_recut(run):
    recut = len(run.attempts("editing_director")) > 1
    assert run.trace.has_cycles() == recut
    if not recut:
        chain = run.trace.handoff_chain()
        assert chain[0] == "clip_analysis" and chain[-1] == "learning"


# --------------------------------------------------------- 3. THE ENDING

def test_a_run_ends_done_only_when_its_last_critique_passed(run):
    status, last = run.final.get("status"), run.verdicts[-1]
    if last == "PASS":
        assert status == "done", (status, run.verdicts)
    else:
        assert status == "escalated", (status, run.verdicts)


def test_the_expected_path_for_each_run(runs):
    if "passing" in runs:
        p = runs["passing"]
        assert p.final["status"] == "done" and p.verdicts == ["PASS"]
    if "escalating" in runs:
        e = runs["escalating"]
        assert e.final["status"] == "escalated"
        laps = len(e.verdicts)
        assert 1 <= laps <= MAX_REVISIONS + 1
        if laps < MAX_REVISIONS + 1:
            # stopped early by the anti-oscillation guard: the critique
            # asked for a fix already tried, so another lap would only burn
            # a render to reach the same place - and the run says so
            # or stopped because every shot passed the review and nothing
            # was left that a re-cut could fix
            reason = e.final.get("error") or ""
            assert ("already tried" in reason
                    or "revision plateau" in reason
                    or "nothing is left to re-cut" in reason), e.final
    if "replayed" in runs:
        assert runs["replayed"].final["status"] == \
            json.loads(R.EXPECT.read_text(encoding="utf-8"))["status"]


def test_an_escalated_video_is_still_packaged(run):
    for agent in ("thumbnail", "title", "publishing"):
        assert run.first(agent) is not None, f"{agent} never ran"
        assert run.first(agent) > run.last("critic")


# ------------------------------------------------------------ 4. BUDGET

def _groq_calls(run):
    """Text calls (no frames), as the CURRENT code wrote their prompts."""
    if run.replay is None:
        pytest.skip("budgets are read off the real, replayed production")
    return [p for p in run.replay.prompts if p["images"] == 0]


def test_no_prompt_is_too_big_for_groqs_free_tier(runs):
    if "replayed" not in runs:
        pytest.skip("no cassette recorded")
    too_big = [f"{p['agent']}#{p['n']}: ~{p['chars'] // CHARS_PER_TOKEN} + "
               f"{p['max_tokens']} tokens"
               for p in _groq_calls(runs["replayed"])
               if p["chars"] // CHARS_PER_TOKEN + p["max_tokens"] > GROQ_TPM]
    assert not too_big, (
        f"over Groq's {GROQ_TPM}-token minute, refused every time: {too_big}")


def test_one_production_fits_a_quarter_of_a_days_allowance(runs):
    if "replayed" not in runs:
        pytest.skip("no cassette recorded")
    run = runs["replayed"]
    groq = {(p["agent"], p["n"]) for p in _groq_calls(run)}
    sent = sum(p["chars"] // CHARS_PER_TOKEN for p in _groq_calls(run))
    got = sum((i.response.completion_tokens or 0)
              for i in run.replay.engine.cassette.interactions
              if (i.request.body["agent"], i.request.body["n"]) in groq)
    print(f"\none production, Groq: ~{sent} prompt + {got} answer tokens "
          f"over {len(groq)} calls (budget {RUN_BUDGET})")
    assert sent + got <= RUN_BUDGET, (
        f"~{sent + got} tokens a run leaves room for fewer than four a day")
