"""
The seam between Alpha Titans agents and CheckAgent.

Two directions, both through hooks the agents already have - no agent code
knows CheckAgent exists:

  * IN:  `transport_from(mock)` turns a CheckAgent `MockLLM` into the
         `LLMClient(transport=...)` callable every agent accepts. An injected
         fault (rate limit, server error, ...) becomes an `LLMReply` with an
         `error`, which is exactly what the real HTTP path hands an agent once
         its own retries are spent.
  * OUT: `span_to_run(span)` turns one trace span - the dict that
         `TraceRecorder.for_job` and `/api/v2/jobs/{id}/trace` return - into a
         CheckAgent `AgentRun`, so its assertions and its multi-agent trace
         can read what an agent did.

Not collected by pytest (leading underscore); imported by
test_checkagent_contract.py only after `pytest.importorskip("checkagent")`.
"""
from __future__ import annotations

from typing import Any

from checkagent import AgentInput, AgentRun, Step, ToolCall
from checkagent.mock.llm import MockLLM

from agents.tools.llm_tools import LLMReply

# what one fake call costs, so token accounting has something to count
TOKENS_IN, TOKENS_OUT = 200, 40


def transport_from(mock: MockLLM):
    """A CheckAgent MockLLM as an Alpha Titans LLM transport.

    `transport.prompts` lists every prompt the agent sent. Count calls with
    it, not `mock.call_count`: MockLLM raises an injected fault BEFORE it
    records the call, so a faulted call never reaches its own counter.
    """
    def transport(prompt: str, max_tokens: int, images=None) -> LLMReply:
        transport.prompts.append(prompt)
        try:
            text = mock.complete_sync(prompt)
        except Exception as exc:                  # an injected fault
            return LLMReply(text="", error=f"{type(exc).__name__}: {exc}")
        return LLMReply(text=text, tokens_in=TOKENS_IN,
                        tokens_out=TOKENS_OUT, usd=0.001,
                        meta={"provider": "checkagent-mock"})
    transport.prompts = []
    return transport


def span_to_run(span: dict, final_output: Any = None) -> AgentRun:
    """One trace span -> one AgentRun (one step, the span's tool calls)."""
    calls = [ToolCall(name=c.get("tool", "?"),
                      arguments={k: v for k, v in c.items() if k != "tool"})
             for c in span.get("tool_calls") or []]
    dur = None
    if span.get("ended_at") and span.get("started_at"):
        dur = (span["ended_at"] - span["started_at"]) * 1000
    return AgentRun(
        input=AgentInput(query=span.get("node") or ""),
        steps=[Step(step_index=0, tool_calls=calls,
                    prompt_tokens=span.get("tokens_in"),
                    completion_tokens=span.get("tokens_out"),
                    duration_ms=dur,
                    metadata={"notes": span.get("notes") or [],
                              "fallback_used": span.get("fallback_used"),
                              "status": span.get("status")})],
        final_output=final_output,
        error=span.get("error"),
        duration_ms=dur,
        agent_id=span.get("agent"),
        agent_name=span.get("agent"),
        total_prompt_tokens=span.get("tokens_in"),
        total_completion_tokens=span.get("tokens_out"),
        metadata={"attempt": span.get("attempt"), "seq": span.get("seq"),
                  "status": span.get("status")})


def last_run(ctx, agent_id: str, art) -> AgentRun:
    """The AgentRun for the most recent span this agent wrote in this job."""
    spans = [s for s in ctx.tracer.for_job(ctx.job.job_id)
             if s.get("agent") == agent_id]
    assert spans, f"{agent_id} wrote no trace span"
    return span_to_run(spans[-1], final_output=art.payload.model_dump())


# ------------------------------------------------------ record and replay
#
# A whole production shares ONE LLMClient across every agent, so the client
# cannot tell callers apart by itself. `calling_agent()` reads it off the
# stack instead: the first frame in an agent module (`agents.story`,
# `agents.vision_agent`, ...) names the caller. A helper under
# `agents.tools` - shot_check, say - is credited to the agent that called it,
# which keeps its calls in that agent's order.
#
# Calls are keyed (agent, n): the n-th call that agent made. Not the prompt:
# prompts carry ffmpeg measurements that differ in the last digit between
# ffmpeg builds, so a cassette recorded here would never match on CI. The
# prompt's hash and opening are kept in the metadata, for reading a drift.

import hashlib
import inspect
import threading
import time

from checkagent.replay.cassette import Cassette, RecordedRequest
from checkagent.replay.engine import (CassetteMismatchError, MatchStrategy,
                                      ReplayEngine)
from checkagent.replay.recorder import CassetteRecorder

from agents.tools.llm_tools import LLMClient

_NOT_AGENTS = {"agents.base", "agents.graph", "agents.runner", "agents.teams",
               "agents.trace", "agents.store", "agents.api", "agents.compat",
               "agents.artifacts", "agents.render_pool", "agents.scheduler",
               "agents.mission"}


def calling_agent() -> str:
    for frame in inspect.stack(context=0):
        mod = frame.frame.f_globals.get("__name__", "")
        if (mod.startswith("agents.") and not mod.startswith("agents.tools")
                and mod not in _NOT_AGENTS):
            return mod.split(".", 1)[1]
    return "unknown"


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()[:16]


class _Counter:
    """(agent) -> how many calls it has made so far. Thread-safe: Vision and
    Research run side by side."""

    def __init__(self):
        self._n: dict[str, int] = {}
        self._lock = threading.Lock()

    def next(self, agent: str) -> int:
        with self._lock:
            n = self._n.get(agent, 0)
            self._n[agent] = n + 1
            return n


class RecordingLLM(LLMClient):
    """The real client, with every call written to a CheckAgent cassette."""

    def __init__(self, test_id: str):
        super().__init__()
        self.recorder = CassetteRecorder(test_id=test_id)
        self._count = _Counter()
        self._lock = threading.Lock()
        self._depth = threading.local()

    def complete(self, prompt, max_tokens=1600, images=None, retries=None,
                 effort=None, json_mode=True):
        # LLMClient.complete calls itself once when a provider refuses JSON
        # mode (HTTP 400). Only the OUTERMOST call is what the agent sees,
        # and a replayed transport is asked once, so only that one is taped.
        depth = getattr(self._depth, "n", 0)
        if depth:
            return super().complete(prompt, max_tokens, images, retries,
                                    effort, json_mode)
        self._depth.n = 1
        try:
            return self._taped(prompt, max_tokens, images, retries, effort,
                               json_mode)
        finally:
            self._depth.n = 0

    def _taped(self, prompt, max_tokens, images, retries, effort, json_mode):
        agent = calling_agent()
        n = self._count.next(agent)
        t0 = time.time()
        reply = super().complete(prompt, max_tokens, images, retries, effort,
                                 json_mode)
        with self._lock:
            self.recorder.record_llm_call(
                "complete", {"agent": agent, "n": n},
                {"text": reply.text, "error": reply.error,
                 "tokens_in": reply.tokens_in,
                 "tokens_out": reply.tokens_out, "usd": reply.usd,
                 "stop_reason": reply.stop_reason},
                model=(reply.meta or {}).get("model"),
                prompt_tokens=reply.tokens_in,
                completion_tokens=reply.tokens_out,
                duration_ms=(time.time() - t0) * 1000,
                status="error" if reply.error else "ok",
                metadata={"prompt_sha": _sha(prompt),
                          "prompt_head": prompt[:240],
                          "max_tokens": max_tokens,
                          "images": len(images or [])})
        return reply


class Replay:
    """Serves a cassette back through `LLMClient(transport=...)`.

    `mismatches` lists every call the cassette had no answer for; each of
    those reaches the agent as a failed reply, so it degrades visibly.
    `drift` lists calls whose prompt hash differs from the recording - a
    prompt change, or an ffmpeg build that measures differently.
    """

    def __init__(self, cassette: Cassette):
        self.engine = ReplayEngine(cassette, strategy=MatchStrategy.SUBSET)
        self._count = _Counter()
        self._lock = threading.Lock()
        self.mismatches: list[tuple[str, int]] = []
        self.drift: list[tuple[str, int]] = []
        self.calls: list[tuple[str, int]] = []
        # every prompt the CURRENT code sent: its size, its output cap, and
        # whether it carried frames (Gemini) or not (Groq)
        self.prompts: list[dict] = []

    def client(self) -> LLMClient:
        return LLMClient(transport=self.transport)

    def transport(self, prompt, max_tokens, images=None) -> LLMReply:
        agent = calling_agent()
        n = self._count.next(agent)
        with self._lock:
            self.calls.append((agent, n))
            self.prompts.append({"agent": agent, "n": n,
                                 "chars": len(prompt),
                                 "max_tokens": max_tokens,
                                 "images": len(images or [])})
            try:
                hit = self.engine.match(RecordedRequest(
                    kind="llm", method="complete",
                    body={"agent": agent, "n": n}))
            except CassetteMismatchError:
                hit = None
            if hit is None:
                self.mismatches.append((agent, n))
                return LLMReply(text="", error=f"cassette has no call "
                                               f"{n} for {agent}")
            if hit.metadata.get("prompt_sha") != _sha(prompt):
                self.drift.append((agent, n))
        b = hit.response.body
        return LLMReply(text=b.get("text") or "", error=b.get("error"),
                        tokens_in=b.get("tokens_in") or 0,
                        tokens_out=b.get("tokens_out") or 0,
                        usd=b.get("usd") or 0.0,
                        stop_reason=b.get("stop_reason"),
                        meta={"provider": "cassette"})

    def unused(self) -> list[tuple[str, int]]:
        """Recorded calls the replay never asked for, as (agent, n)."""
        used = self.engine._used                    # noqa: SLF001 - no public view
        return [(i.request.body["agent"], i.request.body["n"])
                for k, i in enumerate(self.engine.cassette.interactions)
                if k not in used]


# ---------------------------------------------------------------- judging
#
# CheckAgent's RubricJudge takes any `async (system, user) -> str`. This one
# is the project's own LLMClient pointed at a DIFFERENT model from the one
# that wrote the text, so no model grades its own work.

import asyncio
import os
from pathlib import Path

JUDGE_MODEL = "openai/gpt-oss-120b"
JUDGE_FALLBACK = "qwen/qwen3.8-27b"
ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def use_project_models(monkeypatch) -> dict:
    """Put this machine's model settings back for one test, from .env.

    conftest empties them before every test so nothing spends quota by
    accident; a test that MEANS to (recording, judging) calls this. Values
    are never printed. Returns the settings it restored, keys only usable
    by the caller."""
    assert ENV_FILE.exists(), "this test needs the project's .env"
    found = {}
    for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
        key, sep, val = line.strip().partition("=")
        if sep and key.startswith(("AT_LLM_", "AT_VISION_")):
            found[key] = val.strip().strip("\"'")
            monkeypatch.setenv(key, found[key])
    return found


def judge_llm(monkeypatch):
    """An async judge callable on the judge model, never the writer's."""
    writer = os.environ.get("AT_LLM_MODEL", "")
    judge = os.environ.get("AT_JUDGE_MODEL") or JUDGE_MODEL
    fallback = os.environ.get("AT_JUDGE_FALLBACK") or JUDGE_FALLBACK
    assert judge != writer, f"the judge must not be the writer ({writer})"
    monkeypatch.setenv("AT_LLM_MODEL", judge)
    monkeypatch.setenv("AT_LLM_FALLBACK_MODELS",
                       ",".join(m for m in (fallback,) if m != writer))
    client = LLMClient()

    async def call(system: str, user: str) -> str:
        reply = await asyncio.to_thread(
            client.complete, system + "\n\n" + user, 2000)
        if reply.error:
            raise RuntimeError(f"judge call failed: {reply.error}")
        return reply.text

    call.model = judge
    return call


# ---------------------------------------------------------------- workflow

from checkagent.multiagent.trace import Handoff, MultiAgentTrace

# graph node -> the agent id its trace spans carry; finish/escalate write
# no span of their own
NODE_AGENT = {"render": "rendering"}
SILENT_NODES = {"__start__", "__end__", "finish", "escalate"}


def workflow_trace(spans: list[dict]) -> MultiAgentTrace:
    """A whole production as one CheckAgent MultiAgentTrace: one AgentRun
    per span, in seq order, and a handoff between each consecutive pair."""
    runs = [span_to_run(s) for s in sorted(spans, key=lambda s: s["seq"])]
    mt = MultiAgentTrace()
    for r in runs:
        mt.add_run(r)
    for a, b in zip(runs, runs[1:]):
        if a.agent_id != b.agent_id:
            mt.add_handoff(Handoff(from_agent_id=a.agent_id,
                                   to_agent_id=b.agent_id,
                                   from_run_id=a.run_id, to_run_id=b.run_id))
    return mt


def graph_edges() -> tuple[set, set]:
    """(straight, loop) edges between AGENTS, read off the compiled graph.

    Nodes that write no span are bridged over (critic -> finish ->
    thumbnail becomes critic -> thumbnail). The conditional edge back into
    an earlier node is the loop."""
    import tempfile
    from agents.graph import build_graph
    graph, conn = build_graph(Path(tempfile.mkdtemp()) / "edges.db")
    try:
        raw = [(e.source, e.target, e.conditional)
               for e in graph.get_graph().edges]
    finally:
        conn.close()
    succ: dict[str, list] = {}
    for a, b, cond in raw:
        succ.setdefault(a, []).append((b, cond))

    def reach(node, cond, seen=()):
        out = set()
        for b, c in succ.get(node, []):
            c = c or cond
            if b in SILENT_NODES:
                if b not in seen:
                    out |= reach(b, c, seen + (b,))
            else:
                out.add((NODE_AGENT.get(b, b), c))
        return out

    straight, loop = set(), set()
    for a in succ:
        if a in SILENT_NODES:
            continue
        for b, cond in reach(a, False):
            edge = (NODE_AGENT.get(a, a), b)
            # the only conditional edge into a non-silent node is the cycle
            (loop if cond and b == "editing_director" else straight).add(edge)
    return straight, loop
