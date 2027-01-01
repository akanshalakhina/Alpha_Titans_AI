"""
The orchestrator: a real LangGraph StateGraph with a SQLite checkpointer.

This replaces the `for` loop in server/jobs.py::_run - which has no
dependencies, no routing, no retries, no parallelism and no resumability -
with a graph that has all of them.

                    +-> vision   -+
    clip_analysis --+             +-> content_strategy -> story
                    +-> research -+                         |
                                                            v
                voiceover -> music -> animation -> transition -> caption
                                                                     |
                                                                     v
          +------------------------> editing_director -> render -> critic
          |                                ^                          |
          |                                |    PASS     -> finish   -+
          +--------------------------------+    REVISE   -+           |
                                                ESCALATE -> escalate -+
                                                                      v
                                          thumbnail -> title -> publishing
                                                                      |
                                                                      v
                                    performance_analysis -> learning -> END

The understanding agents (vision, research) fan out and JOIN at the strategy.
From there it is a chain, each layer briefing the next: the strategy briefs
the story, the story briefs the narration, the narration briefs the score,
the score briefs the look, the look briefs the joins, the joins hand
on to the captions, and the captions brief the director.

Packaging sits after it: once the cycle has settled on the video that
will be delivered - passed or escalated - the thumbnail is chosen from that
video and the title is chosen for it, and a publishing PLAN is made for
the operator - once each, and none of them can cost a render or trigger a
revision. Nothing in the project can upload, and nothing claims to. Last,
the video's performance is reported - as unavailable, with the measured
reasons, because nothing here can publish it or read its analytics, and
nothing made before publication is passed off as performance. And what was
learned is reported - nothing, with the gate that stops it: no outcome
exists to learn from, configuration is unchanged and nothing is proposed.

EVERY one of those sits OUTSIDE the revision cycle. A revision re-plans and
re-renders without re-looking at the footage, re-deciding what the video is
about, re-authoring the story, rewriting the narration, re-scoring it, or
re-choosing the words on screen.

WHAT IS GENUINELY IMPLEMENTED HERE
----------------------------------
* dependencies      edges, plus each node loading its inputs by artifact id
* conditional routing  a real `add_conditional_edges` on the critic's verdict
* a real cycle      critic -> editing_director, bounded by max_revisions
* retries           per-node, with backoff, recorded in the trace
* timeouts          per-node deadline on the media pool future
* fallbacks         declared by the agent; the EditingDirector's is the
                    production planner
* persistent state  SqliteSaver checkpoints after every node
* resumability      re-invoking with the same thread_id continues from the
                    last checkpoint rather than restarting
* max revision count + escalation
* tracing           every node, every attempt, every tool call

GRAPH STATE HOLDS POINTERS, NOT PAYLOADS
----------------------------------------
Only ids, counters and small flags live in the checkpointed state. The
artifacts themselves live in the ArtifactStore. That keeps checkpoints small,
keeps them JSON-clean, and means a resumed run reads exactly the same
immutable artifacts the original run produced.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, StateGraph

from .artifacts import (ClipAnalysisSet, ContentStrategy, CriticResult,
                        EditPlan, JobState, RenderResult, ResearchReport,
                        Animation, Caption, Music, RevisionRequest, Story,
                        PerformanceAnalysis, Publishing, Thumbnail, Title,
                        Transition, VisionAnalysis, VisualReview, Voiceover)
from .base import AgentContext
from .caption import CaptionAgent
from .clip_analysis import ClipAnalysisAgent
from .content_strategy import ContentStrategyAgent
from .critic import DEFAULT_PASS_THRESHOLD, CriticAgent
from .editing_director import EditingDirectorAgent
from .render_pool import (MediaPool, ProcessCancelled, ProcessTimeout,
                          global_pool)
from .scheduler import RenderScheduler, WorkCancelled
from .animation import AnimationAgent
from .music import MusicAgent
from .learning import LearningAgent
from .performance import PerformanceAnalysisAgent
from .publishing import PublishingAgent
from .story import StoryAgent
from .thumbnail import ThumbnailAgent
from .title import TitleAgent
from .transition import TransitionAgent
from .voiceover import VoiceoverAgent
from .rendering import RenderingAgent
from .research_agent import ResearchAgent
from .vision_agent import VisionAgent
from .visual_review import VisualReviewAgent
from .store import ArtifactStore
from .tools.llm_tools import LLMClient
from .trace import TraceRecorder


# ------------------------------------------------------------------ state

class GraphState(TypedDict, total=False):
    job_id: str
    status: str                       # running | done | escalated | error
    error: str | None

    clip_analysis_id: str
    vision_id: str | None
    vision_failed: str | None
    research_id: str | None
    research_failed: str | None
    strategy_id: str | None
    strategy_failed: str | None
    story_id: str | None
    story_failed: str | None
    voiceover_id: str | None
    voiceover_failed: str | None
    music_id: str | None
    music_failed: str | None
    animation_id: str | None
    animation_failed: str | None
    transition_id: str | None
    transition_failed: str | None
    caption_id: str | None
    caption_failed: str | None
    thumbnail_id: str | None
    thumbnail_failed: str | None
    title_id: str | None
    title_failed: str | None
    publishing_id: str | None
    publishing_failed: str | None
    performance_id: str | None
    performance_failed: str | None
    learning_id: str | None
    learning_failed: str | None
    edit_plan_id: str
    creative_reviews: list[dict]
    # Set when the Creative Director held the cut but a valid review draft
    # exists: that draft is rendered once for PRIVATE review, the critic
    # never loops on it and the job always ends escalated (needs review).
    creative_hold: str | None
    render_id: str
    render_plan_id: str | None       # the EditPlan the current render was cut from
    visual_review_id: str | None
    visual_review_failed: str | None
    critic_id: str

    attempt: int                      # render attempts, 1-based
    revision_count: int
    max_revisions: int
    pass_threshold: float

    verdict: str
    revision_request: dict | None
    previously_tried: list[dict]
    history: list[dict]               # one row per completed attempt


# --------------------------------------------------------------- runtime

class Runtime:
    """Non-serialisable collaborators, held outside the checkpoint.

    A resumed process rebuilds this before invoking the graph; the checkpoint
    holds only ids, so nothing here needs to survive a restart.
    """

    def __init__(self, job: JobState, store: ArtifactStore,
                 tracer: TraceRecorder, pool: MediaPool, llm: LLMClient,
                 node_timeout_s: float = 1800.0,
                 scheduler: RenderScheduler | None = None):
        self.job = job
        self.store = store
        self.tracer = tracer
        self.pool = pool
        self.llm = llm
        self.node_timeout_s = node_timeout_s
        # the scheduler shares the runtime's pool, so there is exactly one
        # concurrency bound and one process registry for the whole job
        self.scheduler = scheduler or RenderScheduler(pool=pool)
        self.log: list[str] = []

    def context(self) -> AgentContext:
        return AgentContext(job=self.job, store=self.store,
                            tracer=self.tracer, pool=self.pool, llm=self.llm,
                            log=self.log)


_REGISTRY: dict[str, Runtime] = {}
_REG_LOCK = threading.RLock()


def register(runtime: Runtime) -> None:
    with _REG_LOCK:
        _REGISTRY[runtime.job.job_id] = runtime


def runtime_for(job_id: str) -> Runtime:
    with _REG_LOCK:
        rt = _REGISTRY.get(job_id)
    if rt is None:                                     # pragma: no cover
        raise RuntimeError(f"no runtime registered for job {job_id}; the "
                           f"process must rebuild it before resuming")
    return rt


def unregister(job_id: str) -> None:
    with _REG_LOCK:
        _REGISTRY.pop(job_id, None)


# ------------------------------------------------------- retry machinery

class NodePolicy:
    """Per-node retry and timeout policy, declared rather than scattered."""

    def __init__(self, attempts: int = 1, backoff_s: float = 2.0,
                 timeout_s: float | None = None):
        self.attempts = attempts
        self.backoff_s = backoff_s
        self.timeout_s = timeout_s


POLICIES = {
    "clip_analysis": NodePolicy(attempts=2, backoff_s=2.0, timeout_s=3600),
    "vision": NodePolicy(attempts=2, backoff_s=2.0, timeout_s=900),
    "research": NodePolicy(attempts=2, backoff_s=2.0, timeout_s=300),
    "content_strategy": NodePolicy(attempts=2, backoff_s=1.0,
                                   timeout_s=300),
    "story": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "voiceover": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "music": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "animation": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "transition": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "caption": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "editing_director": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "render": NodePolicy(attempts=2, backoff_s=3.0, timeout_s=3600),
    "visual_review": NodePolicy(attempts=1, timeout_s=900),
    "critic": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=900),
    "thumbnail": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "title": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
    "publishing": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=900),
    "performance_analysis": NodePolicy(attempts=2, backoff_s=1.0,
                                       timeout_s=300),
    "learning": NodePolicy(attempts=2, backoff_s=1.0, timeout_s=300),
}


def _heartbeat(job_id: str, node: str) -> None:
    """Project a node boundary into the compatibility layer.

    Best effort by design: the existing UI seeing a stale stage is a cosmetic
    problem, whereas a projection error killing a real build is not. Nothing
    here may raise.
    """
    try:
        from . import compat
        rt = runtime_for(job_id)
        outputs = Path(rt.job.build_dir).resolve().parent
        compat.project_running(job_id, root=outputs.parent, node=node)
    except Exception:                                 # noqa: BLE001
        pass


def _check_cancelled(job_id: str) -> None:
    """Honour a cancel requested from another process, at a node boundary."""
    try:
        from . import compat
        rt = runtime_for(job_id)
        outputs = Path(rt.job.build_dir).resolve().parent
        if not compat.cancel_requested(job_id, root=outputs.parent):
            return
    except Exception:                                 # noqa: BLE001
        return
    rt.scheduler.cancel(job_id)
    raise WorkCancelled(f"job {job_id} was cancelled")


class CancelWatcher:
    """Polls the cancel marker while a long node runs.

    A render is a single node that can take minutes, so checking only at node
    boundaries would make a cancel useless exactly when it matters. This polls
    once a second and performs the REAL kill through the scheduler, which
    tree-kills the ffmpeg the pool owns.
    """

    def __init__(self, job_id: str, scheduler, root: Path | None,
                 interval: float = 1.0):
        self.job_id = job_id
        self.scheduler = scheduler
        self.root = root
        self.interval = interval
        self.fired = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def _loop(self) -> None:
        from . import compat
        while not self._stop.wait(self.interval):
            try:
                if compat.cancel_requested(self.job_id, root=self.root):
                    self.fired = True
                    self.scheduler.cancel(self.job_id)
                    return
            except Exception:                         # noqa: BLE001
                return

    def __enter__(self) -> "CancelWatcher":
        self._thread = threading.Thread(target=self._loop, daemon=True,
                                        name=f"cancelwatch-{self.job_id[:8]}")
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)


def _run_node(node: str, agent_id: str, job_id: str, attempt: int,
              inputs: list[str], body):
    """Execute one node under its policy, tracing every attempt.

    A retried node writes ONE trace row per try, so a flaky stage is visible
    as retries rather than hidden behind a single green tick.

    The deadline is enforced by the SCHEDULER, not here: `policy.timeout_s` is
    passed down so that blowing it kills the process tree rather than merely
    abandoning the wait. (Until Phase 2 Step 3 this field was declared and
    never read - there was no timeout in the execution path at all.)
    """
    policy = POLICIES.get(node, NodePolicy())
    rt = runtime_for(job_id)
    last: Exception | None = None
    _check_cancelled(job_id)

    for i in range(policy.attempts):
        with rt.tracer.node(job_id, node, agent_id, attempt=attempt,
                            input_artifacts=inputs) as span:
            if i:
                span.retry()
                span.note(f"retry {i} of {policy.attempts - 1}")
            if policy.timeout_s:
                span.note(f"deadline {policy.timeout_s}s "
                          f"(kills the process tree on overrun)")
            try:
                result = body(span)
                _heartbeat(job_id, node)
                return result
            except (ProcessTimeout, WorkCancelled, ProcessCancelled) as exc:
                # A killed process is terminal for this node: retrying a
                # cancelled job, or a stage that already blew its deadline,
                # only burns the deadline again.
                span.note(f"terminal: {type(exc).__name__}")
                raise
            except Exception as exc:                  # noqa: BLE001
                last = exc
                if i == policy.attempts - 1:
                    raise
        time.sleep(policy.backoff_s * (2 ** i))
    raise last                                        # pragma: no cover


async def _run_node_async(node: str, agent_id: str, job_id: str, attempt: int,
                          inputs: list[str], body):
    """Async twin of `_run_node`, for nodes that await the scheduler.

    Identical policy and tracing; the only difference is that `body` is a
    coroutine, so the event loop stays free while the work runs instead of one
    node monopolising the graph's thread for the whole render.
    """
    policy = POLICIES.get(node, NodePolicy())
    rt = runtime_for(job_id)
    last: Exception | None = None
    _check_cancelled(job_id)
    outputs_root = Path(rt.job.build_dir).resolve().parent.parent

    for i in range(policy.attempts):
        with rt.tracer.node(job_id, node, agent_id, attempt=attempt,
                            input_artifacts=inputs) as span:
            if i:
                span.retry()
                span.note(f"retry {i} of {policy.attempts - 1}")
            if policy.timeout_s:
                span.note(f"deadline {policy.timeout_s}s "
                          f"(kills the process tree on overrun)")
            try:
                # a render is one long node, so a cancel that only landed at
                # node boundaries would be useless exactly when it matters
                with CancelWatcher(job_id, rt.scheduler, outputs_root) as w:
                    result = await body(span)
                if w.fired:                           # pragma: no cover
                    raise WorkCancelled(f"job {job_id} was cancelled")
                _heartbeat(job_id, node)
                return result
            except (ProcessTimeout, WorkCancelled, ProcessCancelled) as exc:
                span.note(f"terminal: {type(exc).__name__}")
                raise
            except Exception as exc:                  # noqa: BLE001
                last = exc
                if i == policy.attempts - 1:
                    raise
        await asyncio.sleep(policy.backoff_s * (2 ** i))
    raise last                                        # pragma: no cover


# ----------------------------------------------------------------- nodes

def node_clip_analysis(state: GraphState) -> dict:
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = ClipAnalysisAgent()

    def body(span):
        rev = rt.store.next_revision(job_id, "ClipAnalysis")
        art = agent.execute(rt.context(), span, revision=rev)
        return art

    art = _run_node("clip_analysis", ClipAnalysisAgent.id, job_id,
                    state.get("attempt", 1), [], body)
    return {"clip_analysis_id": art.artifact_id, "status": "running"}


def node_vision(state: GraphState) -> dict:
    """Semantic pass over the footage.

    Runs AFTER clip_analysis rather than beside it, and that is a real
    dependency rather than incidental serialisation: the model is only allowed
    to pick from windows the measurement pass produced, so there is nothing for
    it to choose from until those exist. Research runs beside it in parallel -
    it needs no measurements - and the two join at content_strategy.

    Never blocking. A vision failure degrades the artifact and the build
    continues on measurements alone, exactly as it did before this agent
    existed.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = VisionAgent()

    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    if clip_art is None:                              # pragma: no cover
        raise RuntimeError("ClipAnalysis artifact missing")

    def body(span):
        rev = rt.store.next_revision(job_id, "VisionAnalysis")
        return agent.execute(rt.context(), span, clip_set=clip_art.payload,
                             revision=rev)

    try:
        art = _run_node("vision", VisionAgent.id, job_id,
                        state.get("attempt", 1), [clip_art.artifact_id], body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        # Vision is an enhancement, not a prerequisite. Losing it must not
        # cost the operator the video.
        rt.log.append(f"vision failed ({type(exc).__name__}: {exc}); "
                      f"continuing on measurements alone")
        return {"vision_id": None, "vision_failed": str(exc)[:200]}
    return {"vision_id": art.artifact_id, "vision_failed": None}


def node_research(state: GraphState) -> dict:
    """What the world currently says about this video's subject.

    Runs in PARALLEL with vision, both fanning out from clip_analysis and
    joining at content_strategy. That join was verified against this exact
    graph shape before it was adopted: on a revision the director re-runs
    while vision, research and the strategy correctly do not, so the critic
    cycle is unaffected.

    Writes only `research_id` / `research_failed`. Parallel nodes must touch
    DISJOINT state keys - LangGraph raises InvalidUpdateError if two of them
    write the same one, which is why this does not share vision's keys.

    Never blocking: no provider, no results or a bad reply all degrade the
    report and leave the pipeline running.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = ResearchAgent()

    # Vision is a sibling, so it may not have finished. Research reads it only
    # if it happens to be there and works fine without it.
    vision_art = rt.store.get(job_id, "VisionAnalysis", VisionAnalysis)

    def body(span):
        rev = rt.store.next_revision(job_id, "ResearchReport")
        return agent.execute(rt.context(), span,
                             vision=vision_art.payload if vision_art else None,
                             revision=rev)

    try:
        art = _run_node("research", ResearchAgent.id, job_id,
                        state.get("attempt", 1), [], body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"research failed ({type(exc).__name__}: {exc}); "
                      f"continuing without it")
        return {"research_id": None, "research_failed": str(exc)[:200]}
    return {"research_id": art.artifact_id, "research_failed": None}


def node_content_strategy(state: GraphState) -> dict:
    """The decision layer between understanding and execution.

    JOINS vision and research. LangGraph runs it once, after BOTH siblings
    have landed - verified against this exact shape before it was adopted, as
    was the property that matters more: on a revision the director re-runs and
    this node does NOT, because it sits upstream of the cycle. A revision that
    only re-plans the edit therefore costs no second strategy.

    Reads the two artifacts out of the store rather than out of graph state,
    which is the standing rule here - state carries pointers, the store
    carries payloads.

    Never blocking. Losing the strategy costs the director its brief, not the
    operator their video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = ContentStrategyAgent()

    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    if clip_art is None:                              # pragma: no cover
        raise RuntimeError("ClipAnalysis artifact missing")
    vision_art = rt.store.get(job_id, "VisionAnalysis", VisionAnalysis)
    research_art = rt.store.get(job_id, "ResearchReport", ResearchReport)

    inputs = [clip_art.artifact_id]
    inputs += [a.artifact_id for a in (vision_art, research_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "ContentStrategy")
        return agent.execute(
            rt.context(), span, clip_set=clip_art.payload,
            vision=vision_art.payload if vision_art else None,
            research=research_art.payload if research_art else None,
            revision=rev)

    try:
        art = _run_node("content_strategy", ContentStrategyAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"content strategy failed ({type(exc).__name__}: "
                      f"{exc}); the director plans without a brief")
        return {"strategy_id": None, "strategy_failed": str(exc)[:200]}
    return {"strategy_id": art.artifact_id, "strategy_failed": None}


def node_story(state: GraphState) -> dict:
    """The narrative layer between the brief and the edit.

    Runs ONCE, after content_strategy and before editing_director. It sits
    upstream of the critic cycle, so a revision re-plans and re-renders
    without re-authoring the story - the narrative did not change just
    because the cut needs fixing.

    Reads its three upstreams out of the store rather than out of graph
    state, which is the standing rule here: state carries pointers, the store
    carries payloads.

    Never blocking. Losing the story costs the director its narrative order,
    not the operator their video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = StoryAgent()

    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    if clip_art is None:                              # pragma: no cover
        raise RuntimeError("ClipAnalysis artifact missing")
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)
    vision_art = rt.store.get(job_id, "VisionAnalysis", VisionAnalysis)
    research_art = rt.store.get(job_id, "ResearchReport", ResearchReport)

    inputs = [clip_art.artifact_id]
    inputs += [a.artifact_id
               for a in (strategy_art, vision_art, research_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Story")
        return agent.execute(
            rt.context(), span, clip_set=clip_art.payload,
            strategy=strategy_art.payload if strategy_art else None,
            vision=vision_art.payload if vision_art else None,
            research=research_art.payload if research_art else None,
            revision=rev)

    try:
        art = _run_node("story", StoryAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"story failed ({type(exc).__name__}: {exc}); "
                      f"the director plans without a narrative")
        return {"story_id": None, "story_failed": str(exc)[:200]}
    return {"story_id": art.artifact_id, "story_failed": None}


def node_voiceover(state: GraphState) -> dict:
    """What is SAID over the story.

    Runs ONCE, after story and before editing_director, and sits upstream of
    the critic cycle: a revision re-plans and re-renders without rewriting the
    narration, because the words did not change just because the cut needs
    fixing.

    Reads its upstreams out of the store rather than out of graph state,
    which is the standing rule here: state carries pointers, the store
    carries payloads.

    Never blocking. Losing the narration costs the director a script, not the
    operator their video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = VoiceoverAgent()

    story_art = rt.store.get(job_id, "Story", Story)
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)
    research_art = rt.store.get(job_id, "ResearchReport", ResearchReport)

    inputs = [a.artifact_id
              for a in (story_art, strategy_art, research_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Voiceover")
        if rt.job.settings.voiceover == "none":
            # Keep a typed empty artifact for dependent workers and old jobs.
            # No model request, no narration hints or text to duck under.
            span.tool("voiceover.disabled", reason="operator setting")
            empty = Voiceover(domain=rt.job.settings.domain, insufficient_signal=False,
                              voice_rationale="No narration requested", confidence=1.0)
            return agent.wrap(rt.context(), empty, revision=rev,
                              inputs_hash=agent.hash_inputs("disabled-v1", inputs),
                              span=span, confidence=1.0)
        return agent.execute(
            rt.context(), span,
            story=story_art.payload if story_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            research=research_art.payload if research_art else None,
            revision=rev)

    try:
        art = _run_node("voiceover", VoiceoverAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"voiceover failed ({type(exc).__name__}: {exc}); "
                      f"the director plans without a script")
        return {"voiceover_id": None, "voiceover_failed": str(exc)[:200]}
    return {"voiceover_id": art.artifact_id, "voiceover_failed": None}


def node_music(state: GraphState) -> dict:
    """What the cut should sound like underneath.

    Runs ONCE, after voiceover and before editing_director, and sits upstream
    of the critic cycle: a revision re-plans and re-renders without
    re-deciding the score, because the music direction did not change just
    because the cut needs fixing.

    Takes ClipAnalysis as well as the narrative layers - its deterministic
    fallback picks the mood from measured motion using the pipeline's own
    MOOD_BANDS, which needs the measurements.

    Never blocking. Losing the direction costs the director a score brief, not
    the operator their video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = MusicAgent()

    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    story_art = rt.store.get(job_id, "Story", Story)
    vo_art = rt.store.get(job_id, "Voiceover", Voiceover)
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)

    inputs = [a.artifact_id
              for a in (clip_art, story_art, vo_art, strategy_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Music")
        return agent.execute(
            rt.context(), span,
            clip_set=clip_art.payload if clip_art else None,
            story=story_art.payload if story_art else None,
            voiceover=vo_art.payload if vo_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            revision=rev)

    try:
        art = _run_node("music", MusicAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"music failed ({type(exc).__name__}: {exc}); "
                      f"the director plans without a score brief")
        return {"music_id": None, "music_failed": str(exc)[:200]}
    return {"music_id": art.artifact_id, "music_failed": None}


def node_animation(state: GraphState) -> dict:
    """How the cut should LOOK on the canvas.

    Runs ONCE, after music and before editing_director, and sits upstream of
    the critic cycle: a revision re-plans and re-renders without re-deciding
    the look.

    Takes ClipAnalysis as well as the narrative layers, because every framing
    treatment is derived from the clip's orientation against the canvas - the
    same comparison the renderer itself makes.

    Never blocking. Losing the direction costs the director a look brief, not
    the operator their video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = AnimationAgent()

    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    story_art = rt.store.get(job_id, "Story", Story)
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)
    vision_art = rt.store.get(job_id, "VisionAnalysis", VisionAnalysis)

    inputs = [a.artifact_id
              for a in (clip_art, story_art, strategy_art, vision_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Animation")
        return agent.execute(
            rt.context(), span,
            clip_set=clip_art.payload if clip_art else None,
            story=story_art.payload if story_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            vision=vision_art.payload if vision_art else None,
            revision=rev)

    try:
        art = _run_node("animation", AnimationAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"animation failed ({type(exc).__name__}: {exc}); "
                      f"the director plans without a look brief")
        return {"animation_id": None, "animation_failed": str(exc)[:200]}
    return {"animation_id": art.artifact_id, "animation_failed": None}


def node_transition(state: GraphState) -> dict:
    """How one beat gives way to the next.

    Runs ONCE, after animation and before editing_director, and sits upstream
    of the critic cycle: a revision re-plans and re-renders without
    re-choosing the joins.

    Its output reaches the renderer through a path that already exists -
    RenderSpec.xfade_list feeds AT_XFADES, which build_video reads.

    Never blocking. Losing it costs the director a join brief, not the
    operator their video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = TransitionAgent()

    story_art = rt.store.get(job_id, "Story", Story)
    anim_art = rt.store.get(job_id, "Animation", Animation)
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)

    inputs = [a.artifact_id
              for a in (story_art, anim_art, strategy_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Transition")
        return agent.execute(
            rt.context(), span,
            story=story_art.payload if story_art else None,
            animation=anim_art.payload if anim_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            revision=rev)

    try:
        art = _run_node("transition", TransitionAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"transition failed ({type(exc).__name__}: {exc}); "
                      f"the director plans without a join brief")
        return {"transition_id": None, "transition_failed": str(exc)[:200]}
    return {"transition_id": art.artifact_id, "transition_failed": None}


def node_caption(state: GraphState) -> dict:
    """Which of the words already written also appear on screen.

    Runs ONCE, after transition and before editing_director, and sits
    upstream of the critic cycle: a revision re-plans and re-renders without
    re-choosing the words.

    Takes ClipAnalysis as well as the narrative layers, because how much text
    fits on one line depends on the canvas the renderer draws onto.

    Its output reaches the renderer through a path that already exists -
    Segment.caption -> captions.json -> build_video `cut` -> drawtext.

    Never blocking. Losing it costs the cut its captions, not the operator
    their video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = CaptionAgent()

    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    story_art = rt.store.get(job_id, "Story", Story)
    vo_art = rt.store.get(job_id, "Voiceover", Voiceover)
    anim_art = rt.store.get(job_id, "Animation", Animation)

    inputs = [a.artifact_id
              for a in (clip_art, story_art, vo_art, anim_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Caption")
        return agent.execute(
            rt.context(), span,
            story=story_art.payload if story_art else None,
            voiceover=vo_art.payload if vo_art else None,
            animation=anim_art.payload if anim_art else None,
            clip_set=clip_art.payload if clip_art else None,
            revision=rev)

    try:
        art = _run_node("caption", CaptionAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"caption failed ({type(exc).__name__}: {exc}); "
                      f"the director plans without captions")
        return {"caption_id": None, "caption_failed": str(exc)[:200]}
    return {"caption_id": art.artifact_id, "caption_failed": None}


def node_editing_director(state: GraphState) -> dict:
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = EditingDirectorAgent()

    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    if clip_art is None:                              # pragma: no cover
        raise RuntimeError("ClipAnalysis artifact missing")
    vision_art = rt.store.get(job_id, "VisionAnalysis", VisionAnalysis)
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)
    story_art = rt.store.get(job_id, "Story", Story)
    vo_art = rt.store.get(job_id, "Voiceover", Voiceover)
    music_art = rt.store.get(job_id, "Music", Music)
    anim_art = rt.store.get(job_id, "Animation", Animation)
    trans_art = rt.store.get(job_id, "Transition", Transition)
    cap_art = rt.store.get(job_id, "Caption", Caption)

    raw_req = state.get("revision_request")
    request = RevisionRequest(**raw_req) if raw_req else None
    from . import creative_hook as creative
    from .tools import select_tools as select
    long_job = (isinstance(clip_art.payload, ClipAnalysisSet) and
                select.long_form(clip_art.payload.canvas, clip_art.payload.target_seconds))
    reviews = []
    attempt = state.get("attempt", 1)

    def draft(span, request, style=None):
        rev = rt.store.next_revision(job_id, "EditPlan")
        if request is not None:
            span.note(f"revision {state.get('revision_count', 0)}: "
                      f"{request.issue[:120]}")
            span.note("constraints: " + ", ".join(
                f"{k}={v}" for k, v in request.constraints.items()))
        return agent.execute(
            rt.context(), span, clip_set=clip_art.payload,
            revision=rev, revision_request=request,
            clip_analysis_id=clip_art.artifact_id,
            vision=vision_art.payload if vision_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            story=story_art.payload if story_art else None,
            voiceover=vo_art.payload if vo_art else None,
            music=music_art.payload if music_art else None,
            animation=anim_art.payload if anim_art else None,
            transition=trans_art.payload if trans_art else None,
            caption=cap_art.payload if cap_art else None,
            **({"style": style} if style else {}))

    def evaluate(span, art):
        """The same checks a draft gets in the loop below, before rendering."""
        plan = art.payload
        if not isinstance(plan, EditPlan):
            return creative.hold("No edit plan")
        if plan.preflight_issue:
            return creative.hold(plan.preflight_issue)
        issue = (select.duration_issue(clip_art.payload.target_seconds, plan.total_duration)
                 if long_job else None)
        if issue:
            return {**creative.hold(issue), "duration_issue": issue}
        report = creative.evidence_gate(
            rt.context(), span, clip_art.payload, plan, {},
            vision=vision_art.payload if vision_art else None)
        if report is None:
            report = creative.review_draft(rt.context(), span, clip_art.payload, plan,
                                           story_art.payload if story_art else None)
        return report

    def candidates(span):
        """Up to three different editorial plans; the strongest valid one wins.

        Each is checked exactly like a single draft (framing, length, the
        footage evidence, every join, the creative review). A plan that fails
        a check can still win only if no plan passed, and then it goes
        through the normal rewrite loop like any other draft.
        """
        scored = []
        for style in creative.candidate_styles():
            _check_cancelled(job_id)
            try:
                art = draft(span, None, style)
            except (ValueError, RuntimeError) as exc:
                span.note(f"candidate {style} unavailable: {type(exc).__name__}")
                continue
            report = evaluate(span, art)
            report = {**report, "candidate": style, "plan_id": art.artifact_id,
                      "attempt": attempt}
            span.tool("creative.candidate", style=style, decision=report["decision"],
                      score=report.get("score"), reason=report.get("reason", "")[:200],
                      shots=len(art.payload.segments),
                      seconds=round(art.payload.total_duration, 2))
            rt.log.append(f"candidate {style}: {report['decision']} "
                          f"{report.get('score') if report.get('score') is not None else 'unscored'}"
                          f" - {report.get('reason', '')[:120]}")
            scored.append((art, report))
        if not scored:
            return None, None
        art, report = max(scored, key=lambda pair: creative.candidate_rank(pair[1]))
        span.tool("creative.candidate_choice", style=report["candidate"],
                  ranking=[(r["candidate"], r["decision"], r.get("score")) for _, r in scored])
        rt.log.append(f"candidate chosen: {report['candidate']}")
        return art, report

    def targeted(span, request):
        """Repair the rendered plan in place: keep good shots, swap bad ones."""
        if not (long_job and request is not None and state.get("history")
                and creative.targeted_request(request)):
            return None
        try:
            previous = _pinned(rt, job_id, "EditPlan", EditPlan,
                               state["history"][-1].get("edit_plan_id"))
        except RuntimeError:
            return None
        if previous is None or not isinstance(previous.payload, EditPlan):
            return None
        started = time.time()
        before = (span.tokens_in, span.tokens_out, span.usd) if hasattr(span, "tokens_in") else (0, 0, 0.0)
        try:
            rebuilt = creative.repair_long(
                rt.context(), span, previous.payload, clip_art.payload, request,
                {"issues": []}, vision_art.payload if vision_art else None,
                agent._cut_cap(rt.context()))
        except (OSError, ValueError, TypeError, KeyError) as exc:
            span.note(f"targeted revision unavailable: {type(exc).__name__}")
            return None
        if rebuilt is None:
            span.tool("revision.targeted", applied=False)
            return None
        from .artifacts import Decision, Cost
        kept = sum(1 for s in rebuilt.segments if any(
            (s.clip_id, s.start, s.end) == (p.clip_id, p.start, p.end)
            for p in previous.payload.segments))
        span.tool("revision.targeted", applied=True, kept=kept,
                  replaced=len(rebuilt.segments) - kept,
                  windows=request.constraints.get("replace_windows"))
        rt.log.append(f"targeted revision: kept {kept} shot(s), "
                      f"replaced {len(rebuilt.segments) - kept}")
        rev = rt.store.next_revision(job_id, "EditPlan")
        cost = Cost(tokens_in=getattr(span, "tokens_in", 0) - before[0],
                    tokens_out=getattr(span, "tokens_out", 0) - before[1],
                    usd=getattr(span, "usd", 0.0) - before[2], wall_s=time.time() - started)
        return agent.wrap(
            rt.context(), rebuilt, revision=rev, span=span,
            inputs_hash=agent.hash_inputs("targeted-revision-v1", previous.artifact_id,
                                          creative.draft_key(rebuilt)),
            decisions=[Decision(what="Targeted revision", chose=f"kept {kept} shot(s)",
                                why=request.issue[:240], decided_by="policy",
                                confidence=0.8)], cost=cost)

    def body(span):
        # The Creative Director checks a storyboard, not an encoded video.
        # One rewrite plus at most one targeted assembly repair. Neither
        # consumes a render attempt or resets the critic's separate budget.
        reviews.clear()
        correction = request
        seen_drafts = set()
        for round_no in (1, 2, 3):
            checked_report = None
            if round_no >= 2:
                from .artifacts import Decision, Cost
                started = time.time()
                cost_before = (span.tokens_in, span.tokens_out, span.usd) if hasattr(span, "tokens_in") else None
                _check_cancelled(job_id)
                short_storyboard = (not long_job and isinstance(clip_art.payload, ClipAnalysisSet)
                                    and len(art.payload.segments) <= 12)
                try:
                    if long_job:
                        rebuilt = creative.repair_long(
                            rt.context(), span, art.payload, clip_art.payload, correction,
                            reviews[-1], vision_art.payload if vision_art else None,
                            agent._cut_cap(rt.context()))
                    elif round_no == 3:
                        repair = (creative.trim_rejected if creative.trim_targets(art.payload, reviews[-1])
                                  else creative.repair_assembly)
                        rebuilt = repair(rt.context(), span, art.payload, clip_art.payload,
                                         correction, reviews[-1])
                        if rebuilt is None:
                            _check_cancelled(job_id)
                            rebuilt = creative.adaptive_story(
                                rt.context(), span, art.payload, clip_art.payload, correction,
                                vision=vision_art.payload if vision_art else None)
                    else:
                        rebuilt = None
                        if short_storyboard and vision_art is not None:
                            rebuilt, checked_report = creative.compete(
                                rt.context(), span, art.payload, clip_art.payload, correction,
                                vision_art.payload, story_art.payload if story_art else None,
                                cancel=lambda: _check_cancelled(job_id))
                        if rebuilt is None:
                            _check_cancelled(job_id)
                            rebuilt = creative.picture_rewrite(
                                rt.context(), span, art.payload, clip_art.payload, correction,
                                vision=vision_art.payload if vision_art else None)
                        if (rebuilt is None and short_storyboard and vision_art is not None
                                and getattr(vision_art.payload, "analysed_clips", None)):
                            _check_cancelled(job_id)
                            span.tool("creative.alternative", reason="no verified recut")
                            rebuilt = creative.adaptive_story(
                                rt.context(), span, art.payload, clip_art.payload, correction,
                                vision=vision_art.payload)
                except (OSError, ValueError, TypeError, KeyError) as exc:
                    span.note(f"Picture rewrite unavailable: {type(exc).__name__}")
                    rebuilt = None
                if round_no == 3 and rebuilt is None:
                    # Retain the actual scored report, not an unscored third review.
                    reviews[-1]["decision"] = "HOLD"
                    reviews[-1]["repair"] = "No verified replacement or alternative story"
                    span.tool("creative.repair_hold", **reviews[-1])
                    rt.log.append("creative repair: HOLD - " + reviews[-1]["repair"])
                    return art
                if rebuilt is not None:
                    rev = rt.store.next_revision(job_id, "EditPlan")
                    cost = Cost(tokens_in=span.tokens_in - cost_before[0],
                                tokens_out=span.tokens_out - cost_before[1],
                                usd=span.usd - cost_before[2], wall_s=time.time()-started)
                    art = agent.wrap(
                        rt.context(), rebuilt, revision=rev, span=span,
                        inputs_hash=agent.hash_inputs("picture-rewrite-v1", art.artifact_id,
                                                      creative.draft_key(rebuilt)),
                        decisions=[Decision(what="Creative Director recut",
                                            chose=rebuilt.strategy[:180],
                                            why=correction.issue[:240], decided_by="llm",
                                            confidence=0.7)], cost=cost)
                elif short_storyboard:
                    # Do not undo a failed evidence check by asking the text
                    # planner to invent a replacement scene.
                    report = creative.hold("No safe sequence with a visible opening, "
                                           "assembly action and answer; review source footage")
                    report.update(round=round_no, attempt=attempt, plan_id=art.artifact_id)
                    reviews.append(report)
                    span.tool("creative.review", **report)
                    rt.log.append("creative review 2: HOLD - " + report["reason"])
                    return art
                else:
                    art = draft(span, correction)
            elif correction is None and creative.candidate_count() > 1 and \
                    isinstance(clip_art.payload, ClipAnalysisSet):
                art, checked_report = candidates(span)
                if art is None:
                    art, checked_report = draft(span, correction), None
            else:
                art = targeted(span, correction) or draft(span, correction)
            if isinstance(art.payload, EditPlan) and art.payload.preflight_issue:
                report = creative.hold(art.payload.preflight_issue)
                report.update(round=round_no, attempt=attempt, plan_id=art.artifact_id)
                reviews.append(report)
                span.tool("creative.review", **report)
                rt.log.append("creative hold: " + report["reason"])
                return art
            length_issue = (select.duration_issue(clip_art.payload.target_seconds,
                                                  art.payload.total_duration) if long_job else None)
            review_on = creative.review_enabled()
            if not review_on and not length_issue:
                return art
            _check_cancelled(job_id)
            key = creative.draft_key(art.payload)
            if length_issue:
                # Never ask a grader to legitimise an excerpt as the full brief.
                report = creative.hold(length_issue)
                report["duration_issue"] = length_issue
                # A replan can close a gap, not conjure missing steps: a
                # draft under REPLAN_MIN_SHARE of the target (27 Dec real
                # run: 23 s of 300 s) is held at once, not paid for twice.
                if (review_on and round_no == 1 and len(art.payload.segments) >= 2 and
                        art.payload.total_duration
                        >= select.REPLAN_MIN_SHARE * clip_art.payload.target_seconds and
                        sum(c.technical.duration for c in clip_art.payload.usable_clips)
                        >= clip_art.payload.target_seconds - select.TOP_UP_MIN):
                    report.update(decision="REWRITE", issues=["duration"], replace_shots=[],
                                  rewrite="Replan the full build around distinct visible steps.")
            elif key in seen_drafts:
                report = creative.hold("Rewrite did not change the visible edit")
            elif checked_report is not None:
                report = dict(checked_report)
            else:
                report = None
                if isinstance(clip_art.payload, ClipAnalysisSet):
                    report = creative.evidence_gate(
                        rt.context(), span, clip_art.payload, art.payload,
                        correction.constraints if correction else {},
                        vision=vision_art.payload if vision_art else None)
                if report is None:
                    report = creative.review_draft(
                        rt.context(), span, clip_art.payload, art.payload,
                        story_art.payload if story_art else None)
            if long_job:
                report.update(target_seconds=clip_art.payload.target_seconds,
                              planned_seconds=art.payload.total_duration)
            if report["decision"] == "REWRITE" and round_no >= 2:
                if (round_no == 3 or not isinstance(clip_art.payload, ClipAnalysisSet)
                        or not (bool(report.get("replace_shots")) if long_job else
                                (creative.repair_target(art.payload, report)
                                 or creative.trim_targets(art.payload, report)
                                 or creative.pivot_required(art.payload, report)))):
                    report["decision"] = "HOLD"
            report.update(round=round_no, attempt=attempt, plan_id=art.artifact_id)
            reviews.append(report)
            span.tool("creative.review", **report)
            rt.log.append(f"creative review {round_no}: {report['decision']} "
                          f"{report['score'] if report['score'] is not None else 'unscored'} "
                          f"- {report['reason']}")
            if report["decision"] != "REWRITE":
                return art
            seen_drafts.add(key)
            correction = creative.rewrite_request(art.payload, report, correction, attempt)
        raise AssertionError("creative review exceeded its revision limit")

    _write_footage_quality(rt, vision_art, clip_art)
    inputs = [clip_art.artifact_id]
    inputs += [a.artifact_id
               for a in (vision_art, strategy_art, story_art, vo_art,
                         music_art, anim_art, trans_art, cap_art)
               if a]
    if request is not None and state.get("critic_id"):
        inputs.append(state["critic_id"])
    art = _run_node("editing_director", EditingDirectorAgent.id, job_id,
                    state.get("attempt", 1), inputs, body)
    out = {"edit_plan_id": art.artifact_id, "revision_request": None,
           "creative_reviews": list(state.get("creative_reviews") or []) + reviews}
    if reviews and reviews[-1]["decision"] == "HOLD":
        out.update(status="escalated", verdict="ESCALATE",
                   error="Creative hold before rendering: " + reviews[-1]["reason"])
        # An earlier reviewed render, if any, still owns its own plan.
        if state.get("history"):
            last = state["history"][-1]
            out["edit_plan_id"] = last["edit_plan_id"]
            # The critic counted a revision for a re-cut that was held and
            # never rendered: a creative hold does not use up a revision.
            if type(last.get("attempt")) is int:
                out["attempt"] = last["attempt"]
                out["revision_count"] = max(0, len(state["history"]) - 1)
            out["render_plan_id"] = last["edit_plan_id"]
        else:
            best = creative.best_review_draft(reviews)
            if best:
                out["edit_plan_id"] = best["plan_id"]
                reviews[-1]["review_only_plan"] = best["plan_id"]
                reviews[-1]["review_only_score"] = best["score"]
                out["creative_hold"] = reviews[-1]["reason"]
                rt.log.append(f"creative hold: rendering the best valid draft "
                              f"(review score {best['score']}) for private review only")
    return out


def _write_footage_quality(rt, vision_art, clip_art):
    """Before any cut: what the recording shows, and what it is missing."""
    if vision_art is None or not isinstance(clip_art.payload, ClipAnalysisSet):
        return
    try:
        import json
        from .tools import build_state
        report = build_state.footage_report(vision_art.payload, clip_art.payload)
        build = Path(rt.job.build_dir)
        build.mkdir(parents=True, exist_ok=True)
        (build / "footage_quality.json").write_text(json.dumps(report, indent=2),
                                                     encoding="utf-8")
        rt.log.append("footage quality: %d observed step(s), %d complete, %d demo(s)%s" % (
            report["observed_steps"], report["complete_attachments"],
            report["demonstrations"],
            "; " + " ".join(report["recommended_footage"][:2])
            if report["recommended_footage"] else ""))
    except (OSError, TypeError, ValueError, AttributeError) as exc:
        rt.log.append(f"footage quality report skipped: {type(exc).__name__}")


def _pinned(rt, job_id: str, kind: str, model, want: str | None):
    """The exact revision the graph selected, never "whatever is newest".

    A creative hold can select an earlier draft than the latest EditPlan, and
    an escalation can select an earlier render. With an id in state, only that
    revision is acceptable: a missing one is a technical error, not a reason
    to fall back to another revision. Without an id (a checkpoint from before
    the id existed) the newest revision is the only answer there is.
    """
    if want:
        for art in rt.store.all_revisions(job_id, kind, model):
            if art.artifact_id == want:
                return art
        raise RuntimeError(f"selected {kind} {want} is missing from the store")
    return rt.store.get(job_id, kind, model)


async def node_render(state: GraphState) -> dict:
    """The one async node - and the reason the graph runs under `ainvoke`.

    Rendering is the only stage that blocks for minutes. Awaiting the
    scheduler instead of calling `pool.run(...)` means the event loop is free
    for that whole time: other jobs' nodes progress, the deadline timer fires
    on schedule, and a cancel is delivered promptly rather than after ffmpeg
    happens to finish.

    The work itself still runs on a bounded pool worker, so concurrency,
    determinism, caching and artifact recording are all unchanged.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = RenderingAgent()
    attempt = state.get("attempt", 1)
    policy = POLICIES.get("render", NodePolicy())

    plan_art = _pinned(rt, job_id, "EditPlan", EditPlan, state.get("edit_plan_id"))
    if plan_art is None:                              # pragma: no cover
        raise RuntimeError("EditPlan artifact missing")

    # The score. Optional on purpose: the music node is never blocking, and a
    # job resumed from a checkpoint written before the Music agent existed has
    # no such artifact. Absent, the renderer takes its silent-mux path exactly
    # as it did before - present, the mood reaches generate_music.
    music_art = rt.store.get(job_id, "Music", Music)
    # The visual directions, for the graphics they may carry. Optional for
    # the same reason the score is: a job resumed from an older checkpoint,
    # or one whose Animation node degraded, renders exactly as before.
    animation_art = rt.store.get(job_id, "Animation", Animation)

    async def body(span):
        rev = rt.store.next_revision(job_id, "RenderResult")
        span.tool("scheduler.submit", job_id=job_id, label="render",
                  timeout_s=policy.timeout_s)
        from contextvars import copy_context
        work = rt.scheduler.submit(
            job_id, copy_context().run, agent.execute, rt.context(), span,
            plan=plan_art.payload, attempt=attempt, revision=rev,
            edit_plan_id=plan_art.artifact_id,
            music=music_art.payload if music_art else None,
            animation=animation_art.payload if animation_art else None,
            stage_timeout_s=policy.timeout_s,
            label="render", timeout_s=policy.timeout_s)
        return await work

    upstream = [plan_art.artifact_id]
    if music_art:
        upstream.append(music_art.artifact_id)
    if animation_art:
        upstream.append(animation_art.artifact_id)
    art = await _run_node_async("render", RenderingAgent.id, job_id, attempt,
                                upstream, body)
    return {"render_id": art.artifact_id, "render_plan_id": plan_art.artifact_id}


def node_visual_review(state: GraphState) -> dict:
    """The Quality team's look at the finished video, shot by shot.

    Inside the revise cycle: it runs after EVERY render, so a re-cut is
    looked at again. Never blocking - a review that fails leaves the Critic
    judging exactly as it did before this node existed.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    attempt = state.get("attempt", 1)
    try:
        render_art = _pinned(rt, job_id, "RenderResult", RenderResult,
                             state.get("render_id"))
        plan_art = _pinned(rt, job_id, "EditPlan", EditPlan, state.get("edit_plan_id"))
    except RuntimeError as exc:
        return {"visual_review_id": None, "visual_review_failed": str(exc)[:200]}
    if render_art is None or plan_art is None:          # pragma: no cover
        return {"visual_review_id": None,
                "visual_review_failed": "no render to review"}
    story_art = rt.store.get(job_id, "Story", Story)
    about = story_art.payload.logline if story_art else ""

    def body(span):
        rev = rt.store.next_revision(job_id, "VisualReview")
        return VisualReviewAgent().execute(
            rt.context(), span, render=render_art.payload,
            plan=plan_art.payload, attempt=attempt, about=about,
            revision=rev)

    try:
        art = _run_node("visual_review", VisualReviewAgent.id, job_id,
                        attempt, [render_art.artifact_id,
                                  plan_art.artifact_id], body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"visual review failed ({type(exc).__name__}: {exc}); "
                      f"the critic judges without it")
        return {"visual_review_id": None,
                "visual_review_failed": str(exc)[:200]}
    return {"visual_review_id": art.artifact_id, "visual_review_failed": None}


def node_critic(state: GraphState) -> dict:
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = CriticAgent()
    attempt = state.get("attempt", 1)

    render_art = _pinned(rt, job_id, "RenderResult", RenderResult, state.get("render_id"))
    plan_art = _pinned(rt, job_id, "EditPlan", EditPlan, state.get("edit_plan_id"))
    clip_art = rt.store.get(job_id, "ClipAnalysis", ClipAnalysisSet)
    if not (render_art and plan_art and clip_art):    # pragma: no cover
        raise RuntimeError("critic is missing an upstream artifact")
    cut_from = state.get("render_plan_id")
    if cut_from and cut_from != plan_art.artifact_id:
        raise RuntimeError(f"render {render_art.artifact_id} was cut from "
                           f"{cut_from}, not the selected plan {plan_art.artifact_id}")

    previous = None
    prior = rt.store.all_revisions(job_id, "CriticResult", CriticResult)
    if prior:
        previous = prior[-1].payload

    # only the review of THIS render counts
    visual = None
    want = state.get("visual_review_id")
    if want:
        visual_art = next(
            (a for a in rt.store.all_revisions(job_id, "VisualReview",
                                               VisualReview)
             if a.artifact_id == want), None)
        if visual_art is not None and visual_art.payload.attempt == attempt:
            visual = visual_art.payload
    if visual is None and state.get("visual_review_failed"):
        visual = VisualReview(attempt=attempt, reviewed=False,
                              summary="not reviewed: visual review node failed")

    holder: dict[str, Any] = {}

    def body(span):
        rev = rt.store.next_revision(job_id, "CriticResult")
        art, request = agent.execute(
            rt.context(), span, render=render_art.payload,
            plan=plan_art.payload, clip_set=clip_art.payload, attempt=attempt,
            revision_count=state.get("revision_count", 0),
            max_revisions=state.get("max_revisions", 2),
            previous=previous,
            previously_tried=state.get("previously_tried", []),
            pass_threshold=state.get("pass_threshold",
                                     DEFAULT_PASS_THRESHOLD),
            revision=rev, render_id=render_art.artifact_id,
            visual=visual)
        holder["request"] = request
        return art

    inputs = [render_art.artifact_id, plan_art.artifact_id, clip_art.artifact_id]
    if want and visual is not None and visual.reviewed:
        inputs.append(want)
    if prior:
        inputs.append(prior[-1].artifact_id)
    art = _run_node("critic", CriticAgent.id, job_id, attempt, inputs, body)

    result: CriticResult = art.payload
    request: RevisionRequest | None = holder.get("request")

    history = list(state.get("history", []))
    history.append({
        "attempt": attempt, "verdict": result.verdict,
        "score": result.overall_score,
        "video": render_art.payload.video_path,
        "cache_hits": render_art.payload.cache_hits,
        "edit_plan_id": plan_art.artifact_id,
        "render_id": render_art.artifact_id,
        "critic_id": art.artifact_id,
    })
    if state.get("creative_hold"):
        # A review-only render of a held cut. The critic's result is kept
        # for the reviewer, but it neither approves the cut nor starts a
        # revision: no request, no revision or attempt counted.
        history[-1]["creative_hold"] = True
        return {"critic_id": art.artifact_id, "verdict": "ESCALATE",
                "history": history, "revision_request": None}

    # Each attempt renders over the same file. Keep a copy of the best one so
    # far, so an escalation can ship it rather than a worse last attempt.
    if result.verdict != "PASS" and _best_attempt(history) is history[-1]:
        history[-1]["kept"] = _keep_copy(render_art.payload.video_path,
                                         history)

    out: dict = {"critic_id": art.artifact_id, "verdict": result.verdict,
                 "history": history}
    if (result.verdict == "ESCALATE"
            and state.get("revision_count", 0) < state.get("max_revisions", 2)):
        out["error"] = result.summary      # why it stopped before the limit

    if result.verdict == "REVISE" and request is not None:
        tried = list(state.get("previously_tried", []))
        key = request.constraint_key()
        if any(t.get("key") == key for t in tried):
            # Anti-oscillation: this exact constraint has already been tried
            # and did not fix it. Looping on it again would burn a render to
            # reach the same place.
            out["verdict"] = "ESCALATE"
            out["revision_request"] = None
            out["status"] = "escalated"
            out["error"] = ("the critic re-issued a constraint that was "
                            "already tried and did not resolve the issue")
            return out
        scores = [h.get("score") for h in history if type(h.get("score")) in (int, float)]
        if len(scores) >= 2 and scores[-1] <= max(scores[:-1]) + PLATEAU_GAIN:
            # A revision that did not lift the score is a plateau: another
            # render would cost time for the same verdict. Keep the best.
            out["verdict"] = "ESCALATE"
            out["revision_request"] = None
            out["status"] = "escalated"
            out["error"] = ("revision plateau: %.1f after a best of %.1f; the best "
                            "attempt is kept for review" % (scores[-1], max(scores[:-1])))
            return out
        tried.append({"key": key, "constraints": request.constraints,
                      "from_attempt": attempt})
        out["revision_request"] = request.model_dump(mode="json")
        out["previously_tried"] = tried
        out["revision_count"] = state.get("revision_count", 0) + 1
        out["attempt"] = attempt + 1
    return out


KEPT_SUFFIX = ".best"
# A revision must beat the best earlier score by more than this to earn
# another render.
PLATEAU_GAIN = 1.0


def _best_attempt(history: list[dict]) -> dict | None:
    """The highest-scoring attempt; on a tie, the later one."""
    best = None
    for h in history:
        if best is None or (h.get("score") or 0) >= (best.get("score") or 0):
            best = h
    return best


def _keep_copy(video: str | None, history: list[dict]) -> str | None:
    """Copy `video` aside as the best attempt so far; drop older copies."""
    import shutil
    if not video or not Path(video).is_file():
        return None
    src = Path(video)
    kept = src.with_name(f".{src.stem}{KEPT_SUFFIX}{src.suffix}")
    try:
        shutil.copyfile(src, kept)
    except OSError:
        return None
    for h in history[:-1]:
        h.pop("kept", None)
    return str(kept)


def _drop_kept(history: list[dict]) -> None:
    for h in history:
        k = h.get("kept")
        if k:
            Path(k).unlink(missing_ok=True)


def node_finish(state: GraphState) -> dict:
    _drop_kept(state.get("history") or [])
    return {"status": "done"}


def node_escalate(state: GraphState) -> dict:
    """Hand the job to a human, with the BEST attempt rather than the last.

    Each revision renders over the same file, and a revision can score lower
    than the one before it. When the best attempt was not the last, its kept
    copy is moved back over the video and the ids the packaging steps read
    (render, edit plan, critic) point at that attempt again.
    """
    out = {"status": "escalated",
           "error": state.get("error")
                    or "maximum revisions reached without a passing render"}
    if state.get("creative_hold"):
        out.update(verdict="ESCALATE", error=(
            "Creative hold before rendering: " + state["creative_hold"]
            + " (best valid draft rendered for private review only)"))
    history = list(state.get("history") or [])
    best = _best_attempt(history)
    if best is None or best is history[-1]:
        _drop_kept(history)
        return out
    kept, video = best.get("kept"), best.get("video")
    if kept and video and Path(kept).is_file():
        import os
        os.replace(kept, video)
        best.pop("kept", None)
        out.update(render_id=best["render_id"],
                   edit_plan_id=best["edit_plan_id"],
                   critic_id=best["critic_id"])
        try:
            runtime_for(state["job_id"]).log.append(
                f"escalate: shipping attempt {best['attempt']} "
                f"(score {best.get('score')}), not the last attempt "
                f"(score {history[-1].get('score')})")
        except Exception:                 # noqa: BLE001 - log only
            pass
    _drop_kept(history)
    return out


def node_thumbnail(state: GraphState) -> dict:
    """Which frame of the delivered video represents it. PACKAGING.

    Runs ONCE, after finish or escalate - so after the render/critic cycle
    has settled on the video that ships. It reads that render and the plan
    it was cut from by the ids the cycle left in state, chooses a frame of
    it, and grabs it with master_stage's own single-frame operation. It
    cannot cost a render, trigger a revision or change the video.

    Never blocking, and never touches the job's status: losing it leaves
    master_stage's thumbnail in place, not the operator without a video.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = ThumbnailAgent()

    def pick(kind, model, wanted):
        revs = rt.store.all_revisions(job_id, kind, model)
        return next((a for a in revs if a.artifact_id == wanted),
                    revs[-1] if revs else None)

    render_art = pick("RenderResult", RenderResult, state.get("render_id"))
    plan_art = pick("EditPlan", EditPlan, state.get("edit_plan_id"))
    if render_art is None or plan_art is None:
        rt.log.append("thumbnail skipped: there is no delivered render to "
                      "package")
        return {"thumbnail_id": None,
                "thumbnail_failed": "no delivered render"}
    vision_art = rt.store.get(job_id, "VisionAnalysis", VisionAnalysis)
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)
    story_art = rt.store.get(job_id, "Story", Story)

    inputs = [render_art.artifact_id, plan_art.artifact_id]
    inputs += [a.artifact_id
               for a in (vision_art, strategy_art, story_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Thumbnail")
        return agent.execute(
            rt.context(), span, plan=plan_art.payload,
            render=render_art.payload,
            vision=vision_art.payload if vision_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            story=story_art.payload if story_art else None,
            verdict=state.get("verdict"), revision=rev)

    try:
        art = _run_node("thumbnail", ThumbnailAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"thumbnail failed ({type(exc).__name__}: {exc}); "
                      f"master_stage's thumbnail stays the one shown")
        return {"thumbnail_id": None, "thumbnail_failed": str(exc)[:200]}
    return {"thumbnail_id": art.artifact_id, "thumbnail_failed": None}


def node_title(state: GraphState) -> dict:
    """The title the delivered video is published under. PACKAGING.

    Runs ONCE, after the thumbnail - so after the render/critic cycle has
    settled on the video that ships. It reads the plan that video was cut
    from by the id the cycle left in state, so story beats on clips the cut
    dropped cannot lend it a word. It cannot cost a render, trigger a
    revision or rename the delivered file.

    Never blocking, and never touches the job's status: losing it leaves the
    operator's title, or the placeholder, exactly as it was.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = TitleAgent()

    plans = rt.store.all_revisions(job_id, "EditPlan", EditPlan)
    plan_art = next((a for a in plans
                     if a.artifact_id == state.get("edit_plan_id")),
                    plans[-1] if plans else None)
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)
    story_art = rt.store.get(job_id, "Story", Story)
    research_art = rt.store.get(job_id, "ResearchReport", ResearchReport)

    inputs = [a.artifact_id
              for a in (plan_art, strategy_art, story_art, research_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Title")
        return agent.execute(
            rt.context(), span,
            plan=plan_art.payload if plan_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            story=story_art.payload if story_art else None,
            research=research_art.payload if research_art else None,
            revision=rev)

    try:
        art = _run_node("title", TitleAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"title failed ({type(exc).__name__}: {exc}); the "
                      f"video keeps the title it already had")
        return {"title_id": None, "title_failed": str(exc)[:200]}
    return {"title_id": art.artifact_id, "title_failed": None}


def node_publishing(state: GraphState) -> dict:
    """The publishing PLAN for the delivered video. PACKAGING's last step.

    Runs ONCE, after the title - so after the cycle has settled on the video
    that ships and after its thumbnail and title exist. It reads that render
    by the id the cycle left in state, verifies the deliverables and states
    what the operator must do to publish. It uploads nothing: no provider
    exists, and publishing is the operator's act.

    Never blocking, and never touches the job's status.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = PublishingAgent()

    renders = rt.store.all_revisions(job_id, "RenderResult", RenderResult)
    render_art = next((a for a in renders
                       if a.artifact_id == state.get("render_id")),
                      renders[-1] if renders else None)
    if render_art is None:
        rt.log.append("publishing skipped: there is no delivered render")
        return {"publishing_id": None,
                "publishing_failed": "no delivered render"}
    thumb_art = rt.store.get(job_id, "Thumbnail", Thumbnail)
    title_art = rt.store.get(job_id, "Title", Title)

    inputs = [a.artifact_id for a in (render_art, thumb_art, title_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Publishing")
        return agent.execute(
            rt.context(), span, render=render_art.payload,
            thumbnail=thumb_art.payload if thumb_art else None,
            title=title_art.payload if title_art else None,
            # a creatively held cut is never "ready", whatever the critic said
            verdict=("ESCALATE" if state.get("creative_hold") else state.get("verdict")),
            revision=rev)

    try:
        art = _run_node("publishing", PublishingAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"publishing failed ({type(exc).__name__}: {exc}); "
                      f"no plan was made, and nothing was published")
        return {"publishing_id": None, "publishing_failed": str(exc)[:200]}
    return {"publishing_id": art.artifact_id, "publishing_failed": None}


def node_performance_analysis(state: GraphState) -> dict:
    """How the delivered video performed. The last step, after packaging.

    Runs ONCE, after the publishing plan exists. It reads that plan by the
    id the packaging step left in state, and reports performance as
    unavailable with the measured reasons: nothing here publishes, nothing
    records which video was uploaded, and nothing can read analytics. The
    critic's result and Research's report are passed in only so they can be
    named as EXCLUDED - pre-publication signals, never performance.

    Never blocking, and never touches the job's status.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = PerformanceAnalysisAgent()

    plans = rt.store.all_revisions(job_id, "Publishing", Publishing)
    pub_art = next((a for a in plans
                    if a.artifact_id == state.get("publishing_id")),
                   plans[-1] if plans else None)
    critics = rt.store.all_revisions(job_id, "CriticResult", CriticResult)
    critic_art = next((a for a in critics
                       if a.artifact_id == state.get("critic_id")),
                      critics[-1] if critics else None)
    research_art = rt.store.get(job_id, "ResearchReport", ResearchReport)
    title_art = rt.store.get(job_id, "Title", Title)

    inputs = [a.artifact_id for a in (pub_art, critic_art, research_art,
                                      title_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "PerformanceAnalysis")
        return agent.execute(
            rt.context(), span,
            publishing=pub_art.payload if pub_art else None,
            critic=critic_art.payload if critic_art else None,
            research=research_art.payload if research_art else None,
            title=title_art.payload if title_art else None,
            revision=rev)

    try:
        art = _run_node("performance_analysis", PerformanceAnalysisAgent.id,
                        job_id, state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"performance analysis failed ({type(exc).__name__}: "
                      f"{exc}); no report was made, and no figure was "
                      f"invented")
        return {"performance_id": None, "performance_failed": str(exc)[:200]}
    return {"performance_id": art.artifact_id, "performance_failed": None}


def node_learning(state: GraphState) -> dict:
    """What was learned from how the video performed. The very last step.

    Runs ONCE, after the performance report. It reads that report by the id
    left in state, this job's strategy, the edit that shipped, the critic's
    final result and the publishing plan - each by the id the cycle and the
    packaging left in state - plus the whole shared history, and reports
    that nothing can be learned while no outcome exists. It proposes nothing
    and changes no configuration; it has no path to code at all.

    Never blocking, and never touches the job's status.
    """
    job_id = state["job_id"]
    rt = runtime_for(job_id)
    agent = LearningAgent()

    def chosen(kind, model, key):
        arts = rt.store.all_revisions(job_id, kind, model)
        return next((a for a in arts if a.artifact_id == state.get(key)),
                    arts[-1] if arts else None)

    perf_art = chosen("PerformanceAnalysis", PerformanceAnalysis,
                      "performance_id")
    strategy_art = rt.store.get(job_id, "ContentStrategy", ContentStrategy)
    plan_art = chosen("EditPlan", EditPlan, "edit_plan_id")
    critic_art = chosen("CriticResult", CriticResult, "critic_id")
    pub_art = chosen("Publishing", Publishing, "publishing_id")

    inputs = [a.artifact_id for a in (perf_art, strategy_art, plan_art,
                                      critic_art, pub_art) if a]

    def body(span):
        rev = rt.store.next_revision(job_id, "Learning")
        return agent.execute(
            rt.context(), span,
            performance=perf_art.payload if perf_art else None,
            strategy=strategy_art.payload if strategy_art else None,
            plan=plan_art.payload if plan_art else None,
            critic=critic_art.payload if critic_art else None,
            publishing=pub_art.payload if pub_art else None,
            revision=rev,
            creative_reviews=state.get("creative_reviews") or [])

    try:
        art = _run_node("learning", LearningAgent.id, job_id,
                        state.get("attempt", 1), inputs, body)
    except (ProcessTimeout, WorkCancelled, ProcessCancelled):
        raise
    except Exception as exc:                          # noqa: BLE001
        rt.log.append(f"learning failed ({type(exc).__name__}: {exc}); "
                      f"nothing was learned, proposed or changed")
        return {"learning_id": None, "learning_failed": str(exc)[:200]}
    return {"learning_id": art.artifact_id, "learning_failed": None}


# ------------------------------------------------------------- routing

def route_after_edit(state: GraphState) -> Literal["render", "hold", "previous"]:
    reviews = state.get("creative_reviews") or []
    if reviews and reviews[-1]["decision"] == "HOLD":
        if state.get("history"):
            return "previous"
        # A held cut with a valid draft is still rendered, for review only.
        # With no valid draft there is nothing honest to render.
        return "render" if reviews[-1].get("review_only_plan") else "hold"
    return "render"


def route_after_critic(state: GraphState) -> Literal["revise", "escalate", "finish"]:
    if state.get("creative_hold"):
        # Creatively rejected: never re-cut automatically, never finish as PASS.
        return "escalate"
    verdict = state.get("verdict", "PASS")
    if verdict == "REVISE" and state.get("revision_request"):
        return "revise"
    if verdict == "ESCALATE":
        return "escalate"
    if verdict == "REVISE":                # REVISE with nothing to act on
        return "escalate"
    return "finish"


# --------------------------------------------------------------- builder

def _wire(g: "StateGraph") -> "StateGraph":
    """Nodes and edges. Shared by the sync and async builders so the two can
    never drift into different topologies."""
    g.add_node("clip_analysis", node_clip_analysis)
    g.add_node("vision", node_vision)
    g.add_node("research", node_research)
    g.add_node("content_strategy", node_content_strategy)
    g.add_node("story", node_story)
    g.add_node("voiceover", node_voiceover)
    g.add_node("music", node_music)
    g.add_node("animation", node_animation)
    g.add_node("transition", node_transition)
    g.add_node("caption", node_caption)
    g.add_node("editing_director", node_editing_director)
    g.add_node("render", node_render)
    g.add_node("visual_review", node_visual_review)
    g.add_node("critic", node_critic)
    g.add_node("finish", node_finish)
    g.add_node("escalate", node_escalate)
    g.add_node("thumbnail", node_thumbnail)
    g.add_node("title", node_title)
    g.add_node("publishing", node_publishing)
    g.add_node("performance_analysis", node_performance_analysis)
    g.add_node("learning", node_learning)

    g.set_entry_point("clip_analysis")
    # fan out: vision and research are independent of each other
    g.add_edge("clip_analysis", "vision")
    g.add_edge("clip_analysis", "research")
    # join: the STRATEGY waits for both, then briefs the director. Vision and
    # research answer "what is there"; the director answers "how to cut it".
    # Neither question is "what are we saying", which is why they no longer
    # meet at the director.
    g.add_edge("vision", "content_strategy")
    g.add_edge("research", "content_strategy")
    # the brief becomes a narrative, and only then an edit. Three distinct
    # questions - what we are saying, how it is told, how it is cut - and
    # every one of them sits OUTSIDE the critic cycle, so a revision re-plans
    # without re-deciding the message or re-authoring the story.
    g.add_edge("content_strategy", "story")
    g.add_edge("story", "voiceover")
    g.add_edge("voiceover", "music")
    g.add_edge("music", "animation")
    g.add_edge("animation", "transition")
    g.add_edge("transition", "caption")
    g.add_edge("caption", "editing_director")
    g.add_conditional_edges("editing_director", route_after_edit, {
        "render": "render", "hold": "learning", "previous": "escalate"})
    # the Quality team: a vision model looks at the cut, then the critic
    # judges with what it saw - both inside the cycle, after every render
    g.add_edge("render", "visual_review")
    g.add_edge("visual_review", "critic")
    g.add_conditional_edges("critic", route_after_critic, {
        "revise": "editing_director",     # <- the cycle
        "escalate": "escalate",
        "finish": "finish",
    })
    # packaging: whichever way the cycle ended, the delivered video gets its
    # thumbnail once - after the cycle, so it can never re-enter it
    g.add_edge("finish", "thumbnail")
    g.add_edge("escalate", "thumbnail")
    g.add_edge("thumbnail", "title")
    g.add_edge("title", "publishing")
    g.add_edge("publishing", "performance_analysis")
    g.add_edge("performance_analysis", "learning")
    g.add_edge("learning", END)
    return g


def build_graph(checkpoint_path: str | Path):
    """Compile with the SYNC checkpointer - for reading state, not running.

    `node_render` is a coroutine, so this build cannot be `invoke`d; it exists
    so `peek_state` and the resume tests can inspect a checkpoint without an
    event loop. The two savers share one on-disk format, so a checkpoint
    written by the async run is fully readable here.

    `check_same_thread=False` because LangGraph writes checkpoints from
    whichever thread is executing the graph, and the connection is guarded by
    the saver itself.
    """
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(checkpoint_path), check_same_thread=False)
    saver = SqliteSaver(conn)
    return _wire(StateGraph(GraphState)).compile(checkpointer=saver), conn


@asynccontextmanager
async def build_graph_async(checkpoint_path: str | Path):
    """Compile with the ASYNC checkpointer - what actually runs a job.

    `SqliteSaver` raises NotImplementedError on every async method, so driving
    the graph with `ainvoke` requires `AsyncSqliteSaver`. Both write the same
    `checkpoints` / `writes` tables, which is what lets a job started before
    this change still resume, and lets `peek_state` keep its sync reader.
    """
    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
    async with AsyncSqliteSaver.from_conn_string(str(checkpoint_path)) as saver:
        yield _wire(StateGraph(GraphState)).compile(checkpointer=saver)


def initial_state(job: JobState,
                  pass_threshold: float = DEFAULT_PASS_THRESHOLD) -> GraphState:
    return {
        "job_id": job.job_id, "status": "running", "error": None,
        "attempt": 1, "revision_count": 0,
        "max_revisions": job.max_revisions,
        "pass_threshold": pass_threshold,
        "verdict": "", "revision_request": None,
        "previously_tried": [], "history": [],
    }


__all__ = ["GraphState", "Runtime", "register", "runtime_for", "unregister",
           "build_graph", "build_graph_async", "initial_state",
           "route_after_critic", "POLICIES", "NodePolicy"]
