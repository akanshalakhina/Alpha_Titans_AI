"""
Vision Agent - semantic understanding of the footage.

WHAT IT IS FOR
--------------
ClipAnalysis can tell you a clip measures 9.7 mean YDIF between 4.2s and 7.8s.
It cannot tell you that stretch is the moment the dish comes out of the oven,
the summit comes into view, or the product is first switched on. Vision adds
that layer, and nothing else in the system can.

DOMAIN NEUTRAL, DELIBERATELY
----------------------------
The prompt describes whatever the operator says the footage is - a recipe, a
trail run, a match, an unboxing - or says plainly that the subject is
unspecified. There are no LEGO assumptions, no fixed shot taxonomy and no
enumerated "kinds". The existing server/vision.py hardcodes "a LEGO build" in
its prompts; this agent reuses that module's genuinely neutral machinery
(frame sampling, the defensive JSON parser) and leaves its prompts behind.

THE RULE THIS AGENT EXISTS TO ENFORCE
-------------------------------------
The model may NOT author a timestamp. Deterministic code scans each clip's
measured YDIF series and offers a short list of candidate windows; the model
returns an INDEX into that list. So "which stretch is the strongest reveal" is
a judgement the model makes, while "where exactly that stretch is" stays a
measurement. Every other number the model returns - moment offsets, scores -
is clamped to the clip's real duration and to 0-100 before it is stored.

Everything the model returns is untrusted input. Clip ids are clamped to ones
actually uploaded, and no model output ever becomes a path, an argument or a
filter string.

FALLBACK
--------
With no API key the agent still produces a VisionAnalysis: the measured
candidate windows, no semantics, `live=False` and `degraded=True`. Downstream
agents get the windows and simply have no interpretation to use - which is the
state the system was in before this agent existed, made explicit rather than
implied.
"""

from __future__ import annotations

import math
import re
import os
import time
from pathlib import Path

from .tools.llm_tools import VISION_RETRIES
from .artifacts import (Artifact, CandidateWindow, ClipAnalysis,
                        ClipAnalysisSet, Cost, Decision, InterestingMoment,
                        VisionAnalysis, VisionClip)
from .base import Agent, AgentContext
from .store import is_transient
from .tools import select_tools as ST
from .tools.pipeline_bridge import SERVER_DIR  # noqa: F401  (sys.path)
from .trace import TraceSpan

import vision as _legacy_vision    # existing module, UNMODIFIED
from .tools.llm_tools import answer_identity, prefer_for

# Frames are the cost driver, so the cap is explicit and configurable. The env
# name is the one the legacy vision layer already documents.
DEFAULT_FRAMES = 4
MAX_FRAMES = 8
DEFAULT_MAX_CLIPS = 12

CLIP_PROMPT = """You are analysing frames from ONE clip of {subject}.

{n} frames are shown, evenly spaced across a clip that is {dur:.1f} seconds long.

Describe only what you can actually see. "unclear" is far more useful to me
than a confident guess.

MEASURED WINDOWS
These stretches were measured from the footage itself. You may NOT invent your
own timestamps - choose one of these by its index, or use null if none of them
captures the most interesting moment:

{windows}

Reply with ONLY a JSON object, no prose around it:

{{
  "summary": "<one sentence on what this clip shows>",
  "subjects": ["<the main things visible>"],
  "actions": ["<what is being done, if anything>"],
  "scene_description": "<the setting, in a few words>",
  "interesting_moments": [
    {{"at": <seconds from clip start, 0-{dur:.1f}>, "what": "<what happens>"}}
  ],
  "hook_score": <0-100, how well this clip would OPEN a short video>,
  "visual_quality": <0-100, framing, focus, lighting, steadiness>,
  "chosen_window": <index from the list above, or null>,
  "window_rationale": "<why that window, in a few words>",
  "confidence": <0-100, how sure you are about `summary`>,
  "notes": "<anything else worth knowing, or empty>"
}}"""

CROSS_PROMPT = """Here are descriptions of {n} clips from one shoot of {subject},
each already analysed.

{summaries}

Decide how they fit together as ONE short video.

Reply with ONLY a JSON object:

{{
  "order": ["<clip>", "..."],
  "hook": "<the clip that should open, or null>",
  "duplicates": [["<clip>", "<clip that covers the same thing>"]],
  "story": "<one sentence describing the sequence you chose>"
}}

Use ONLY these exact clip names: {names}
If two clips genuinely show different things, do NOT call them duplicates.
If no clip is a clear opener, set "hook" to null."""


def _subject(domain: str) -> str:
    """How the prompt refers to the footage. Never assumes a subject."""
    domain = (domain or "").strip()
    return domain if domain else "an unspecified subject - work it out from the frames"


def _frames_per_clip() -> int:
    try:
        return max(1, min(MAX_FRAMES,
                          int(os.environ.get("AT_VISION_FRAMES", DEFAULT_FRAMES))))
    except (TypeError, ValueError):
        return DEFAULT_FRAMES


def _max_clips() -> int:
    try:
        return max(1, int(os.environ.get("AT_VISION_MAX_CLIPS",
                                         DEFAULT_MAX_CLIPS)))
    except (TypeError, ValueError):
        return DEFAULT_MAX_CLIPS


def _num(raw, lo: float, hi: float, fallback: float = 0.0) -> float:
    if isinstance(raw, bool):
        return fallback
    try:
        v = float(raw)
    except (TypeError, ValueError, OverflowError):
        return fallback
    if not math.isfinite(v):
        return fallback
    return max(lo, min(hi, v))


def _str_list(raw, limit: int = 8, each: int = 60) -> list[str]:
    if not isinstance(raw, list):
        return []
    return [str(x)[:each] for x in raw[:limit] if isinstance(x, (str, int, float))]


# `HTTP Error 503: Service Unavailable`, as urllib words it.
_STATUS = re.compile(r"HTTP Error \d{3}: [A-Za-z ]+")


def _why_nothing(failures: list[str]) -> str:
    """Why there are no semantics: the provider, or the model.

    Run 2cf39b516a5f: Gemini answered every call with HTTP 503, "this
    model is currently experiencing high demand", through all six
    retries. The artifact recorded "the model produced nothing usable",
    which is the sentence for a model that answers badly - and
    `store.is_transient` reads exactly these strings to decide what may
    be cached. So a passing outage was filed as a settled fact about
    this job, and every later run would have been handed the
    vision-less analysis from cache long after the provider recovered.

    The reasons are already in `failures`, one per clip. When they are
    ALL the transport's, the transport is the answer and the provider's
    own status goes in the message. One clip failing for its own
    reasons is not an outage, so that keeps the original wording.
    """
    if failures and all(is_transient(f) for f in failures):
        # The provider's own status line, verbatim. Paraphrasing it
        # would lose the words `is_transient` matches on, which is the
        # whole point of saying it here rather than in a note.
        m = _STATUS.search(failures[0])
        said = m.group(0) if m else failures[0][:80]
        return (f"the provider refused every call ({said}) - a busy "
                f"service, not an answer about this footage")
    return "the model produced nothing usable"


class VisionAgent(Agent):
    id = "vision"
    produces = "VisionAnalysis"
    uses_llm = True
    agency = "reasoning"

    def execute(self, ctx: AgentContext, span: TraceSpan,
                clip_set: ClipAnalysisSet,
                revision: int = 0) -> Artifact[VisionAnalysis]:
        started = time.time()
        from .tools import temporal
        domain = ctx.job.settings.domain
        describe = ctx.llm.describe()
        follow = temporal.enabled() and any(k in (domain or "").lower()
                                            for k in ("lego", "robot", "build", "technic"))

        inputs_hash = self.hash_inputs(
            [(c.clip_id, c.technical.duration, c.motion.mean_ydif)
             for c in clip_set.clips],
            domain, describe.get("provider"), describe.get("model"),
            _frames_per_clip(), "vision-prompt-v2-validated-evidence", temporal.VERSION, follow,
            temporal.strip_settings(),
            [(c.clip_id, c.technical.display, c.technical.fps) for c in clip_set.clips],
            answer_identity("vision"),
        )

        # Existing cache convention: same footage, same domain, same model and
        # same prompt version means the previous answer still stands.
        cached = ctx.store.get_by_inputs(ctx.job.job_id, "VisionAnalysis",
                                         inputs_hash, VisionAnalysis)
        if cached is not None:
            span.note(f"inputs unchanged - reusing VisionAnalysis "
                      f"rev{cached.revision}")
            span.cache(len(cached.payload.clips))
            span.skipped("cache hit")
            return cached

        usable = clip_set.usable_clips[:_max_clips()]
        if not usable:
            raise RuntimeError("no usable clips to analyse")

        # ---- deterministic first: windows come from the measurements -------
        windows: dict[str, list[dict]] = {}
        for c in usable:
            span.tool("select.candidate_windows", clip=c.clip_id)
            windows[c.clip_id] = ST.candidate_windows(c)

        if not ctx.llm.available():
            return self._fallback(ctx, span, clip_set, usable, windows,
                                  inputs_hash, revision, started,
                                  describe.get("why_disabled") or
                                  "no LLM configured")

        # ---- semantic pass, one call per clip ------------------------------
        clips: dict[str, VisionClip] = {}
        failures: list[str] = []
        tok_in = tok_out = 0
        usd = 0.0

        # A provider that refused one clip through every retry is down for
        # the next one too. Run 2cf39b516a5f spent ~154s of a 268s vision
        # span learning that twice - the same six retries and 63s of backoff
        # per clip - while the studio sat on "Analyzing your footage". The
        # first clip pays full price for the finding; the rest are told.
        #
        # Only a TRANSPORT refusal trips this (the same test the cache uses,
        # `store.is_transient`). A model that cannot describe a dark clip may
        # describe a bright one perfectly and is asked again. And the skipped
        # clip's reason carries the provider's own status line, so the
        # degradation is still recognised as transient and not cached.
        provider_down: str | None = None
        for c in usable:
            if provider_down is not None:
                got = VisionClip(
                    clip_id=c.clip_id, analysed=False,
                    candidate_windows=[CandidateWindow(**w)
                                       for w in windows[c.clip_id]],
                    failure=f"not asked: the provider refused the previous "
                            f"clip ({provider_down})")
                span.note(f"{c.clip_id}: skipped, provider down")
                clips[c.clip_id] = got
                failures.append(f"{c.clip_id}: {got.failure}")
                continue
            got, cost = self._analyse_clip(ctx, span, c, windows[c.clip_id],
                                           domain)
            tok_in += cost[0]
            tok_out += cost[1]
            usd += cost[2]
            clips[c.clip_id] = got
            if got.failure:
                failures.append(f"{c.clip_id}: {got.failure}")
                if is_transient(got.failure):
                    m = _STATUS.search(got.failure)
                    provider_down = m.group(0) if m else got.failure[:120]

        analysed = [c for c in clips.values() if c.analysed]
        if not analysed:
            span.note("every clip failed - falling back to measurements only")
            return self._fallback(ctx, span, clip_set, usable, windows,
                                  inputs_hash, revision, started,
                                  _why_nothing(failures),
                                  partial=clips, failures=failures,
                                  cost=(tok_in, tok_out, usd))

        if follow:
            # Bound requests for an entire production, not just individual clips.
            budget = temporal.strip_budget(len(analysed))
            deadline = started + temporal.strip_settings()[2]
            for previous in analysed:
                clip = clip_set.by_id(previous.clip_id)
                if time.time() >= deadline:
                    span.note("Temporal analysis budget exhausted; remaining clips use overview")
                    break
                if not clip or clip.technical.duration < 2.5:
                    continue
                updated, spent = temporal.analyse(ctx, span, clip, previous, budget)
                tok_in += spent[0]
                tok_out += spent[1]
                usd += spent[2]
                clips[clip.clip_id] = updated
            analysed = [c for c in clips.values() if c.analysed]

        # ---- cross-clip pass: summaries only, no images --------------------
        cross, cross_cost = self._analyse_across(ctx, span, analysed, domain)
        tok_in += cross_cost[0]
        tok_out += cross_cost[1]
        usd += cross_cost[2]

        payload = VisionAnalysis(
            domain=domain, provider=describe.get("provider"),
            model=describe.get("model"), frames_per_clip=_frames_per_clip(),
            live=True, clips=clips, failures=failures, **cross)

        decisions = self._decisions(payload, live=True)
        for c in analysed:
            ctx.emit("  %-26s %s (hook %.0f, quality %.0f, conf %.0f)"
                     % (c.clip_id, (c.summary or "")[:44], c.hook_score,
                        c.visual_quality, c.confidence))

        confidence = round(
            sum(c.confidence for c in analysed) / len(analysed) / 100.0, 3)
        return self.wrap(ctx, payload, revision=revision,
                         inputs_hash=inputs_hash, span=span,
                         decisions=decisions, confidence=confidence,
                         degraded=bool(failures),
                         fallback_used=None,
                         cost=Cost(tokens_in=tok_in, tokens_out=tok_out,
                                   usd=round(usd, 6),
                                   wall_s=round(time.time() - started, 2)))

    # --------------------------------------------------------- per clip

    def _analyse_clip(self, ctx: AgentContext, span: TraceSpan,
                      clip: ClipAnalysis, windows: list[dict],
                      domain: str) -> tuple[VisionClip, tuple[int, int, float]]:
        cw = [CandidateWindow(**w) for w in windows]
        dur = clip.technical.duration

        span.tool("probe.sample_frames", clip=clip.clip_id,
                  frames=_frames_per_clip())
        frames = _legacy_vision.sample_frames(Path(clip.path), dur,
                                              _frames_per_clip())
        if not frames:
            return (VisionClip(clip_id=clip.clip_id, analysed=False,
                               candidate_windows=cw,
                               failure="could not sample frames"),
                    (0, 0, 0.0))

        listing = "\n".join(
            "  [%d] %.1f-%.1fs (%.1fs), measured motion %.2f"
            % (w["index"], w["start"], w["end"], w["duration"], w["mean_ydif"])
            for w in windows) or "  (none - this clip could not be measured)"

        prompt = CLIP_PROMPT.format(subject=_subject(domain), n=len(frames),
                                    dur=dur, windows=listing)
        span.tool("llm.complete_json", clip=clip.clip_id, images=len(frames),
                  prompt_chars=len(prompt))
        # Worth far more patience than a text call: a clip refused here is
        # a clip nothing downstream can ground a beat in, so the whole story
        # ends up built on whatever else succeeded.
        raw, reply = ctx.llm.complete_json(prompt, max_tokens=1200, prefer=prefer_for("vision"),
                                           images=frames,
                                           retries=VISION_RETRIES)
        cost = (reply.tokens_in, reply.tokens_out, reply.usd)
        span.llm(reply.tokens_in, reply.tokens_out, reply.usd)

        if not reply.ok:
            return (VisionClip(clip_id=clip.clip_id, analysed=False,
                               candidate_windows=cw,
                               failure=f"call failed: {reply.error}"), cost)
        if not isinstance(raw, dict):
            return (VisionClip(clip_id=clip.clip_id, analysed=False,
                               candidate_windows=cw,
                               failure="reply was not a JSON object"), cost)

        return self._clean(clip, raw, cw), cost

    def _clean(self, clip: ClipAnalysis, raw: dict,
               cw: list[CandidateWindow]) -> VisionClip:
        """Range-check and clamp one reply. The model is untrusted input."""
        dur = clip.technical.duration

        moments = []
        rows = raw.get("interesting_moments")
        seen = set()
        for m in rows if isinstance(rows, list) else []:
            if not isinstance(m, dict) or not isinstance(m.get("what"), str):
                continue
            # Do not turn an invented offset into a real opening or ending.
            at = _num(m.get("at"), -1.0, math.inf, -1.0)
            what = " ".join(m["what"].split())[:120]
            if not what or not 0 <= at < dur:
                continue
            if round(at, 2) < dur:
                at = round(at, 2)
            key = (at, what.casefold())
            if key in seen:
                continue
            seen.add(key)
            moments.append(InterestingMoment(at=at, what=what))
            if len(moments) == 6:
                break

        chosen = raw.get("chosen_window")
        valid = {w.index for w in cw}
        if type(chosen) not in (int, float) or chosen not in valid:
            chosen = None
        else:
            chosen = int(chosen)

        return VisionClip(
            clip_id=clip.clip_id, analysed=True,
            summary=str(raw.get("summary") or "")[:200],
            subjects=_str_list(raw.get("subjects")),
            actions=_str_list(raw.get("actions")),
            scene_description=str(raw.get("scene_description") or "")[:200],
            interesting_moments=moments,
            hook_score=_num(raw.get("hook_score"), 0, 100),
            visual_quality=_num(raw.get("visual_quality"), 0, 100),
            candidate_windows=cw,
            chosen_window=chosen,
            window_rationale=str(raw.get("window_rationale") or "")[:200],
            confidence=_num(raw.get("confidence"), 0, 100),
            notes=str(raw.get("notes") or "")[:200],
        )

    # ------------------------------------------------------- across clips

    def _analyse_across(self, ctx: AgentContext, span: TraceSpan,
                        analysed: list[VisionClip],
                        domain: str) -> tuple[dict, tuple[int, int, float]]:
        known = {c.clip_id for c in analysed}
        if len(analysed) < 2:
            return ({"ordering_signal": [c.clip_id for c in analysed],
                     "hook_clip": analysed[0].clip_id if analysed else None,
                     "duplicates": [], "story": ""}, (0, 0, 0.0))

        summaries = "\n".join(
            "- %s: %s | subjects: %s | hook %.0f | quality %.0f | conf %.0f"
            % (c.clip_id, c.summary or "unclear", ", ".join(c.subjects) or "-",
               c.hook_score, c.visual_quality, c.confidence)
            for c in analysed)
        prompt = CROSS_PROMPT.format(n=len(analysed), subject=_subject(domain),
                                     summaries=summaries,
                                     names=", ".join(sorted(known)))
        span.tool("llm.complete_json", pass_="cross-clip", images=0,
                  clips=len(analysed))
        raw, reply = ctx.llm.complete_json(prompt, max_tokens=800, prefer=prefer_for("vision"))
        cost = (reply.tokens_in, reply.tokens_out, reply.usd)
        span.llm(reply.tokens_in, reply.tokens_out, reply.usd)

        if not reply.ok or not isinstance(raw, dict):
            span.note("cross-clip pass unusable - per-clip analysis kept")
            return ({"ordering_signal": [], "hook_clip": None,
                     "duplicates": [], "story": ""}, cost)

        # every id clamped to one we actually analysed
        order = raw.get("order")
        if (not isinstance(order, list) or len(order) != len(known)
                or not all(isinstance(n, str) for n in order) or set(order) != known):
            order = []  # even a full-length answer can repeat one clip and omit another
        hook = raw.get("hook")
        if not isinstance(hook, str) or hook not in known:
            hook = None
        dups = []
        pairs = raw.get("duplicates")
        for pair in pairs[:8] if isinstance(pairs, list) else []:
            if (isinstance(pair, (list, tuple)) and len(pair) == 2
                    and all(isinstance(n, str) and n in known for n in pair)
                    and pair[0] != pair[1]):
                dups.append((pair[0], pair[1]))
        return ({"ordering_signal": order,
                 "hook_clip": hook,
                 "duplicates": dups,
                 "story": str(raw.get("story") or "")[:300]}, cost)

    # ---------------------------------------------------------- fallback

    def _fallback(self, ctx: AgentContext, span: TraceSpan,
                  clip_set: ClipAnalysisSet, usable: list[ClipAnalysis],
                  windows: dict, inputs_hash: str, revision: int,
                  started: float, why: str, partial: dict | None = None,
                  failures: list[str] | None = None,
                  cost: tuple = (0, 0, 0.0)) -> Artifact[VisionAnalysis]:
        """Measured windows, no semantics. Honest about what is missing."""
        span.fallback(f"measurements only ({why})")
        clips = dict(partial or {})
        for c in usable:
            if c.clip_id in clips:
                continue
            clips[c.clip_id] = VisionClip(
                clip_id=c.clip_id, analysed=False,
                candidate_windows=[CandidateWindow(**w)
                                   for w in windows[c.clip_id]],
                failure=why)

        payload = VisionAnalysis(
            domain=ctx.job.settings.domain, provider=None, model=None,
            frames_per_clip=0, live=False, clips=clips,
            failures=list(failures or []))

        ctx.emit("vision: %s - candidate windows measured for %d clip(s), "
                 "no semantic analysis" % (why, len(clips)))
        return self.wrap(
            ctx, payload, revision=revision, inputs_hash=inputs_hash,
            span=span, decisions=self._decisions(payload, live=False, why=why),
            confidence=0.0, degraded=True,
            fallback_used=f"measurements only ({why})",
            cost=Cost(tokens_in=cost[0], tokens_out=cost[1], usd=cost[2],
                      wall_s=round(time.time() - started, 2)))

    # --------------------------------------------------------- decisions

    def _decisions(self, payload: VisionAnalysis, live: bool,
                   why: str = "") -> list[Decision]:
        out: list[Decision] = []
        if not live:
            out.append(Decision(
                what="Semantic analysis",
                chose="not performed - measurements only",
                why=(f"{why}; the candidate windows below were still measured "
                     f"from the footage, so downstream agents keep the timing "
                     f"data and simply have no interpretation to use"),
                decided_by="fallback", confidence=1.0))
            return out

        analysed = payload.analysed_clips
        out.append(Decision(
            what="What the footage shows",
            chose=f"{len(analysed)} of {len(payload.clips)} clip(s) analysed",
            why="; ".join(f"{c.clip_id}: {c.summary}" for c in analysed[:4])
                or "nothing legible",
            decided_by="llm",
            confidence=round(
                sum(c.confidence for c in analysed) / len(analysed) / 100.0, 2)
                if analysed else 0.0))

        picked = [c for c in analysed if c.chosen_window is not None]
        if picked:
            out.append(Decision(
                what="Strongest measured window per clip",
                chose="; ".join(
                    "%s -> %.1f-%.1fs" % (c.clip_id, c.best_window().start,
                                          c.best_window().end)
                    for c in picked[:4]),
                why=("the model chose from windows the pipeline MEASURED; it "
                     "cannot author a timestamp, only pick one of these: "
                     + "; ".join(c.window_rationale for c in picked[:3]
                                 if c.window_rationale)),
                decided_by="llm", confidence=0.7))

        if payload.hook_clip:
            best = payload.for_clip(payload.hook_clip)
            out.append(Decision(
                what="Suggested opener", chose=payload.hook_clip,
                why=(f"highest hook score ({best.hook_score:.0f}) across the "
                     f"batch: {best.summary}" if best else "cross-clip pass"),
                decided_by="llm", confidence=0.65))

        if payload.duplicates:
            out.append(Decision(
                what="Redundant material",
                chose=f"{len(payload.duplicates)} pair(s)",
                why="; ".join(f"{a} ~ {b}" for a, b in payload.duplicates),
                decided_by="llm", confidence=0.6))

        if payload.story:
            out.append(Decision(
                what="Story reading", chose=payload.story[:120],
                why="the sequence the model would cut these into",
                decided_by="llm", confidence=0.6))
        return out


__all__ = ["VisionAgent"]
