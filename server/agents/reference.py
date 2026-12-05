"""
Make a new video look like an earlier one.

The operator picks one of their past Alpha Titans productions. Every decision
that production made is in the shared store, so its LOOK can be read back
exactly and applied to new clips. The content - story, narration, captions,
title - is still written fresh for the new footage: this copies how a video
looks and moves, never what it says.

What is copied, and how firmly
------------------------------
Hard - filled into the job's settings, which every agent already obeys:
  * music mood          (`music`, when it is "auto")
  * pacing              (`pacing`, from the reference's average cut length,
                         when it is "auto")
  * length              (`target_seconds`, when none was asked for)
  * transitions         the reference's rendered sequence, cycled over the
                         new junctions by the Transition agent

Guidance - shown to the agents that write the look:
  * visual style and pacing feel   -> Animation
  * narration voice                -> Voiceover

An explicit choice the operator made always wins over the reference; only
"auto" fields are filled.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

JOB_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

# average cut length -> the pacing literal the planner already understands
_FAST_BELOW_S = 3.0
_BALANCED_BELOW_S = 5.0


@dataclass(frozen=True)
class ReferenceLook:
    job_id: str
    title: str = ""
    mood: str | None = None
    xfades: list[str] = field(default_factory=list)
    cuts: int = 0
    mean_cut_s: float | None = None
    total_s: float | None = None
    visual_style: str = ""
    pacing_feel: str = ""
    voice: str = ""
    caption_share: float | None = None     # beats with words / beats

    @property
    def pacing(self) -> str | None:
        if self.mean_cut_s is None:
            return None
        if self.mean_cut_s < _FAST_BELOW_S:
            return "fast"
        if self.mean_cut_s < _BALANCED_BELOW_S:
            return "balanced"
        return "relaxed"

    def guidance(self) -> str:
        """A prompt section for the agents that write the LOOK. Says plainly
        that only the look is copied, never the content."""
        rows = [f"A PAST VIDEO TO MATCH IN LOOK - production {self.job_id}"
                + (f' ("{self.title}")' if self.title else ""),
                "  Match how it LOOKS and MOVES. Do not copy what it shows "
                "or says: the footage and story here are new."]
        if self.visual_style:
            rows.append(f"  visual style  {self.visual_style}")
        if self.pacing_feel:
            rows.append(f"  pacing feel   {self.pacing_feel}")
        if self.mean_cut_s is not None:
            rows.append(f"  cuts          {self.cuts} of about "
                        f"{self.mean_cut_s:.1f}s each")
        if self.voice:
            rows.append(f"  narration     voice: {self.voice}")
        if self.caption_share is not None:
            rows.append(f"  on-screen words  on about "
                        f"{round(self.caption_share * 100)}% of beats")
        return "\n".join(rows) + "\n"

    def summary(self) -> dict:
        return {"job_id": self.job_id, "title": self.title,
                "mood": self.mood, "transitions": self.xfades,
                "cuts": self.cuts, "mean_cut_s": self.mean_cut_s,
                "total_s": self.total_s, "pacing": self.pacing,
                "visual_style": self.visual_style, "voice": self.voice}


def _payload(store, job_id: str, kind: str) -> dict | None:
    raw = store.get_raw(job_id, kind)
    p = (raw or {}).get("payload")
    return p if isinstance(p, dict) else None


def look_for(store, job_id: str) -> ReferenceLook | None:
    """The look of a FINISHED production, or None if there is none to copy.

    Finished means it has an edit plan and a render: a reference must be a
    video that exists, not a plan that never became one."""
    if not job_id or not JOB_ID.match(job_id) or store is None:
        return None
    plan = _payload(store, job_id, "EditPlan")
    render = _payload(store, job_id, "RenderResult")
    if not plan or not render or not plan.get("segments"):
        return None

    segs = plan["segments"]
    durs = [float(s.get("duration") or 0) for s in segs]
    music = _payload(store, job_id, "Music") or {}
    trans = _payload(store, job_id, "Transition") or {}
    anim = _payload(store, job_id, "Animation") or {}
    vo = _payload(store, job_id, "Voiceover") or {}
    title = _payload(store, job_id, "Title") or {}

    xfades = [x for x in plan.get("xfade_list") or [] if isinstance(x, str)]
    if not xfades:
        xfades = [c.get("kind") for c in trans.get("choices") or []
                  if isinstance(c, dict) and c.get("kind")]

    directions = anim.get("directions") or []
    worded = [d for d in directions if isinstance(d, dict)
              and d.get("caption_intent") not in (None, "none")]
    mood = music.get("mood") if music.get("mood") not in (None, "none") \
        else None
    total = (render.get("technical") or {}).get("duration") \
        or plan.get("total_duration")

    return ReferenceLook(
        job_id=job_id,
        title=str(title.get("text") or "")[:120],
        mood=mood,
        xfades=xfades,
        cuts=len(segs),
        mean_cut_s=round(sum(durs) / len(durs), 2) if durs else None,
        total_s=round(float(total), 1) if total else None,
        visual_style=str(anim.get("visual_style") or "")[:240],
        pacing_feel=str(anim.get("pacing_feel") or "")[:160],
        voice=str(vo.get("voice") or "") if vo.get("segments") else "",
        caption_share=(len(worded) / len(directions)) if directions else None,
    )


def apply(settings, look: ReferenceLook):
    """Settings with the reference's hard choices filled into every field
    the operator left on "auto". Their own choices are never overwritten."""
    from .artifacts import JobSettings
    import typing

    moods = typing.get_args(JobSettings.model_fields["music"].annotation)
    update = {}
    if settings.music == "auto" and look.mood in moods:
        update["music"] = look.mood
    if settings.pacing == "auto" and look.pacing:
        update["pacing"] = look.pacing
    if settings.target_seconds is None and look.total_s:
        update["target_seconds"] = look.total_s
    return settings.model_copy(update=update) if update else settings


def listing(store, limit: int = 40) -> list[dict]:
    """Finished productions that can be copied, newest first, for the
    Create screen's picker."""
    out = []
    for job_id in store.jobs():
        look = look_for(store, job_id)
        if look is not None:
            out.append(look.summary())
        if len(out) >= limit:
            break
    return out


def for_job(ctx) -> ReferenceLook | None:
    """The reference look of the job an agent is working on, if it has one."""
    ref = (getattr(ctx.job.settings, "reference_job", "") or "").strip()
    if not ref or ref == ctx.job.job_id:
        return None
    return look_for(ctx.store, ref)


__all__ = ["ReferenceLook", "apply", "for_job", "listing", "look_for"]
