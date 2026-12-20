"""
Build-state tracking from observed action sequences.

The temporal scan records, per clip, when a part was picked up, touched to
the model, released and seen in place (``ActionSequence``). Until now only
the window code used those times; the story writer, the planner and the
reviewers saw a line of text. This module keeps the observations as a build
timeline so that:

* a plan can be checked for backward progression (a step shown after a
  later step of the same build) and repeated steps, with the exact shot
  and transition named instead of "the last shot of the batch";
* a footage report can say, before rendering, what the recording actually
  contains and what it is missing.

Only observed sequences count. Nothing here infers an action from a label,
and the report never proposes an action that was not seen.
"""

from __future__ import annotations

from dataclasses import dataclass

ATTACH_KINDS = {"attachment", "contact", "release"}
DEMO_KINDS = {"manual_demo", "motion_demo"}


@dataclass(frozen=True)
class Step:
    clip_id: str
    clip_order: int
    part: str
    kind: str
    start: float
    end: float
    contact: float | None
    release: float | None
    result: float | None
    at: float

    @property
    def key(self) -> str:
        return self.part.strip().lower()

    @property
    def is_attachment(self) -> bool:
        return self.kind in ATTACH_KINDS

    @property
    def is_demo(self) -> bool:
        return self.kind in DEMO_KINDS

    @property
    def action(self) -> tuple[float, float]:
        """The span that must stay visible: contact to result, else the window."""
        a = self.contact if self.contact is not None else self.start
        b = self.result if self.result is not None else (
            self.release if self.release is not None else self.end)
        return a, max(b, a)

    def describe(self) -> str:
        bits = [f"{self.part} {self.kind.replace('_', ' ')}"]
        times = [(n, v) for n, v in (("contact", self.contact), ("release", self.release),
                                    ("in place", self.result)) if v is not None]
        if times:
            bits.append("(" + ", ".join(f"{n} {v:.1f}s" for n, v in times) + ")")
        return " ".join(bits)


def steps(vision, clip_order: list[str] | None = None) -> list[Step]:
    """Every observed sequence, in recording order (clip order, then time)."""
    if vision is None:
        return []
    clips = [c for c in getattr(vision, "analysed_clips", []) or []]
    order = {cid: i for i, cid in enumerate(clip_order or [c.clip_id for c in clips])}
    found = []
    for c in clips:
        for m in c.interesting_moments or []:
            seq = getattr(m, "sequence", None)
            if seq is None:
                continue
            found.append(Step(c.clip_id, order.get(c.clip_id, len(order)), seq.part,
                              seq.kind, seq.start, seq.end, seq.contact, seq.release,
                              seq.result, m.at))
    found.sort(key=lambda s: (s.clip_order, s.action[0], s.start))
    return found


def moment_timing(moment) -> str:
    """Prompt text for one moment, with its observed action times when known."""
    seq = getattr(moment, "sequence", None)
    if seq is None:
        return moment.what
    parts = [f"{n} {v:.1f}s" for n, v in (("contact", seq.contact), ("release", seq.release),
                                          ("in place", seq.result)) if v is not None]
    if seq.motion:
        parts.append(f"moving {seq.motion[0]:.1f}-{seq.motion[1]:.1f}s")
    return moment.what + (" [" + ", ".join(parts) + "]" if parts else "")


def shot_steps(shot, timeline: list[Step], *, whole: bool = True) -> list[Step]:
    """Steps whose action a shot shows. ``whole`` requires contact-to-result."""
    out = []
    for s in timeline:
        if s.clip_id != shot.clip_id:
            continue
        a, b = s.action
        if whole and shot.start - 0.05 <= a and b <= shot.end + 0.05:
            out.append(s)
        elif not whole and a < shot.end and b > shot.start:
            out.append(s)
    return out


def check_plan(plan, timeline: list[Step], *, teaser_shots: set[int] = frozenset()):
    """Name the exact shots and joins that break the build order.

    Returns a list of ``(shot_index, previous_index, problem)``. A teaser
    (the opening result-first question) and demonstrations are exempt: an
    intentional preview of the finished model is not a regression.
    """
    if not timeline:
        return []
    position = {id(s): i for i, s in enumerate(timeline)}
    shown: dict[str, int] = {}          # part -> shot that showed it attached
    furthest: tuple[int, int] | None = None   # (timeline position, shot)
    problems = []
    for shot in plan.segments:
        if shot.index in teaser_shots:
            continue
        here = [s for s in shot_steps(shot, timeline, whole=False) if s.is_attachment]
        for s in here:
            if s.key in shown and shown[s.key] != shot.index:
                problems.append((shot.index, shown[s.key],
                                 f"repeats the {s.part} step already shown in shot {shown[s.key]}"))
        if here:
            first = min(position[id(s)] for s in here)
            if (furthest is not None and first < furthest[0]
                    and timeline[first].clip_id == timeline[furthest[0]].clip_id
                    and timeline[first].key not in shown):
                # An earlier, not-yet-shown step after a later one: backward.
                problems.append((shot.index, furthest[1],
                                 f"goes back to {timeline[first].part} after shot "
                                 f"{furthest[1]} showed a later step"))
            for s in here:
                shown.setdefault(s.key, shot.index)
            last = max(position[id(s)] for s in here)
            if furthest is None or last > furthest[0]:
                furthest = (last, shot.index)
    return problems


def footage_report(vision, clip_set=None) -> dict:
    """What the recording contains, before any edit is made.

    Counts only observed sequences. Recommendations name kinds of footage
    to record; they never describe an action as if it happened.
    """
    timeline = steps(vision, [c.clip_id for c in clip_set.clips] if clip_set else None)
    attachments = [s for s in timeline if s.is_attachment]
    complete = [s for s in attachments
                if None not in (s.contact, s.release, s.result)]
    demos = [s for s in timeline if s.is_demo]
    motion = [s for s in demos if s.kind == "motion_demo"]
    parts = []
    for s in attachments:
        if s.key not in parts:
            parts.append(s.key)
    repeats = sorted({s.part for s in attachments
                      if sum(t.key == s.key for t in attachments) > 1})
    clips = list(getattr(vision, "analysed_clips", []) or []) if vision else []
    silent = [c.clip_id for c in clips
              if not any(getattr(m, "sequence", None) for m in c.interesting_moments or [])]
    recommend = []
    if len(complete) < 4:
        recommend.append("Record more build steps from start to finish (part picked up, "
                         "fitted and released) with the connection facing the camera.")
    if len(complete) < len(attachments):
        recommend.append(f"{len(attachments) - len(complete)} step(s) were seen without a "
                         "clear release and result; keep hands clear of the joint for a "
                         "second after each fit.")
    if not motion:
        recommend.append("No powered demonstration was observed; record the finished "
                         "model running, uninterrupted, for at least 5 seconds.")
    if not demos and not motion:
        recommend.append("No finished-model view was observed; record a slow, steady "
                         "view of the completed build.")
    if silent:
        recommend.append(f"{len(silent)} clip(s) contained no verifiable build step.")
    return {
        "observed_steps": len(timeline),
        "attachments": len(attachments),
        "complete_attachments": len(complete),
        "distinct_parts": parts,
        "repeated_parts": repeats,
        "demonstrations": len(demos),
        "motion_demonstrations": len(motion),
        "clips_without_steps": silent,
        "steps": [{"clip": s.clip_id, "what": s.describe(),
                   "window": [round(s.start, 2), round(s.end, 2)]} for s in timeline],
        "recommended_footage": recommend,
    }
