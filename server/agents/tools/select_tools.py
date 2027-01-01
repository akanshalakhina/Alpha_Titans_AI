"""
Selection and timing tools - the deterministic half of the EditingDirector.

THE DIVISION OF LABOUR THIS FILE ENFORCES
-----------------------------------------
The LLM decides WHICH clips, in WHAT ORDER, and ROUGHLY how long each should
run. It never decides exact timestamps. `best_window` does - by scanning the
measured YDIF series in 0.2s steps and penalising overlap with freezedetect
runs. That is arithmetic over real measurements, and a model guessing
timestamps from a text summary would be strictly worse at it.

So every duration the LLM proposes is passed through `resolve_window()`, which
clamps it to the pipeline's own MIN_SEG/MAX_SEG and the clip's real length,
then asks the existing `best_window` where that window actually goes.

`deterministic_plan()` is the fallback: it runs the REAL `plan` stage as a
subprocess, so the fallback is the production planner itself rather than a
reimplementation of it that could drift.
"""

from __future__ import annotations

import math
from pathlib import Path

from ..artifacts import ClipAnalysis, ClipAnalysisSet, Segment
from .analysis_tools import read_manifest, run_pipeline_stage
from .pipeline_bridge import build_video
from .focus import steady_evidence


# --------------------------------------------------------------- windows

def window_score(clip: ClipAnalysis, start: float, end: float) -> float:
    """Existing pipeline scorer, unmodified (build_video.window_score)."""
    return float(build_video.window_score(clip.to_planner_dict(), start, end))


def best_window(clip: ClipAnalysis, length: float) -> tuple[float, float, float]:
    """Existing pipeline window search, unmodified (build_video.best_window).

    Returns (start, end, score).
    """
    a, b, s = build_video.best_window(clip.to_planner_dict(), length)
    return float(a), float(b), float(s)


def clamp_length(clip: ClipAnalysis, wanted: float) -> tuple[float, list[str]]:
    """Clamp a proposed duration to what is physically and editorially legal.

    Bounds come from build_video.py itself (MIN_SEG 2.5, MAX_SEG 12.0) so they
    cannot diverge from the pipeline. Returns the clamped value and a list of
    human-readable notes describing every clamp that fired - those notes end up
    in the EditPlan's Decision records, so an operator can see that the model
    asked for 30s and the planner allowed 12.
    """
    notes: list[str] = []
    out = float(wanted)
    dur = clip.technical.duration

    if out < build_video.MIN_SEG:
        notes.append(f"{clip.clip_id}: {out:.1f}s raised to the "
                     f"{build_video.MIN_SEG}s minimum segment length")
        out = build_video.MIN_SEG
    if out > build_video.MAX_SEG:
        notes.append(f"{clip.clip_id}: {out:.1f}s cut to the "
                     f"{build_video.MAX_SEG}s maximum segment length")
        out = build_video.MAX_SEG
    if out > dur:
        notes.append(f"{clip.clip_id}: {out:.1f}s cut to the clip's real "
                     f"length of {dur:.1f}s")
        out = dur
    return round(out, 2), notes


def resolve_window(clip: ClipAnalysis, wanted_length: float,
                   min_mean_ydif: float | None = None,
                   search_within: tuple[float, float] | None = None,
                   avoid: list[tuple[float, float]] | None = None
                   ) -> tuple[float, float, float, list[str]]:
    """Turn a requested LENGTH into exact in/out points.

    `min_mean_ydif` is how a revision constraint reaches the timing layer: when
    the critic says the opening is too flat, the window search is re-run and
    the result is accepted only if it actually clears the bar. If nothing in
    the clip clears it, the best available window is returned together with a
    note saying so - the constraint is reported as unmet rather than faked.
    """
    length, notes = clamp_length(clip, wanted_length)

    if search_within:
        lo, hi = search_within
        sub = _restricted_best(clip, length, lo, hi)
        if sub:
            a, b, s = sub
            notes.append(f"{clip.clip_id}: window restricted to "
                         f"{lo:.1f}-{hi:.1f}s by a revision constraint")
            return a, b, s, notes

    if avoid:
        got = best_window_avoiding(clip, length, avoid)
        if got is None:
            notes.append(f"{clip.clip_id}: no {length:.1f}s left that does "
                         f"not repeat a moment already used")
            return 0.0, 0.0, 0.0, notes          # caller drops this segment
        a, b, s = got
    else:
        a, b, s = best_window(clip, length)

    if min_mean_ydif is not None:
        got = _mean_ydif_over(clip, a, b)
        if got < min_mean_ydif:
            alt = _highest_motion_window(clip, length)
            if alt and _mean_ydif_over(clip, alt[0], alt[1]) > got:
                a, b, s = alt
                got = _mean_ydif_over(clip, a, b)
                notes.append(
                    f"{clip.clip_id}: re-searched for the liveliest window to "
                    f"satisfy a minimum-motion constraint of {min_mean_ydif:.2f}")
            if got < min_mean_ydif:
                notes.append(
                    f"{clip.clip_id}: CONSTRAINT UNMET - best window reaches "
                    f"only {got:.2f} mean motion against a required "
                    f"{min_mean_ydif:.2f}; this clip does not contain a "
                    f"livelier stretch")
    return a, b, s, notes


def _restricted_best(clip: ClipAnalysis, length: float, lo: float, hi: float):
    """best_window over a sub-range, by measuring the clip's own series."""
    dur = clip.technical.duration
    lo = max(0.0, min(lo, dur))
    hi = max(lo, min(hi, dur))
    if hi - lo < length:
        return None
    best = None
    t = lo
    while t + length <= hi + 1e-6:
        s = window_score(clip, t, t + length)
        if best is None or s > best[2]:
            best = (round(t, 2), round(t + length, 2), round(s, 3))
        t += 0.2
    return best


def _overlaps(a: float, b: float, taken) -> bool:
    return any(a < hi and lo < b for lo, hi in taken)


def best_window_avoiding(clip: ClipAnalysis, length: float, taken):
    """The best window of `length` that does not overlap one already used.

    One clip used to yield exactly one segment, so two clips meant two
    shots and a single cut however "punchy" the brief asked for. Letting a
    clip appear more than once only helps if each appearance is a DIFFERENT
    moment - calling `best_window` again returns the same answer every
    time - so the ranges already spent are stepped over here.

    Returns None when nothing of this length is left, which the caller
    reports rather than papering over with a repeat of the same frames.
    """
    if not taken:
        return best_window(clip, length)
    dur = clip.technical.duration
    if length > dur:
        return None
    best = None
    t = 0.0
    while t + length <= dur + 1e-6:
        if not _overlaps(t, t + length, taken):
            s = window_score(clip, t, t + length)
            if best is None or s > best[2]:
                best = (round(t, 2), round(t + length, 2), round(s, 3))
        t += 0.2
    return best


def top_windows(clip: ClipAnalysis, length: float, taken=None, k: int = 4,
                step: float = 0.5, spread: float = 0.0
                ) -> list[tuple[float, float, float]]:
    """The `k` best windows of `length` by the pipeline's own score, none
    overlapping another or a range already used - the CANDIDATES a shot can
    be chosen from by looking at it (`shot_check`). The motion score alone
    favours a hand waving in front of the lens; this keeps the next few
    contenders so something can choose between them.

    The planner dict is built once: `window_score` builds it per call,
    which over an 80-minute clip is thousands of copies of its series.
    """
    dur = clip.technical.duration
    if length > dur or length <= 0:
        return []
    d = clip.to_planner_dict()
    scored = []
    t = 0.0
    while t + length <= dur + 1e-6:
        if not taken or not _overlaps(t, t + length, taken):
            scored.append((float(build_video.window_score(d, t, t + length)),
                           round(t, 2)))
        t += step
    scored.sort(key=lambda x: (-x[0], x[1]))
    # `spread`: candidates at least this far apart. The busiest windows
    # cluster where the hands are busiest; a steadier moment elsewhere in
    # the clip is often the better shot, so it has to be among the choices.
    gap = max(length, spread)
    out: list[tuple[float, float, float]] = []
    for score, a in scored:
        b = round(a + length, 2)
        if all(abs(a - x) >= gap for x, _, _ in out):
            out.append((a, b, round(score, 3)))
            if len(out) == k:
                break
    return out


def calm_windows(clip: ClipAnalysis, length: float, taken=None, k: int = 3,
                 step: float = 0.5, spread: float = 0.0
                 ) -> list[tuple[float, float, float]]:
    """The `k` steadiest windows of `length`, as `top_windows` returns them.

    In build footage most motion is a hand or an arm, so the busiest windows
    are mostly hands. A finished model resting on the table barely moves and
    was never offered as a choice. When we have central edge coverage,
    keep blank stretches from crowding out real candidates. The same shot
    check must still confirm the subject, framing and action.
    """
    dur = clip.technical.duration
    if length > dur or length <= 0:
        return []
    d = clip.to_planner_dict()
    rate = float(d.get("sample_fps") or 0.0)
    series = d.get("ydif") or []
    if rate <= 0 or not series:
        return []
    support = steady_evidence(series, clip.motion.center_edges)
    scored = []
    t = 0.0
    while t + length <= dur + 1e-6:
        if not taken or not _overlaps(t, t + length, taken):
            i0 = int(t * rate)
            i1 = max(int((t + length) * rate), i0 + 1)
            values = series[i0:i1]
            if values:
                # mean motion, plus a share of the peak so one hand passing
                # through an otherwise still shot does not look steady
                calm = sum(values) / len(values) + 0.25 * max(values)
                detail = support[i0:i1]
                # A single glimpse amid blank frames isn't a usable hold.
                # With old measurements retain the motion-only ordering.
                if not detail or sum(v > 0 for v in detail) >= 0.7 * len(values):
                    evidence = sum(detail) / len(values)
                    scored.append((-evidence, calm, round(t, 2)))
        t += step
    scored.sort()
    gap = max(length, spread)
    out: list[tuple[float, float, float]] = []
    for _, _calm, a in scored:
        if all(abs(a - x) >= gap for x, _, _ in out):
            b = round(a + length, 2)
            out.append((a, b, round(float(build_video.window_score(d, a, b)), 3)))
            if len(out) == k:
                break
    return out


def _highest_motion_window(clip: ClipAnalysis, length: float):
    """The window with the highest RAW mean motion, ignoring freeze penalty.

    `best_window` optimises a freeze-penalised score, which is the right
    default. When the critic's complaint is specifically 'the opening is not
    lively enough', raw motion is the thing being asked for.
    """
    rate = clip.motion.sample_fps
    vals = clip.motion.ydif_series
    if not vals or rate <= 0:
        return None
    dur = clip.technical.duration
    n = max(1, int(length * rate))
    best = None
    t = 0.0
    while t + length <= dur + 1e-6:
        i0 = int(t * rate)
        chunk = vals[i0:i0 + n]
        if chunk:
            m = sum(chunk) / len(chunk)
            if best is None or m > best[3]:
                best = (round(t, 2), round(t + length, 2),
                        round(window_score(clip, t, t + length), 3), m)
        t += 0.2
    return best[:3] if best else None


def _mean_ydif_over(clip: ClipAnalysis, a: float, b: float) -> float:
    rate = clip.motion.sample_fps
    vals = clip.motion.ydif_series
    if not vals or rate <= 0:
        return 0.0
    i0, i1 = int(a * rate), max(int(b * rate), int(a * rate) + 1)
    chunk = vals[i0:i1]
    return round(sum(chunk) / len(chunk), 3) if chunk else 0.0


def mean_ydif_over(clip: ClipAnalysis, a: float, b: float) -> float:
    return _mean_ydif_over(clip, a, b)


# ------------------------------------------------------------ allocation

def sqrt_weighted_budget(clips: list[ClipAnalysis],
                         target: float) -> dict[str, float]:
    """Share a runtime budget out by the square root of measured motion.

    This is build_video.py's allocation rule (stage_plan, the `weights` block).
    It is re-expressed here rather than called because `stage_plan` does
    rejection, allocation, window search, ordering and manifest writing in one
    function with no seam - but the rule itself is reproduced exactly, and the
    deterministic FALLBACK path below runs the real `stage_plan` subprocess, so
    the production planner remains the authority.

    The square root is what stops one frenetic clip eating the whole reel while
    still letting livelier shots earn more screen time.
    """
    if not clips:
        return {}
    weights = {c.clip_id: max(c.motion.mean_ydif, 0.25) ** 0.5 for c in clips}
    wsum = sum(weights.values()) or 1.0
    lengths: dict[str, float] = {}
    for c in clips:
        want = target * weights[c.clip_id] / wsum
        lengths[c.clip_id] = max(build_video.MIN_SEG,
                                 min(build_video.MAX_SEG, want,
                                     c.technical.duration))
    # grow whatever has room if the first pass undershoots (same as stage_plan)
    for _ in range(80):
        totalled = sum(lengths.values())
        if totalled >= target - 0.5:
            break
        room = [c for c in clips
                if lengths[c.clip_id] < min(build_video.MAX_SEG,
                                            c.technical.duration) - 0.05]
        if not room:
            break
        add = min(0.5, (target - totalled) / len(room))
        for c in room:
            lengths[c.clip_id] = min(build_video.MAX_SEG, c.technical.duration,
                                     lengths[c.clip_id] + add)
    return {k: round(v, 2) for k, v in lengths.items()}


def candidate_windows(clip: ClipAnalysis, lengths: list[float] | None = None,
                      top_n: int = 4) -> list[dict]:
    """Measured windows to OFFER a model, so it never invents a timestamp.

    Every window here comes out of the same scan the planner uses: stepped
    0.2s at a time over the clip's real YDIF series, scored with the freeze
    penalty. The model is shown this list and may only return an INDEX into
    it - which is what makes "the LLM decides what, deterministic code decides
    where" enforceable rather than aspirational.

    Windows are offered at several lengths so a model choosing a hook is not
    forced into one duration, and near-duplicates are dropped so the list
    stays short enough to put in a prompt.
    """
    dur = clip.technical.duration
    if dur <= 0 or not clip.motion.ydif_series:
        return []

    if lengths is None:
        lengths = [l for l in (3.0, 5.0, 8.0, build_video.MAX_SEG)
                   if l <= dur + 0.01] or [min(dur, build_video.MIN_SEG)]

    found: list[dict] = []
    for length in lengths:
        length = min(length, dur)
        if length < 0.5:
            continue
        a, b, score = best_window(clip, length)
        if any(abs(w["start"] - a) < 0.3 and abs(w["end"] - b) < 0.3
               for w in found):
            continue                      # near-duplicate of one we have
        overlap = 0.0
        for fa, fb in clip.motion.freeze_runs:
            overlap += max(0.0, min(b, fb) - max(a, fa))
        found.append({
            "start": round(a, 2), "end": round(b, 2),
            "duration": round(b - a, 2),
            "mean_ydif": _mean_ydif_over(clip, a, b),
            "score": round(score, 3),
            "freeze_overlap": round(overlap, 2),
        })

    found.sort(key=lambda w: -w["score"])
    for i, w in enumerate(found[:top_n]):
        w["index"] = i
    return found[:top_n]


def total_with_crossfades(durations: list[float], xfade: float) -> float:
    """Finished length once crossfades overlap. Same arithmetic as stage_join."""
    if not durations:
        return 0.0
    return round(sum(durations) - (len(durations) - 1) * xfade, 2)


# ------------------------------------------------------ deterministic plan

# A shot long enough to read, short enough that the top-up looks edited
# rather than like one clip left running.
TOP_UP_SHOT = 6.0
# Below this there is nothing worth cutting to.
TOP_UP_MIN = 2.0
# A long draft shorter than this share of its target is not replanned.
REPLAN_MIN_SHARE = 0.5
# A looked-at window scoring below this (0-10, shot_check) is not used: an
# empty table or a hand over the lens is worse than a shorter video.
TOP_UP_MIN_LOOK = 5.0
# A story-first cut (a numbered story, or a long video) may grow to this
# multiple of its story shots, with looked-at moments scoring at least
# STORY_MIN_LOOK - build steps a viewer can see, not filler.
STORY_TOP_UP_FACTOR = 2.0
STORY_MIN_LOOK = 6.0


def long_form(canvas, target_seconds):
    """Use the brief, never the number of shots left after visual review."""
    return (isinstance(canvas, (list, tuple)) and len(canvas) == 2
            and canvas[0] > canvas[1] and (target_seconds or 0) >= 60)


def duration_issue(target, seconds):
    """A long master must be within one minimum edit of the requested length."""
    if (type(target) not in (float, int) or not math.isfinite(target) or target <= 0):
        return "No valid requested duration for the long edit"
    if (type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds <= 0):
        return "No verified duration for the long edit"
    if abs(target - seconds) <= TOP_UP_MIN:
        return None
    return (f"Long edit {seconds:.1f}s vs {target:.1f}s requested; "
            "not enough distinct verified footage at the requested length"
            if seconds < target else
            f"Long edit {seconds:.1f}s exceeds {target:.1f}s requested")


def _story_slot(shots, extra):
    """Insert only between the bookends, on the source's own timeline."""
    lower, upper = 1, len(shots) - 1
    distances = {}
    for i, shot in enumerate(shots):
        if shot.clip_id != extra.clip_id:
            continue
        if extra.start >= shot.end:
            lower = max(lower, i + 1)
            distances[i + 1] = extra.start - shot.end
        elif extra.end <= shot.start:
            upper = min(upper, i)
            distances[i] = min(distances.get(i, math.inf), shot.start - extra.end)
        else:
            return None
    possible = [slot for slot in distances if lower <= slot <= upper]
    return min(possible, key=lambda slot: (distances[slot], slot), default=None)


def _release_windows(clip, length, taken, limit):
    """Seek a visible action followed by a readable release, not peak motion.

    Require persistent detail on both sides. This only nominates candidates;
    only the independent five-frame check can confirm visible progress.
    """
    motion = clip.motion
    values, edges = motion.ydif_series, motion.center_edges
    if not values or len(values) != len(edges) or motion.sample_fps <= 0:
        return []
    rate = motion.sample_fps
    width = round(length * rate)
    if width < 6 or width > len(values):
        return []
    scale = max(1.0, motion.mean_ydif)
    detail = max(1.0, sum(edges) / len(edges))
    hold = max(2, round(0.3 * width))
    ranked = []
    for i in range(0, len(values)-width+1, max(1, round(rate/2))):
        a, b = round(i/rate, 2), round(i/rate + length, 2)
        if b > clip.technical.duration or _overlaps(a, b, taken):
            continue
        motion_samples = values[i:i+width]
        features = edges[i:i+width]
        if min(features) <= 1:
            continue
        moving = sum(motion_samples[:-hold]) / (width-hold)
        released = sum(motion_samples[-hold:]) / hold
        if not (moving > 0.4 * scale and released < moving):
            continue
        # Prefer steadier post-action views and consistent detail across time.
        activity = min(1.0, moving/scale) / (1 + max(0, moving/scale-1.5))
        value = activity * min(1.0, min(features)/detail) / (1 + released/scale)
        ranked.append((-value, a, b))
    chosen = []
    for score, a, b in sorted(ranked):
        if not any(a < y and b > x for x, y, _ in chosen):
            chosen.append((a, b, -score))
            if len(chosen) == limit:
                break
    return chosen


def _duration_pool(clips, shots, avoid, vision, cap, limit):
    """Measured windows only. Reserve actual observed actions before motion peaks."""
    from .temporal import action_window
    taken = {}
    for shot in shots:
        taken.setdefault(shot.clip_id, []).append((shot.start, shot.end))
    for source, start, end in avoid:
        taken.setdefault(source, []).append((start, end))
    chosen = {shot.clip_id for shot in shots}
    sources = [clip for clip in clips.usable_clips if clip.clip_id in chosen]
    pool = []

    def offer(clip, window, label):
        start, end, score = window[:3]
        occupied = taken[clip.clip_id]
        if (not 0 <= start < end <= clip.technical.duration or
                not TOP_UP_MIN <= end-start <= cap + 0.001 or
                _overlaps(start, end, occupied)):
            return
        segment = Segment(index=len(pool)+1, clip_id=clip.clip_id, start=start, end=end,
                          duration=round(end-start, 2), score=score,
                          orientation=clip.technical.orientation, reason=label)
        if _story_slot(shots, segment) is not None:
            pool.append(segment)
            occupied.append((start, end))

    for clip in sources:
        view = vision.for_clip(clip.clip_id) if vision else None
        for moment in view.interesting_moments if view else []:
            seq = moment.sequence
            if not seq or seq.kind == "pickup":
                continue
            window = action_window(clip, moment, taken[clip.clip_id], cap)
            if window:
                offer(clip, window, "observed: " + moment.what[:128])
            if len(pool) == limit:
                return pool
    # A single bounded inspection pass, with multiple shot lengths so a
    # sub-cut gap does not force trimming a window after it was checked.
    for length in dict.fromkeys((cap, min(cap, 4.0), min(cap, 2.5))):
        for clip in sources:
            per_source = max(2, math.ceil(limit / (2 * len(sources))))
            windows = _release_windows(clip, length, taken[clip.clip_id], per_source)
            if len(windows) < per_source:
                windows.extend(top_windows(clip, length, taken[clip.clip_id], k=limit,
                                          spread=clip.technical.duration / (2 * limit)))
            before = len(pool)
            for window in windows:
                offer(clip, window, "possible additional build step, verify visible progress")
                if len(pool) == limit:
                    return pool
                if len(pool) - before >= per_source:
                    break
    return pool


def _fit_inserts(candidates, need, xfade, raw_room):
    """Bounded subset selection in hundredths; never stretch or loop a shot."""
    # Same added runtime can cost different raw time with more transitions.
    states = {(0, 0): (0.0, ())}
    target = round(100 * need)
    for idx, shot in enumerate(candidates):
        net = round(100 * (shot.duration - xfade))
        if net <= 0:
            continue
        for (added, count), (grade, subset) in list(states.items()):
            elapsed = added + net
            if (elapsed > target + round(100 * TOP_UP_MIN)
                    or elapsed + round((count+1)*xfade*100) > raw_room):
                continue
            merit = grade + shot.score * net
            key = (elapsed, count+1)
            if key not in states or merit > states[key][0]:
                states[key] = (merit, subset + (idx,))
    best = min(states, key=lambda k: (abs(k[0]-target), -states[k][0], k[1]))
    return [candidates[i] for i in states[best][1]]


def restore_duration(clips, shots, *, target, xfade, cap, vision, avoid, verify):
    """Recover time after preflight, using only *new*, checked assembly actions.

    Do not move the opening/reveal, reuse rejected time, stretch a take,
    or recursively grow the insert allowance from earlier length inserts.
    """
    total = total_with_crossfades([s.duration for s in shots], xfade)
    need = round(target-total, 2)
    cap = min(cap or TOP_UP_SHOT, TOP_UP_SHOT)
    if (len(shots) < 2 or need <= TOP_UP_MIN or cap < TOP_UP_MIN
            or not callable(verify) or not 0 <= xfade < TOP_UP_MIN):
        return shots
    anchors = sum(s.duration for s in shots if s.beat_index is not None)
    allowance = round(100 * (anchors * STORY_TOP_UP_FACTOR - sum(s.duration for s in shots)))
    # Do not spend a visual pass on a draft that cannot possibly fit, even
    # if every insert passed. The graph can instead replan the full story.
    if allowance < TOP_UP_MIN * 100 or allowance / 100 < need - TOP_UP_MIN:
        return shots
    limit = min(32, max(8, 3 * math.ceil(need / (cap-xfade))))
    candidates = _duration_pool(clips, shots, avoid, vision, cap, limit)
    if sum(s.duration - xfade for s in candidates) < need - TOP_UP_MIN - 0.001:
        return shots
    seen = set()
    eligible = []
    for checked in verify(candidates):
        if (not 1 <= checked.index <= len(candidates) or checked.index in seen
                or not STORY_MIN_LOOK <= checked.score <= 10):
            continue
        source = candidates[checked.index-1]
        if ((checked.clip_id, checked.start, checked.end, checked.duration) !=
                (source.clip_id, source.start, source.end, source.duration)):
            continue
        seen.add(checked.index)
        eligible.append(checked.model_copy(update={
            "caption": "", "beat_index": None, "detail_move": None,
            "reason": "looked at: verified new action; " + source.reason}))
    merged = list(shots)
    for extra in _fit_inserts(eligible, need, xfade, allowance):
        slot = _story_slot(merged, extra)
        if slot is not None:
            merged.insert(slot, extra)
    return [s.model_copy(update={"index": i}) for i, s in enumerate(merged, 1)]


def top_up_to_target(clip_set: ClipAnalysisSet, segments: list[Segment],
                     target_seconds: float | None,
                     avoid: list[tuple[str, float, float]] | None = None,
                     max_shot: float | None = None,
                     screen=None, *, story_first=False
                     ) -> tuple[list[Segment], list[str]]:
    """Add more moments until the cut is as long as the person asked for.

    THE BUG THIS FIXES
    ------------------
    `pipeline/build_video.py` gives each clip ONE window and caps it at
    `MAX_SEG = 12.0`, so a two-clip job can never exceed 24 seconds
    however long a video was asked for. Every degraded run of a 30-second
    brief came out at 23.6s, and a 25-second brief came out at 23.6s too -
    the same number, because the target was never what decided it.

    The reasoned planner does not have this problem: it takes several
    moments from one clip (30s asked, 28.0s delivered over six cuts). So
    the shortfall is not a shortage of footage, it is the fallback asking
    for one window per clip. This takes more windows from the same clips,
    stepping over what is already spent, exactly as the reasoned path
    does.

    Deliberately NOT done by raising `MAX_SEG`: one 15-second shot is a
    clip left running, not an edit, and the cap is in a protected file.

    `screen(clip, length, taken)`, when given, LOOKS at a clip's candidate
    windows (shot_check.screen_windows) and returns them scored for showing
    the subject, or None if it could not look. Looked-at windows are used
    best first and those below TOP_UP_MIN_LOOK never; a clip with none left
    adds nothing (the shortfall is reported). Without an answer the motion
    choice is used, as before.

    The plan's FIRST shot stays first: it is the opening the director chose
    as the hook, and earlier moments of the same clip added here used to
    land in front of it (16 Jul: the hook became shot 8, 40s in).

    Returns the lengthened list and a note for each addition, so a
    degraded plan still says exactly how it reached its length.
    """
    if not target_seconds or not segments:
        return segments, []
    have = sum(s.duration for s in segments)
    policy_notes = []
    if any(s.beat_index is not None for s in segments):
        # Intentional edits keep their narrative order on Shorts as well.
        story_first = True
    if story_first:
        # Added screen time may be at most half of the resulting raw cut.
        # Keep the bookends and never pad a long story with unseen windows.
        # (It was a fifth; 13 Dec: the long cuts came out short and repeated
        # the few story shots instead of showing more of the build.)
        cap = round(have * STORY_TOP_UP_FACTOR, 2)
        # A Short's target is a length for its format, not padding: it may
        # be filled up to it, still only with looked-at, clean moments.
        if target_seconds >= 60 and target_seconds > cap:
            policy_notes.append(f"Story first: {target_seconds:g}s is a ceiling; "
                                f"limiting additions to {cap - have:.1f}s")
            target_seconds = cap
        if screen is None or len(segments) < 2:
            return segments, policy_notes + ["No reviewed story inserts available"]
    short = target_seconds - have
    if short < TOP_UP_MIN:
        return segments, policy_notes

    taken: dict[str, list[tuple[float, float]]] = {}
    for s in segments:
        taken.setdefault(s.clip_id, []).append((s.start, s.end))
    # moments a reviewer rejected count as spent too
    for clip_id, a, b in avoid or []:
        taken.setdefault(clip_id, []).append((a, b))

    # ONLY the clips already in the plan.
    #
    # A director that used one clip and left the other out made a
    # judgement - the footage was weak, or off the point, or wrong for
    # the story. Reaching into it to pad the length would overrule that
    # silently, and the person would get a longer video made partly of
    # material the agent had deliberately rejected.
    #
    # So the extra moments come from the footage already chosen. When
    # that cannot fill the target, the shortfall is reported instead,
    # which is a true thing to say about two clips and a long brief.
    chosen = {s.clip_id for s in segments}
    order = sorted((c for c in clip_set.clips if c.clip_id in chosen),
                   key=lambda c: -(c.motion.mean_ydif or 0.0))
    added: list[Segment] = []
    notes = policy_notes
    shot_len = round(min(max_shot or TOP_UP_SHOT, TOP_UP_SHOT), 2)
    pools: dict[str, list | None] = {}
    turned_down = 0

    def looked_spot(clip, length):
        """The best looked-at window left in `clip`: (st, en, sc, look),
        False when the clip has no good one left, None if not looked."""
        nonlocal turned_down
        if clip.clip_id not in pools:
            pool = screen(clip, shot_len, taken.get(clip.clip_id, []))
            if pool is not None:
                turned_down += sum(1 for w in pool
                                   if w[3] < TOP_UP_MIN_LOOK)
                minimum = STORY_MIN_LOOK if story_first else TOP_UP_MIN_LOOK
                pool = [w for w in pool if w[3] >= minimum]
            pools[clip.clip_id] = pool
        pool = pools[clip.clip_id]
        if pool is None:
            return None
        while pool:
            a, b, sc, look = pool.pop(0)
            if any(a < y and x < b for x, y in taken.get(clip.clip_id, [])):
                continue
            return a, min(b, round(a + length, 2)), sc, look
        return False

    progress = True
    while short >= TOP_UP_MIN and progress:
        progress = False
        for clip in order:
            if short < TOP_UP_MIN:
                break
            length = round(min(shot_len, short), 2)
            look = None
            spot = looked_spot(clip, length) if screen is not None else None
            if spot is False:
                continue                  # looked: nothing good is left
            if spot is None and story_first:
                continue
            if spot is None:
                spot = best_window_avoiding(clip, length,
                                            taken.get(clip.clip_id, []))
                if spot is None:
                    continue              # this clip has nothing left
            else:
                spot, look = spot[:3], spot[3]
            st, en, sc = spot
            if en - st < TOP_UP_MIN:
                continue
            taken.setdefault(clip.clip_id, []).append((st, en))
            why = (f"added to reach the {target_seconds:g}s asked for; "
                   + (f"looked at: {look:.0f}/10 for showing the subject"
                      if look is not None else
                      "best unused window in this clip"))
            added.append(Segment(
                index=1,                  # renumbered below
                clip_id=clip.clip_id, start=st, end=en,
                duration=round(en - st, 2), score=sc,
                orientation=clip.technical.orientation, caption="",
                reason=why))
            short = round(short - (en - st), 2)
            progress = True
    if turned_down:
        notes.append(f"{turned_down} candidate moment(s) were looked at and "
                     f"not used: the subject was not clearly visible")

    if not added:
        return segments, notes + [
            f"{short:.1f}s short of the {target_seconds:g}s asked for, and "
            f"no unused window of {TOP_UP_MIN:g}s or more is left in any clip"
            + (" that shows the subject" if pools else "")]
    if short >= TOP_UP_MIN and pools:
        notes.append(f"{short:.1f}s short of the {target_seconds:g}s asked "
                     f"for: no more moments that show the subject clearly")

    # Keep each clip where the planner put it, and each clip's own moments
    # in the order they happen - a cut that jumps backwards inside one clip
    # reads as a mistake.
    first_seen = {s.clip_id: i for i, s in enumerate(reversed(segments))}
    if story_first:
        # Insert beside a related moment, without reordering any story beats.
        merged = list(segments)
        for extra in added:
            def distance(slot):
                left, right = merged[slot - 1], merged[slot]
                before = (abs(extra.start - left.end)
                          if left.clip_id == extra.clip_id else float("inf"))
                after = (abs(right.start - extra.end)
                         if right.clip_id == extra.clip_id else float("inf"))
                return min(before, after)
            merged.insert(min(range(1, len(merged)), key=distance), extra)
    else:
        merged = segments[:1] + sorted(
            segments[1:] + added,
            key=lambda s: (-first_seen.get(s.clip_id, 0), s.start))
    notes.append(f"{len(added)} moment(s) added to reach "
                 f"{sum(s.duration for s in merged):.1f}s of the "
                 f"{target_seconds:g}s asked for")
    return ([s.model_copy(update={"index": i + 1})
             for i, s in enumerate(merged)], notes)


def deterministic_plan(build_dir: str, clip_set: ClipAnalysisSet,
                       target_seconds: float | None = None,
                       sequence: str = "hook",
                       on_line=None, *, pool=None,
                       job_id: str | None = None) -> list[Segment]:
    """THE FALLBACK: run the real `plan` stage and read back its segments.

    This is the production planner - the one that produced every video the
    system has shipped - not a reimplementation of it. When the LLM fails,
    returns nonsense, or names a clip that does not exist, this is what runs,
    and the artifact is marked degraded so nobody mistakes it for reasoning.
    """
    args = ["--sequence", sequence]
    if target_seconds:
        args += ["--target", str(float(target_seconds))]
    rc, out = run_pipeline_stage("plan", build_dir, extra_args=args,
                                 on_line=on_line, pool=pool,
                                 job_id=job_id)
    if rc != 0:
        raise RuntimeError(f"the deterministic planner failed (exit {rc}): "
                           f"{out[-500:]}")
    m = read_manifest(build_dir) or {}
    segs = m.get("segments") or []
    if not segs:
        raise RuntimeError("the deterministic planner selected no segments")
    return [
        Segment(
            index=int(s["index"]),
            clip_id=s["clip"],
            start=float(s["start"]),
            end=float(s["end"]),
            duration=float(s["duration"]),
            score=float(s.get("score") or 0.0),
            orientation=s.get("orientation") or clip_set.orientation,
            caption="",
            reason=s.get("reason") or "best-scoring window",
        )
        for s in segs
    ]


__all__ = ["window_score", "best_window", "clamp_length", "resolve_window",
           "candidate_windows",
           "sqrt_weighted_budget", "total_with_crossfades",
           "deterministic_plan", "mean_ydif_over"]
