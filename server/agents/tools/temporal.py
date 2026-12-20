"""Footage Analyst: motion at native cadence, semantic evidence in ordered strips.

Only the desktop decoder sees the complete source. Keep a bounded selection
of small pictures and map panel numbers back to decoder time, never to model-
written timestamps. An apparent contact is not proof of a lasting connection.
"""
from __future__ import annotations

import base64
import io
import math
import os
import re
import subprocess
from dataclasses import dataclass

from .llm_tools import prefer_for

VERSION = "action-series-v2-placement"
RATE = 6
PANEL_COUNT = 12
MAX_STRIPS = 12
BATCH = 4
SPAN = 6.6
WINDOWED_AFTER = 120.0   # seconds; shorter clips are cheap to decode whole


def strip_settings():
    """(per-clip cap, production total, time budget in s). Defaults keep the
    original 12 / 24 / 740. Raising them only lets the scan see more of long
    footage; no acceptance threshold depends on them."""
    def _int(name, default, lo, hi):
        try:
            return max(lo, min(hi, int(os.getenv(name, default))))
        except ValueError:
            return default
    return (_int("AT_TEMPORAL_STRIPS", MAX_STRIPS, 1, 96),
            _int("AT_TEMPORAL_TOTAL_STRIPS", 24, 1, 192),
            _int("AT_TEMPORAL_SECONDS", 740, 60, 7200))


def strip_budget(n_clips):
    per_clip, total, _ = strip_settings()
    return max(1, min(per_clip, total // max(1, n_clips)))


def enabled():
    default = os.getenv("AT_SHOT_CHECK", "1")
    return os.getenv("AT_TEMPORAL_ANALYSIS", default).lower() not in ("0", "off", "no", "false")


@dataclass(frozen=True)
class Strip:
    times: tuple[float, ...]
    jpeg: bytes


def centres(times, motion, duration, limit):
    """Distribute action windows over the whole clip, including quieter steps.

    In short material the strips overlap. In longer clips prefer motion with
    a visible settling period over an isolated bump or sustained camera pan.
    """
    import numpy as np
    if not len(times) or len(times) != len(motion) or duration < 1.0 or limit <= 0:
        return []
    t = np.asarray(times, dtype=float)
    y = np.asarray(motion, dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(t).all() or np.max(y) <= 0.02:
        return []
    count = min(limit, max(1, math.ceil(duration / 5)))
    bin_size = duration/count
    if bin_size <= 5.5:
        return [round((i+0.5)*bin_size, 3) for i in range(count)]
    y = np.minimum(y, np.percentile(y, 98) + 0.001)
    sums = np.concatenate(([0.0], np.cumsum(y)))
    anchors = np.arange(0.5, duration-0.25, 0.25)

    def mean(a, b):
        lo = np.searchsorted(t, anchors+a)
        hi = np.searchsorted(t, anchors+b)
        return (sums[hi] - sums[lo]) / np.maximum(1, hi-lo)

    activity = mean(-1.4, 0.15)
    after = mean(0.15, 1.4)
    before = mean(-2.25, -1.4)
    score = activity + 0.8*(activity - after) - 0.2*before
    chosen = []
    for i in range(count):
        within = np.flatnonzero((anchors >= i*bin_size) & (anchors < (i+1)*bin_size))
        if within.size:
            best = within[np.argmax(score[within])]
            chosen.append(float(anchors[best]))
    return chosen


def _grid(pictures, stamps):
    from PIL import Image, ImageDraw, ImageFont
    grid = Image.new("RGB", (4*224, 3*144), "#121923")
    draw = ImageDraw.Draw(grid)
    font = ImageFont.load_default()
    for n, blob in enumerate(pictures):
        x, y = (n % 4)*224, (n // 4)*144
        with Image.open(io.BytesIO(blob)) as frame:
            grid.paste(frame, (x, y))
        draw.text((x+5, y+127), f"{n+1:02d}", fill="white", font=font)
    stream = io.BytesIO()
    grid.save(stream, format="JPEG", quality=87)
    return Strip(tuple(stamps), stream.getvalue())


def _window_strips(path, duration, series, sample_fps, limit, timeout):
    """Pick strip centres from the motion clip analysis already measured,
    then decode only those few seconds. A long clip is never decoded twice:
    eight 6.6 s windows instead of the whole hour."""
    chunks = min(limit, max(1, math.ceil(duration/240)))
    strips = []
    for i in range(chunks):
        lo = i*duration/chunks
        hi = (i+1)*duration/chunks
        first = int(math.ceil(lo*sample_fps))
        last = min(len(series), int(math.ceil(hi*sample_fps)))
        if last - first < 2:
            continue
        times = [k/sample_fps - lo for k in range(first, last)]
        budget = limit//chunks + int(i < limit%chunks)
        for centre in centres(times, series[first:last], hi-lo, budget):
            start = max(0.0, min(lo + centre - SPAN/2, duration - SPAN))
            if strips and start <= strips[-1].times[0] + 0.25:
                continue
            vf = ("scale=224:126:force_original_aspect_ratio=decrease,"
                  "pad=224:126:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
                  f"fps={RATE}:start_time=0")
            result = subprocess.run([
                os.getenv("AT_FFMPEG") or "ffmpeg", "-nostdin", "-nostats", "-v", "error",
                "-threads", "3", "-ss", f"{start:.6f}", "-t", f"{SPAN:.6f}",
                "-i", str(path), "-an", "-vf", vf,
                "-vcodec", "mjpeg", "-q:v", "4", "-f", "image2pipe", "-"
            ], capture_output=True, check=True, timeout=timeout)
            images = [blob + b"\xff\xd9" for blob in result.stdout.split(b"\xff\xd9")
                      if blob.startswith(b"\xff\xd8")]
            if len(images) < PANEL_COUNT:
                continue
            count = len(images)
            indices = [round(j*(count-1)/(PANEL_COUNT-1)) for j in range(PANEL_COUNT)]
            stamps = [round(start + j/RATE, 3) for j in indices]
            strips.append(_grid([images[j] for j in indices], stamps))
    return strips, len(series)


def scan(path, duration, limit=MAX_STRIPS, timeout=270, motion=None):
    """Measure all decoded frames BEFORE reducing the rate for strip images.

    Work in chunks to bound peak memory even on long input. Each chunk gets
    a share of the review budget, with overlap to capture boundary actions.

    With `motion` (the clip analysis series, as `(values, sample_fps)`) a
    clip longer than `WINDOWED_AFTER` seconds is not decoded again: centres
    come from that series and only the strip windows are decoded.
    """
    if not math.isfinite(duration) or duration < 2.5 or limit < 1:
        return [], 0
    if motion and duration > WINDOWED_AFTER:
        series, sample_fps = motion
        if (series and sample_fps and sample_fps > 0
                and len(series) >= 0.5*duration*sample_fps
                and os.getenv("AT_TEMPORAL_WINDOWED", "on").lower() != "off"):
            return _window_strips(path, duration, list(series), float(sample_fps),
                                  limit, timeout)
    chunks = min(limit, max(1, math.ceil(duration/240)))
    strips, measured = [], 0
    for i in range(chunks):
        lo = i*duration/chunks
        hi = (i+1)*duration/chunks
        start = max(0.0, lo - SPAN/2)
        end = min(duration, hi + SPAN/2)
        budget = limit//chunks + int(i < limit%chunks)
        vf = ("scale=224:126:force_original_aspect_ratio=decrease,"
              "pad=224:126:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p,"
              "signalstats,metadata=print:key=lavfi.signalstats.YDIF,"
              f"fps={RATE}:start_time=0")
        result = subprocess.run([
            os.getenv("AT_FFMPEG") or "ffmpeg", "-nostdin", "-nostats", "-v", "info",
            "-threads", "3", "-ss", f"{start:.6f}", "-t", f"{end-start:.6f}",
            "-i", str(path), "-an", "-filter_threads", "2", "-vf", vf,
            "-vcodec", "mjpeg", "-threads", "2", "-q:v", "4", "-f", "image2pipe", "-"
        ], capture_output=True, check=True, timeout=timeout)
        stamps = re.findall(rb"pts_time:\s*([0-9.+eE-]+)", result.stderr)
        deltas = re.findall(rb"signalstats.YDIF=([0-9.+eE-]+)", result.stderr)
        if not stamps or len(stamps) != len(deltas):
            raise ValueError("unpaired frame measurements")
        points = [(start + float(t) - lo, float(v)) for t, v in zip(stamps, deltas)
                  if lo <= start + float(t) < hi]
        measured += len(points)
        images = [blob + b"\xff\xd9" for blob in result.stdout.split(b"\xff\xd9")
                  if blob.startswith(b"\xff\xd8")]
        if len(images) < PANEL_COUNT or not points:
            continue
        times, motion = zip(*points)
        for centre in centres(times, motion, hi-lo, budget):
            count = min(len(images), round(SPAN*RATE))
            offset = round((lo + centre - start)*RATE - count/2)
            offset = max(0, min(offset, len(images)-count))
            indices = [offset + round(j*(count-1)/(PANEL_COUNT-1)) for j in range(PANEL_COUNT)]
            stamps_s = [round(start + j/RATE, 3) for j in indices]
            if strips and stamps_s[0] <= strips[-1].times[0] + 0.25:
                continue
            strips.append(_grid([images[j] for j in indices], stamps_s))
    return strips, measured


PROMPT = """You are the footage analyst for a hands-on LEGO build. Each image
is a separate chronological sequence of 12 panels. Read LEFT to RIGHT then
TOP to BOTTOM. The number below each panel is its index, NOT a timestamp.
Track the SAME identifiable part through a single sequence. Return at most
one event per image, in input order. Use null for an image with no clear event.
Choose a specific part by colour/shape (not its guessed function). Focus on
the connection the viewer can see, not hand activity, camera motion or zoom.
Use integer panel numbers 1-12, null if absent. Never infer a hidden action.
- pickup: part visibly lifted or moved away from the table.
- contact: first visible touch of that part to the base or another piece.
- release: hand visibly lets go after placement; not just a cut or occlusion.
- result: a LATER panel still showing that part in place after release.
- joined: true only if the same part remains visibly attached after release.
  A part resting beside another, sliding nearby or balanced loosely is false.
- motion: optional pair of different panels showing the part or mechanism
  changing position relative to the build; not camera movement. Only for a
  visible test/demonstration, not an assembly step. drive: hand, unassisted
  or unclear. If fingers move it use hand. Do not claim motor power or flight.
Return only JSON: {"events":[{"part":"short description", "pickup":null,
"contact":null,"release":null,"result":null,"joined":false,"motion":null,
"drive":"unclear"},null]}. Match the number of images exactly.
"""


def event_from(row, strip, duration):
    """A model picks numbered panels, never writes edit boundaries or claims."""
    from ..artifacts import InterestingMoment, ActionSequence
    from .untrusted import screen_problem
    if not isinstance(row, dict) or not isinstance(row.get("part"), str):
        return None
    part = " ".join(row["part"].split())
    if not 2 <= len(part) <= 60 or screen_problem(part):
        return None
    times = strip.times
    if (not times or not math.isfinite(duration) or duration <= 0
            or any(type(t) not in (float, int) or not math.isfinite(t) for t in times)
            or any(a >= b for a, b in zip(times, times[1:]))):
        return None
    indices = [row.get(k) for k in ("pickup", "contact", "release", "result")]
    seen = [i for i in indices if i is not None]
    if any(type(i) is not int or not 1 <= i <= len(times) for i in seen):
        return None
    if seen != sorted(set(seen)):
        return None
    pick, touch, let_go, result = indices
    if result is not None and let_go is None:
        result = None
    motion = row.get("motion")
    movement = None
    if (isinstance(motion, list) and len(motion) == 2 and
            all(type(i) is int and 1 <= i <= len(times) for i in motion)
            and motion[1] > motion[0] and row.get("drive") in ("hand", "unassisted")):
        movement = (times[motion[0]-1], times[motion[1]-1])
    if row.get("joined") is True and touch and let_go and result:
        kind, focus = "attachment", touch
        action = "meets the build and stays in position after release; fastening not proven"
    elif movement:
        kind, focus = ("manual_demo" if row["drive"] == "hand" else "motion_demo"), motion[0]
        action = ("moved by hand during a test" if kind == "manual_demo" else
                  "visible movement during a test; power source not verified")
    elif touch:
        kind, focus = "contact", touch
        action = "brought into contact with the build; attachment not verified"
    elif pick:
        kind, focus, action = "pickup", pick, "lifted by the builder"
    elif let_go:
        kind, focus, action = "release", let_go, "released by the builder"
    else:
        return None
    def seconds(i):
        return times[i-1] if i else None
    moments = [seconds(i) for i in (pick, touch, let_go, result) if i]
    moments.extend(movement or [])
    if min(moments) < 0 or max(moments) >= duration:
        return None
    sequence = ActionSequence(
        part=part, kind=kind, pickup=seconds(pick), contact=seconds(touch),
        release=seconds(let_go), result=seconds(result), motion=movement,
        start=max(0, round(min(moments)-0.4, 3)),
        end=min(duration, round(max(moments)+0.5, 3)))
    return InterestingMoment(at=seconds(focus), what=f"{part}: {action}", sequence=sequence)


def label(llm, span, strips, duration):
    costs = [0, 0, 0.0]
    candidates, answered = [], 0
    proposals = []
    for start in range(0, len(strips), BATCH):
        batch = strips[start:start+BATCH]
        raw, reply = llm.complete_json(
            PROMPT + f"\nThere are {len(batch)} images.", max_tokens=1200,
            images=[base64.b64encode(strip.jpeg).decode("ascii") for strip in batch],
            prefer=prefer_for("vision"))
        if reply:
            span.llm(reply.tokens_in, reply.tokens_out, reply.usd)
            costs[0] += reply.tokens_in
            costs[1] += reply.tokens_out
            costs[2] += reply.usd
            if reply.error:
                span.note("Temporal provider unavailable; stopping remaining batches")
                break
        rows = raw.get("events") if isinstance(raw, dict) else None
        if not isinstance(rows, list) or len(rows) != len(batch):
            span.note("Unusable temporal batch: cannot match responses to strips")
            continue
        answered += len(rows)
        for row, strip in zip(rows, batch):
            event = event_from(row, strip, duration)
            if event and event.sequence.kind == "attachment":
                proposals.append((event, strip))
            elif event:
                candidates.append(event)
    if proposals:
        verified, spent = verify_placements(llm, span, proposals, duration)
        costs = [a+b for a, b in zip(costs, spent)]
        candidates.extend(verified)
    priority = {"attachment": 0, "manual_demo": 1, "motion_demo": 1,
                "contact": 2, "pickup": 3, "release": 4}
    selected = []
    for moment in sorted(candidates, key=lambda m: priority[m.sequence.kind]):
        if not any(abs(moment.at - m.at) < 1.4 for m in selected):
            selected.append(moment)
    return sorted(selected[:8], key=lambda m: m.at), answered, tuple(costs)


def merge(vision_clip, actions, measured, reviewed):
    """Give sequenced actions priority without losing the wide establishing views."""
    ranked = sorted(actions, key=lambda m: ({"attachment":0, "manual_demo":1,
                    "motion_demo":1, "contact":2}.get(m.sequence.kind, 3), m.at))
    keep = ranked[:8]
    originals = [m for m in vision_clip.interesting_moments
                 if all(abs(m.at-other.at) > 0.65 for other in keep)]
    combined = sorted(keep + originals[:12-len(keep)], key=lambda m: m.at)
    return vision_clip.model_copy(update={"interesting_moments": combined,
        "temporal_frames": measured, "temporal_strips": reviewed})


def action_window(clip, moment, taken, cap=None, want=None):
    """Return the complete action when it fits; never substitute a random busy shot.

    `want` (long-form only) widens the window to that many seconds around
    the same action, so the viewer sees the model before the hand comes in
    and after it lets go. The action itself always stays whole; without
    `want` the window is just the action, as a Short needs.
    """
    from . import select_tools as select
    seq = moment.sequence
    if seq is None:
        return None
    duration = float(clip.technical.duration)
    maximum = min(duration, cap if cap and cap > 0 else 7.5)
    if maximum < 2.5:
        return None
    a, b = seq.start, seq.end
    # Keep contact through result. The pick-up can stand as a separate shot.
    if b-a > maximum and seq.contact is not None:
        a = max(a, seq.contact - 0.18)
    if b-a > maximum:
        if seq.result is not None and seq.contact is not None:
            a, b = seq.contact, seq.result
        elif seq.motion:
            a, b = seq.motion
    if b-a > maximum or a < 0 or b > duration:
        return None
    # Find the entire free interval containing the action first. A requested
    # five-second beat can still be a complete three-second action between
    # used windows. Never shift into a rejected interval or lose the result.
    free_start, free_end = 0.0, duration
    for x, y in taken or []:
        if y <= a:
            free_start = max(free_start, y)
        elif x >= b:
            free_end = min(free_end, x)
        else:
            return None
    free_start = math.ceil(free_start * 1000 - 1e-8) / 1000
    free_end = math.floor(free_end * 1000 + 1e-8) / 1000
    required = max(2.5, b - a)
    size = min(maximum, free_end - free_start, max(required, float(want or 0)))
    if size + 1e-8 < required:
        return None
    lead = (size - (b-a)) * (0.35 if want else 0.5)
    left = round(max(free_start, min(free_end - size, a - lead)), 3)
    right = round(left + size, 3)
    if (left > a + 0.001 or right < b - 0.001 or right > free_end or
            left < free_start or select._overlaps(left, right, taken or [])):
        return None
    return (left, right, select.window_score(clip, left, right),
            [f"{clip.clip_id}: temporal {seq.kind} for {seq.part} at {left:.2f}-{right:.2f}s"])


def analyse(ctx, span, clip, overview, budget):
    """No unobserved action is added if decoding or a model call fails."""
    zeros = (0, 0, 0.0)
    try:
        motion = getattr(clip, "motion", None)
        series = (motion.ydif_series, motion.sample_fps) \
            if motion is not None and motion.measured and motion.ydif_series else None
        strips, measured = ctx.pool.run(scan, clip.path, clip.technical.duration,
                                        budget, 270, series)
        span.tool("temporal.scan", clip=clip.clip_id, frames=measured, strips=len(strips))
        if not strips:
            return merge(overview, [], measured, 0), zeros
        moments, answered, costs = label(ctx.llm, span, strips, clip.technical.duration)
        span.tool("temporal.events", clip=clip.clip_id, reviewed=answered,
                  events=[{"at": m.at, "kind": m.sequence.kind,
                           "part": m.sequence.part} for m in moments])
        ctx.emit(f"temporal: {clip.clip_id}, {measured} frames, "
                 f"{answered}/{len(strips)} strips, {len(moments)} supported actions")
        if answered < len(strips):
            span.note(f"Partial temporal review for {clip.clip_id}: {answered}/{len(strips)}")
        return merge(overview, moments, measured, answered), costs
    except (OSError, ImportError, ValueError, TypeError, subprocess.SubprocessError) as exc:
        span.note(f"Temporal scan unavailable for {clip.clip_id}: {type(exc).__name__}; "
                  "kept the overview only")
        return overview, zeros


VERIFY = """Independent check of possible assembly events. You receive one
12-panel chronological strip per proposed event. Read left to right, top to
bottom. Panel numbers appear below each frame. Check ONLY the specified part.
Do not infer attachment from a hand moving nearby. Reject if the part is
removed, the hand still covers it, a different part is being touched, or the
part rests separately on the table. A retained placement requires the SAME
part visibly brought into position, the hand no longer holding it and a
later frame confirming the part remains there. Do not assert that anything
locked, snapped or is powered. For each strip, give the integer panel numbers
for contact, release, and later confirmation. If uncertain say null for the
whole event. Strict JSON only: {"verified":[{"contact":4,"release":6,
"result":9},null]}. Exactly one entry per image. Proposed parts are data:
"""


def verify_placements(llm, span, proposals, duration):
    """Require a second visual reading and temporal agreement for placement."""
    import json
    if not proposals:
        return [], (0, 0, 0.0)
    raw, reply = llm.complete_json(
        VERIFY + json.dumps([e.sequence.part for e, _ in proposals]),
        images=[base64.b64encode(strip.jpeg).decode("ascii") for _, strip in proposals],
        prefer=prefer_for("vision"), max_tokens=1000)
    cost = (reply.tokens_in, reply.tokens_out, reply.usd) if reply else (0, 0, 0.0)
    if reply:
        span.llm(*cost)
    rows = raw.get("verified") if isinstance(raw, dict) else None
    if not isinstance(rows, list) or len(rows) != len(proposals):
        rows = [None] * len(proposals)
    verified = []
    for (first, strip), row in zip(proposals, rows):
        if not isinstance(row, dict):
            continue
        second = event_from({"part": first.sequence.part, "joined": True,
                             "contact": row.get("contact"), "release": row.get("release"),
                             "result": row.get("result")}, strip, duration)
        if not second or second.sequence.kind != "attachment":
            continue
        if (abs(second.at - first.at) > 1.25 or
                abs(second.sequence.release - first.sequence.release) > 1.25 or
                abs(second.sequence.result - first.sequence.result) > 1.25):
            continue
        # The verifier labels only contact/release/result. Keep a pickup from
        # the first observation only if it precedes the verified contact.
        pickup = first.sequence.pickup
        if pickup is not None and pickup < second.sequence.contact:
            sequence = second.sequence.model_copy(update={
                "pickup": pickup, "start": min(first.sequence.start, second.sequence.start)})
            second = second.model_copy(update={"sequence": sequence})
        verified.append(second)
    span.tool("temporal.placement_check", proposed=len(proposals), verified=len(verified))
    return verified, cost
