"""The Video Editor's finishing touches: a measured grade and time-lapses.

LOOK (every shot)
-----------------
Phone footage of a build on a desk is often a little dark and flat. Each
shot is MEASURED (ffmpeg `signalstats` on a few frames: mean brightness
and mean saturation) and gets only the lift it needs: dark shots are
brightened toward a target, flat shots get more colour, every shot gets a
light contrast and sharpening pass. A shot that is already bright and
colourful is barely touched. The numbers are kept in the plan so anyone
can see why a shot was changed. `AT_LOOK=off` turns it off.

ZOOM (every video)
------------------
The reveal (last shot) gets a slow push-in; every fourth middle shot that
is not sped up gets a steady close-up on the centre, so the framing
changes now and then. `AT_ZOOM=off` turns it off.

TIME-LAPSE AND SPEED RAMPS (long video only)
----------------------------
A long video can show MORE of the build in the same seconds: a middle shot
takes a longer stretch of footage and plays it at 2-3x. The slot's length
does not change, so the cut, the music and the Critic's duration check all
stay exactly as planned. Only middle shots (never the hook or the reveal),
only shots of 2.5s or more, at most three, and never into footage another
shot already uses. Shorts keep real speed: they are too short to rush.
Each time-lapse is a RAMP: the first quarter plays at real speed, the rest
faster (`AT_RAMP=off` for a constant speed). `AT_TIMELAPSE=off` turns
time-lapses off.

Both go to `pipeline/build_video.py` as plain fields on the segment
(`look` - an ffmpeg filter - and `speed` with a longer `end`), which its
cut stage applies to that shot alone.
"""

from __future__ import annotations

import os
import math
import re
import subprocess
from pathlib import Path

TARGET_Y = 118.0        # mean luma we lift dark shots toward (8-bit)
MAX_LIFT = 0.10         # eq brightness is additive in 0..1 units
MAX_FACTOR = 3.0
MIN_FACTOR = 1.5
MAX_TIMELAPSES = 3       # at least this many; a long cut may use one per 4 shots
CHECKED_MAX_FACTOR = 2.0  # a verified shot is stretched less into unchecked footage
CROPPED_MAX_FACTOR = 1.5
MIN_SLOT = 2.5
RAMP_HOLD = 0.25        # share of a time-lapse shot played at real speed


def _on(name: str) -> bool:
    return os.environ.get(name, "on").strip().lower() not in (
        "off", "0", "false", "no")


def _ffmpeg() -> str:
    from .pipeline_bridge import config_mod
    return str(config_mod.FFMPEG)


def measure(clip: Path, start: float, end: float) -> dict | None:
    """Mean brightness (YAVG) and saturation (SATAVG) over a few frames."""
    dur = max(0.2, end - start)
    cmd = [_ffmpeg(), "-nostdin", "-v", "info", "-ss", f"{start:.3f}",
           "-t", f"{dur:.3f}", "-i", str(clip), "-an", "-vf",
           # 8-bit first: on 10-bit footage YAVG/SATAVG come out 4x, and a
           # dark shot read as bright was never lifted
           f"fps={min(5.0, 5.0 / dur):.4f},scale=320:-2,format=yuv420p,"
           "signalstats,"
           "metadata=print:key=lavfi.signalstats.YAVG,"
           "metadata=print:key=lavfi.signalstats.SATAVG",
           "-f", "null", "-"]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True,
                             errors="replace", timeout=90).stderr
    except Exception:                                       # noqa: BLE001
        return None
    y = [float(v) for v in re.findall(r"YAVG=([\d.]+)", out)]
    s = [float(v) for v in re.findall(r"SATAVG=([\d.]+)", out)]
    if not y:
        return None
    return {"y": round(sum(y) / len(y), 1),
            "sat": round(sum(s) / len(s), 1) if s else None}


def grade(m: dict | None) -> tuple[str, dict]:
    """The filter for one measured shot, and why."""
    y = (m or {}).get("y")
    sat = (m or {}).get("sat")
    lift = 0.0
    if y is not None and y < TARGET_Y:
        lift = min(MAX_LIFT, (TARGET_Y - y) / 255.0 * 0.8)
    if sat is None:
        s = 1.08
    elif sat < 25:
        s = 1.25
    elif sat < 45:
        s = 1.15
    else:
        s = 1.05
    f = (f"eq=brightness={lift:.3f}:contrast=1.05:saturation={s:.2f},"
         "unsharp=5:5:0.35:5:5:0.0")
    return f, {"y": y, "sat": sat, "lift": round(lift, 3), "saturation": s}



def plan_detail(row, display, canvas, crop=None):
    """Convert three source-frame boxes into one safe camera move.

    Reject unreliable targets instead of chasing a passing hand. The crop
    coordinates used here match the cut stage: crop first, then look, then
    resizing, captions and logo. Coordinates never come from a filter string.
    """
    from ..artifacts import DetailMove
    if not (_on("AT_DETAIL_CAMERA") and _on("AT_ZOOM")):
        return None
    label = row.get("part")
    boxes = row.get("detail")
    if (row.get("clear") is not True or not display
            or not isinstance(label, str) or not label.strip()
            or len(label) > 36 or not isinstance(boxes, list) or len(boxes) != 3):
        return None
    if re.search(r"\b(hand|hands|wrist|finger|arm|table|face|background)\b", label, re.I):
        return None
    if not all(isinstance(b, list) and len(b) == 4 and all(
            type(v) in (float, int) and 0 <= v <= 100 for v in b) for b in boxes):
        return None
    w, h = display
    cw, ch, ox, oy = crop or (w, h, 0, 0)
    if min(cw, ch, w, h) <= 0:
        return None
    if not crop and (w > h) != (canvas[0] > canvas[1]):
        return None  # not sure how much a centre-fill would take away
    points = []
    extent = 0
    for left, top, right, bottom in boxes:
        x1, x2 = [(x * w / 100 - ox) / cw for x in (left, right)]
        y1, y2 = [(y * h / 100 - oy) / ch for y in (top, bottom)]
        if min(x2 - x1, y2 - y1) < 0.035 or min(x1, y1) < 0 or max(x2, y2) > 1:
            return None
        extent = max(extent, x2 - x1, y2 - y1)
        points.append((round((x1 + x2) / 2, 4), round((y1 + y2) / 2, 4)))
    travel = max(math.dist(a, b) for a, b in zip(points, points[1:]))
    if travel > 0.29:
        return None
    # Moving subjects need breathing room. Avoid blowing up a small source.
    limit = 1.50 if not crop else 1.31
    resolution = min(1.55, 1 + min(cw, ch) / 2200)
    zoom = min(limit, resolution, 1 / (extent + travel * 0.65 + 0.15))
    if zoom < 1.12:
        return None
    peak = {"early": 0.25, "middle": 0.5, "late": 0.75}.get(str(row.get("when")), 0.5)
    return DetailMove(part=label.strip(), centres=tuple(points), zoom=round(zoom, 3),
                      peak=peak)


def guard_framing(display, canvas, box, move, crop, margin=0.065):
    """Constrain both crops and camera moves to the complete model, not the
    smaller featured component. Without reliable extents, show the whole source.
    All measurements are in display coordinates after source rotation.
    """
    if (not display or not isinstance(box, (list, tuple)) or len(box) != 4
            or not all(type(v) in (float, int) and 0 <= v <= 100 for v in box)):
        return None, None
    w, h = display
    if min(w, h) <= 0:
        return None, None
    l, t, r, b = [v / 100 for v in box]
    if r-l < 0.05 or b-t < 0.05:
        return None, None
    left, top = max(0.0, l-margin), max(0.0, t-margin)
    right, bottom = min(1.0, r+margin), min(1.0, b+margin)
    # Plan a static envelope for the complete movement. If a detail required
    # more room, widen rather than panning past an end of the model.
    old_w, old_h, old_x, old_y = crop or (w, h, 0, 0)
    new_crop = None
    if crop and (w > h) == (canvas[0] > canvas[1]):
        # An optional punch-in remains valid only if it contains the whole
        # padded subject, including the tips of moving attachments.
        if (0 <= old_x <= left*w and right*w <= old_x + old_w <= w
                and 0 <= old_y <= top*h and bottom*h <= old_y + old_h <= h):
            new_crop = crop
    if w > h and canvas[0] < canvas[1]:
        x0 = max(0, math.floor(left*w/2)*2)
        x1 = min(w, math.ceil(right*w/2)*2)
        # Leave some travel for a controlled push; the tightest framing
        # must still include the entire padded box at peak magnification.
        travel = 1.18 if move else 1.0
        width = min(w, max(math.ceil((x1-x0)*travel/2)*2,
                           math.ceil(h*canvas[0]/canvas[1]/2)*2))
        x0 = max(0, min(x0 - ((width-(x1-x0))//4)*2, (w-width)//2*2))
        if width < w-2 and x0+width >= right*w:
            new_crop = (width, h, x0, 0)
    cw, ch, ox, oy = new_crop or (w, h, 0, 0)
    if move is None:
        return None, new_crop
    guard = (max(0.0, (left*w-ox)/cw), max(0.0, (top*h-oy)/ch),
             min(1.0, (right*w-ox)/cw), min(1.0, (bottom*h-oy)/ch))
    limit = min(move.zoom, 1 / max(guard[2]-guard[0], guard[3]-guard[1]))
    if limit < 1.06:
        return None, new_crop
    centres = []
    for i, (x, y) in enumerate(move.centres):
        at = old_x if not move.pan else (w-old_w)*move.pan[i]
        cx, cy = (x*old_w + at - ox)/cw, (y*old_h + old_y - oy)/ch
        if not (0 <= cx <= 1 and 0 <= cy <= 1):
            return None, new_crop
        centres.append((cx, cy))
    return move.model_copy(update={"centres": tuple(centres), "pan": None,
                                   "zoom": math.floor(limit*10000)/10000,
                                   "guard": guard}), new_crop


def pan_filter(xs, crop, frames):
    """Ease between three measured horizontal crop offsets on a portrait cut."""
    a, b, c = [max(0, min(1, float(v))) for v in xs]
    w, h, _, _ = crop
    n = max(1, frames - 1)
    t = f"(n/{n})"
    x = (f"{a:.5f}+({(b-a)/2:.5f})*(1-cos(PI*clip(({t}-0.10)/0.40,0,1)))"
         f"+({(c-b)/2:.5f})*(1-cos(PI*clip(({t}-0.50)/0.37,0,1)))")
    return f"crop={int(w)}:{int(h)}:x='(iw-ow)*({x})':y=0"


def focus_filter(move, frames):
    """Ease in, hold at the part and ease back before the crossfade.

    Perspective with a rectangular source region supports subpixel motion
    without zoompan's integer rounding jitter. Never skew or rotate the model.
    """
    from ..artifacts import DetailMove
    move = DetailMove.model_validate(move)
    n = max(1, frames - 1)
    position = f"(on/{n})"
    peak = move.peak
    first = max(0.02, peak - 0.43)
    last = min(0.97, peak + 0.43)
    rise = max(0.12, peak - first - 0.065)
    fall = max(0.12, last - peak - 0.065)
    ease_in = f"(0.5-0.5*cos(PI*clip(({position}-{first:.3f})/{rise:.3f},0,1)))"
    ease_out = f"(0.5+0.5*cos(PI*clip(({position}-{peak+0.065:.3f})/{fall:.3f},0,1)))"
    removed = f"({1 - 1 / move.zoom:.6f}*{ease_in}*{ease_out})"

    def edges(axis, dimension):
        a, b, c = (xy[axis] for xy in move.centres)
        # Smoothly interpolate the three selected positions around the peak.
        centre = (f"({a:.5f}+({(b-a)/2:.5f})*(1-cos(PI*clip(({position}-{peak-0.15:.3f})/0.15,0,1)))"
                  f"+({(c-b)/2:.5f})*(1-cos(PI*clip(({position}-{peak:.3f})/0.15,0,1))))")
        # Move the detail toward the centre without ever showing a border.
        low, high = "0", removed
        if move.guard:
            # For every frame, x <= protected left and x+width >= protected right.
            lo, hi = move.guard[axis], move.guard[axis+2]
            low = f"max(0,{hi:.9f}-1+{removed})"
            high = f"min({lo:.9f},{removed})"
        offset = f"clip({removed}*(1.9*{centre}-0.45),{low},{high})"
        return f"{dimension}*{offset}", f"{dimension}*(1-{removed}+{offset})"

    left, right = edges(0, 'W')
    top, bottom = edges(1, 'H')
    return (f"perspective=x0='{left}':y0='{top}':x1='{right}':y1='{top}':"
            f"x2='{left}':y2='{bottom}':x3='{right}':y3='{bottom}':"
            "eval=frame:interpolation=linear")


def light_balance(path, start, end, move=None, crop=None):
    """One tonal curve per cut: expose the subject, preserving bright bricks.
    Five measurements are pooled so hands cannot make the lighting flicker.
    """
    import numpy as np
    dur = max(0.2, end - start)
    region = ("crop=%d:%d:%d:%d," % tuple(crop)) if crop else ""
    cmd = [_ffmpeg(), '-v', 'error', '-nostdin', '-threads', '2', '-ss', f'{start:.3f}',
           '-t', f'{dur:.3f}', '-i', str(path), '-an', '-frames:v', '5', '-vf',
           f'fps={5 / dur:.6f},{region}scale=160:90,format=rgb24', '-f', 'rawvideo', '-']
    try:
        raw = subprocess.check_output(cmd, timeout=45, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return None
    if not raw or len(raw) % (160 * 90 * 3):
        return None
    pixels = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 90, 160, 3).astype('float32') / 255
    luma = pixels @ np.array([0.2126, 0.7152, 0.0722])
    levels = []
    for i, plane in enumerate(luma):
        x, y = move['centres'][round(i * 2 / max(1, len(luma)-1))] if move else (0.5, 0.5)
        patch = plane[max(0, int(y*90)-20):int(y*90)+20,
                      max(0, int(x*160)-32):int(x*160)+32]
        levels.append(float(np.median(patch)))
    subject = float(np.median(levels))
    middle = float(np.median(luma))
    highlight = float(np.percentile(luma, 97))
    # Lift the midtones in dark scenes, roll off hot highlights. No exposure
    # increase for frames where highlights are already near clipping.
    lift = max(-0.035, min(0.085, (0.48 - (0.65*subject + 0.35*middle)) * 0.34))
    bright = max(0.0, min(0.04, (highlight - 0.87)*0.4))
    shadow = 0.152 + 0.68 * lift
    mid = 0.505 + lift
    high = 0.834 + min(lift, 0.024) - bright
    curve = f"curves=all='0/0.012 0.16/{shadow:.4f} 0.5/{mid:.4f} 0.82/{high:.4f} 1/0.986'"
    # Correct a mild colour cast only if the shot contains enough near-grey pixels.
    neutral = pixels[(luma > 0.48) & (luma < 0.9) & (np.ptp(pixels, axis=3) < 0.125)]
    if len(neutral) >= 1000:
        med = np.median(neutral, axis=0)
        gains = np.clip((np.mean(med) - med) * 0.35, -0.026, 0.026)
        curve += (f",colorbalance=rm={gains[0]:.4f}:gm={gains[1]:.4f}:"
                  f"bm={gains[2]:.4f}:pl=1")
    sat = 1.04 if float(np.mean(np.ptp(pixels, axis=3))) > 0.20 else 1.10
    curve += f",eq=saturation={sat},unsharp=5:5:0.32:5:5:0.0"
    return curve, {"subject": round(subject, 3), "lift": round(lift, 3),
                   "highlight": round(highlight, 3), "saturation": sat}


def timelapse(segs: list[dict], clip_len: dict[str, float],
              steady: dict[str, list[tuple[float, float]]] | None = None
              ) -> dict[int, tuple[float, float]]:
    """{segment index: (new end, speed)} for the shots that get sped up.

    Shots inside a long steady stretch of assembly (the Footage Analyst's
    "Speed up") are chosen first; never two neighbours, so the pace varies."""
    out: dict[int, tuple[float, float]] = {}
    if len(segs) < 3:
        return out
    steady = steady or {}

    def in_steady(s):
        return any(a <= s["start"] < b for a, b in steady.get(s["clip"], []))

    order = sorted(range(1, len(segs) - 1),
                   key=lambda p: (not in_steady(segs[p]), p % 2 == 0, p))
    # Rhythm, not one speed for the whole video: simple, repetitive steps
    # move quickly, everything else plays at real speed. A long cut gets up
    # to one sped-up shot in four (never neighbours).
    most = max(MAX_TIMELAPSES, len(segs) // 4)
    taken: set[int] = set()
    for pos in order:
        if len(out) >= most:
            break
        if pos - 1 in taken or pos + 1 in taken:
            continue
        s = segs[pos]
        if s.get("detail_move"):
            # a directed close-up was framed for this window only
            continue
        cap = MAX_FACTOR
        if s.get("crop"):
            # a crop was framed on this window: only a steady stretch, where
            # the model stays put on the table, and only 1.5x
            if not in_steady(s):
                continue
            cap = CROPPED_MAX_FACTOR
        if s.get("checked"):
            # 13 Dec: a 5.5s close-up the shot check had passed became a 3x
            # pan over 16.5s of source, mostly an empty table. A verified
            # shot is sped up only inside a steady stretch of assembly, and
            # at most 2x, so it stays on the same work.
            if not in_steady(s):
                continue
            cap = min(cap, CHECKED_MAX_FACTOR)
        slot = s["end"] - s["start"]
        if slot < MIN_SLOT:
            continue
        limit = clip_len.get(s["clip"], s["end"])
        # never run into footage another shot of the same clip uses
        for o in segs:
            if o is not s and o["clip"] == s["clip"] and o["start"] >= s["end"]:
                limit = min(limit, o["start"])
        room = max(0.0, limit - 0.1 - s["start"])
        factor = min(cap, room / slot)
        factor = int(factor * 2) / 2.0                     # 1.5, 2.0, 2.5, 3.0
        if factor < MIN_FACTOR:
            continue
        out[s["index"]] = (round(s["start"] + slot * factor, 2), factor)
        taken.add(pos)
    return out


GLIMPSE_S = 2.0          # seconds of the finished build shown first
GLIMPSE_CAPTION = "Where this build ends up"   # no apostrophes: drawtext drops them
GLIMPSE_INDEX = 0        # its part file is parts/p00.mp4
REVEAL_RE = re.compile(r"reveal|payoff|finished (build|robot|model)|"
                       r"\bcompleted?\b|in action", re.I)


def _xfade() -> float:
    try:
        from .pipeline_bridge import build_video
        return float(build_video.T)
    except Exception:                                       # noqa: BLE001
        return 0.4


def _stillest(clip: dict | None, a: float, b: float, span: float) -> float:
    """Start of the calmest `span` seconds inside [a, b] of a measured clip:
    hands away, the model standing there. Falls back to the end of the shot."""
    series = (clip or {}).get("ydif") or []
    fps = float((clip or {}).get("sample_fps") or 0)
    if not series or fps <= 0 or b - a <= span:
        return round(b - span, 2)
    w = max(1, int(round(span * fps)))
    lo, hi = int(a * fps), min(len(series), int(b * fps))
    best, at = None, b - span
    for i in range(lo, max(lo, hi - w) + 1):
        win = series[i:i + w]
        if len(win) < w:
            break
        m = sum(win) / w
        # ties go to the later window: nearer the finished state
        if best is None or m <= best:
            best, at = m, i / fps
    return round(min(max(at, a), b - span), 2)


def glimpse(segs: list[dict], clips: list[dict] | None = None,
            caption: str = "") -> dict | None:
    """The brief's opening: "show a glimpse of the finished model".

    Puts the calmest GLIMPSE_S seconds of the reveal shot first (the model
    standing, hands away). The time comes
    out of the first shot (GLIMPSE_S minus one crossfade, because the extra
    join overlaps), so the video is exactly as long as planned and every
    later cut lands where the music expects it. `caption` is the editing
    director's hook line; without one the glimpse says GLIMPSE_CAPTION."""
    if len(segs) < 3 or any(s.get("index") == GLIMPSE_INDEX for s in segs):
        return None
    first = segs[0]
    # the reveal: the shot the editor said shows the result, else the last
    named = [s for s in segs[1:]
             if REVEAL_RE.search(str(s.get("reason") or ""))
             and "hook" not in str(s.get("reason") or "").lower()]
    last = named[-1] if named else segs[-1]
    trim = round(GLIMPSE_S - _xfade(), 2)
    if (first.get("speed") or last.get("speed")
            or first["end"] - first["start"] - trim < 2.0
            or last["end"] - last["start"] < GLIMPSE_S):
        return None
    g = {k: last[k] for k in ("clip", "orientation") if k in last}
    at = _stillest(next((c for c in clips or [] if c.get("name") == last["clip"]),
                        None), last["start"], last["end"], GLIMPSE_S)
    g.update(start=at, end=round(at + GLIMPSE_S, 2),
             duration=GLIMPSE_S, score=0.0, slowmo=False, mean_ydif=0.0,
             reason="opening glimpse of the finished build",
             index=GLIMPSE_INDEX, caption=caption or GLIMPSE_CAPTION)
    first["start"] = round(first["start"] + trim, 2)
    first["duration"] = round(first["end"] - first["start"], 2)
    segs.insert(0, g)
    return {"from_shot": last.get("index"), "clip": g["clip"],
            "at": [g["start"], g["end"]], "first_shot_trimmed_s": trim}


def finish(manifest: dict, *, long_form: bool) -> dict:
    """Add `look` and time-lapse fields to the manifest's segments in place.
    Returns a summary for the trace."""
    segs = manifest.get("segments") or []
    src = Path(manifest.get("src") or "")
    report: dict = {"look": [], "timelapse": []}
    if _on("AT_TIMELAPSE") and long_form:
        lens = {c.get("name"): float(c.get("duration") or 0)
                for c in manifest.get("clips") or [] if c.get("name")}
        from ..footage_report import REPETITIVE_S, _stretches
        steady = {c["name"]: [(a, b) for a, b in _stretches(
                      c.get("ydif") or [], float(c.get("sample_fps") or 0),
                      active=True) if b - a >= REPETITIVE_S]
                  for c in manifest.get("clips") or [] if c.get("name")}
        plan_tl = timelapse(segs, lens, steady)
        for s in segs:
            hit = plan_tl.get(s["index"])
            if hit:
                end, factor = hit
                report["timelapse"].append(
                    {"index": s["index"], "from": [s["start"], s["end"]],
                     "to": [s["start"], end], "speed": factor})
        for t in report["timelapse"]:
            s = next(x for x in segs if x["index"] == t["index"])
            slot = s["end"] - s["start"]
            s["end"], s["speed"] = t["to"][1], t["speed"]
            # a speed RAMP rather than a jump: the first quarter at real
            # speed, then faster, so the eye catches the step before it races
            if _on("AT_RAMP"):
                hold = round(slot * RAMP_HOLD, 2)
                s["ramp_hold"] = hold
                s["ramp_k"] = round((t["speed"] * slot - hold) / (slot - hold), 3)
                t["ramp"] = {"real_speed_s": hold, "then": s["ramp_k"]}
    if _on("AT_ZOOM") and len(segs) >= 2:
        sped = {t["index"] for t in report["timelapse"]}
        report["zoom"] = []
        for pos, s in enumerate(segs):
            kind = None
            if pos == len(segs) - 1:
                kind = "push"                      # push in on the reveal
            elif 0 < pos and s["index"] not in sped and pos % 4 == 2:
                kind = "close"                     # a close-up now and then
            # A generic centre zoom must never compete with a directed move.
            # The reveal is the exception to "checked": a slow 12% push on
            # the finished model is the payoff the whole video builds to,
            # and it keeps the centre 89% of a frame the check already saw.
            reveal_ok = kind == "push"
            if (kind and not s.get("crop") and not s.get("detail_move")
                    and (reveal_ok or not s.get("checked"))):
                s["zoom"] = kind
                report["zoom"].append({"index": s["index"], "zoom": kind})
    hook = str(manifest.get("hook_text") or "").strip()
    # Never replace the reviewed opening with a still from a different shot.
    planned_opening = bool(segs and segs[0].get("checked"))
    g = (glimpse(segs, manifest.get("clips"), caption=hook) if long_form
         and not planned_opening and _on("AT_GLIMPSE") else None)
    if g:
        report["glimpse"] = g
    elif hook and segs and not segs[0].get("caption"):
        # no glimpse to carry it: the hook line goes on the first shot
        segs[0]["caption"] = hook
    if hook:
        report["hook_text"] = hook
    for s in segs:
        chain = []
        move = s.get("detail_move")
        if move and _on("AT_ZOOM") and _on("AT_DETAIL_CAMERA"):
            frames = round(s["duration"] * 30)
            if move.get("pan") and s.get("crop"):
                # Apply this crop once, dynamically, in the look stage.
                crop = s.pop("crop")
                chain.append(pan_filter(move["pan"], crop, frames))
                s["orientation"] = "horizontal"
            chain.append(focus_filter(move, frames))
            report.setdefault("closeups", []).append({
                "index": s["index"], "part": move["part"], "zoom": move["zoom"]})
        if _on("AT_LOOK") and str(src) not in ("", ".") and src.is_dir():
            path = src / s["clip"]
            tuned = (light_balance(path, s["start"], s["end"], move, s.get("crop"))
                     if _on("AT_CINEMA_LIGHT") else None)
            f, why = tuned or grade(measure(path, s["start"], s["end"]))
            chain.append(f)
            report["look"].append({"index": s["index"], **why})
        if chain:
            s["look"] = ",".join(chain)
    return report
