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
import re
import subprocess
from pathlib import Path

TARGET_Y = 118.0        # mean luma we lift dark shots toward (8-bit)
MAX_LIFT = 0.10         # eq brightness is additive in 0..1 units
MAX_FACTOR = 3.0
MIN_FACTOR = 1.5
MAX_TIMELAPSES = 3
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
    taken: set[int] = set()
    for pos in order:
        if len(out) >= MAX_TIMELAPSES:
            break
        if pos - 1 in taken or pos + 1 in taken:
            continue
        s = segs[pos]
        if s.get("checked"):
            # 13 Dec: a 5.5s close-up the shot check had passed became a 3x
            # pan over 16.5s of source, mostly an empty table
            continue
        slot = s["end"] - s["start"]
        if slot < MIN_SLOT:
            continue
        limit = clip_len.get(s["clip"], s["end"])
        # never run into footage another shot of the same clip uses
        for o in segs:
            if o is not s and o["clip"] == s["clip"] and o["start"] >= s["end"]:
                limit = min(limit, o["start"])
        room = max(0.0, limit - 0.1 - s["start"])
        factor = min(MAX_FACTOR, room / slot)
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


def glimpse(segs: list[dict], clips: list[dict] | None = None) -> dict | None:
    """The brief's opening: "show a glimpse of the finished model".

    Puts the calmest GLIMPSE_S seconds of the reveal shot first (the model
    standing, hands away). The time comes
    out of the first shot (GLIMPSE_S minus one crossfade, because the extra
    join overlaps), so the video is exactly as long as planned and every
    later cut lands where the music expects it."""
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
             index=GLIMPSE_INDEX, caption=GLIMPSE_CAPTION)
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
            if kind and not s.get("crop"):
                s["zoom"] = kind
                report["zoom"].append({"index": s["index"], "zoom": kind})
    g = (glimpse(segs, manifest.get("clips")) if long_form
         and _on("AT_GLIMPSE") else None)
    if g:
        report["glimpse"] = g
    if _on("AT_LOOK") and str(src) not in ("", ".") and src.is_dir():
        for s in segs:
            f, why = grade(measure(src / s["clip"], s["start"], s["end"]))
            s["look"] = f
            report["look"].append({"index": s["index"], **why})
    return report
