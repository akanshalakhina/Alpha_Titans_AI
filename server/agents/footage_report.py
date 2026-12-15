"""The Footage Analyst's report: a timestamped account of the day's footage.

The brief's first role watches the raw footage and hands the team a report:
what is in each clip, WHEN the key moments happen, which stretches are
usable and which are dead (camera left still, hands out of frame), and
which parts the edit finally used. The agents already work all of that out
- `measure` times every still stretch, Vision timestamps the moments it
saw - but it lived in a database and a manifest nobody reads. This writes
it out as `footage_report.md` (for a person) and `footage_report.json`.

Nothing here is new judgement. Every line comes from a measurement or from
what the Vision agent said, and says which. When Vision could not run, the
report says so instead of filling the gap.
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

ACTIVE_YDIF = 12.0       # motion above this, sustained, reads as "work on screen"
MIN_STRETCH = 3.0        # seconds; shorter runs are not worth listing


def ts(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):02d}:{sec % 60:04.1f}"


def _stretches(series: list[float], fps: float, *, active: bool) -> list[tuple[float, float]]:
    """Runs of sampled motion above (active) or below (quiet) the line."""
    if not series or fps <= 0:
        return []
    k = max(1, int(round(fps)))               # smooth over ~1 second
    sm = [sum(series[max(0, i - k):i + k + 1]) / len(series[max(0, i - k):i + k + 1])
          for i in range(len(series))]
    out, start = [], None
    for i, v in enumerate(sm + [None]):
        hit = v is not None and ((v >= ACTIVE_YDIF) if active else (v < ACTIVE_YDIF / 2))
        if hit and start is None:
            start = i
        elif not hit and start is not None:
            a, b = start / fps, i / fps
            if b - a >= MIN_STRETCH:
                out.append((round(a, 1), round(b, 1)))
            start = None
    return out


LIGHT_JUMP = 25.0        # mean-brightness change (8-bit) that reads as a light change
REPETITIVE_S = 20.0      # an unbroken busy stretch this long is steady assembly


def lighting(clip: Path) -> list[tuple[float, float, float]]:
    """(time, before, after) where the brightness jumps. Keyframes only,
    so a long clip costs seconds, not minutes."""
    from .tools.pipeline_bridge import config_mod
    cmd = [str(config_mod.FFMPEG), "-nostdin", "-v", "info", "-skip_frame",
           "nokey", "-i", str(clip), "-an", "-vf",
           # format=yuv420p: 10-bit phone footage reports YAVG on a 0-1023
           # scale (seen on the VM: 673 -> 706), which LIGHT_JUMP (8-bit)
           # read as a light change at every 4%. 8-bit input is unchanged.
           "scale=160:-2,format=yuv420p,signalstats,"
           "metadata=print:key=lavfi.signalstats.YAVG",
           "-vsync", "0", "-f", "null", "-"]
    try:
        err = subprocess.run(cmd, capture_output=True, text=True,
                             errors="replace", timeout=300).stderr
    except Exception:                                       # noqa: BLE001
        return []
    pts = [float(t) for t in re.findall(r"pts_time:([\d.]+)", err)]
    ys = [float(v) for v in re.findall(r"YAVG=([\d.]+)", err)]
    out = []
    for i in range(1, min(len(pts), len(ys))):
        if abs(ys[i] - ys[i - 1]) >= LIGHT_JUMP:
            out.append((round(pts[i], 1), round(ys[i - 1]), round(ys[i])))
    return out[:12]


CAM_FPS = 2.0            # frames a second sampled for camera movement
CAM_W, CAM_H = 64, 36    # tiny grey frames: whole-frame shift, not detail
CAM_SHIFT = 1.5          # px of 64 per sample: the whole picture moved
CAM_BUMP = 6.0           # px in one step: a knock, not a pan
CAM_GAP = 1.0            # s: pauses this short belong to the same move
CAM_MIN_S = 1.5          # s: a shorter move is only listed if it is a knock


def _shift(a, b) -> tuple[float, float]:
    """Whole-frame translation between two grey frames (phase correlation).
    Hands moving in a corner barely move the peak; the camera moving does."""
    import numpy as np
    fa, fb = np.fft.fft2(a), np.fft.fft2(b)
    r = fa * np.conj(fb)
    r /= np.abs(r) + 1e-9
    c = np.abs(np.fft.ifft2(r))
    y, x = np.unravel_index(int(np.argmax(c)), c.shape)
    if y > a.shape[0] // 2:
        y -= a.shape[0]
    if x > a.shape[1] // 2:
        x -= a.shape[1]
    return float(x), float(y)


def camera_moves(clip: Path, *, keyframes: bool = False,
                 duration: float = 0.0) -> list[dict]:
    """Stretches where the CAMERA moved (pan/tilt/slide) and single knocks.
    Measured from the picture: the whole frame shifting between samples."""
    import numpy as np
    from .tools.pipeline_bridge import config_mod
    # A long clip is read on its keyframes only (about one a second on a
    # phone): several times faster than decoding every frame, and a camera
    # move lasting seconds still spans several samples.
    vf = (f"scale={CAM_W}:{CAM_H},format=gray" if keyframes else
          f"fps={CAM_FPS},scale={CAM_W}:{CAM_H},format=gray")
    cmd = ([str(config_mod.FFMPEG), "-nostdin", "-v", "error"]
           + (["-skip_frame", "nokey"] if keyframes else [])
           + ["-i", str(clip), "-an", "-vf", vf, "-vsync", "0",
              "-f", "rawvideo", "-"])
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=600).stdout
    except Exception:                                       # noqa: BLE001
        return []
    n = len(raw) // (CAM_W * CAM_H)
    if n < 3:
        return []
    fr = np.frombuffer(raw[:n * CAM_W * CAM_H], np.uint8).reshape(
        n, CAM_H, CAM_W).astype(np.float32)
    win = np.outer(np.hanning(CAM_H), np.hanning(CAM_W)).astype(np.float32)
    mags = []
    for i in range(1, n):
        dx, dy = _shift(fr[i - 1] * win, fr[i] * win)
        mags.append((float(np.hypot(dx, dy)), dx, dy))
    step = (duration / n if keyframes and duration > 0 else 1.0 / CAM_FPS)
    moving = [m >= CAM_SHIFT for m, _, _ in mags]
    # stretches of movement, bridging gaps of up to CAM_GAP seconds
    runs, i = [], 0
    while i < len(moving):
        if not moving[i]:
            i += 1
            continue
        j = i
        while True:
            k = j + 1
            while (k < len(moving) and not moving[k]
                   and (k - j) * step <= max(CAM_GAP, 1.5 * step)):
                k += 1
            if k < len(moving) and moving[k]:
                j = k
                continue
            break
        runs.append((i, j))
        i = j + 1
    out = []
    for i, j in runs:
        a_, b_ = (i + 1) * step - step, (j + 1) * step
        seg = [x for x in mags[i:j + 1] if x[0] >= CAM_SHIFT]
        hx = sum(abs(x[1]) for x in seg)
        vy = sum(abs(x[2]) for x in seg)
        if b_ - a_ < CAM_MIN_S:
            if max(x[0] for x in seg) >= CAM_BUMP:
                out.append({"from": round(a_, 1), "to": round(b_, 1),
                            "kind": "camera knocked / moved suddenly"})
            continue
        kind = ("camera pans" if hx >= 1.8 * vy else
                "camera tilts" if vy >= 1.8 * hx else
                "handheld camera moving")
        out.append({"from": round(a_, 1), "to": round(b_, 1), "kind": kind})
    return out


def recommendations(c: dict) -> list[dict]:
    """Per stretch: what it is and what the edit should do with it, in the
    brief's words (Highlight / Speed up / Close-up / Cut / Keep selectively)."""
    rows = []
    moments = sorted(c.get("moments") or [])
    for a, w in moments:
        rows.append({"from": max(0.0, a - 2), "to": a + 3, "finding": w,
                     "do": "Close-up" if re.search(
                         r"detail|sensor|small|insert|wire|gear|align", w, re.I)
                     else "Highlight", "source": "vision"})
    for a, b in c.get("active") or []:
        if any(a - 3 <= m <= b + 3 for m, _ in moments):
            continue
        if b - a >= REPETITIVE_S:
            rows.append({"from": a, "to": b, "finding": "long steady assembly",
                         "do": "Speed up", "source": "measured"})
        else:
            rows.append({"from": a, "to": b, "finding": "busy building",
                         "do": "Highlight", "source": "measured"})
    for a, b in c.get("quiet") or []:
        rows.append({"from": a, "to": b, "finding": "little happening",
                     "do": "Keep selectively", "source": "measured"})
    for a, b in c.get("frozen") or []:
        rows.append({"from": a, "to": b, "finding": "frame frozen / camera still",
                     "do": "Cut", "source": "measured"})
    if c.get("duration"):
        end = c["duration"]
        rows.append({"from": max(0.0, end - min(20.0, end * 0.1)), "to": end,
                     "finding": "the build's final state",
                     "do": "Build anticipation (reveal)", "source": "position"})
    if c.get("active"):
        a0 = c["active"][0][0]
        rows.append({"from": a0, "to": a0 + 3, "finding": "the build begins "
                     "(first sustained work)", "do": "Keep selectively",
                     "source": "measured"})
    for mv in c.get("camera_moves") or []:
        rows.append({"from": mv["from"], "to": mv["to"],
                     "finding": mv["kind"],
                     "do": "Cut around" if "knock" in mv["kind"]
                     else "Keep only if it shows the build",
                     "source": "measured"})
    for t, y0, y1 in c.get("light_changes") or []:
        rows.append({"from": t, "to": t + 1, "finding":
                     f"lighting {'brightens' if y1 > y0 else 'darkens'} "
                     f"({y0} -> {y1})", "do": "Cut around or grade",
                     "source": "measured"})
    return sorted(rows, key=lambda r: r["from"])


def _vision(job_id: str, build: Path) -> dict | None:
    try:
        from .artifacts import VisionAnalysis
        from .store import shared_store
        art = shared_store(outputs=build.parent).get(job_id, "VisionAnalysis",
                                                     VisionAnalysis)
        return art.payload.model_dump(mode="json") if art else None
    except Exception:                                       # noqa: BLE001
        return None


def build_report(job_id: str, build_dir, *, light_check: bool = True) -> dict:
    build = Path(build_dir)
    m = json.loads((build / "manifest.json").read_text(encoding="utf-8"))
    vis = _vision(job_id, build)
    vclips = (vis or {}).get("clips") or {}
    used: dict[str, list] = {}
    for s in m.get("segments") or []:
        used.setdefault(s["clip"], []).append(
            (s["start"], s["end"], s.get("caption") or "", s.get("speed")))

    def vision_for(name):
        if name in vclips:
            return vclips[name]
        # the cut may rename "IMG.MOV" to "01_IMG.MOV"
        return next((v for k, v in vclips.items()
                     if k.endswith(name) or name.endswith(k)), None)

    clips = []
    for c in m.get("clips") or []:
        name = c.get("name")
        series, fps = c.get("ydif") or [], float(c.get("sample_fps") or 0)
        v = vision_for(name) or {}
        src = Path(m.get("src") or "")
        readable = (light_check and str(src) not in ("", ".")
                    and (src / name).exists())
        light = lighting(src / name) if readable else []
        dur = float(c.get("duration") or 0)
        cam = (camera_moves(src / name, keyframes=dur > 120, duration=dur)
               if readable else [])
        clips.append({
            "clip": name,
            "duration": round(float(c.get("duration") or 0), 1),
            "orientation": c.get("orientation"),
            "has_audio": bool(c.get("audio")),
            "motion_mean": c.get("mean_ydif"),
            "still_share": c.get("freeze_share"),
            "active": _stretches(series, fps, active=True),
            "quiet": _stretches(series, fps, active=False),
            "frozen": [tuple(r) for r in c.get("freeze_runs") or []],
            "seen": bool(v.get("analysed")),
            "summary": v.get("summary") or "",
            "subjects": v.get("subjects") or [],
            "actions": v.get("actions") or [],
            "moments": [(x["at"], x["what"]) for x in v.get("interesting_moments") or []],
            "sequences": [x["sequence"] for x in v.get("interesting_moments") or []
                          if x.get("sequence")],
            "frames_measured": v.get("temporal_frames", 0),
            "windows_reviewed": v.get("temporal_strips", 0),
            "hook_score": v.get("hook_score"),
            "used": sorted(used.get(name, [])),
            "light_changes": light,
            "camera_moves": cam,
            "camera_moving_share": (round(sum(
                m["to"] - m["from"] for m in cam
                if "knock" not in m["kind"]) / float(c["duration"]), 2)
                if cam and c.get("duration") else 0.0),
        })
        clips[-1]["recommendations"] = recommendations(clips[-1])
    return {
        "job_id": job_id,
        "clips": clips,
        "unreadable": m.get("unreadable") or [],
        "dropped": m.get("dropped") or {},
        "vision": ("seen by the Vision agent" if vis and vis.get("live")
                   else "the Vision agent could not look at this footage; "
                        "only measurements are reported"),
        "hook_clip": (vis or {}).get("hook_clip"),
        "story": (vis or {}).get("story") or "",
    }


def to_markdown(r: dict) -> str:
    L = [f"# Footage report: {r['job_id']}", "",
         f"Source: {r['vision']}.", ""]
    if r["story"]:
        L += [f"**What the footage shows overall:** {r['story']}", ""]
    for c in r["clips"]:
        L += [f"## {c['clip']}  ({ts(c['duration'])}, {c['orientation']}, "
              f"{'with' if c['has_audio'] else 'no'} sound)", ""]
        if c["summary"]:
            L.append(f"**Seen:** {c['summary']}")
        if c["actions"]:
            L.append(f"**Actions:** {', '.join(c['actions'])}")
        if c["subjects"]:
            L.append(f"**Subjects:** {', '.join(c['subjects'])}")
        if c["hook_score"]:
            L.append(f"**Hook strength:** {c['hook_score']:.0f}/100")
        if r.get("hook_clip") and r["hook_clip"] in c["clip"]:
            L.append("**Chosen as the opening hook.**")
        L.append("")
        if c.get("frames_measured"):
            L.append(f"Temporal pass: {c['frames_measured']} frames measured; "
                     f"{c['windows_reviewed']} ordered sequences reviewed.")
            for event in c.get("sequences", []):
                stamps = [f"{phase} {ts(event[phase])}" for phase in
                          ("pickup", "contact", "release", "result")
                          if event.get(phase) is not None]
                if event.get("motion"):
                    stamps.append("motion " + " to ".join(ts(t) for t in event["motion"]))
                L.append(f"- {event['part']} ({event['kind']}): " + " → ".join(stamps))
        if c["moments"]:
            L += ["**Key moments (Vision):**", ""]
            L += [f"- `{ts(a)}` {w}" for a, w in sorted(c["moments"])]
            L.append("")
        if c["active"]:
            L.append("**Most action (measured):** " + ", ".join(
                f"`{ts(a)}-{ts(b)}`" for a, b in c["active"][:12]))
        if c["quiet"]:
            L.append("**Little happening (measured):** " + ", ".join(
                f"`{ts(a)}-{ts(b)}`" for a, b in c["quiet"][:12]))
        if c.get("camera_moves"):
            share = c.get("camera_moving_share") or 0
            head = ("**Camera movement (measured):** "
                    + (f"handheld, moving {share:.0%} of the clip; "
                       if share >= 0.3 else ""))
            L.append(head + ", ".join(
                f"`{ts(m['from'])}-{ts(m['to'])}` {m['kind']}"
                for m in c["camera_moves"][:12]))
        if c.get("light_changes"):
            L.append("**Lighting changes (measured):** " + ", ".join(
                f"`{ts(t)}` {y0}->{y1}" for t, y0, y1 in c["light_changes"]))
        if c["frozen"]:
            L.append("**Frame frozen, not usable:** " + ", ".join(
                f"`{ts(a)}-{ts(b)}`" for a, b in c["frozen"][:12]))
        if c.get("recommendations"):
            L += ["", "| Timestamp | Finding | Recommendation |",
                  "|---|---|---|"]
            for rc in c["recommendations"][:40]:
                L.append(f"| `{ts(rc['from'])}-{ts(rc['to'])}` | "
                         f"{rc['finding'].replace('|', '/')} | {rc['do']} |")
        if c["used"]:
            L += ["", "**Used in the edit:**", ""]
            for a, b, cap, sp in c["used"]:
                extra = f" (time-lapse x{sp:g})" if sp else ""
                L.append(f"- `{ts(a)}-{ts(b)}`{extra} {cap}".rstrip())
        L.append("")
    if r["unreadable"]:
        L += ["## Unreadable files", ""] + [f"- {u}" for u in r["unreadable"]] + [""]
    if r["dropped"]:
        L += ["## Left out", ""] + [f"- {k}: {v}" for k, v in r["dropped"].items()] + [""]
    return "\n".join(L)


def write_report(job_id: str, build_dir) -> Path:
    build = Path(build_dir)
    r = build_report(job_id, build)
    (build / "footage_report.json").write_text(json.dumps(r, indent=2),
                                               encoding="utf-8")
    out = build / "footage_report.md"
    out.write_text(to_markdown(r), encoding="utf-8")
    return out
