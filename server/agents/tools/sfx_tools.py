"""Sound effects laid over the score: brick clicks, whooshes, a reveal hit.

WHAT THE BRIEF ASKS FOR
-----------------------
The Audio Designer in the team brief adds "brick clicks, whooshes at
transitions and a hit on the reveal". The score alone carried none of it:
the music is fitted to the joins, but a join you can SEE with no sound on
it feels unfinished, and a LEGO build with no click of a brick sounds like
a slideshow.

WHERE EACH SOUND GOES, AND WHY THERE
------------------------------------
* whoosh  - at every join of the cut. The joins are known exactly from the
            render spec (`_cut_shape`), so nothing is guessed.
* click   - where the footage's OWN audio has a sharp transient: a brick
            snapping on is a short loud click on the phone's mic. When the
            clip has no audio, one click goes on a shot whose caption says
            a piece is joined ("attach", "snap", "connect"...). Otherwise
            none: a click laid where nothing snapped would be a lie.
* reveal  - one low hit at the start of the last shot, which the Story
            makes the payoff. A Short is too short for more than one.
* title   - a short mechanical clank-and-servo as the opening title lands
            (when the cut opens on a title), so the question arrives with a
            sound instead of appearing silently.

The sounds are drawn in code (numpy), never downloaded, so there is no
licence question and the same cut always gets the same sounds.

The effects are mixed INTO the score file before `music_stage` fits it, so
the protected stages still do the fitting and the loudness pass. If
anything here fails, the score is returned untouched: an effect is never
worth a silent video. `AT_SFX=off` turns the layer off.
"""

from __future__ import annotations

import os
import re
import subprocess
import wave
from pathlib import Path

import numpy as np

SR = 48000
MAX_CLICKS_PER_SHOT = 2
MAX_CLICKS = 12
CLICK_GAP = 0.35          # seconds between two clicks, so they do not smear
WHOOSH_LEAD = 0.30        # a whoosh peaks a little before the join it marks
SFX_GAIN_DB = -6.0        # under the music's own level after mixing

# When a clip has no audio (the cleaned phone footage usually has none), a
# click goes only on a shot whose caption says a piece is being joined -
# words the agents wrote from what they saw, never a guess.
BUILD_WORDS = re.compile(
    r"\b(attach\w*|snap\w*|connect\w*|click\w*|clip\w*|join\w*|"
    r"fit\w*|press\w*|plug\w*|insert\w*|add\w*|plac\w*|mount\w*|"
    r"lock\w*|secur\w*|align\w*)\b", re.I)


def enabled() -> bool:
    return os.environ.get("AT_SFX", "on").strip().lower() not in (
        "off", "0", "false", "no")


def _ffmpeg() -> str:
    # the project's own resolver: the FFMPEG variable may name a folder
    from .pipeline_bridge import config_mod
    return str(config_mod.FFMPEG)


# ----------------------------------------------------------------- sounds

def click(seed: int = 0) -> np.ndarray:
    """A plastic snap: a 2-4 kHz burst that dies in about 25 ms."""
    rng = np.random.default_rng(1000 + seed)
    n = int(0.035 * SR)
    t = np.arange(n) / SR
    env = np.exp(-t / 0.006)
    tone = np.sin(2 * np.pi * (2600 + 300 * (seed % 5)) * t)
    noise = rng.standard_normal(n)
    noise = np.diff(noise, prepend=0.0)               # bright noise
    return (0.55 * tone + 0.45 * noise / 3) * env * 0.9


def whoosh(dur: float = 0.45, seed: int = 0) -> np.ndarray:
    """Filtered noise that swells and falls, with a rising centre."""
    rng = np.random.default_rng(2000 + seed)
    n = int(dur * SR)
    noise = rng.standard_normal(n)
    # a moving one-pole low-pass: the cutoff sweeps up then down
    sweep = np.sin(np.linspace(0, np.pi, n)) ** 1.5
    alpha = 0.02 + 0.25 * sweep
    out = np.empty(n)
    y = 0.0
    for i in range(n):
        y += alpha[i] * (noise[i] - y)
        out[i] = y
    env = np.sin(np.linspace(0, np.pi, n)) ** 2
    out = out * env
    peak = np.abs(out).max() or 1.0
    return out / peak * 0.5


def reveal(dur: float = 1.2) -> np.ndarray:
    """A low hit: a falling sine thump with a short noise crack on top."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    freq = 55 + 70 * np.exp(-t / 0.05)
    phase = 2 * np.pi * np.cumsum(freq) / SR
    body = np.sin(phase) * np.exp(-t / 0.35)
    rng = np.random.default_rng(7)
    crack = rng.standard_normal(n) * np.exp(-t / 0.02) * 0.25
    return (body + crack) * 0.9


def mech(dur: float = 0.55) -> np.ndarray:
    """A metal clank (two inharmonic partials, fast decay) followed by a
    short servo whirr: reads as 'machine' without being loud."""
    n = int(dur * SR)
    t = np.arange(n) / SR
    clank = (np.sin(2 * np.pi * 820 * t) + 0.6 * np.sin(2 * np.pi * 1370 * t)
             + 0.35 * np.sin(2 * np.pi * 2210 * t)) * np.exp(-t / 0.045)
    rng = np.random.default_rng(11)
    hit = rng.standard_normal(n) * np.exp(-t / 0.008) * 0.4
    servo_t = np.clip(t - 0.08, 0, None)
    freq = 180 + 260 * np.clip(servo_t / 0.35, 0, 1)
    servo = (np.sign(np.sin(2 * np.pi * np.cumsum(freq) / SR)) * 0.12
             * np.where(t > 0.08, 1, 0) * np.exp(-servo_t / 0.25))
    out = clank * 0.45 + hit + servo
    return out / (np.abs(out).max() or 1.0) * 0.7


# ------------------------------------------------------------ where they go

def transients(clip: Path, start: float, end: float, *, most: int) -> list[float]:
    """Times (seconds into the clip) of sharp clicks in its own audio.

    A frame counts when its short-term energy jumps well above the level
    around it AND above an absolute floor, so steady noise and talking do
    not count. Empty when the clip has no audio or ffmpeg fails.
    """
    if end - start < 0.2:
        return []
    cmd = [_ffmpeg(), "-nostdin", "-v", "error", "-ss", f"{start:.3f}",
           "-t", f"{end - start:.3f}", "-i", str(clip), "-vn", "-ac", "1",
           "-ar", "16000", "-f", "s16le", "-"]
    try:
        raw = subprocess.run(cmd, capture_output=True, timeout=60).stdout
    except Exception:                                       # noqa: BLE001
        return []
    x = np.frombuffer(raw, dtype=np.int16).astype(np.float64) / 32768.0
    hop = 160                                              # 10 ms
    if len(x) < hop * 10:
        return []
    frames = len(x) // hop
    e = np.sqrt((x[:frames * hop].reshape(frames, hop) ** 2).mean(axis=1))
    # local background: a 0.5 s running median-ish (mean of lower values)
    k = 25
    pad = np.pad(e, k, mode="edge")
    bg = np.array([np.percentile(pad[i:i + 2 * k + 1], 40)
                   for i in range(frames)])
    score = e / (bg + 1e-4)
    found: list[tuple[float, float]] = []
    for i in range(1, frames - 1):
        if (score[i] > 4.0 and e[i] > 0.02 and e[i] >= e[i - 1]
                and e[i] >= e[i + 1]):
            found.append((score[i], i * hop / 16000))
    found.sort(reverse=True)
    picked: list[float] = []
    for _s, t in found:
        if all(abs(t - p) >= CLICK_GAP for p in picked):
            picked.append(t)
        if len(picked) >= most:
            break
    return sorted(start + t for t in picked)


def plan(segments, xfade: float, src_dir: Path | None,
         title_at: float | None = None) -> dict:
    """Every effect and its time in the finished cut.

    `segments` need clip_id, start, end and duration (the render spec's).
    """
    segs = list(segments)
    offsets, t = [], 0.0
    for i, sg in enumerate(segs):
        offsets.append(t)
        t += sg.duration - (xfade if i < len(segs) - 1 else 0.0)
    total = t
    whooshes = [round(offsets[i] - WHOOSH_LEAD + xfade / 2, 3)
                for i in range(1, len(segs))]
    whooshes = [w for w in whooshes if w > 0.2]
    clicks: list[float] = []
    sources: list[str] = []
    if src_dir is not None and src_dir.is_dir():
        for i, sg in enumerate(segs):
            span = sg.end - sg.start
            if span <= 0:
                continue
            rate = sg.duration / span                    # speed changes
            heard = transients(src_dir / sg.clip_id, sg.start, sg.end,
                               most=MAX_CLICKS_PER_SHOT)
            for ct in heard:
                at = offsets[i] + (ct - sg.start) * rate
                if 0.1 < at < total - 0.1:
                    clicks.append(round(at, 3))
                    sources.append("audio")
            if not heard and BUILD_WORDS.search(getattr(sg, "caption", "") or ""):
                at = offsets[i] + 0.45 * sg.duration
                if 0.1 < at < total - 0.1:
                    clicks.append(round(at, 3))
                    sources.append("caption")
    pairs = sorted(zip(clicks, sources))[:MAX_CLICKS]
    clicks = [c for c, _ in pairs]
    reveal_at = round(offsets[-1], 3) if len(segs) >= 2 else None
    # a whoosh right on the reveal would blur it; the hit wins
    if reveal_at is not None:
        whooshes = [w for w in whooshes if abs(w - reveal_at) > 0.6]
    title = (round(title_at, 3) if title_at is not None
             and 0 <= title_at < total - 0.3 else None)
    if title is not None:
        whooshes = [w for w in whooshes if abs(w - title) > 0.5]
        clicks = [c for c in clicks if abs(c - title) > 0.3]
    return {"total": round(total, 3), "whoosh": whooshes, "click": clicks,
            "click_from": [w for _, w in pairs][:len(clicks)], "reveal": reveal_at,
            "title": title}


# ------------------------------------------------------------------- mixing

def render(events: dict) -> np.ndarray:
    total = max(0.5, float(events["total"]))
    buf = np.zeros(int(total * SR) + SR)

    def put(sig, at, gain=1.0):
        i = int(max(0.0, at) * SR)
        j = min(len(buf), i + len(sig))
        if j > i:
            buf[i:j] += sig[: j - i] * gain

    for n, w in enumerate(events.get("whoosh") or []):
        put(whoosh(seed=n), w, 0.7)
    for n, c in enumerate(events.get("click") or []):
        put(click(seed=n), c, 0.8)
    if events.get("reveal") is not None:
        put(reveal(), events["reveal"], 1.0)
    if events.get("title") is not None:
        put(mech(), events["title"], 0.9)
    return buf[: int(total * SR)]


def write_wav(path: Path, mono: np.ndarray) -> Path:
    data = np.clip(mono, -1.0, 1.0)
    pcm = (np.repeat(data[:, None], 2, axis=1) * 32767).astype("<i2")
    with wave.open(str(path), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())
    return path


def mix(score: Path, events: dict, out: Path) -> Path | None:
    """The score with the effects laid over it, as a new wav. None on any
    failure, so the caller keeps the plain score."""
    if not (events.get("whoosh") or events.get("click")
            or events.get("reveal") is not None or events.get("title") is not None):
        return None
    fx = write_wav(out.with_name(out.stem + "_fx_only.wav"), render(events))
    gain = 10 ** (SFX_GAIN_DB / 20)
    cmd = [_ffmpeg(), "-nostdin", "-v", "error", "-y", "-i", str(score),
           "-i", str(fx), "-filter_complex",
           f"[1:a]volume={gain:.3f}[f];"
           "[0:a][f]amix=inputs=2:duration=first:normalize=0[a]",
           "-map", "[a]", "-c:a", "pcm_s16le", "-ar", str(SR), "-ac", "2",
           str(out)]
    try:
        rc = subprocess.run(cmd, capture_output=True, timeout=120).returncode
    except Exception:                                       # noqa: BLE001
        return None
    if rc != 0 or not out.exists() or out.stat().st_size == 0:
        return None
    return out


def apply(score: Path, segments, xfade: float, src_dir: Path | None,
          on_line=None, title_at: float | None = None) -> tuple[Path, dict]:
    """Lay the effects over `score`. Returns the file to use and the plan.
    The plain score comes back whenever the layer is off or fails."""
    say = on_line or (lambda _l: None)
    if not enabled():
        return score, {"sfx": "off"}
    try:
        events = plan(segments, xfade, src_dir, title_at)
        out = mix(score, events, Path(score).with_name(
            Path(score).stem + "_sfx.wav"))
    except Exception as exc:                                # noqa: BLE001
        say(f"sound effects skipped ({type(exc).__name__}: {exc})")
        return score, {"sfx": "failed", "error": str(exc)}
    if out is None:
        say("sound effects: nothing to add, or the mix failed - score kept")
        return score, {"sfx": "none", **events}
    say(f"sound effects: {len(events['whoosh'])} whoosh(es) at joins, "
        f"{len(events['click'])} brick click(s) "
        f"({events['click_from'].count('audio')} heard in the footage, "
        f"{events['click_from'].count('caption')} from build captions), "
        f"reveal hit "
        f"{'at %.2fs' % events['reveal'] if events['reveal'] is not None else 'none'}"
        + (f", title clank at {events['title']:.2f}s" if events.get("title") is not None else ""))
    return out, {"sfx": "mixed", **events}
