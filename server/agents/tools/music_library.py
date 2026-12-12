"""Real music from the library: licensed tracks, chosen by the Music agent's mood.

WHY
---
With no Lyria access the score was the code synthesiser (`bgm_stdlib` /
`beatbed`): fine under a 26-second Short, audibly repetitive under a
five-minute long video. A person-made track is better than either. This
takes the mood the Music agent chose and finds tracks for it in the
library; the caller hands the result to `music_stage` down the same path an
operator's own upload takes, so `prepare_track` still fits, fades and levels
it, and the sound effects are still mixed in.

LIBRARY LAYOUT
--------------
    <MUSIC_DIR>/<mood>/*.mp3|wav|m4a|aac|flac|ogg

`<mood>` is one of the Music agent's moods (`extras.MOODS`): lofi, calm,
bright, upbeat, beat, energetic, cinematic. A mood with no folder of its own
borrows from its neighbours (calm <-> lofi, bright <-> upbeat, energetic <->
beat <-> cinematic). Loose files at the top level are used for any mood, last.

On the VM the library is synced from the bucket (`music/` next to `clean/`)
before each pass, so adding a track means uploading it there.

CHOICE
------
* Which track: rotated by the job id, so consecutive days and the long video
  and Shorts of one day do not all get the same track.
* Long cuts: tracks of the mood are joined with a crossfade until the bed is
  at least as long as the cut, rather than looping one track (a loop restarts
  audibly; a second song does not).

Nothing here can make a build silent: any failure returns None and the
caller composes the score as before.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

AUDIO_EXT = {".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg"}
NEIGHBOURS = {
    "lofi": ("calm",), "calm": ("lofi",),
    "bright": ("upbeat",), "upbeat": ("bright",),
    "energetic": ("beat", "cinematic"), "beat": ("energetic", "cinematic"),
    "cinematic": ("energetic", "beat"),
}
XFADE_S = 3.0
MAX_TRACKS = 4


def _config():
    from .pipeline_bridge import config_mod
    return config_mod


def _audio(d: Path) -> list[Path]:
    try:
        return sorted(p for p in d.iterdir()
                      if p.is_file() and p.suffix.lower() in AUDIO_EXT)
    except OSError:
        return []


def candidates(mood: str, root: Path | None = None) -> list[Path]:
    """Tracks for `mood`: its own folder, then its neighbours', then loose
    files. Empty when the library has nothing usable."""
    root = Path(root or _config().MUSIC_DIR)
    out: list[Path] = []
    for m in (mood, *NEIGHBOURS.get(mood, ())):
        if not out:
            out = _audio(root / m)
    return out or _audio(root)


def duration_of(path: Path) -> float:
    """Seconds, from ffprobe; 0.0 when it cannot be read."""
    try:
        r = subprocess.run(
            [str(_config().FFPROBE), "-v", "error", "-show_entries",
             "format=duration", "-of", "json", str(path)],
            capture_output=True, text=True, timeout=60)
        return float(json.loads(r.stdout)["format"]["duration"])
    except Exception:                                       # noqa: BLE001
        return 0.0


def _rotation(tracks: list[Path], job_id: str) -> list[Path]:
    """The tracks in an order that starts at a job-dependent place."""
    if not tracks:
        return []
    k = int(hashlib.sha1(job_id.encode()).hexdigest(), 16) % len(tracks)
    return tracks[k:] + tracks[:k]


def plan(mood: str, duration: float, job_id: str,
         root: Path | None = None, *, length=duration_of) -> list[Path]:
    """Which tracks to use, in order, to cover `duration` seconds."""
    order = [t for t in _rotation(candidates(mood, root), job_id)
             if length(t) > 0]
    chosen, covered = [], 0.0
    for t in order[:MAX_TRACKS]:
        chosen.append(t)
        covered += length(t) - (XFADE_S if len(chosen) > 1 else 0.0)
        if covered >= duration:
            break
    return chosen


def build(mood: str, duration: float, job_id: str, out: Path,
          root: Path | None = None, on_line=None) -> tuple[Path | None, dict]:
    """One audio file for the cut, from the library. (None, plan) when the
    library has nothing for it or ffmpeg fails."""
    emit = on_line or (lambda _l: None)
    tracks = plan(mood, duration, job_id, root)
    info = {"provider": "library", "mood": mood,
            "tracks": [t.name for t in tracks]}
    if not tracks:
        info["why"] = "the music library has no track for this mood"
        return None, info
    if len(tracks) == 1:
        emit(f"music from the library: {tracks[0].name} ({mood})")
        return tracks[0], info
    # join with crossfades: [0][1]acrossfade[a1];[a1][2]acrossfade[a2]...
    cmd = [str(_config().FFMPEG), "-y", "-v", "error"]
    for t in tracks:
        cmd += ["-i", str(t)]
    parts, last = [], "0:a"
    for i in range(1, len(tracks)):
        tag = f"a{i}"
        parts.append(f"[{last}][{i}:a]acrossfade=d={XFADE_S}:c1=tri:c2=tri"
                     f"[{tag}]")
        last = tag
    cmd += ["-filter_complex", ";".join(parts), "-map", f"[{last}]",
            "-ar", "48000", "-ac", "2", str(out)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    except Exception as exc:                                # noqa: BLE001
        info["why"] = f"joining the tracks failed ({type(exc).__name__})"
        return None, info
    if r.returncode != 0 or not out.is_file():
        info["why"] = f"joining the tracks failed: {r.stderr.strip()[:200]}"
        return None, info
    emit(f"music from the library: {' + '.join(t.name for t in tracks)} "
         f"({mood}, crossfaded)")
    return out, info


__all__ = ["build", "candidates", "plan", "NEIGHBOURS"]
