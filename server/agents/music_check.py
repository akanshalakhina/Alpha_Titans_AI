"""The editor's music check: the same cut under different scores, compared.

An editor does not take the first track: they lay a few under the cut and
pick the one that sits best. This does that for a finished video. For each
candidate mood it composes a score with the same engine the pipeline uses,
lays the same sound effects over it, puts it under the picture at the
channel's loudness, and MEASURES how well it fits:

* cut sync   - share of the cuts that land within 0.06s of a beat
* energy fit - whether the music is louder where the picture is busier
               (correlation of the music's level and the shot's motion)
* loudness   - integrated LUFS after levelling (target -16)

The variants are written to `music_check/` for a person to listen to, with a
table and the measured pick. The agent's own choice is in the table too, so
a disagreement is visible. Listening is still the final word; the numbers
say where to start.
"""

from __future__ import annotations

import json
import os
import math
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

MOODS = (("calm", "slow"), ("lofi", "moderate"), ("bright", "moderate"),
         ("energetic", "driving"), ("cinematic", "moderate"))
SYNC_WINDOW = 0.06     # a hit further than this from the cut sounds late


def _ff():
    from .tools.pipeline_bridge import config_mod
    return str(config_mod.FFMPEG)


def _shape(m: dict) -> tuple[float, list[float], list[dict]]:
    segs = m.get("segments") or []
    xf = 0.4
    durs = [float(s.get("duration") or (s["end"] - s["start"])) for s in segs]
    marks, t = [], 0.0
    for d in durs[:-1]:
        t += d - xf
        marks.append(round(t, 3))
    total = sum(durs) - max(0, len(durs) - 1) * xf
    return max(0.1, total), marks, segs


def _motion_per_shot(m: dict, segs: list[dict]) -> list[float]:
    clips = {c["name"]: c for c in m.get("clips") or []}
    out = []
    for s in segs:
        c = clips.get(s["clip"]) or {}
        ys, fps = c.get("ydif") or [], float(c.get("sample_fps") or 0)
        if not ys or fps <= 0:
            out.append(0.0)
            continue
        a, b = int(s["start"] * fps), max(int(s["end"] * fps), int(s["start"] * fps) + 1)
        part = ys[a:b] or [0.0]
        out.append(sum(part) / len(part))
    return out


def _levels(wav: Path, total: float, marks: list[float]) -> list[float]:
    """RMS of the music in each shot's span."""
    import wave

    import numpy as np
    with wave.open(str(wav)) as w:
        sr = w.getframerate()
        x = np.frombuffer(w.readframes(w.getnframes()), "<i2").astype(float)
        x = x.reshape(-1, w.getnchannels()).mean(axis=1) / 32768
    edges = [0.0] + marks + [total]
    out = []
    for a, b in zip(edges, edges[1:]):
        seg = x[int(a * sr):max(int(b * sr), int(a * sr) + 1)]
        out.append(float(np.sqrt((seg ** 2).mean())) if len(seg) else 0.0)
    return out


def _corr(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 3:
        return 0.0
    a, b = a[:n], b[:n]
    ma, mb = sum(a) / n, sum(b) / n
    va = sum((x - ma) ** 2 for x in a)
    vb = sum((y - mb) ** 2 for y in b)
    if va == 0 or vb == 0:
        return 0.0
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / math.sqrt(va * vb)


def _sync(bpm: float, marks: list[float]) -> float:
    if not marks or not bpm:
        return 0.0
    beat = 60.0 / bpm
    hit = sum(1 for t in marks
              if min(t % beat, beat - t % beat) <= SYNC_WINDOW)
    return hit / len(marks)


def _lufs(path: Path) -> float | None:
    p = subprocess.run([_ff(), "-nostdin", "-v", "info", "-i", str(path),
                        "-af", "ebur128", "-f", "null", "-"],
                       capture_output=True, text=True, errors="replace")
    m = re.findall(r"I:\s*(-?[\d.]+)\s*LUFS", p.stderr.split("Summary:")[-1])
    return float(m[0]) if m else None


def check(build_dir, job_id: str = "", moods=MOODS, *, render: bool = True) -> dict:
    from . import artifacts as A
    from .tools import score_tools as ST
    from .tools import sfx_tools as SFX
    build = Path(build_dir)
    m = json.loads((build / "manifest.json").read_text(encoding="utf-8"))
    total, marks, segs = _shape(m)
    motion = _motion_per_shot(m, segs)
    video = next((p for p in sorted(build.glob("ALPHA_TITANS_*.mp4"))
                  if "_branded" not in p.name), None)
    out_dir = build / "music_check"
    out_dir.mkdir(exist_ok=True)
    agent = None
    try:
        from .store import shared_store
        art = shared_store(outputs=build.parent).get(job_id or build.name,
                                                     "Music", A.Music)
        if art is not None:
            agent = f"{art.payload.mood} ({art.payload.tempo_feel})"
    except Exception:                                       # noqa: BLE001
        pass
    rows = []
    src = Path(m.get("src") or "")
    seg_ns = [SimpleNamespace(clip_id=s["clip"], start=s["start"], end=s["end"],
                              duration=float(s.get("duration") or 0),
                              caption=s.get("caption") or "") for s in segs]
    def _one(mood, tempo):
        music = A.Music(mood=mood, tempo_feel=tempo, insufficient_signal=False,
                        sonic_direction=f"editor's check: {mood}")
        wav, plan = ST.compose(music, job_id or build.name,
                               out_dir / f"{mood}.wav", total, marks)
        if wav is None:
            return {"mood": mood, "error": plan.get("error")}
        mixed, _ = SFX.apply(wav, seg_ns, 0.4,
                             src if src.is_dir() else None)
        lv = _levels(Path(wav), total, marks)
        row = {"mood": mood, "tempo": tempo, "bpm": plan.get("bpm"),
               "cut_sync": round(_sync(plan.get("bpm") or 0, marks), 2),
               "energy_fit": round(_corr(lv, motion), 2),
               "beat_error_s": plan.get("beat_error_s")}
        if render and video is not None:
            mp4 = out_dir / f"{video.stem}_{mood}.mp4"
            subprocess.run(
                [_ff(), "-nostdin", "-v", "error", "-y", "-i", str(video),
                 "-i", str(mixed), "-map", "0:v:0", "-map", "1:a:0",
                 "-af", "loudnorm=I=-16:TP=-1.5:LRA=11", "-c:v", "copy",
                 "-c:a", "aac", "-b:a", "192k", "-shortest", str(mp4)],
                capture_output=True, timeout=600)
            row["file"] = mp4.name
            row["lufs"] = _lufs(mp4) if mp4.exists() else None
        row["score"] = round(0.6 * row["cut_sync"]
                             + 0.4 * max(0.0, row["energy_fit"]), 3)
        return row

    # the five moods are independent: compose and mix them side by side
    from concurrent.futures import ThreadPoolExecutor
    jobs = max(1, min(len(moods), int(os.environ.get("AT_MUSIC_CHECK_JOBS")
                                      or 3)))
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(lambda mt: _one(*mt), moods))
    good = [r for r in rows if "score" in r]
    pick = max(good, key=lambda r: r["score"])["mood"] if good else None
    rep = {"build": build.name, "agent_choice": agent, "measured_pick": pick,
           "cuts": len(marks), "seconds": round(total, 1), "variants": rows}
    (out_dir / "music_check.json").write_text(json.dumps(rep, indent=2),
                                              encoding="utf-8")
    L = [f"# Music check: {build.name}", "",
         f"{len(marks)} cuts over {total:.0f}s. The agent chose "
         f"**{agent or 'unknown'}**; measured best fit: **{pick}**. "
         "Listen before deciding.", "",
         "| Mood | Tempo | BPM | Cut sync | Energy fit | LUFS | Score | File |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "score" not in r:
            L.append(f"| {r['mood']} | - | - | - | - | - | failed | |")
            continue
        L.append(f"| {r['mood']} | {r['tempo']} | {r['bpm']} | "
                 f"{r['cut_sync']:.0%} | {r['energy_fit']:+.2f} | "
                 f"{r.get('lufs')} | {r['score']} | {r.get('file', '')} |")
    (out_dir / "music_check.md").write_text("\n".join(L) + "\n",
                                            encoding="utf-8")
    return rep
