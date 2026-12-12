"""Licensed tracks from the music library, chosen by the Music agent's mood."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from agents.tools import music_library as ML

FFMPEG = shutil.which("ffmpeg")


def _tone(path: Path, seconds: float, freq: int = 440) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "lavfi", "-i",
                    f"sine=frequency={freq}:duration={seconds}",
                    "-ac", "2", str(path)], check=True)
    return path


def _lengths(table):
    return lambda p: table.get(p.name, 0.0)


def _touch(root: Path, rel: str) -> Path:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(b"x")
    return p


def test_a_mood_uses_its_own_folder_first(tmp_path):
    _touch(tmp_path, "bright/a.mp3")
    _touch(tmp_path, "upbeat/b.mp3")
    _touch(tmp_path, "loose.mp3")
    assert [p.name for p in ML.candidates("bright", tmp_path)] == ["a.mp3"]


def test_an_empty_mood_borrows_from_its_neighbour_then_loose_files(tmp_path):
    _touch(tmp_path, "upbeat/b.mp3")
    assert [p.name for p in ML.candidates("bright", tmp_path)] == ["b.mp3"]
    _touch(tmp_path, "loose.wav")
    assert [p.name for p in ML.candidates("calm", tmp_path)] == ["loose.wav"]


def test_an_empty_library_has_nothing(tmp_path):
    assert ML.candidates("bright", tmp_path) == []
    assert ML.candidates("bright", tmp_path / "missing") == []


def test_a_short_cut_gets_one_track(tmp_path):
    for n in ("a", "b", "c"):
        _touch(tmp_path, f"bright/{n}.mp3")
    got = ML.plan("bright", 26, "job", tmp_path,
                  length=_lengths({"a.mp3": 150, "b.mp3": 150, "c.mp3": 150}))
    assert len(got) == 1


def test_a_long_cut_joins_tracks_instead_of_looping_one(tmp_path):
    for n in ("a", "b", "c"):
        _touch(tmp_path, f"bright/{n}.mp3")
    got = ML.plan("bright", 283, "job", tmp_path,
                  length=_lengths({"a.mp3": 150, "b.mp3": 150, "c.mp3": 150}))
    assert len(got) == 2 and len({p.name for p in got}) == 2


def test_different_days_start_on_different_tracks(tmp_path):
    for n in "abcdefgh":
        _touch(tmp_path, f"lofi/{n}.mp3")
    firsts = {ML.plan("lofi", 20, f"p63-202607{d:02d}", tmp_path,
                      length=lambda p: 100)[0].name for d in range(1, 15)}
    assert len(firsts) > 1


def test_unreadable_tracks_are_skipped(tmp_path):
    _touch(tmp_path, "lofi/bad.mp3")
    assert ML.plan("lofi", 20, "j", tmp_path, length=lambda p: 0.0) == []


@pytest.mark.skipif(not FFMPEG, reason="ffmpeg not on PATH")
def test_build_crossfades_real_tracks_to_cover_the_cut(tmp_path, monkeypatch):
    lib = tmp_path / "lib"
    _tone(lib / "energetic" / "one.wav", 6, 440)
    _tone(lib / "energetic" / "two.wav", 6, 660)
    cfg = type("C", (), {"FFMPEG": FFMPEG,
                         "FFPROBE": shutil.which("ffprobe") or "ffprobe",
                         "MUSIC_DIR": lib})
    monkeypatch.setattr(ML, "_config", lambda: cfg)

    out, info = ML.build("energetic", 8.0, "job", tmp_path / "bed.wav")

    assert out == tmp_path / "bed.wav" and out.is_file()
    assert info["provider"] == "library" and len(info["tracks"]) == 2
    # 6 + 6 - 3s crossfade
    assert ML.duration_of(out) == pytest.approx(9.0, abs=0.3)


def test_build_with_no_track_says_why(tmp_path):
    out, info = ML.build("calm", 30, "j", tmp_path / "x.wav", root=tmp_path)
    assert out is None and "no track" in info["why"]
