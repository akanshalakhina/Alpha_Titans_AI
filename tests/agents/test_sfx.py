"""Sound effects: whooshes at joins, grounded brick clicks, one reveal hit."""

from __future__ import annotations

import shutil
import wave
from pathlib import Path
from types import SimpleNamespace as S

import numpy as np
import pytest

from agents.tools import sfx_tools as X

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not on PATH")


def seg(start, dur=4.0, caption="", clip="c.wav"):
    return S(clip_id=clip, start=start, end=start + dur, duration=dur,
             caption=caption)


def test_whoosh_at_each_join_and_reveal_on_the_last_shot():
    ev = X.plan([seg(0), seg(10), seg(20), seg(30)], 0.4, None)
    assert ev["total"] == pytest.approx(4 * 4 - 3 * 0.4)
    assert len(ev["whoosh"]) == 2            # the third join is the reveal
    assert ev["reveal"] == pytest.approx(3 * (4 - 0.4))
    assert all(abs(w - ev["reveal"]) > 0.6 for w in ev["whoosh"])


def test_no_click_without_audio_or_a_build_caption():
    ev = X.plan([seg(0, caption="a subtle glow"), seg(10, caption="the car")],
                0.4, Path("."))
    assert ev["click"] == []


def test_click_only_on_shots_whose_caption_says_a_piece_is_joined():
    ev = X.plan([seg(0, caption="Open the box"),
                 seg(10, caption="Attach the wheel"),
                 seg(20, caption="It drives")], 0.4, Path("."))
    assert len(ev["click"]) == 1 and ev["click_from"] == ["caption"]
    assert 3.6 < ev["click"][0] < 7.2        # inside the second shot


def write_clicks_wav(path: Path, times, total=3.0, sr=16000):
    x = np.random.default_rng(0).standard_normal(int(total * sr)) * 0.003
    for t in times:
        i = int(t * sr)
        x[i:i + 80] += np.hanning(80) * 0.8
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sr)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())


@needs_ffmpeg
def test_clicks_heard_in_the_footage_are_found(tmp_path):
    write_clicks_wav(tmp_path / "c.wav", [0.8, 2.1])
    found = X.transients(tmp_path / "c.wav", 0.0, 3.0, most=4)
    assert len(found) == 2
    assert found[0] == pytest.approx(0.8, abs=0.03)
    assert found[1] == pytest.approx(2.1, abs=0.03)


@needs_ffmpeg
def test_heard_clicks_win_over_captions(tmp_path):
    write_clicks_wav(tmp_path / "c.wav", [1.0])
    ev = X.plan([seg(0, 3.0, "attach it"), seg(0, 3.0)], 0.4, tmp_path)
    assert "audio" in ev["click_from"]


@needs_ffmpeg
def test_effects_are_mixed_into_the_score_at_its_length(tmp_path):
    score = X.write_wav(tmp_path / "score.wav", np.zeros(int(5 * X.SR)))
    ev = {"total": 5.0, "whoosh": [1.0], "click": [2.0],
          "click_from": ["caption"], "reveal": 3.0}
    out, info = X.apply(score, [seg(0, 2.7), seg(5, 2.7)], 0.4, None)
    assert info["sfx"] == "mixed" and out != score
    with wave.open(str(out)) as w:
        assert w.getnframes() / w.getframerate() == pytest.approx(5.0, abs=0.05)
        pcm = np.frombuffer(w.readframes(w.getnframes()), "<i2")
    assert np.abs(pcm).max() > 1000          # something is audible now
    mixed = X.mix(score, ev, tmp_path / "m.wav")
    assert mixed is not None and mixed.exists()


def test_off_switch_keeps_the_score(tmp_path, monkeypatch):
    monkeypatch.setenv("AT_SFX", "off")
    score = tmp_path / "score.wav"
    score.write_bytes(b"x")
    out, info = X.apply(score, [seg(0), seg(5)], 0.4, None)
    assert out == score and info == {"sfx": "off"}


def test_a_failing_mix_keeps_the_score(tmp_path, monkeypatch):
    score = tmp_path / "score.wav"
    score.write_bytes(b"not audio")
    monkeypatch.setattr(X, "mix", lambda *a, **k: None)
    out, info = X.apply(score, [seg(0), seg(5)], 0.4, None)
    assert out == score and info["sfx"] == "none"


def test_an_opening_title_gets_a_mechanical_clank():
    import numpy as np
    from types import SimpleNamespace as N
    from agents.tools import sfx_tools as X
    segs = [N(clip_id="a", start=0, end=3, duration=3.0, caption=""),
            N(clip_id="a", start=3, end=6, duration=3.0, caption="")]
    ev = X.plan(segs, 0.4, None, title_at=0.25)
    assert ev["title"] == 0.25
    assert all(abs(w - 0.25) > 0.5 for w in ev["whoosh"])
    assert X.plan(segs, 0.4, None)["title"] is None
    buf = X.render(ev)
    i = int(0.25 * X.SR)
    assert np.abs(buf[i:i + 2000]).max() > 0.3
    assert np.abs(X.mech()).max() <= 0.71
