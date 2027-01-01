"""Completed steps are numbered and end on a short hold; the slot length stays."""
import shutil
import subprocess

import pytest

from agents.tools.pipeline_bridge import build_video as bv

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not on PATH")


def _segs(caps, length=3.0, **extra):
    return [dict(index=i + 1, clip="a.mov", start=10.0 * i, end=10.0 * i + length,
                 orientation="horizontal", caption=c, **extra)
            for i, c in enumerate(caps)]


def test_middle_captions_are_numbered_and_paused(monkeypatch):
    monkeypatch.delenv("AT_STEP_NUMBERS", raising=False)
    monkeypatch.delenv("AT_MILESTONE_PAUSE", raising=False)
    segs = _segs(["What is this?", "Arms on", "", "Core joined", "Done"])
    assert bv.mark_milestones(segs) == 2
    assert [s["caption"] for s in segs] == [
        "What is this?", "01  Arms on", "", "02  Core joined", "Done"]
    assert [bool(s.get("pause")) for s in segs] == [False, True, False, True, False]
    assert [bool(s.get("step_label")) for s in segs] == [False, True, False, True, False]


def test_no_pause_on_short_or_sped_up_shots_and_switches_work(monkeypatch):
    segs = _segs(["hook", "Arms on", "reveal"], length=2.0)
    bv.mark_milestones(segs)
    assert not segs[1].get("pause")                       # slot too short
    segs = _segs(["hook", "Arms on", "reveal"], speed=2.0)
    bv.mark_milestones(segs)
    assert not segs[1].get("pause")                       # time-lapse keeps moving
    monkeypatch.setenv("AT_STEP_NUMBERS", "off")
    monkeypatch.setenv("AT_MILESTONE_PAUSE", "off")
    segs = _segs(["hook", "Arms on", "reveal"])
    bv.mark_milestones(segs)
    assert segs[1]["caption"] == "Arms on" and not segs[1].get("pause")


def test_an_existing_number_is_not_doubled():
    segs = _segs(["hook", "3 arms fitted", "reveal"])
    bv.mark_milestones(segs)
    assert segs[1]["caption"] == "3 arms fitted"


def test_pause_trims_the_footage_and_holds_the_last_frame():
    seg = dict(index=2, clip="a.mov", start=1.0, end=4.0, orientation="horizontal",
               caption="01  Arms on", pause=0.8, step_label=True)
    body, label, _ = bv.fit_filter(seg, (1920, 1080))
    assert "trim=start=1.000000:end=3.200000" in body
    assert "tpad=stop_mode=clone:stop_duration=0.80" in body
    assert "fontsize=58" in body and "60*max(0" in body


def test_the_hook_caption_keeps_its_plain_style():
    seg = dict(index=1, clip="a.mov", start=0.0, end=3.0, orientation="horizontal",
               caption="What is this?")
    body, _, _ = bv.fit_filter(seg, (1920, 1080))
    assert "fontsize=48" in body and "60*max(0" not in body and "24*max(0" in body


@needs_ffmpeg
def test_a_paused_part_keeps_its_length(tmp_path):
    src = tmp_path / "a.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc=d=6:s=640x360:r=30", "-pix_fmt", "yuv420p", str(src)],
                   check=True)
    seg = dict(index=2, clip="a.mp4", start=1.0, end=4.0, orientation="horizontal",
               caption="", pause=0.8)
    body, label, _ = bv.fit_filter(seg, (640, 360))
    out = tmp_path / "p.mp4"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(src), "-filter_complex",
                    body, "-map", label, "-an", str(out)], check=True)
    n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams",
                        "v:0", "-show_entries", "stream=nb_read_frames", "-of",
                        "csv=p=0", str(out)], capture_output=True, text=True).stdout
    assert abs(int(n.strip()) - 90) <= 1


def test_a_number_that_would_overflow_the_line_is_left_off():
    room = bv.caption_chars((1080, 1920), bv.STEP_SCALE)
    long_cap = "x" * (room - 2)
    segs = _segs(["hook", long_cap, "reveal"])
    bv.mark_milestones(segs, (1080, 1920))
    assert segs[1]["caption"] == long_cap and segs[1].get("pause")
    assert not segs[1].get("step_label"), "kept at the size the caption was written for"


def test_the_renderer_and_the_caption_agent_agree_on_the_budget():
    from agents.caption import _engine_caption, _max_chars
    for canvas in ((1920, 1080), (1080, 1920)):
        assert bv.caption_chars(canvas) == _max_chars(_engine_caption(), canvas)
