"""The Video Editor's finish: measured grade and long-video time-lapses."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from agents.tools import look_tools as L

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not on PATH")


def seg(i, start, end, clip="a.mov"):
    return {"index": i, "clip": clip, "start": start, "end": end,
            "duration": end - start}


def test_dark_flat_shot_is_lifted_bright_colourful_one_is_not():
    f, why = L.grade({"y": 60.0, "sat": 15.0})
    assert why["lift"] > 0.05 and why["saturation"] == 1.25
    assert f.startswith("eq=brightness=")
    _, why2 = L.grade({"y": 150.0, "sat": 80.0})
    assert why2["lift"] == 0.0 and why2["saturation"] == 1.05


def test_lift_is_capped():
    _, why = L.grade({"y": 0.0, "sat": 0.0})
    assert why["lift"] == L.MAX_LIFT


def test_timelapse_only_middle_shots_and_keeps_out_of_others_footage():
    segs = [seg(1, 0, 4), seg(2, 10, 14), seg(3, 20, 24), seg(4, 30, 34),
            seg(5, 60, 64)]
    tl = L.timelapse(segs, {"a.mov": 100.0})
    assert 1 not in tl and 5 not in tl              # hook and reveal
    end, factor = tl[2]
    assert end == 18.0 and factor == 2.0             # stops before shot 3
    end4, f4 = tl[4]
    assert f4 == 3.0 and end4 == 42.0


def test_no_timelapse_when_there_is_no_room_or_the_shot_is_short():
    segs = [seg(1, 0, 4), seg(2, 10, 14), seg(3, 14.5, 18)]
    assert L.timelapse(segs, {"a.mov": 100.0}) == {}
    segs = [seg(1, 0, 4), seg(2, 10, 12), seg(3, 30, 34)]
    assert L.timelapse(segs, {"a.mov": 100.0}) == {}


def test_finish_keeps_slot_lengths_and_skips_shorts(monkeypatch):
    monkeypatch.setenv("AT_LOOK", "off")
    monkeypatch.setenv("AT_GLIMPSE", "off")
    m = {"src": "", "clips": [{"name": "a.mov", "duration": 100.0}],
         "segments": [seg(1, 0, 4), seg(2, 10, 14), seg(3, 40, 44)]}
    short = {**m, "segments": [dict(s) for s in m["segments"]]}
    assert L.finish(short, long_form=False)["timelapse"] == []
    rep = L.finish(m, long_form=True)
    s2 = m["segments"][1]
    assert rep["timelapse"] and s2["speed"] == 3.0
    assert (s2["end"] - s2["start"]) / s2["speed"] == pytest.approx(4.0)
    assert s2["duration"] == 4.0


def test_switches_turn_it_off(monkeypatch):
    monkeypatch.setenv("AT_LOOK", "off")
    monkeypatch.setenv("AT_TIMELAPSE", "off")
    monkeypatch.setenv("AT_ZOOM", "off")
    monkeypatch.setenv("AT_GLIMPSE", "off")
    m = {"src": ".", "clips": [{"name": "a.mov", "duration": 100.0}],
         "segments": [seg(1, 0, 4), seg(2, 10, 14), seg(3, 40, 44)]}
    assert L.finish(m, long_form=True) == {"look": [], "timelapse": []}
    assert all("look" not in s and "speed" not in s for s in m["segments"])


@needs_ffmpeg
def test_measure_reads_brightness(tmp_path):
    clip = tmp_path / "grey.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "lavfi", "-i",
                    "color=c=0x404040:s=320x240:d=2", "-pix_fmt", "yuv420p",
                    str(clip)], check=True)
    m = L.measure(clip, 0.0, 2.0)
    assert m is not None and 50 < m["y"] < 80


@needs_ffmpeg
def test_build_video_applies_the_look_to_that_shot_only():
    from agents.tools.pipeline_bridge import build_video as bv
    base = {"start": 0.0, "end": 2.0, "orientation": "horizontal",
            "caption": ""}
    plain, _, _ = bv.fit_filter(base, (1920, 1080))
    graded, _, _ = bv.fit_filter({**base, "look": "eq=saturation=1.2"},
                                 (1920, 1080))
    assert "eq=saturation=1.2" not in plain
    assert "eq=saturation=1.2" in graded


def test_steady_assembly_is_sped_up_first_and_neighbours_are_not():
    segs = [seg(1, 0, 4), seg(2, 10, 14), seg(3, 30, 34), seg(4, 50, 54),
            seg(5, 70, 74), seg(6, 90, 94)]
    tl = L.timelapse(segs, {"a.mov": 100.0}, {"a.mov": [(48.0, 80.0)]})
    assert 4 in tl                       # inside the steady stretch
    assert 3 not in tl and 5 not in tl   # its neighbours are left at speed


def _total(segs, x):
    return sum((s["end"] - s["start"]) / (s.get("speed") or 1)
               for s in segs) - x * (len(segs) - 1)


def test_the_opening_is_a_glimpse_of_the_finished_build(monkeypatch):
    for k in ("AT_LOOK", "AT_TIMELAPSE", "AT_ZOOM"):
        monkeypatch.setenv(k, "off")
    x = L._xfade()
    segs = [seg(1, 0, 6), seg(2, 10, 14), seg(3, 40, 46, clip="b.mov")]
    before = _total(segs, x)
    m = {"src": "", "clips": [], "segments": segs}
    rep = L.finish(m, long_form=True)
    g = m["segments"][0]
    assert rep["glimpse"]["from_shot"] == 3
    assert g["index"] == L.GLIMPSE_INDEX and g["clip"] == "b.mov"
    assert (g["start"], g["end"]) == (44.0, 46.0)     # the reveal's last 2 s
    assert g["caption"] == L.GLIMPSE_CAPTION
    # the video stays exactly as long as planned (the critic checks 0.5 s)
    assert _total(m["segments"], x) == pytest.approx(before)
    # and every later cut stays where the music expects it
    assert m["segments"][2]["start"] == 10


def test_no_glimpse_for_shorts_short_openings_or_when_switched_off(
        monkeypatch):
    for k in ("AT_LOOK", "AT_TIMELAPSE", "AT_ZOOM"):
        monkeypatch.setenv(k, "off")
    def mk():
        return {"src": "", "clips": [], "segments": [
            seg(1, 0, 6), seg(2, 10, 14), seg(3, 40, 46)]}
    m = mk()
    assert "glimpse" not in L.finish(m, long_form=False)
    assert len(m["segments"]) == 3
    m = {"src": "", "clips": [], "segments": [
        seg(1, 0, 3), seg(2, 10, 14), seg(3, 40, 46)]}   # opening too short
    assert "glimpse" not in L.finish(m, long_form=True)
    monkeypatch.setenv("AT_GLIMPSE", "off")
    m = mk()
    assert "glimpse" not in L.finish(m, long_form=True)


def test_the_glimpse_is_the_calmest_part_of_the_reveal():
    # 2 samples/s; busy hands except a still stretch at 41-43 s
    ydif = [30.0] * 200
    for i in range(82, 86):
        ydif[i] = 1.0
    clips = [{"name": "b.mov", "ydif": ydif, "sample_fps": 2.0}]
    segs = [seg(1, 0, 6), seg(2, 10, 14), seg(3, 40, 46, clip="b.mov")]
    g = L.glimpse(segs, clips)
    assert (segs[0]["start"], segs[0]["end"]) == (41.0, 43.0)
    assert g["at"] == [41.0, 43.0]


def test_the_glimpse_comes_from_the_shot_the_editor_called_the_reveal():
    segs = [seg(1, 0, 6), seg(2, 10, 14, clip="r.mov"), seg(3, 40, 46)]
    segs[1]["reason"] = "Closing reveal: full robot in action"
    g = L.glimpse(segs)
    assert g["from_shot"] == 2 and segs[0]["clip"] == "r.mov"



def test_a_looked_at_story_shot_is_never_stretched_into_unchecked_footage():
    segs = [{"index": i, "clip": "a.mov", "start": 10.0 * i, "end": 10.0 * i + 6.0}
            for i in range(1, 6)]
    free = L.timelapse(segs, {"a.mov": 100.0})
    assert free, "an unchecked middle shot may still be sped up"
    for s in segs:
        s["checked"] = True
    assert L.timelapse(segs, {"a.mov": 100.0}) == {}
