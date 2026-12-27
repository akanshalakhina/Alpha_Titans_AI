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



def test_the_glimpse_carries_the_hook_line(monkeypatch):
    for k in ("AT_LOOK", "AT_TIMELAPSE", "AT_ZOOM"):
        monkeypatch.setenv(k, "off")
    m = {"src": "", "clips": [], "hook_text": "Watch this crane come alive",
         "segments": [seg(1, 0, 6), seg(2, 10, 14), seg(3, 40, 46)]}
    rep = L.finish(m, long_form=True)
    assert m["segments"][0]["index"] == L.GLIMPSE_INDEX
    assert m["segments"][0]["caption"] == "Watch this crane come alive"
    assert not m["segments"][1].get("caption"), "said once, on the glimpse"
    assert rep["hook_text"] == "Watch this crane come alive"


def test_without_a_glimpse_the_first_shot_carries_the_hook_line(monkeypatch):
    for k in ("AT_LOOK", "AT_TIMELAPSE", "AT_ZOOM"):
        monkeypatch.setenv(k, "off")
    m = {"src": "", "clips": [], "hook_text": "Watch this crane come alive",
         "segments": [seg(1, 0, 6), seg(2, 10, 14)]}
    L.finish(m, long_form=True)                 # too few shots for a glimpse
    assert m["segments"][0]["caption"] == "Watch this crane come alive"
    # a shot that already has its own caption keeps it
    first = dict(seg(1, 0, 6), caption="Batteries in")
    m = {"src": "", "clips": [], "hook_text": "Watch this crane come alive",
         "segments": [first, seg(2, 10, 14)]}
    L.finish(m, long_form=False)
    assert m["segments"][0]["caption"] == "Batteries in"


def test_directed_zoom_tracks_the_part_not_the_hands():
    from agents.tools.shot_check import detail_framing
    display = (1920, 1080)
    row = {"part": "battery", "clear": True, "when": "early", "detail": [60, 20, 75, 42]}
    move, crop = detail_framing(row, display, display, None)
    assert move.part == "battery" and 1.1 < move.zoom <= 1.5
    assert move.centres[1] == (0.675, 0.31) and move.peak == 0.25
    assert crop is None
    for changes in ({"part": "hand"}, {"detail": [5, 7, 101, 30]},
                    {"clear": False}, {"detail": None}, {"detail": [0, 0, 98, 100]}):
        assert detail_framing({**row, **changes}, display, display, None)[0] is None


def test_camera_tracks_a_pan_across_the_short():
    from agents.tools.shot_check import detail_framing
    boxes = [[55, 10, 64, 55], [28, 8, 39, 55], [5, 10, 19, 50]]
    row = {"part": "propeller", "clear": True, "detail": boxes}
    move, crop = detail_framing(row, (1920, 1080), (1080, 1920), None)
    assert move.pan[0] > move.pan[1] > move.pan[2]
    for x, (left, _, right, _) in zip(move.pan, boxes):
        start = (1920 - crop[0]) * x
        assert start <= left * 19.2 and start + crop[0] >= right * 19.2


@needs_ffmpeg
def test_render_real_tracked_closeup(tmp_path):
    from agents.tools.shot_check import detail_framing
    row = {"part": "gear", "clear": True,
           "detail": [[55, 10, 64, 55], [28, 8, 39, 55], [5, 10, 19, 50]]}
    move, crop = detail_framing(row, (640, 360), (360, 640), None)
    chain = L.pan_filter(move.pan, crop, 30) + "," + L.focus_filter(move, 30)
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "testsrc2=s=640x360:r=30:d=1", "-vf", chain, "-an", "-f", "null", "-"
    ], capture_output=True, timeout=30)
    assert result.returncode == 0, result.stderr


def test_detail_move_changes_cache_identity_and_skips_centre_zoom(monkeypatch):
    from agents.artifacts import Segment
    from agents.tools.shot_check import detail_framing
    for key in ("AT_LOOK", "AT_TIMELAPSE", "AT_GLIMPSE"):
        monkeypatch.setenv(key, "off")
    layout = (1920, 1080)
    move, _ = detail_framing({"part": "hub", "clear": True, "detail": [10, 20, 40, 55]},
                             layout, layout, None)
    first = Segment(index=1, clip_id="a.mov", start=0, end=3, duration=3,
                    orientation="horizontal")
    second = first.model_copy(update={"detail_move": move})
    assert first.cache_key() != second.cache_key()
    manifest = {"segments": [seg(1, 0, 3), dict(seg(2, 3, 6), detail_move=move.model_dump())]}
    report = L.finish(manifest, long_form=False)
    assert report["closeups"][0]["part"] == "hub"
    assert "zoom" not in manifest["segments"][1]
    assert "perspective=" in manifest["segments"][1]["look"]


def test_full_model_limits_the_detail_zoom():
    from agents.artifacts import DetailMove
    candidate = DetailMove(part="propeller", centres=((0.95, 0.3),) * 3, zoom=1.5)
    frame = (1920, 1080)
    guarded, crop = L.guard_framing(frame, frame, [9, 16, 83, 88], candidate, None)
    assert crop is None and guarded is not None
    assert guarded.zoom < candidate.zoom
    left, top, right, bottom = guarded.guard
    assert left <= 0.03 and right >= 0.89 and bottom >= 0.94
    assert 1 / guarded.zoom >= max(right - left, bottom - top)
    for bad in (None, [0, 5, 100, 90], [8, 80, 20, 0], [20, 10, 105, 90]):
        assert L.guard_framing(frame, frame, bad, candidate, None) == (None, None)


def test_vertical_framing_widens_when_a_tail_or_wheel_would_be_lost():
    source = (1920, 1080)
    canvas = (1080, 1920)
    zoom, crop = L.guard_framing(source, canvas, [8, 5, 92, 85], None,
                                 (760, 1080, 600, 0))
    assert zoom is None
    width, height, left, top = crop
    assert left <= 0.015 * source[0] and left + width >= 0.985 * source[0]
    assert top == 0 and height == 1080


@needs_ffmpeg
def test_guarded_camera_filter_renders_edge_detail():
    from agents.artifacts import DetailMove
    candidate = DetailMove(part="wheel", centres=((0.96, 0.72),) * 3, zoom=1.5)
    move, _ = L.guard_framing((640, 360), (640, 360), [16, 10, 91, 89], candidate, None)
    cmd = ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=640x360:r=30:d=1",
           "-vf", L.focus_filter(move, 30), "-f", "null", "-"]
    subprocess.run(cmd, timeout=30, check=True, capture_output=True)


def test_checked_shots_speed_up_only_inside_steady_assembly_and_gently():
    segs = [seg(1, 0, 4), seg(2, 10, 14), seg(3, 40, 44), seg(4, 70, 74),
            seg(5, 90, 94)]
    for s in segs:
        s["checked"] = True
    assert L.timelapse(segs, {"a.mov": 200.0}) == {}          # no steady stretch
    steady = {"a.mov": [(5.0, 30.0), (60.0, 80.0)]}
    tl = L.timelapse(segs, {"a.mov": 200.0}, steady)
    assert tl and all(f <= L.CHECKED_MAX_FACTOR for _, f in tl.values())
    assert 3 not in tl                                         # not in a stretch
    segs[1]["crop"] = [1600, 900, 100, 100]
    tl = L.timelapse(segs, {"a.mov": 200.0}, steady)
    assert tl[2][1] <= L.CROPPED_MAX_FACTOR


def test_a_long_cut_gets_more_than_three_sped_up_shots():
    segs = [seg(i, i * 20, i * 20 + 4) for i in range(1, 22)]
    tl = L.timelapse(segs, {"a.mov": 1000.0})
    assert len(tl) == 5
    picked = sorted(tl)
    assert all(b - a > 1 for a, b in zip(picked, picked[1:]))  # never neighbours


def test_the_checked_reveal_still_gets_its_push_in(monkeypatch):
    monkeypatch.setenv("AT_LOOK", "off")
    monkeypatch.setenv("AT_GLIMPSE", "off")
    segs = [seg(1, 0, 4), seg(2, 10, 14), seg(3, 40, 44)]
    for s in segs:
        s["checked"] = True
    m = {"src": "", "clips": [{"name": "a.mov", "duration": 100.0}], "segments": segs}
    L.finish(m, long_form=True)
    assert segs[-1].get("zoom") == "push"
    assert segs[1].get("zoom") is None
