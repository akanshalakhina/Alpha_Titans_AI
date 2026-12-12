"""The Footage Analyst's timestamped report."""

from __future__ import annotations

import json

import pytest

from agents import footage_report as F


def test_report_lists_action_still_frozen_and_used_parts(tmp_path):
    series = [2.0] * 50 + [30.0] * 50 + [1.0] * 50     # 5 fps: still, busy, still
    m = {"clips": [{"name": "a.mov", "duration": 30.0, "orientation": "vertical",
                    "audio": None, "mean_ydif": 11.0, "freeze_share": 0.1,
                    "ydif": series, "sample_fps": 5.0,
                    "freeze_runs": [[25.0, 27.0]]}],
         "segments": [{"clip": "a.mov", "start": 11.0, "end": 15.0,
                       "caption": "Attach the wheel", "speed": None}],
         "unreadable": ["b.mov"], "dropped": {}}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    out = F.write_report("job-x", tmp_path)
    text = out.read_text(encoding="utf-8")
    r = json.loads((tmp_path / "footage_report.json").read_text())
    c = r["clips"][0]
    assert c["active"] and 9 <= c["active"][0][0] <= 11
    assert c["quiet"] and c["quiet"][0][0] == 0.0
    assert "`00:25.0-00:27.0`" in text                 # frozen stretch
    assert "| Cut |" in text and "Highlight" in text and "Build anticipation" in text
    assert "`00:11.0-00:15.0` Attach the wheel" in text
    assert "could not look" in text                    # honest about vision
    assert "b.mov" in text


def test_timestamps_are_minutes_and_seconds():
    assert F.ts(0) == "00:00.0"
    assert F.ts(332) == "05:32.0"


def test_the_build_start_is_marked():
    rows = F.recommendations({"active": [(12.0, 20.0)], "duration": 60.0})
    assert any("build begins" in r["finding"] and r["from"] == 12.0
               for r in rows)


def test_whole_frame_shift_is_measured_not_hand_motion():
    import numpy as np
    rng = np.random.default_rng(1)
    a = rng.random((36, 64)).astype(np.float32)
    panned = np.roll(a, 4, axis=1)                    # the camera slid 4 px
    hands = a.copy()
    hands[25:35, 50:62] = rng.random((10, 12))        # something moved in a corner
    dx, dy = F._shift(a, panned)
    assert abs(abs(dx) - 4) < 0.5 and abs(dy) < 0.5
    assert F._shift(a, hands) == (0.0, 0.0)


def test_a_panning_clip_reports_a_camera_move(tmp_path):
    import shutil
    import subprocess

    import pytest
    from agents.tools.pipeline_bridge import config_mod
    ff = str(config_mod.FFMPEG)
    if not shutil.which(ff) and not __import__("os").path.exists(ff):
        pytest.skip("ffmpeg not available")
    clip, still = tmp_path / "pan.mp4", tmp_path / "still.png"
    subprocess.run([ff, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "testsrc2=size=640x360", "-frames:v", "1", str(still)],
                   check=True)
    # a still scene: 4 s held, 4 s of the camera sliding sideways, held again
    subprocess.run([ff, "-v", "error", "-y", "-loop", "1", "-r", "25",
                    "-t", "12", "-i", str(still),
                    "-vf", "crop=320:360:'if(between(t,4,8),(t-4)*60,"
                    "if(gt(t,8),240,0))':0", "-pix_fmt", "yuv420p",
                    str(clip)], check=True)
    moves = F.camera_moves(clip)
    assert moves, "the slide was not seen"
    assert any(m["kind"] == "camera pans" and 3 <= m["from"] <= 5.5
               for m in moves), moves


def test_ten_bit_footage_is_measured_on_the_8bit_scale(tmp_path):
    # iPhone HEVC is 10-bit: signalstats reported YAVG 673 -> 706 on the VM
    # and every 4% change was called a light change. The same picture must
    # read the same at either bit depth.
    import subprocess
    from agents.tools.pipeline_bridge import config_mod
    from agents.tools import look_tools as LT
    ten = tmp_path / "ten.mp4"
    p = subprocess.run(
        [str(config_mod.FFMPEG), "-v", "error", "-y", "-f", "lavfi", "-i",
         "color=c=gray:s=320x180:r=10:d=2", "-c:v", "libx265",
         "-pix_fmt", "yuv420p10le", "-x265-params", "log-level=error",
         str(ten)], capture_output=True)
    if p.returncode != 0:
        pytest.skip("this ffmpeg cannot write 10-bit HEVC")
    m = LT.measure(ten, 0.0, 2.0)
    assert m and 100 <= m["y"] <= 160, m          # mid-grey on 0-255
    assert F.lighting(ten) == []                  # a steady picture
