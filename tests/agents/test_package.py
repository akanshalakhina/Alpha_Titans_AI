"""Package (long + Shorts), growth pack and branding - the parts that run
around the agents, not inside them."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from agents import branding, growth
from agents import package as P

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None,
                                  reason="ffmpeg not on PATH")


def _clip(path: Path, seconds: float, size="320x180", audio=True) -> Path:
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "lavfi", "-i",
           f"testsrc2=s={size}:r=30:d={seconds}"]
    if audio:
        cmd += ["-f", "lavfi", "-i",
                f"sine=f=440:sample_rate=48000:d={seconds}", "-ac", "2"]
    cmd += ["-c:v", "libx264", "-g", "15", "-pix_fmt", "yuv420p"]
    if audio:
        cmd += ["-c:a", "aac", "-shortest"]
    subprocess.run(cmd + [str(path)], check=True)
    return path


# ------------------------------------------------------------- windows

def test_windows_split_the_day_evenly_across_clips():
    clips = [(Path("a.mov"), 60.0), (Path("b.mov"), 30.0),
             (Path("c.mov"), 30.0)]
    w = P.plan_windows(clips, 3)
    assert len(w) == 3
    assert [(p.clip, p.start, p.end) for p in w[0]] == [("a.mov", 0, 40)]
    assert [(p.clip, p.start, p.end) for p in w[1]] == [("a.mov", 40, 60),
                                                         ("b.mov", 0, 20)]
    assert [(p.clip, p.start, p.end) for p in w[2]] == [("b.mov", 20, 30),
                                                         ("c.mov", 0, 30)]
    # every second of the day is used exactly once
    assert sum(p.end - p.start for win in w for p in win) == 120


def test_too_little_footage_makes_fewer_shorts():
    assert len(P.plan_windows([(Path("a.mov"), 50.0)], 3)) == 2
    assert P.plan_windows([(Path("a.mov"), 10.0)], 3) == []


def test_slivers_at_a_seam_are_dropped():
    w = P.plan_windows([(Path("a.mov"), 40.2), (Path("b.mov"), 39.8)], 2)
    assert [p.clip for p in w[0]] == ["a.mov"]


@needs_ffmpeg
def test_a_window_is_cut_without_reencoding(tmp_path):
    src = _clip(tmp_path / "IMG_1.mp4", 6)
    made = P.cut_window([P.Piece(str(src), 2.0, 5.0)], tmp_path / "up")
    assert [m.name for m in made] == ["01_IMG_1.mp4"]
    assert 2.5 <= P._duration(made[0]) <= 4.0      # keyframe-snapped


def test_replanning_replaces_changed_ranges_but_retries_reuse_them(tmp_path, monkeypatch):
    src = tmp_path / "same.mov"
    src.write_bytes(b"original")
    dest = tmp_path / "short"
    copied = []

    def copy_piece(piece, out):
        copied.append(piece.start)
        out.write_text(str(piece.start))

    monkeypatch.setattr(P, "_copy_piece", copy_piece)
    monkeypatch.setattr(P, "_duration", lambda path: 10.0)
    first = [P.Piece(str(src), 1, 11), P.Piece(str(src), 20, 30)]
    new = [P.Piece(str(src), 50, 60)]
    P.cut_window(first, dest)
    P.cut_window(first, dest)
    assert copied == [1, 20]
    got = P.cut_window(new, dest)
    assert copied == [1, 20, 50]
    assert list(dest.glob("*.mov")) == got
    assert got[0].read_text() == "50"
    assert src.read_bytes() == b"original"
    assert {p.read_text() for p in tmp_path.glob(".short.previous-cuts/*.mov")} == {"1", "20"}

    def fail(piece, out):
        raise RuntimeError("short read")

    monkeypatch.setattr(P, "_copy_piece", fail)
    with pytest.raises(RuntimeError, match="short read"):
        P.cut_window(first, dest)
    assert P.cut_window(new, dest) == got
    assert got[0].read_text() == "50"


# ------------------------------------------------------------- growth

def _material(**over):
    m = {"title": {"text": "Building a LEGO Technic Gearbox",
                   "grounded_terms": ["lego<-domain", "technic<-vision",
                                      "gearbox<-story", "building<-story"],
                   "alternatives": ["LEGO Gearbox Build"]},
         "strategy": {"insufficient_signal": False,
                      "central_topic": "A gearbox that shifts three speeds",
                      "key_points": [{"point": "Shows the shift", "support":
                                      "vision"},
                                     {"point": "Fastest build ever",
                                      "support": "vision"},
                                     {"point": "Guess", "support": "none"}]},
         "story": {"insufficient_signal": False,
                   "logline": "A gearbox comes together piece by piece",
                   "payoff": "Unknown"}}
    m.update(over)
    return m


def test_growth_uses_only_what_the_agents_saw(monkeypatch, tmp_path):
    monkeypatch.setattr(growth, "_material", lambda j, b: _material())
    pack = growth.build_pack("j", tmp_path, vertical=True, domain="LEGO")
    d = pack["description"]
    assert "A gearbox comes together piece by piece." in d
    assert "A gearbox that shifts three speeds." in d
    assert "Shows the shift." in d
    assert "Fastest" not in d, "hype is filtered"
    assert "Guess" not in d, "an unsupported point is left out"
    assert "Unknown" not in d, "placeholders are left out"
    assert pack["hashtags"][0] == "#Shorts"
    assert "#Mechanism" in pack["hashtags"]
    assert not any("LEGO" in h for h in pack["hashtags"]), "no brand names"
    assert "#Mechanism" in pack["hashtags"]          # from "gearbox"
    assert "#LEGORobotics" not in pack["hashtags"], "nothing says robot"
    assert len(pack["hashtags"]) <= growth.HASHTAGS_MAX
    assert sum(len(t) + 1 for t in pack["tags"]) <= growth.TAGS_MAX_CHARS


def test_growth_says_what_it_left_out_when_the_agents_were_blind(
        monkeypatch, tmp_path):
    blind = _material(strategy={"insufficient_signal": True,
                                "central_topic": "A guess"},
                      story={"insufficient_signal": True,
                             "logline": "Unknown"})
    blind["title"]["grounded_terms"] = ["lego<-domain", "gearbox<-story"]
    monkeypatch.setattr(growth, "_material", lambda j, b: blind)
    pack = growth.build_pack("j", tmp_path, vertical=False, domain="LEGO")
    assert "A guess" not in pack["description"]
    assert pack["grounded"] is False and len(pack["left_out"]) == 2
    assert "gearbox" not in pack["tags"], "grounded only in blind material"
    assert "#Shorts" not in pack["hashtags"]
    assert growth.QUESTION in pack["description"]


def test_growth_sheet_is_replaced_not_stacked(monkeypatch, tmp_path):
    monkeypatch.setattr(growth, "_material", lambda j, b: _material())
    (tmp_path / "youtube.txt").write_text("YOUTUBE UPLOAD SHEET\n\nTitle\n"
                                          "  X\n", encoding="utf-8")
    pack = growth.build_pack("j", tmp_path, vertical=True)
    growth.write_pack(tmp_path, pack)
    growth.write_pack(tmp_path, pack)
    sheet = (tmp_path / "youtube.txt").read_text(encoding="utf-8")
    assert sheet.count(growth.SECTION) == 1 and sheet.startswith("YOUTUBE")
    assert json.loads((tmp_path / "growth.json").read_text())["job_id"] == "j"


# ------------------------------------------------------------- branding

def test_branding_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("AT_BRANDING", "off")
    assert not branding.enabled()
    monkeypatch.setenv("AT_BRANDING", "on")
    assert branding.enabled()


@needs_ffmpeg
@pytest.mark.skipif(branding.font() is None, reason="no font for drawtext")
@pytest.mark.parametrize("vertical,size,extra,cold", [
    (False, "320x180", branding.OUTRO_LONG_S, "on"),
    (False, "320x180", branding.INTRO_S + branding.OUTRO_LONG_S, "off"),
    (True, "180x320", branding.OUTRO_SHORT_S, "on")])
def test_branded_copy_adds_the_cards_and_keeps_the_original(
        tmp_path, monkeypatch, vertical, size, extra, cold):
    """A long video opens cold on its own footage (the channel name comes
    in over the picture); AT_COLD_OPEN=off puts the intro card back."""
    monkeypatch.setenv("AT_COLD_OPEN", cold)
    src = _clip(tmp_path / "v.mp4", 3, size=size)
    before = src.read_bytes()
    out = branding.brand_video(src, vertical=vertical)
    assert out.name == "v_branded.mp4" and src.read_bytes() == before
    info = branding.probe(out)
    assert info["has_audio"]
    assert (info["width"], info["height"]) == tuple(map(int,
                                                        size.split("x")))
    assert abs(info["duration"] - (3 + extra)) < 0.25


@needs_ffmpeg
@pytest.mark.skipif(branding.font() is None, reason="no font for drawtext")
def test_branding_copes_with_a_silent_video(tmp_path):
    src = _clip(tmp_path / "s.mp4", 2, audio=False)
    out = branding.brand_video(src, vertical=True)
    assert branding.probe(out)["has_audio"]


def test_the_channel_band_sits_clear_of_captions_and_only_after_the_glimpse():
    graph = branding.band_filter(1920, 1080, branding.BAND_AT, 2.4,
                                 "C:/Windows/Fonts/arialbd.ttf")
    assert graph.count("drawtext=") == 2 and graph.count("drawbox=") == 2
    assert "between(t\\,2.0\\,4.4)" in graph
    # top-left: well above the captions at the bottom of the frame
    assert "y=64:" in graph and "x=57:" in graph


# ------------------------------------------------------------- package

def test_a_package_runs_every_item_and_survives_a_failure(monkeypatch,
                                                          tmp_path):
    src = tmp_path / "day"
    src.mkdir()
    for n in ("A.MOV", "B.MOV"):
        (src / n).write_bytes(b"x")
    monkeypatch.setattr(P, "_duration", lambda p: 60.0)
    cut = []
    monkeypatch.setattr(P, "cut_window",
                        lambda pieces, dest: cut.append((pieces, dest)))
    ran = []

    def fake_item(item, settings, llm, log, root, max_revisions):
        ran.append((item.job_id, settings.orientation,
                    settings.target_seconds))
        if item.job_id.endswith("-s2"):
            raise RuntimeError("model quota spent")
        output = tmp_path / f"{item.job_id}.mp4"
        output.write_bytes(b"current render")
        item.status, item.verdict, item.video = "done", "PASS", str(output)

    monkeypatch.setattr(P, "_run_item", fake_item)
    from agents.artifacts import JobSettings
    rec = P.run_package(src, "pkg", shorts=3, root=tmp_path, llm=object(),
                        base_settings=JobSettings(target_seconds=90),
                        log=lambda *_: None)
    assert [r[0] for r in ran] == ["pkg-long", "pkg-s1", "pkg-s2", "pkg-s3"]
    assert ran[0][1] == "horizontal"
    assert all(r[1] == "vertical" and r[2] is None for r in ran[1:]), \
        "Shorts take their length from the playbook, not the long target"
    assert rec["done"] == 3
    s2 = next(i for i in rec["items"] if i["job_id"] == "pkg-s2")
    assert s2["status"] == "failed" and "quota" in s2["error"]
    assert len(cut) == 3
    # the long video sees the whole day, linked not re-cut
    assert sorted(p.name for p in (tmp_path / "uploads" / "pkg-long")
                  .iterdir()) == ["A.MOV", "B.MOV"]
    saved = json.loads((tmp_path / "outputs" / "pkg" / "package.json")
                       .read_text())
    assert saved["done"] == 3 and saved["shorts_planned"] == 3


def test_each_short_takes_the_liveliest_part_of_its_window():
    from agents import package as PK
    clip = PK.Path("day.mov")
    windows = PK.plan_windows([(clip, 600.0)], 3)        # 3 x 200s
    calm, busy = [2.0] * 1200, [2.0] * 1200
    for k in range(2 * 250, 2 * 330):                   # busy 250-330s
        busy[k] = 40.0
    fake = lambda p: busy
    out, notes = PK.focus_windows([(clip, 600.0)], windows, motion=fake,
                                  focus=60.0, calm=0.0)   # liveliest only
    mid = out[1]                                        # window 200-400s
    assert len(mid) == 1 and 250 <= mid[0].start <= 271
    assert mid[0].end - mid[0].start == pytest.approx(60.0, abs=0.6)
    assert notes[1]["mean_motion"] > notes[1]["window_mean_motion"]
    # every Short stays inside its own window
    for (lo, hi), w in zip(((0, 200), (200, 400), (400, 600)), out):
        assert lo <= w[0].start and w[-1].end <= hi + 0.6


def test_short_windows_are_kept_whole():
    from agents import package as PK
    clip = PK.Path("day.mov")
    windows = PK.plan_windows([(clip, 120.0)], 2)
    out, notes = PK.focus_windows([(clip, 120.0)], windows,
                                  motion=lambda p: [], focus=75.0)
    assert out == windows and notes[0]["kept"] == "whole window"


def test_empty_table_does_not_win_over_a_short_hold_after_assembly(monkeypatch):
    # Synthetic timeline for the 22 Jul S3 failure. Even a twelve-second
    # result should survive a 24.5 s allocation, despite lower motion elsewhere.
    path = Path("overhead.mov")
    clips = [(path, 4809.0)]
    windows = [[P.Piece(str(path), 906.0, 4809.0)]]
    motion = [2.0] * 9618
    detail = [1] * len(motion)
    motion[3514:3615] = [10.0] * 101      # 29:17 - 30:07.5, assembly
    detail[3514:3615] = [8] * 101
    motion[3681:3730] = [0.0] * 49        # 30:40.5 - 31:05, empty table
    motion[3816:3840] = [0.6] * 24        # 31:48 - 32:00, model at rest
    detail[3816:3840] = [9] * 24
    old, _ = P.focus_windows(clips, windows, motion=lambda p: motion, calm=0.33)
    assert old[0][-1].start == 1840.5
    monkeypatch.setattr(P, "_scan_focus", lambda *a, **kw: P.Scan(motion, detail))
    focused, notes = P.focus_windows(clips, windows, calm=0.33)
    action, result = focused[0]
    assert action.start == 1757 and action.end <= result.start
    assert 1865 <= result.start <= 1908 and result.end >= 1920
    assert sum(piece.end - piece.start for piece in focused[0]) == 75.0
    assert notes[0]["steady_candidate"]["after_action"]


@pytest.mark.parametrize("other_detail,expected", [(0, "build.mov"), (8, "result.mov")])
def test_another_camera_must_have_a_visible_candidate(monkeypatch, other_detail, expected):
    clips = [(Path("build.mov"), 150.0), (Path("result.mov"), 60.0)]
    scans = {
        "build.mov": ([22.0] * 101 + [0.8] * 199, [9] * 101 + [2] * 199),
        "result.mov": ([0.0] * 120, [other_detail] * 120),
    }
    monkeypatch.setattr(P, "_scan_focus", lambda path, *a, **kw: P.Scan(*scans[path.name]))
    _, notes = P.focus_windows(clips, P.plan_windows(clips, 1), calm=0.33)
    assert notes[0]["steady_candidate"]["clip"] == expected


def test_brief_glimpse_does_not_count_as_a_result_or_spill_into_next_short(monkeypatch):
    clips = [(Path("source.mov"), 401.5)]
    windows = P.plan_windows(clips, 2)
    calls = []

    def scan(path, fps, *, detail):
        calls.append(path)
        edges = [0] * 803
        edges[250:253] = [10] * 3
        return P.Scan([1.0] * 803, edges)

    monkeypatch.setattr(P, "_scan_focus", scan)
    out, notes = P.focus_windows(clips, windows, calm=0.33)
    assert len(calls) == 1
    for original, chosen, note in zip(windows, out, notes):
        assert "steady_candidate" not in note
        assert len(chosen) == 1 and chosen[0].end - chosen[0].start == 75.0
        assert original[0].start <= chosen[0].start < chosen[0].end <= original[0].end


@needs_ffmpeg
def test_measured_detail_reaches_both_short_picker_and_long_recut(tmp_path):
    from types import SimpleNamespace
    from agents.tools import analysis_tools, select_tools
    from agents.tools.pipeline_bridge import build_video

    # A moving build, a perfectly blank tabletop, then a stationary patterned
    # object. Decode real pixels, including the long-video measurement path.
    source = tmp_path / "table.mp4"
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
        "testsrc2=size=160x96:rate=4:duration=52", "-vf",
        "drawbox=color=white:t=fill:enable='gte(t,21)',"
        "drawgrid=w=16:h=16:t=3:color=black:enable='between(t,39,49)'",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source),
    ], check=True)
    clips = [(source, 52.0)]
    _, notes = P.focus_windows(clips, P.plan_windows(clips, 1), focus=30, calm=0.4)
    assert notes[0]["selection"] == "motion+center_edges"
    result = notes[0]["steady_candidate"]
    assert result["start"] <= 44 < result["end"]

    build_video.save(str(tmp_path), {"src": str(tmp_path), "clips": [
        {"name": source.name, "duration": 52.0, "display": [160, 96]},
    ]})
    build_video.stage_measure(SimpleNamespace(out=str(tmp_path)))
    manifest = build_video.load(str(tmp_path))
    shot = analysis_tools.manifest_to_clip_set(manifest, str(tmp_path)).clips[0]
    assert len(shot.motion.center_edges) == len(shot.motion.ydif_series) > 0
    assert shot.motion.center_edges[300] <= 1 < shot.motion.center_edges[440]
    picked = select_tools.calm_windows(shot, 3, taken=[(0.0, 21.0)], k=1)
    assert picked and 39 <= picked[0][0] < picked[0][1] <= 49.5


@pytest.mark.parametrize("bad_data", [[], [2.0] * 10, [float("nan")] * 800])
def test_missing_scan_is_bounded_and_does_not_drop_a_source(monkeypatch, bad_data):
    clips = [(Path("left.mov"), 400.0), (Path("right.mov"), 400.0)]
    windows = P.plan_windows(clips, 2)

    def scan(path, fps, *, detail):
        if path.name == "left.mov":
            return P.Scan(bad_data)
        return P.Scan([2.0] * 800, [8] * 800)

    monkeypatch.setattr(P, "_scan_focus", scan)
    cuts, notes = P.focus_windows(clips, windows)
    assert notes[0]["selection"] == "time_spread" and notes[0]["issues"]
    assert cuts[0][0].start == 0 and cuts[0][-1].end == 400
    assert sum(p.end - p.start for p in cuts[0]) == pytest.approx(75.0)
    assert notes[1]["selection"] == "motion+center_edges"
    assert not notes[1]["issues"]


def test_focus_can_be_disabled_or_rolled_back_without_replanning_retries(monkeypatch):
    clips = [(Path("source.mov"), 140.0)]
    detail_requests = []

    def scan(path, fps, *, detail):
        detail_requests.append(detail)
        return P.Scan([2.0] * 280)

    monkeypatch.setattr(P, "_scan_focus", scan)
    monkeypatch.setenv("AT_SHORT_FOCUS", "off")
    whole, notes = P.plan_shorts(clips, 1)
    assert whole == P.plan_windows(clips, 1) and not detail_requests
    monkeypatch.setenv("AT_SHORT_FOCUS", "motion")
    cuts, notes = P.plan_shorts(clips, 1)
    assert detail_requests == [False] and notes[0]["selection"] == "motion"
    assert sum(p.end - p.start for p in cuts[0]) == 75


def test_joint_search_moves_off_late_action_to_keep_the_result(monkeypatch):
    clips = [(Path("source.mov"), 180.0)]
    # The busiest burst is last, after the only readable result.
    motion = [13.0] * 110 + [0.2] * 100 + [1.0] * 40 + [16.0] * 110
    edges = [9] * 210 + [0] * 40 + [9] * 110
    monkeypatch.setattr(P, "_scan_focus", lambda *a, **kw: P.Scan(motion, edges))
    selected, notes = P.focus_windows(clips, P.plan_windows(clips, 1))
    assert notes[0]["steady_candidate"]["after_action"]
    assert selected[0][0].start < 55 and notes[0]["audit"]["core_start"] < 105
    assert notes[0]["audit"]["actions_considered"] > 1


def test_different_color_camera_cannot_supply_the_only_result(monkeypatch):
    from agents.tools.focus import View
    clips = [(Path("first.mov"), 120.0), (Path("other.mov"), 30.0)]
    first = P.Scan([15.0] * 240, [8] * 240, [View(1.0, (1.0, 0.0))] * 240)
    other = P.Scan([0.0] * 60, [8] * 60, [View(1.0, (0.0, 1.0))] * 60)
    monkeypatch.setattr(P, "_scan_focus", lambda p, *a, **kw: first if p == clips[0][0] else other)
    cuts, notes = P.focus_windows(clips, P.plan_windows(clips, 1))
    assert notes[0]["audit"]["color_conflicts"] > 0
    assert all(pc.clip == "first.mov" for pc in cuts[0])


def test_moving_ending_requires_a_real_boundary_and_better_framing():
    from agents.tools.focus import View, _clear_endings
    color = (0.2, 0.8)
    cropped = View(1.0, color, 0.1)
    clear = View(1.0, color, 0.95)
    views = [cropped] * 55 + [clear] * 5
    args = ([0] * 60, [9] * 60, views, 49, 2)
    assert not list(_clear_endings(*args, set()))
    assert list(_clear_endings(*args, {0}))[0][1] == 55
    views[-1] = cropped
    assert not list(_clear_endings(*args, {0}))


def test_interrupted_checkpoint_keeps_last_good_json(tmp_path, monkeypatch):
    target = tmp_path / "package.json"
    P._save_json(target, {"items": [1]})

    def interrupt(*args):
        raise OSError("simulated interruption")

    monkeypatch.setattr(P.os, "replace", interrupt)
    with pytest.raises(OSError):
        P._save_json(target, {"items": [2]})
    assert json.loads(target.read_text()) == {"items": [1]}
    assert not list(tmp_path.glob(".saving-*"))


def test_package_lock_is_exclusive_and_released_even_on_failure(tmp_path):
    path = tmp_path / ".package.lock"
    with pytest.raises(RuntimeError, match="Another worker"):
        with P._exclusive(path):
            with P._exclusive(path):
                pytest.fail("Two simultaneous writers admitted")
    with P._exclusive(path):
        assert path.is_file()


def test_swap_failure_or_interrupted_swap_restores_previous_cuts(tmp_path, monkeypatch):
    src = tmp_path / "source.mov"
    src.write_bytes(b"original")
    dest = tmp_path / "short"
    old = [P.Piece(str(src), 0, 2)]
    new = [P.Piece(str(src), 5, 7)]
    monkeypatch.setattr(P, "_duration", lambda _: 2.0)
    monkeypatch.setattr(P, "_copy_piece", lambda pc, out: out.write_text(str(pc.start)))
    first = P.cut_window(old, dest)
    rename = Path.rename

    def interrupt(self, target):
        if self.name == "next":
            raise OSError("swap interrupted")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", interrupt)
    with pytest.raises(OSError, match="swap interrupted"):
        P.cut_window(new, dest)
    assert first[0].read_text() == "0"
    dest.rename(tmp_path / ".short.previous-cuts")
    assert P.cut_window(old, dest) == first
    assert first[0].read_text() == "0"


def test_untracked_camera_original_is_never_moved(tmp_path):
    src = tmp_path / "source.mov"
    src.write_bytes(b"original")
    dest = tmp_path / "short"
    dest.mkdir()
    external = dest / "01_other.mov"
    external.write_bytes(b"operator file")
    with pytest.raises(ValueError, match="Unrecognized"):
        P.cut_window([P.Piece(str(src), 0, 5)], dest)
    assert external.read_bytes() == b"operator file"


def _revisions_given(monkeypatch, tmp_path, kind):
    import agents.runner as R
    seen = {}

    def make_job(_src, job_id, root, settings, max_revisions=2):
        seen["max_revisions"] = max_revisions
        raise RuntimeError("stop here")
    monkeypatch.setattr(R, "make_job", make_job)
    item = P.Item(kind=kind, job_id=f"j-{kind}")
    with pytest.raises(RuntimeError, match="stop here"):
        P._run_item(item, None, None, print, tmp_path, 2)
    return seen["max_revisions"]


def test_the_long_video_gets_up_to_three_revisions(monkeypatch, tmp_path):
    monkeypatch.delenv("AT_LONG_MAX_REVISIONS", raising=False)
    assert _revisions_given(monkeypatch, tmp_path, "long") == 3
    assert _revisions_given(monkeypatch, tmp_path, "short") == 2


def test_the_long_cap_can_be_changed(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_LONG_MAX_REVISIONS", "2")
    assert _revisions_given(monkeypatch, tmp_path, "long") == 2
    monkeypatch.setenv("AT_LONG_MAX_REVISIONS", "junk")
    assert _revisions_given(monkeypatch, tmp_path, "long") == 3


def test_an_escalated_item_reports_the_attempt_it_shipped(monkeypatch,
                                                          tmp_path):
    """16 Jul: attempt 1 (56.0) shipped, the package said 52.0 (attempt 3)."""
    import agents.compat as C
    import agents.store as S

    class A:
        def __init__(self, aid, payload):
            self.artifact_id, self.payload = aid, payload

    class V:
        def __init__(self, score, path):
            self.verdict, self.overall_score = "ESCALATE", score
            self.video_path = path

    video = tmp_path / "final.mp4"
    video.write_bytes(b"v")
    revs = {"CriticResult": [A("c1", V(56.0, "")), A("c3", V(52.0, ""))],
            "RenderResult": [A("r1", V(0, str(video))),
                             A("r3", V(0, str(video)))]}

    class Store:
        def get(self, job, kind, model):
            return (revs.get(kind) or [None])[-1]

        def all_revisions(self, job, kind, model):
            return revs.get(kind, [])
    monkeypatch.setattr(S, "shared_store", lambda **k: Store())
    monkeypatch.setattr(C, "_graph_status",
                        lambda j, b: {"critic_id": "c1", "render_id": "r1"})
    newest = tmp_path / "latest.mp4"
    newest.write_bytes(b"worse render")
    monkeypatch.setattr(C, "_project_output", lambda *a: {"path": str(newest)})
    got = P._delivered("j", tmp_path)
    assert got["score"] == 56.0 and got["video"] == str(video)
    video.unlink()
    with pytest.raises(RuntimeError, match="archive is missing"):
        P._delivered("j", tmp_path)
    monkeypatch.setattr(C, "_graph_status", lambda *args: {"render_id": "missing"})
    with pytest.raises(RuntimeError, match="Selected RenderResult is missing"):
        P._delivered("j", tmp_path)


@pytest.mark.parametrize("creative,verdict,score,ready", [
    (None, "PASS", 90, False),
    ({"decision": "HOLD", "score": 92}, "PASS", 95, False),
    ({"decision": "PASS", "score": 74}, "PASS", 92, False),
    ({"decision": "PASS", "score": 80}, "REVISE", 90, False),
    ({"decision": "PASS", "score": 85}, "PASS", 74.4, False),
    ({"decision": "PASS", "score": 75}, "PASS", 80, True),
])
def test_release_requires_both_reviews(creative, verdict, score, ready):
    item = P.Item(kind="long", job_id="review", score=score, verdict=verdict)
    item.creative_reviews = [creative] if creative else []
    assert (P._release_issue(item) is None) is ready


def test_rejected_preview_has_no_publishing_assets(monkeypatch, tmp_path):
    item = P.Item(kind="long", job_id="review")
    item.creative_reviews = [{"decision": "PASS", "score": 88}]
    monkeypatch.setattr(P, "_delivered", lambda *args: {
        "video": "review.mp4", "thumbnail": None, "verdict": "REVISE", "score": 74.4})
    P._package_item(item, tmp_path, False, "LEGO", lambda line: None)
    assert item.status == "skipped" and item.video
    assert not item.branded and not item.sheet and not item.growth


def test_release_records_must_match_same_attempt_and_plan():
    ids = {"edit_plan_id": "plan2", "render_id": "video2", "critic_id": "score2"}
    review = {"plan_id": "plan2", "attempt": 2, "decision": "PASS", "score": 89}
    final = {**ids, "status": "done", "creative_reviews": [review],
             "history": [{**ids, "attempt": 2, "verdict": "PASS"}]}
    got = {"render_id": "video2", "critic_id": "score2", "render_attempt": 2,
           "critic_attempt": 2, "visual_checked": True}
    assert P._matching_reviews(final, got)
    for invalid in ({"render_id": "video1"}, {"critic_id": "score1"},
                    {"render_attempt": 1}, {"critic_attempt": 1}, {"visual_checked": False}):
        assert not P._matching_reviews(final, {**got, **invalid})
    for invalid in ({"edit_plan_id": "plan1"}, {"status": "escalated"},
                    {"history": []}, {"creative_reviews": []}):
        assert not P._matching_reviews({**final, **invalid}, got)


@pytest.mark.parametrize("outcome", ["HELD", "REVIEW_ONLY", "AWAITING_APPROVAL", "FAILED"])
def test_supervised_cli_package_matches_delivery_contract(tmp_path, monkeypatch, outcome):
    """Exercise argparse through the final saved receipt without models or GCS."""
    import sys
    from agents import distribution, runner
    from agents.tools import llm_tools
    from cloud import bucket_cycle

    day = tmp_path / "day"
    day.mkdir()
    clip = day / "one.mov"
    clip.write_bytes(b"source")
    job = "p63-20260722"
    run_id = "test-cycle-1"
    _, folder = runner.job_paths(job, tmp_path)
    manifest = folder / P.PACKAGE_FILE
    checkpoints = []

    def run_item(item, *args):
        checkpoints.append(json.loads(manifest.read_text()))
        item.status, item.verdict = "skipped", "HOLD"
        if outcome == "HELD":
            return
        output = tmp_path / "one.mp4"
        output.write_bytes(b"selected render")
        item.video = str(output)
        item.branded = str(output)
        item.sheet = "upload kit"
        if outcome == "FAILED":
            raise RuntimeError("worker stopped after finding the video")
        if outcome == "AWAITING_APPROVAL":
            item.rendered_seconds = item.target_seconds
            item.status, item.verdict = "done", "PASS"

    monkeypatch.setattr(P, "footage", lambda folder: [(clip, 12.0)])
    monkeypatch.setattr(P, "_run_item", run_item)
    monkeypatch.setattr(llm_tools, "LLMClient", object)
    monkeypatch.setattr(sys, "argv", ["agents.runner", "package", "--src", str(day),
                                     "--root", str(tmp_path), "--shorts", "0",
                                     "--job-id", job, "--run-id", run_id])
    assert runner._cli() == 0
    assert checkpoints[0]["run_state"] == "running" and "finished" not in checkpoints[0]
    record = json.loads(manifest.read_text())
    row, = bucket_cycle._validate_run(record, job, run_id, None)
    assert row["release_status"] == outcome
    assert record["posting_plan_sha256"] == distribution.media_digest(record["posting_plan"])
    if outcome in ("FAILED", "HELD"):
        assert not row["video"] and not row["video_sha256"] and not row["branded"]
        assert not row["sheet"] and not row["growth"]
    elif outcome == "REVIEW_ONLY":
        assert row["video_sha256"] == distribution.media_digest(row["video"])
        assert not row["branded"] and not row["sheet"]
        with pytest.raises(PermissionError):
            distribution.approve(folder, row["job_id"], "reviewer", force=True)
    else:
        assert row["branded_sha256"] == distribution.media_digest(row["branded"])
        signed = distribution.approve(folder, row["job_id"], "reviewer")
        assert all(e["release_status"] == "APPROVED" for e in signed)


@pytest.mark.parametrize("seconds", [6.5, 62.5, None, float("nan")])
def test_long_duration_is_bound_to_the_delivered_render(monkeypatch, tmp_path, seconds):
    item = P.Item(kind="long", job_id="review", target_seconds=60.0)
    item.creative_reviews = [{"decision": "PASS", "score": 85}]
    monkeypatch.setattr(P, "_delivered", lambda *args: {
        "video": "review.mp4", "rendered_seconds": seconds,
        "thumbnail": None, "verdict": "PASS", "score": 93.0})
    monkeypatch.setattr(P, "_matching_reviews", lambda *_: True)
    P._package_item(item, tmp_path, False, "LEGO", lambda _: None)
    assert item.status == "skipped"
    assert "60.0s" in item.error or "verified duration" in item.error
    assert not any((item.branded, item.sheet, item.growth))
