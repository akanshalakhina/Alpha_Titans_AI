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
    assert "#LEGOTechnic" in pack["hashtags"]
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
        item.status, item.video = "done", f"{item.job_id}.mp4"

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


def test_the_long_video_gets_at_most_two_attempts(monkeypatch, tmp_path):
    monkeypatch.delenv("AT_LONG_MAX_REVISIONS", raising=False)
    assert _revisions_given(monkeypatch, tmp_path, "long") == 1
    assert _revisions_given(monkeypatch, tmp_path, "short") == 2


def test_the_long_cap_can_be_changed(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_LONG_MAX_REVISIONS", "2")
    assert _revisions_given(monkeypatch, tmp_path, "long") == 2
    monkeypatch.setenv("AT_LONG_MAX_REVISIONS", "junk")
    assert _revisions_given(monkeypatch, tmp_path, "long") == 1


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
    monkeypatch.setattr(C, "_project_output", lambda *a: {})
    got = P._delivered("j", tmp_path)
    assert got["score"] == 56.0 and got["video"] == str(video)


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
