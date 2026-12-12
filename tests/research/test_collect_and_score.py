"""Analysts 1 and 2 on recorded shapes of yt-dlp and About-page output.

The fixtures copy the fields yt-dlp really returns (checked live on 8 Dec
2026): a Videos listing has rounded views and durations, a Shorts listing
has rounded views only, and only a full video read has the date, exact
views, likes, comments and subscriber count.

What must hold:
* listings and full reads land in raw, each metric row saying its source;
* a missing number stays NULL - nothing is estimated;
* a channel without a Shorts tab is collected, not failed;
* one blocked channel does not stop the others, and is recorded;
* a URL can never be read as a yt-dlp option;
* outliers compare a video only with its own format and its neighbours;
* an exact view count replaces the rounded one;
* breakout needs enough earlier videos, else it is unknown.
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research import checks as C                      # noqa: E402
from research import collect as K                     # noqa: E402
from research import db as D                          # noqa: E402
from research import performance as P                 # noqa: E402
from research.__main__ import main as cli             # noqa: E402

ABOUT = ('..."subscriberCountText":"2.34M subscribers",..."viewCountText":'
         '"1,017,624,951 views",..."videoCountText":"398 videos",...'
         '"country":"Canada",...')


def listing(channel_id, entries, short=False):
    return {"channel_id": channel_id, "channel": "Test Bricks",
            "entries": [{"id": i, "title": f"t-{i}", "view_count": v,
                         **({} if short else {"duration": 200})}
                        for i, v in entries]}


def full(vid, channel_id, views, *, short=False, date="20261030"):
    return {"id": vid, "title": f"full-{vid}", "channel_id": channel_id,
            "view_count": views, "like_count": 50, "comment_count": 5,
            "upload_date": date, "duration": 20 if short else 200,
            "channel_follower_count": 2340000, "tags": ["lego"],
            "media_type": "short" if short else "video",
            "thumbnail": f"https://i.ytimg.com/vi/{vid}/maxresdefault.jpg"}


class Fake:
    def __init__(self, channels, videos, about=ABOUT, fail=()):
        self.channels, self.videos, self.html = channels, videos, about
        self.fail = set(fail)
        self.video_calls = []

    def tool_version(self):
        return "fake-1"

    def about(self, handle):
        return self.html

    def listing(self, handle, tab, limit):
        if handle in self.fail:
            raise RuntimeError("HTTP Error 429: Too Many Requests")
        return self.channels[handle].get(tab, {"entries": []})

    def video(self, vid):
        self.video_calls.append(vid)
        return self.videos[vid]


@pytest.fixture
def db():
    conn = D.connect(":memory:")
    yield conn
    conn.close()


def one_channel():
    vids = [(f"L{i}", 1000) for i in range(12)]
    vids[3] = ("L3", 9000)                       # one hit among the long
    shorts = [(f"S{i}", 100000) for i in range(8)]
    return Fake(
        {"@Test": {"videos": listing("UC_t", vids),
                   "shorts": listing("UC_t", shorts, short=True)}},
        {**{v: full(v, "UC_t", n + 7) for v, n in vids},
         **{s: full(s, "UC_t", n, short=True) for s, n in shorts}})


# ------------------------------------------------------------- collection

def test_about_page_figures_are_parsed_exactly():
    a = K.parse_about(ABOUT)
    assert a == {"subscribers_text": "2.34M subscribers",
                 "total_views": 1017624951, "video_count": 398,
                 "country": "Canada", "description": None}


def test_a_channel_lands_in_raw_with_sources(db, tmp_path):
    f = one_channel()
    checks = K.collect_all(db, f, ["@Test"], raw_dir=tmp_path, newest=2,
                           top=2, emit=lambda *_: None)
    assert all(c["ok"] for c in checks)
    ch = db.execute("SELECT * FROM raw_channels").fetchone()
    assert (ch["channel_id"], ch["subscribers"], ch["total_views"],
            ch["country"]) == ("UC_t", 2340000, 1017624951, "Canada")
    listed = db.execute("SELECT COUNT(*) FROM raw_video_metrics WHERE "
                        "source='listing'").fetchone()[0]
    exact = db.execute("SELECT COUNT(*) FROM raw_video_metrics WHERE "
                       "source='video'").fetchone()[0]
    assert listed == 20
    # long: newest L0, L1 + top L3, L0 -> 3; Shorts all equal: S0, S1 -> 2.
    # A video picked twice is read once.
    assert exact == len(f.video_calls) == 5
    # the full record is kept, gzipped
    path = db.execute("SELECT info_json_path FROM raw_videos WHERE "
                      "info_json_path IS NOT NULL").fetchone()[0]
    with gzip.open(path, "rt", encoding="utf-8") as g:
        assert json.load(g)["channel_follower_count"] == 2340000
    assert all(c["ok"] for c in C.raw(db))


def test_listing_numbers_are_not_filled_in(db):
    f = one_channel()
    K.collect_all(db, f, ["@Test"], newest=0, top=0, emit=lambda *_: None)
    r = db.execute("SELECT duration_s FROM raw_videos WHERE tab='shorts' "
                   "LIMIT 1").fetchone()
    assert r[0] is None                          # Shorts listing has none
    m = db.execute("SELECT likes, comments FROM raw_video_metrics LIMIT 1"
                   ).fetchone()
    assert tuple(m) == (None, None)
    assert db.execute("SELECT subscribers FROM raw_channels").fetchone()[0] \
        is None                                  # no full read, no number


def test_a_channel_without_shorts_is_fine(db):
    f = Fake({"@NoShorts": {"videos": listing("UC_n", [("A", 5), ("B", 6)])}},
             {"A": full("A", "UC_n", 5), "B": full("B", "UC_n", 6)})
    checks = K.collect_all(db, f, ["@NoShorts"], emit=lambda *_: None)
    assert checks[0]["ok"]


def test_a_blocked_channel_is_recorded_and_the_rest_continue(db):
    f = one_channel()
    f.channels["@Blocked"] = {}
    f.fail = {"@Blocked"}
    checks = K.collect_all(db, f, ["@Blocked", "@Test"],
                           emit=lambda *_: None)
    assert checks[0]["ok"] and "1 of 2" in checks[0]["detail"]
    runs = {r["target"]: r for r in db.execute(
        "SELECT * FROM raw_fetch_runs")}
    assert runs["@Blocked"]["ok"] == 0 and "429" in runs["@Blocked"]["error"]
    assert runs["@Test"]["ok"] == 1
    # nothing half-written for the blocked channel
    assert db.execute("SELECT COUNT(*) FROM raw_videos WHERE run_id=?",
                      (runs["@Blocked"]["run_id"],)).fetchone()[0] == 0


def test_a_failed_full_read_is_a_problem_not_a_failure(db):
    f = one_channel()
    real = f.video

    def flaky(vid):
        if vid == "L3":
            raise RuntimeError("Sign in to confirm you're not a bot")
        return real(vid)
    f.video = flaky
    checks = K.collect_all(db, f, ["@Test"], emit=lambda *_: None)
    assert checks[0]["ok"] and "problem" in checks[1]["detail"]
    run = db.execute("SELECT ok, error FROM raw_fetch_runs").fetchone()
    assert run["ok"] == 0 and "L3" in run["error"]


def test_urls_are_never_options(monkeypatch):
    seen = []

    class Done:
        returncode, stdout, stderr = 0, "{}", ""

    monkeypatch.setattr(K.subprocess, "run",
                        lambda cmd, **kw: seen.append(cmd) or Done())
    y = K.YtDlpFetcher()
    y.listing("--exec=calc", "videos", 5)
    y.video("--exec=calc")
    for cmd in seen:
        assert cmd.index("--") < len(cmd) - 1
        assert cmd[-1].startswith("https://www.youtube.com/")


# ---------------------------------------------------------------- scoring

def test_outliers_compare_within_format(db):
    K.collect_all(db, one_channel(), ["@Test"], newest=0, top=0,
                  emit=lambda *_: None)
    assert P.score(db)[0]["ok"]
    rows = {r["video_id"]: r for r in db.execute(
        "SELECT * FROM measured_performance")}
    assert rows["L3"]["outlier_x"] == 9.0
    assert rows["L0"]["outlier_x"] == 1.0
    # Shorts get 100x the views of long videos but are normal for Shorts
    assert all(rows[f"S{i}"]["outlier_x"] == 1.0 for i in range(8))
    assert rows["S0"]["format"] == "short" and rows["L0"]["format"] == "long"
    assert all(c["ok"] for c in C.measured(db))


def test_exact_views_replace_rounded_ones(db):
    K.collect_all(db, one_channel(), ["@Test"], newest=1, top=0,
                  emit=lambda *_: None)
    P.score(db)
    r = db.execute("SELECT views, views_per_day FROM measured_performance "
                   "WHERE video_id='L0'").fetchone()
    assert r["views"] == 1007                    # exact read, not 1000
    assert r["views_per_day"] is not None        # the read gave a date
    r = db.execute("SELECT views_per_day FROM measured_performance "
                   "WHERE video_id='L5'").fetchone()
    assert r[0] is None                          # no date, no rate


def test_breakout_needs_earlier_videos(db):
    K.collect_all(db, one_channel(), ["@Test"], newest=0, top=0,
                  emit=lambda *_: None)
    P.score(db)
    b = {r["video_id"]: r["breakout"] for r in db.execute(
        "SELECT video_id, breakout FROM measured_performance")}
    assert b["L3"] == 1                          # 9000 vs ~1000 before it
    assert b["L0"] == 0
    assert b["L11"] is None                      # oldest: nothing before it


def test_rescoring_is_reproducible(db):
    K.collect_all(db, one_channel(), ["@Test"], emit=lambda *_: None)
    P.score(db, now=1.8e9)
    first = [tuple(r)[:-1] for r in db.execute(
        "SELECT * FROM measured_performance ORDER BY video_id")]
    P.score(db, now=1.8e9)
    again = [tuple(r)[:-1] for r in db.execute(
        "SELECT * FROM measured_performance ORDER BY video_id")]
    assert first == again


def test_cli_run_and_top(tmp_path, capsys):
    path = str(tmp_path / "r.db")
    f = one_channel()
    assert cli(["run", "--db", path, "--only", "@Test", "--newest", "1",
                "--top", "1"], fetcher=f) == 0
    capsys.readouterr()
    assert cli(["top", "--db", path]) == 0
    out = capsys.readouterr().out
    assert "L3" in out and "x9.0" in out


# --------------------------------------------------------------- playbook

def test_playbook_needs_scored_data(db):
    from research import playbook as PL
    with pytest.raises(ValueError):
        PL.build(db)


def test_playbook_is_built_from_the_data(db, tmp_path):
    from research import playbook as PL
    K.collect_all(db, one_channel(), ["@Test"], emit=lambda *_: None)
    P.score(db)
    pb = PL.build(db)
    assert pb["short"]["max_s"] == 60
    assert 15 <= pb["short"]["target_s"] <= 30
    assert pb["channels"] == ["@Test"]
    rules = {r["id"]: r for r in pb["rules"]}
    # the one long hit (L3, ~x9) is the example, with its real numbers
    ex = rules["long_form"]["evidence"]["examples"][0]
    assert ex["video_id"] == "L3" and ex["outlier_x"] > 8.9  # exact reads
    out = PL.export(db, tmp_path / "pb.json")
    assert json.loads(out.read_text(encoding="utf-8"))["version"] == 1
