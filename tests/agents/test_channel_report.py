"""The Growth Analyst's channel report (no BigQuery call in tests)."""

from __future__ import annotations

import datetime as dt

from agents import channel_report as C


def row(vid, title, pub, views, v7, likes=0, avg=20.0, subs=0):
    return {"video_id": vid, "title": title, "pub": pub, "views": views,
            "views_7d": v7, "likes": likes, "comments": 0, "shares": 0,
            "watch_minutes": 1.0, "subs": subs, "avg_view_s": avg,
            "last_day": "2026-12-06"}


ROWS = [
    row("a", "LEGO Robot Arm Build", "2026-09-16", 1200, 1000, 12),
    row("b", "LEGO Robot Arm Pins", "2026-09-17", 900, 800, 4),
    row("c", "LEGO Car Build", "2026-09-18", 50, 40),
    row("d", "LEGO Ramp Build", "2026-09-19", 20, 10),
    row("x", "Stock tip #Shorts", "2026-11-26", 5, 5),
]


def test_other_channels_are_left_out_and_numbers_add_up():
    r = C.analyse(ROWS, today=dt.date(2026, 12, 10))
    assert r["count"] == 4 and r["other_channel_videos_left_out"] == 1
    assert r["totals"]["views"] == 2170
    assert r["videos"][0]["video_id"] == "a"            # best first week
    assert "lead to test" in r["caution"]


def test_ideas_are_grounded_in_the_numbers():
    r = C.analyse(ROWS, today=dt.date(2026, 12, 10))
    text = " ".join(i["idea"] for i in r["ideas"])
    assert "robot" in text and "arm" in text            # leaders' title words
    assert "Wednesday" in text or "Thursday" in text or "weekday" in text
    assert "subscribe" in text                          # nobody gained one
    eng = [i for i in r["ideas"] if "per view" in i["idea"]]
    assert eng and "Robot Arm Build" in eng[0]["idea"]  # >=100 views only


def test_markdown_has_ideas_and_table(tmp_path):
    p = C.write_report(tmp_path, rows=ROWS, insights=tmp_path / "ins.json")
    t = p.read_text(encoding="utf-8")
    assert "## Growth ideas" in t and "| Published |" in t
    assert (tmp_path / "channel_report.json").exists()


def test_insights_reach_the_agents_prompts(tmp_path, monkeypatch):
    from agents import playbook as P
    ins = tmp_path / "ins.json"
    C.write_report(tmp_path, rows=ROWS, insights=ins)
    monkeypatch.setenv("AT_CHANNEL_INSIGHTS", str(ins))
    assert "OUR OWN CHANNEL" in P.channel_section("title")
    assert "robot" in P.section("title")
    assert P.channel_section("nobody") == ""
    monkeypatch.setenv("AT_CHANNEL_INSIGHTS", "off")
    assert P.channel_section("title") == ""
