"""The research subsystem's foundation, before any collector exists.

What must hold:
* raw tables are append-only: UPDATE and DELETE are refused by the database;
* derived layers can be cleared and rebuilt, raw never can;
* an insight keeps only citations that exist in raw, and is refused with
  none left; it must name its model and prompt version;
* a pattern is stored only when its evidence spans two or more channels,
  and those channels are worked out from raw, not taken from the caller;
* each layer checker catches the broken state it exists for;
* the orchestrator skips unbuilt analysts and stops at a failed checker;
* production code never imports the research package.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from research import checks as C                      # noqa: E402
from research import db as D                          # noqa: E402
from research import evidence as E                    # noqa: E402
from research import orchestrator as O                # noqa: E402
from research.__main__ import main as cli             # noqa: E402

M = "test-model"
P = "v1"


@pytest.fixture
def db():
    conn = D.connect(":memory:")
    yield conn
    conn.close()


def seed(db, videos=(("v1", "UC_a", 0, 600.0), ("v2", "UC_b", 1, 25.0),
                     ("v3", "UC_b", 0, 300.0))):
    db.execute("INSERT INTO raw_fetch_runs VALUES "
               "('r1', 0, 1, 'test', '0', 'fixture', 1, NULL)")
    for ch in sorted({v[1] for v in videos}):
        db.execute("INSERT INTO raw_channels (run_id, channel_id, handle, "
                   "fetched_at) VALUES ('r1', ?, ?, 1)", (ch, "@" + ch))
    for vid, ch, short, dur in videos:
        db.execute("INSERT INTO raw_videos (run_id, video_id, channel_id, "
                   "duration_s, is_short, fetched_at) VALUES "
                   "('r1', ?, ?, ?, ?, 1)", (vid, ch, dur, short))
        db.execute("INSERT INTO raw_video_metrics (run_id, video_id, views,"
                   " likes, comments, fetched_at, source) VALUES "
                   "('r1', ?, 1000, 10, 1, 1, 'video')", (vid,))
    db.commit()


def perf(db, vid, fmt, outlier=1.0):
    db.execute("INSERT INTO measured_performance (video_id, format, "
               "outlier_x, views_per_day) VALUES (?,?,?,1)",
               (vid, fmt, outlier))
    db.commit()


# ----------------------------------------------------------------- schema

def test_every_layer_table_exists(db):
    names = {r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}
    for t in D.RAW_TABLES + D.MEASURED_TABLES + D.INSIGHT_TABLES:
        assert t in names
    assert db.execute("SELECT value FROM meta WHERE key='schema_version'"
                      ).fetchone()[0] == str(D.SCHEMA_VERSION)


def test_connect_twice_is_safe(tmp_path):
    path = tmp_path / "r.db"
    D.connect(path).close()
    D.connect(path).close()


@pytest.mark.parametrize("sql", [
    "UPDATE raw_video_metrics SET views = 5",
    "DELETE FROM raw_videos",
    "UPDATE raw_channels SET subscribers = 1",
])
def test_raw_is_append_only(db, sql):
    seed(db)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"):
        db.execute(sql)


def test_a_second_snapshot_is_a_new_row(db):
    seed(db)
    db.execute("INSERT INTO raw_video_metrics (run_id, video_id, views, "
               "fetched_at) VALUES ('r1', 'v1', 2500, 2)")
    rows = db.execute("SELECT views FROM raw_video_metrics WHERE "
                      "video_id='v1' ORDER BY fetched_at").fetchall()
    assert [r[0] for r in rows] == [1000, 2500]


def test_derived_layers_clear_but_raw_refuses(db):
    seed(db)
    perf(db, "v1", "long")
    D.clear_layer(db, D.MEASURED_TABLES)
    assert db.execute("SELECT COUNT(*) FROM measured_performance"
                      ).fetchone()[0] == 0
    with pytest.raises(ValueError):
        D.clear_layer(db, ["raw_videos"])


def test_transcript_source_is_constrained(db):
    seed(db)
    with pytest.raises(sqlite3.IntegrityError):
        db.execute("INSERT INTO raw_transcripts VALUES "
                   "('r1', 'v1', 'guessed', 'en', '[]', 1)")


# --------------------------------------------------------------- evidence

def test_invented_citations_are_dropped(db):
    seed(db)
    out = E.write_insight(db, "insight_hooks", "v1",
                          {"hook_type": "result_first"},
                          evidence=["v1", "made_up"], model=M,
                          prompt_version=P)
    assert out["written"] and out["kept"] == ["v1"]
    assert out["dropped"] == ["made_up"]
    row = db.execute("SELECT evidence_json, model FROM insight_hooks"
                     ).fetchone()
    assert json.loads(row[0]) == ["v1"] and row[1] == M


def test_an_insight_with_no_real_evidence_is_refused(db):
    seed(db)
    out = E.write_insight(db, "insight_hooks", "ghost", {"hook_type": "x"},
                          evidence=["also_ghost"], model=M,
                          prompt_version=P)
    assert not out["written"]
    assert db.execute("SELECT COUNT(*) FROM insight_hooks").fetchone()[0] == 0


def test_an_insight_must_be_signed(db):
    seed(db)
    with pytest.raises(ValueError):
        E.write_insight(db, "insight_hooks", "v1", {}, evidence=["v1"],
                        model="", prompt_version=P)


def test_unknown_insight_fields_are_refused(db):
    seed(db)
    with pytest.raises(ValueError):
        E.write_insight(db, "insight_hooks", "v1", {"views": 10 ** 9},
                        evidence=["v1"], model=M, prompt_version=P)


def test_a_pattern_needs_two_channels(db):
    seed(db)
    one = E.write_pattern(db, "mechanism Shorts win", applies_to="short",
                          supporting=["v2", "v3"], model=M,
                          prompt_version=P)
    assert not one["written"] and one["channels"] == ["UC_b"]
    two = E.write_pattern(db, "mechanism Shorts win", applies_to="short",
                          supporting=["v1", "v2", "nope"], model=M,
                          prompt_version=P)
    assert two["written"] and two["channels"] == ["UC_a", "UC_b"]
    assert two["dropped"] == ["nope"]


# --------------------------------------------------------------- checkers

def failed(checks):
    return {c["name"] for c in checks if not c["ok"]}


def test_raw_checker_passes_on_clean_rows(db):
    seed(db)
    assert failed(C.raw(db)) == set()


def test_raw_checker_on_an_empty_database(db):
    assert "videos_present" in failed(C.raw(db))


def test_raw_checker_catches_broken_rows(db):
    seed(db, videos=(("v1", "UC_a", 1, 900.0),))
    db.execute("INSERT INTO raw_videos (run_id, video_id, channel_id, "
               "is_short, fetched_at) VALUES ('r1', 'v9', 'UC_x', 0, 1)")
    db.execute("INSERT INTO raw_video_metrics (run_id, video_id, views, "
               "fetched_at) VALUES ('r1', 'nobody', -1, 1)")
    assert failed(C.raw(db)) == {"shorts_plausible", "channels_known",
                                 "metrics_linked", "metrics_sane"}


def test_measured_checker_keeps_formats_apart(db):
    seed(db)
    perf(db, "v1", "long")
    perf(db, "v2", "long")               # v2 is a Short in raw
    perf(db, "zz", "short", outlier=-1)  # not in raw, negative
    assert failed(C.measured(db)) == {"formats_kept_apart",
                                      "measured_linked", "scores_sane"}


def test_insight_checker_catches_rows_written_around_the_rules(db):
    seed(db)
    db.execute("INSERT INTO insight_hooks (video_id, model, prompt_version,"
               " evidence_json) VALUES ('v1', '', 'v1', '[\"ghost\"]')")
    db.execute("INSERT INTO insight_audience (video_id, model, "
               "prompt_version, evidence_json) VALUES ('v2', 'm', 'v1', "
               "'[]')")
    db.execute("INSERT INTO insight_patterns VALUES ('p', 's', 'short', "
               "'[\"UC_a\"]', '[\"v1\"]', NULL, NULL, 'm', 'v1', "
               "'[\"v1\"]', 0)")
    assert failed(C.insight(db)) == {"signed", "cited", "citations_real",
                                     "patterns_cross_channel"}


# ----------------------------------------------------------- orchestrator

def test_eight_analysts_each_with_readers():
    assert [a.number for a in O.ANALYSTS] == list(range(1, 9))
    assert all(a.layer in O.LAYERS and a.consumers for a in O.ANALYSTS)
    every = {t for a in O.ANALYSTS for t in a.writes}
    assert every <= set(D.RAW_TABLES + D.MEASURED_TABLES + D.INSIGHT_TABLES)


def test_unbuilt_analysts_are_skipped_and_raw_checker_stops_the_run(db):
    out = O.run(db, emit=lambda *_: None)
    assert not out["ok"]
    assert [e["who"] for e in out["log"]] == ["Channel Researcher",
                                              "raw checker"]
    assert out["log"][0]["skipped"]
    logged = db.execute("SELECT COUNT(*) FROM analysis_runs").fetchone()[0]
    assert logged == 2


def test_built_steps_run_layer_by_layer(db):
    def collect(d):
        seed(d)
        return [C.check("fetched", True, "3 videos")]

    def score(d):
        for vid, fmt in (("v1", "long"), ("v2", "short"), ("v3", "long")):
            perf(d, vid, fmt)
        return [C.check("scored", True, "3")]

    out = O.run(db, {1: collect, 2: score}, emit=lambda *_: None,
                stop_after="measured")
    assert out["ok"]
    ran = [e["who"] for e in out["log"] if not e["skipped"]]
    assert ran == ["Channel Researcher", "raw checker",
                   "Video Performance Analyst", "measured checker"]


def test_a_failing_step_stops_its_layer(db):
    out = O.run(db, {1: lambda d: [C.check("fetched", False, "blocked")]},
                emit=lambda *_: None)
    assert not out["ok"] and len(out["log"]) == 1


# -------------------------------------------------------------- boundaries

def test_production_never_imports_research():
    offenders = []
    for folder in ("server", "pipeline"):
        for f in (ROOT / folder).rglob("*.py"):
            text = f.read_text(encoding="utf-8", errors="ignore")
            if "import research" in text or "from research" in text:
                offenders.append(str(f.relative_to(ROOT)))
    assert offenders == []


def test_channel_list_is_valid():
    cfg = json.loads((ROOT / "research" / "channels.json").read_text(
        encoding="utf-8"))
    handles = [c["handle"] for c in cfg["channels"]]
    assert len(handles) == 7 and all(h.startswith("@") for h in handles)
    assert len(set(handles)) == len(handles)


def test_cli_init_status_check(tmp_path, capsys):
    path = str(tmp_path / "r.db")
    assert cli(["init", "--db", path]) == 0
    assert cli(["status", "--db", path]) == 0
    assert "raw_videos" in capsys.readouterr().out
    assert cli(["check", "--db", path]) == 1      # empty: nothing collected
    assert cli(["analysts"]) == 0
