"""The research database: raw -> measured -> insight -> playbook.

WHAT EACH LAYER IS FOR
----------------------
  raw       what YouTube showed us, exactly as fetched, with when and how.
            Append-only, and the database enforces it: an UPDATE or DELETE
            on a raw table raises. A bug further down is fixed by rebuilding
            from here, never by editing here. Numbers are snapshots - the
            same video fetched on two days is two rows, which is how growth
            is measured.
  measured  numbers computed by code from raw (outlier score, cuts per
            minute, loudness). Reproducible: drop the layer, run it again,
            get the same rows.
  insight   what a model made of the measured data. Every row names the
            model and the prompt version, and cites the videos it is based
            on. A citation that is not in raw_videos is dropped; a row left
            with no citation is not written.
  playbook  the one versioned file production agents read.

Production never imports this module. Storage is one SQLite file - the
standard library's - like server/datalayers.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA_VERSION = 2

RAW_TABLES = ("raw_fetch_runs", "raw_channels", "raw_videos",
              "raw_video_metrics", "raw_transcripts", "raw_comments",
              "raw_thumbnails", "raw_media")
MEASURED_TABLES = ("measured_performance", "measured_visual",
                   "measured_audio", "measured_thumbnail")
INSIGHT_TABLES = ("insight_hooks", "insight_visual_patterns",
                  "insight_audio_patterns", "insight_titles_thumbs",
                  "insight_audience", "insight_patterns")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

-- ------------------------------------------------------------------ raw
CREATE TABLE IF NOT EXISTS raw_fetch_runs (
  run_id TEXT PRIMARY KEY, started_at REAL, ended_at REAL, tool TEXT,
  tool_version TEXT, target TEXT, ok INTEGER, error TEXT);
CREATE TABLE IF NOT EXISTS raw_channels (
  run_id TEXT NOT NULL REFERENCES raw_fetch_runs(run_id)
  DEFERRABLE INITIALLY DEFERRED,
  channel_id TEXT NOT NULL, handle TEXT, title TEXT, country TEXT,
  subscribers_text TEXT, subscribers INTEGER, total_views INTEGER,
  video_count INTEGER, description TEXT, fetched_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS raw_videos (
  run_id TEXT NOT NULL REFERENCES raw_fetch_runs(run_id)
  DEFERRABLE INITIALLY DEFERRED,
  video_id TEXT NOT NULL, channel_id TEXT NOT NULL, title TEXT,
  description TEXT, tags_json TEXT, duration_s REAL, is_short INTEGER,
  published_at TEXT, chapters_json TEXT, info_json_path TEXT,
  fetched_at REAL NOT NULL, tab TEXT, list_position INTEGER);
CREATE TABLE IF NOT EXISTS raw_video_metrics (
  run_id TEXT NOT NULL REFERENCES raw_fetch_runs(run_id)
  DEFERRABLE INITIALLY DEFERRED,
  video_id TEXT NOT NULL, views INTEGER, likes INTEGER, comments INTEGER,
  fetched_at REAL NOT NULL, source TEXT CHECK (source IN
  ('listing','video')));
CREATE TABLE IF NOT EXISTS raw_transcripts (
  run_id TEXT NOT NULL REFERENCES raw_fetch_runs(run_id)
  DEFERRABLE INITIALLY DEFERRED,
  video_id TEXT NOT NULL, source TEXT CHECK (source IN
  ('manual','auto','whisper')), language TEXT, segments_json TEXT,
  fetched_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS raw_comments (
  run_id TEXT NOT NULL REFERENCES raw_fetch_runs(run_id)
  DEFERRABLE INITIALLY DEFERRED,
  video_id TEXT NOT NULL, comment_id TEXT NOT NULL, author_hash TEXT,
  text TEXT, likes INTEGER, reply_count INTEGER, published_at TEXT,
  fetched_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS raw_thumbnails (
  run_id TEXT NOT NULL REFERENCES raw_fetch_runs(run_id)
  DEFERRABLE INITIALLY DEFERRED,
  video_id TEXT NOT NULL, url TEXT, path TEXT, width INTEGER,
  height INTEGER, sha256 TEXT, fetched_at REAL NOT NULL);
CREATE TABLE IF NOT EXISTS raw_media (
  run_id TEXT NOT NULL REFERENCES raw_fetch_runs(run_id)
  DEFERRABLE INITIALLY DEFERRED,
  video_id TEXT NOT NULL, path TEXT, resolution TEXT, duration_s REAL,
  sha256 TEXT, fetched_at REAL NOT NULL, delete_after REAL);

CREATE INDEX IF NOT EXISTS ix_raw_videos ON raw_videos(video_id);
CREATE INDEX IF NOT EXISTS ix_raw_metrics ON raw_video_metrics(video_id);

-- ------------------------------------------------------------- measured
CREATE TABLE IF NOT EXISTS measured_performance (
  video_id TEXT PRIMARY KEY, channel_id TEXT, format TEXT CHECK (format IN
  ('short','long')), window_videos INTEGER, views INTEGER, outlier_x REAL,
  breakout INTEGER, views_per_day REAL, rank_in_channel INTEGER,
  computed_at REAL);
CREATE TABLE IF NOT EXISTS measured_visual (
  video_id TEXT PRIMARY KEY, cuts_per_min REAL, median_shot_s REAL,
  shot_lengths_json TEXT, motion_curve_json TEXT, speed_ramp_count INTEGER,
  text_on_screen_ratio REAL, computed_at REAL);
CREATE TABLE IF NOT EXISTS measured_audio (
  video_id TEXT PRIMARY KEY, lufs REAL, speech_ratio REAL, bpm REAL,
  beat_on_cut_ratio REAL, music_credit TEXT, sfx_events_json TEXT,
  computed_at REAL);
CREATE TABLE IF NOT EXISTS measured_thumbnail (
  video_id TEXT PRIMARY KEY, dominant_colours_json TEXT, brightness REAL,
  has_face INTEGER, text_area_ratio REAL, computed_at REAL);

-- -------------------------------------------------------------- insight
CREATE TABLE IF NOT EXISTS insight_hooks (
  video_id TEXT PRIMARY KEY, hook_type TEXT, hook_text TEXT,
  first_frame_desc TEXT, seconds_to_payoff REAL, model TEXT NOT NULL,
  prompt_version TEXT NOT NULL, evidence_json TEXT NOT NULL,
  created_at REAL);
CREATE TABLE IF NOT EXISTS insight_visual_patterns (
  video_id TEXT PRIMARY KEY, beats_json TEXT, reveal_at_s REAL,
  model TEXT NOT NULL, prompt_version TEXT NOT NULL,
  evidence_json TEXT NOT NULL, created_at REAL);
CREATE TABLE IF NOT EXISTS insight_audio_patterns (
  video_id TEXT PRIMARY KEY, music_role TEXT, sfx_style TEXT,
  model TEXT NOT NULL, prompt_version TEXT NOT NULL,
  evidence_json TEXT NOT NULL, created_at REAL);
CREATE TABLE IF NOT EXISTS insight_titles_thumbs (
  video_id TEXT PRIMARY KEY, title_pattern TEXT, thumb_traits_json TEXT,
  model TEXT NOT NULL, prompt_version TEXT NOT NULL,
  evidence_json TEXT NOT NULL, created_at REAL);
CREATE TABLE IF NOT EXISTS insight_audience (
  video_id TEXT PRIMARY KEY, themes_json TEXT, top_requests_json TEXT,
  model TEXT NOT NULL, prompt_version TEXT NOT NULL,
  evidence_json TEXT NOT NULL, created_at REAL);
CREATE TABLE IF NOT EXISTS insight_patterns (
  pattern_id TEXT PRIMARY KEY, statement TEXT NOT NULL,
  applies_to TEXT CHECK (applies_to IN ('short','long','both')),
  channels_json TEXT NOT NULL, supporting_videos_json TEXT NOT NULL,
  effect_size REAL, confidence REAL, model TEXT NOT NULL,
  prompt_version TEXT NOT NULL, evidence_json TEXT NOT NULL,
  created_at REAL);

-- --------------------------------------------------------------- output
CREATE TABLE IF NOT EXISTS analysis_runs (
  run_id TEXT, layer TEXT, analyst TEXT, started_at REAL, ended_at REAL,
  ok INTEGER, rows INTEGER, checks_json TEXT);
CREATE TABLE IF NOT EXISTS playbooks (
  version INTEGER PRIMARY KEY, created_at REAL, json TEXT, markdown TEXT,
  source_run_ids_json TEXT);
"""


def _append_only_triggers() -> str:
    out = []
    for t in RAW_TABLES:
        for op in ("UPDATE", "DELETE"):
            out.append(
                f"CREATE TRIGGER IF NOT EXISTS {t}_no_{op.lower()} "
                f"BEFORE {op} ON {t} BEGIN SELECT RAISE(ABORT, "
                f"'{t} is append-only'); END;")
    return "\n".join(out)


# Columns added after version 1. Raw keeps its rows: the columns are added
# empty. Derived tables are simply rebuilt.
_V2_COLUMNS = (("raw_videos", "tab", "TEXT"),
               ("raw_videos", "list_position", "INTEGER"),
               ("raw_video_metrics", "source", "TEXT"))


def _migrate(db) -> None:
    row = db.execute("SELECT value FROM meta WHERE key='schema_version'"
                     ).fetchone()
    if row is None or int(row[0]) >= SCHEMA_VERSION:
        return
    for table, col, kind in _V2_COLUMNS:
        have = {r[1] for r in db.execute(f"PRAGMA table_info({table})")}
        if col not in have:
            db.execute(f"ALTER TABLE {table} ADD COLUMN {col} {kind}")
    db.execute("DROP TABLE IF EXISTS measured_performance")
    db.executescript(SCHEMA)
    db.execute("UPDATE meta SET value=? WHERE key='schema_version'",
               (str(SCHEMA_VERSION),))


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (or create) the research database with every table in place."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(str(path))
    db.row_factory = sqlite3.Row
    db.execute("PRAGMA foreign_keys = ON")
    has_meta = db.execute("SELECT 1 FROM sqlite_master WHERE name='meta'"
                          ).fetchone()
    if has_meta:
        _migrate(db)
    db.executescript(SCHEMA)
    db.executescript(_append_only_triggers())
    db.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)",
               (str(SCHEMA_VERSION),))
    db.commit()
    return db


def clear_layer(db, tables) -> None:
    """Empty a derived layer so it can be rebuilt from raw. Raw refuses."""
    for t in tables:
        if t in RAW_TABLES:
            raise ValueError(f"{t} is raw and is never cleared")
        db.execute(f"DELETE FROM {t}")
    db.commit()


__all__ = ["INSIGHT_TABLES", "MEASURED_TABLES", "RAW_TABLES",
           "SCHEMA_VERSION", "clear_layer", "connect"]
