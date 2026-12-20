"""The temporal scan's coverage is configurable; defaults are unchanged."""
from agents.tools import temporal


def test_defaults_match_the_original_budget(monkeypatch):
    for k in ("AT_TEMPORAL_STRIPS", "AT_TEMPORAL_TOTAL_STRIPS", "AT_TEMPORAL_SECONDS"):
        monkeypatch.delenv(k, raising=False)
    assert temporal.strip_settings() == (12, 24, 740)
    assert temporal.strip_budget(1) == 12
    assert temporal.strip_budget(2) == 12
    assert temporal.strip_budget(3) == 8


def test_long_footage_can_be_scanned_more_densely(monkeypatch):
    monkeypatch.setenv("AT_TEMPORAL_STRIPS", "48")
    monkeypatch.setenv("AT_TEMPORAL_TOTAL_STRIPS", "96")
    assert temporal.strip_budget(2) == 48
    assert temporal.strip_budget(1) == 48


def test_bad_or_extreme_values_are_bounded(monkeypatch):
    monkeypatch.setenv("AT_TEMPORAL_STRIPS", "lots")
    monkeypatch.setenv("AT_TEMPORAL_TOTAL_STRIPS", "100000")
    monkeypatch.setenv("AT_TEMPORAL_SECONDS", "5")
    per, total, secs = temporal.strip_settings()
    assert (per, total, secs) == (12, 192, 60)
