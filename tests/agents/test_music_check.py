"""The editor's music check and the widened beat search."""

from __future__ import annotations

from agents import music_check as M
from agents.tools import score_tools as ST
from agents.artifacts import Music


def test_cut_sync_counts_cuts_on_the_beat():
    assert M._sync(120.0, [0.5, 1.0, 1.25]) == 2 / 3      # beat = 0.5s
    assert M._sync(0, [1.0]) == 0.0


def test_energy_fit_is_a_correlation():
    assert M._corr([1, 2, 3, 4], [2, 4, 6, 8]) > 0.99
    assert M._corr([1, 2, 3, 4], [8, 6, 4, 2]) < -0.99
    assert M._corr([1, 1, 1], [1, 2, 3]) == 0.0


def test_shape_from_manifest():
    total, marks, segs = M._shape({"segments": [
        {"start": 0, "end": 4, "duration": 4.0},
        {"start": 10, "end": 14, "duration": 4.0}]})
    assert marks == [3.6] and abs(total - 7.6) < 1e-6 and len(segs) == 2


def test_a_score_that_misses_the_cuts_searches_the_whole_band(tmp_path, monkeypatch):
    calls = []

    class Eng:
        def best_bpm(self, marks, lo, hi):
            calls.append((lo, hi))
            return (100.0, 0.14) if len(calls) == 1 else (110.0, 0.01)

        def render(self, *a, **k):
            return [0.0] * 10, 0

        def write_wav(self, path, buf, delay):
            open(path, "wb").write(b"RIFFfake")

    monkeypatch.setattr(ST, "_engine", lambda: Eng())
    _, plan = ST.compose(Music(mood="lofi", tempo_feel="moderate"), "j",
                         tmp_path / "s.wav", 30.0, [3.0, 6.0, 9.0])
    assert plan["bpm"] == 110.0 and "widened_from" in plan
    assert calls[1] == ST.TEMPO_BANDS["moderate"]
