"""Small models in a wide frame are judged again on a crop before a drop.

Evidence (3 Dec 2026 footage, job sir-20261203-long2): the preflight judged
1920 px frames at 144 px high; a LEGO part held in the fingers was a few
pixels wide and 11 of 15 shots were dropped as hidden, although the full-size
frames showed the part and the fitting. Hands doing the build are the subject
of a build video; hands that genuinely cover the model are still dropped,
because the verdict on the re-check uses the unchanged rules.
"""
from __future__ import annotations

from unittest.mock import Mock

import pytest

from agents.artifacts import Segment
from agents.tools import shot_check as SC
from test_shot_check import Span


def _shot(i, beat=None):
    return Segment(index=i, clip_id="a.mp4", start=10.0 * i, end=10.0 * i + 4,
                   duration=4.0, orientation="horizontal", beat_index=beat)


def _setup(monkeypatch, first, second=None):
    monkeypatch.setenv("AT_SHOT_CHECK", "1")
    calls = []

    def strip(path, times, **kw):
        calls.append(kw)
        return b"\xff\xd8" + b"x" * 800

    monkeypatch.setattr(SC, "strip_jpeg", strip)
    ctx, clips = Mock(), Mock()
    clips.canvas = (1920, 1080)
    clips.by_id.return_value.technical.display = (1920, 1080)
    replies = [({"shots": first}, None)] + ([({"shots": second}, None)] if second else [])
    ctx.llm.complete_json.side_effect = replies
    return ctx, clips, calls


SMALL = [44, 48, 56, 62]          # a part 12% x 14% of the frame
OK = {"clear": True, "blocked": 5, "blocked_by_frame": [5] * 5, "box": [10, 10, 90, 90],
      "progress": True, "result": True}


def test_small_part_misread_as_hidden_is_kept_when_the_crop_shows_it(monkeypatch):
    misread = {"clear": False, "blocked": 70, "blocked_by_frame": [70] * 5, "box": SMALL}
    crop_view = {"clear": True, "blocked": 15, "blocked_by_frame": [15, 20, 10, 15, 10],
                 "progress": True, "same_step": True}
    ctx, clips, calls = _setup(monkeypatch, [OK, misread, OK], [crop_view])
    span = Span()
    kept = SC.review_selection(ctx, span, clips, [_shot(1, 1), _shot(2, 2), _shot(3, 3)], {})
    assert [s.index for s in kept] == [1, 2, 3]
    assert ctx.llm.complete_json.call_count == 2
    zoomed = [kw for kw in calls if kw.get("crop")]
    assert len(zoomed) == 1 and zoomed[0]["tile"] == SC.RECHECK_TILE
    w, h, x, y = zoomed[0]["crop"]
    assert all(v % 2 == 0 for v in (w, h, x, y))
    assert x + w <= 1920 and y + h <= 1080 and w < 1920 / 2
    assert any("re-checked" in n for n in span.notes)


def test_hands_that_really_hide_the_model_are_still_dropped(monkeypatch):
    misread = {"clear": False, "blocked": 70, "blocked_by_frame": [70] * 5, "box": SMALL}
    still_hidden = {"clear": False, "blocked": 65, "blocked_by_frame": [60, 70, 65, 60, 70],
                    "progress": False}
    ctx, clips, _ = _setup(monkeypatch, [OK, misread, OK], [still_hidden])
    kept = SC.review_selection(ctx, Span(), clips, [_shot(1, 1), _shot(2, 2), _shot(3, 3)], {})
    assert [s.index for s in kept] == [1, 3]


def test_a_large_model_is_not_asked_again(monkeypatch):
    hidden_big = {"clear": False, "blocked": 70, "blocked_by_frame": [70] * 5,
                  "box": [20, 10, 80, 90]}
    ctx, clips, calls = _setup(monkeypatch, [OK, hidden_big, OK])
    kept = SC.review_selection(ctx, Span(), clips, [_shot(1, 1), _shot(2, 2), _shot(3, 3)], {})
    assert [s.index for s in kept] == [1, 3]
    assert ctx.llm.complete_json.call_count == 1
    assert not any(kw.get("crop") for kw in calls)


def test_the_recheck_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("AT_SMALL_SUBJECT_RECHECK", "off")
    misread = {"clear": False, "blocked": 70, "blocked_by_frame": [70] * 5, "box": SMALL}
    ctx, clips, _ = _setup(monkeypatch, [OK, misread, OK])
    kept = SC.review_selection(ctx, Span(), clips, [_shot(1, 1), _shot(2, 2), _shot(3, 3)], {})
    assert [s.index for s in kept] == [1, 3]
    assert ctx.llm.complete_json.call_count == 1


def test_a_failed_recheck_leaves_the_first_verdict(monkeypatch):
    misread = {"clear": False, "blocked": 70, "blocked_by_frame": [70] * 5, "box": SMALL}
    ctx, clips, _ = _setup(monkeypatch, [OK, misread, OK], [{"clear": True}])  # no panels
    kept = SC.review_selection(ctx, Span(), clips, [_shot(1, 1), _shot(2, 2), _shot(3, 3)], {})
    assert [s.index for s in kept] == [1, 3]


@pytest.mark.parametrize("box,expected", [
    (None, None), ([1, 2, 3], None), (["a", 1, 2, 3], None),
    ([50, 50, 50, 60], None),            # zero width
    ([10, 10, 60, 30], None),            # wide enough to judge already
])
def test_subject_crop_rejects_what_it_cannot_use(box, expected):
    assert SC.subject_crop(box, (1920, 1080)) == expected


def test_subject_crop_at_the_frame_edge_stays_inside():
    w, h, x, y = SC.subject_crop([90, 88, 99, 99], (1920, 1080))
    assert x + w <= 1920 and y + h <= 1080 and x >= 0 and y >= 0
    assert abs(w / h - 16 / 9) < 0.02
