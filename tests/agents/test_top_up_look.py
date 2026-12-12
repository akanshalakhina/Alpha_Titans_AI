"""The length top-up looks at the moments it adds, and keeps the hook first.

16 Jul: a five-minute cut opened with seven shots of an empty table, all
added by the top-up on motion alone, and the director's chosen opening
became shot 8. A rejected window only moved the top-up to the one beside
it, which showed the same table.
"""

from __future__ import annotations

from test_target_duration import _clip, _seg

from agents.artifacts import ClipAnalysisSet
from agents.tools import select_tools as ST
from agents.tools import shot_check as SC


def _set(target):
    return ClipAnalysisSet(clips=[_clip("a.mov", 120.0, bias=1.0)],
                           orientation="horizontal", canvas=(1920, 1080),
                           target_seconds=target)


def _screen_by(look):
    """A stand-in look: windows every 6s, scored by `look(start)`."""
    calls = []

    def screen(clip, length, taken):
        calls.append(clip.clip_id)
        out = []
        t = 0.0
        while t + length <= clip.technical.duration:
            if not any(t < y and x < t + length for x, y in taken):
                out.append((t, t + length, 1.0, look(t)))
            t += length
        out.sort(key=lambda w: (-w[3], w[0]))
        return out
    screen.calls = calls
    return screen


def test_empty_moments_are_never_added():
    plan = [_seg(1, "a.mov", 90.0, 96.0)]
    empty = lambda t: 2.0 if t < 60 else 8.0      # first minute: empty table
    out, notes = ST.top_up_to_target(_set(30.0), plan, 30.0,
                                     screen=_screen_by(empty))
    added = out[1:]
    assert added and all(s.start >= 60 for s in added), \
        [(s.start, s.end) for s in added]
    assert any("not clearly visible" in n for n in notes)
    assert all("looked at" in s.reason for s in added)


def test_the_hook_stays_the_first_shot():
    plan = [_seg(1, "a.mov", 90.0, 96.0)]
    out, _ = ST.top_up_to_target(_set(40.0), plan, 40.0,
                                 screen=_screen_by(lambda t: 8.0))
    assert (out[0].start, out[0].end) == (90.0, 96.0)
    assert any(s.start < 90.0 for s in out[1:]), "earlier moments were added"


def test_a_clip_is_looked_at_once():
    screen = _screen_by(lambda t: 8.0)
    ST.top_up_to_target(_set(60.0), [_seg(1, "a.mov", 0.0, 6.0)], 60.0,
                        screen=screen)
    assert screen.calls == ["a.mov"]


def test_nothing_good_left_means_a_shorter_cut_not_an_empty_one():
    plan = [_seg(1, "a.mov", 90.0, 96.0)]
    out, notes = ST.top_up_to_target(_set(60.0), plan, 60.0,
                                     screen=_screen_by(lambda t: 1.0))
    assert out == plan
    assert any("shows the subject" in n for n in notes)


def test_when_it_cannot_look_the_motion_choice_is_used():
    plan = [_seg(1, "a.mov", 90.0, 96.0)]
    out, _ = ST.top_up_to_target(_set(30.0), plan, 30.0,
                                 screen=lambda clip, length, taken: None)
    assert len(out) > 1
    assert all("best unused window" in s.reason for s in out[1:])


def test_batches_never_hold_a_single_image():
    for n in range(0, 40):
        parts = SC._batches(n, SC.SCREEN_BATCH)
        assert sum(len(p) for p in parts) == (n if n >= 2 else 0)
        assert all(2 <= len(p) <= SC.SCREEN_BATCH for p in parts)
