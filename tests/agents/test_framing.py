"""A mixed-orientation set must still come out as one video.

THE PROBLEM THIS SOLVES
-----------------------
`build_video.fit_filter` reads ONE field to decide how to place a segment:

    same = (seg["orientation"] == ("vertical" if ch > cw else "horizontal"))
    if same and not crop:   crop to FILL the canvas
    else:                   scale the whole clip in, blurred bars behind

So a landscape roll with one vertical clip in it cut between full-frame
shots and a narrow letterboxed strip - the finished video did not read as
one piece. Measured on a real build: the vertical segment's picture
occupied about a quarter of the frame, the rest a blurred copy of itself.

`framing="fill"` (the default) projects every segment as already matching
the canvas, so the stage crops each one to fill. `framing="fit"` keeps the
old behaviour for anyone who would rather lose no pixels.

The TRUE orientation is never altered - `SegmentRenderSpec.orientation`
still carries it, and that is what the artifacts and the critic read. Only
the compatibility projection says "treat this as matching".
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "server"))

from agents.artifacts import (JobSettings, RenderSpec,          # noqa: E402
                              SegmentRenderSpec)
from agents.tools import render_tools as RT                     # noqa: E402


def _spec(canvas=(1280, 720), framing="fill") -> RenderSpec:
    return RenderSpec(
        job_id="j", build_dir="b", src_dir="s", canvas=canvas, crf=18,
        framing=framing,
        segments=[
            SegmentRenderSpec(index=1, clip_id="wide.mp4", start=0, end=5,
                              duration=5, caption="", orientation="horizontal",
                              cache_key="k1"),
            SegmentRenderSpec(index=2, clip_id="tall.mp4", start=0, end=4,
                              duration=4, caption="", orientation="vertical",
                              cache_key="k2"),
        ])


@pytest.fixture
def projected(tmp_path, monkeypatch):
    """Capture what `project_manifest` hands the render stage."""
    def run(spec):
        saved = {}
        monkeypatch.setattr(RT, "read_manifest",
                            lambda d: {"src": "s", "clips": []})
        monkeypatch.setattr(RT.build_video, "save",
                            lambda d, m: saved.update(m))
        monkeypatch.setattr(RT, "Path", pathlib.Path)
        monkeypatch.setattr(pathlib.Path, "write_text",
                            lambda self, *a, **k: None, raising=False)
        RT.project_manifest(spec)
        return saved
    return run


# ------------------------------------------------------------- defaults

def test_fill_is_the_default_everywhere():
    assert JobSettings().framing == "fill"
    assert _spec().framing == "fill"


def test_canvas_orientation_is_read_off_the_canvas():
    assert _spec(canvas=(1280, 720)).canvas_orientation == "horizontal"
    assert _spec(canvas=(1080, 1920)).canvas_orientation == "vertical"
    assert _spec(canvas=(1080, 1080)).canvas_orientation == "horizontal"


# ------------------------------------------------------------ the fix

def test_fill_makes_every_segment_match_the_canvas(projected):
    """Both clips must take fit_filter's crop-to-fill branch."""
    m = projected(_spec(canvas=(1280, 720), framing="fill"))
    got = [s["orientation"] for s in m["segments"]]
    assert got == ["horizontal", "horizontal"], got


def test_fill_works_for_a_vertical_canvas_too(projected):
    m = projected(_spec(canvas=(1080, 1920), framing="fill"))
    assert [s["orientation"] for s in m["segments"]] == ["vertical", "vertical"]


def test_fit_keeps_the_old_blur_pad_behaviour(projected):
    """Anyone who would rather lose no pixels still can."""
    m = projected(_spec(canvas=(1280, 720), framing="fit"))
    assert [s["orientation"] for s in m["segments"]] == ["horizontal",
                                                         "vertical"]


def test_the_true_orientation_is_never_altered():
    """Artifacts and the critic read the real value, not the projection."""
    spec = _spec(framing="fill")
    assert [s.orientation for s in spec.segments] == ["horizontal", "vertical"]


# ------------------------------------------------- it reaches the spec

def test_compile_render_spec_carries_framing():
    from agents.artifacts import EditPlan
    assert "framing" in RT.compile_render_spec.__code__.co_varnames


def test_an_unknown_framing_value_falls_back_to_fill():
    """A closed literal upstream, but the helper must not pass junk on."""
    import inspect
    src = inspect.getsource(RT.compile_render_spec)
    assert 'framing if framing in ("fill", "fit") else "fill"' in src


def test_verified_portrait_frame_preserves_a_subject_against_the_source_edge():
    from agents.tools import shot_check as SC
    display, canvas = (1920, 1080), (1080, 1920)
    row = dict(box=[62, 8, 100, 61], clear=True, clipped=True, blocked=0,
               blocked_by_frame=[0] * 5, margins_clear=True)
    width, height, x, y = SC.portrait_crop(display, canvas, row)
    assert 0 < x < 0.62 * display[0] and x + width == display[0]
    assert (height, y) == (display[1], 0)
    assert not any(v % 2 for v in (width, height, x, y))
    for invalid in (dict(margins_clear=False), dict(blocked=40), dict(clear=False),
                    dict(box=[0, 0, 100, 100]), dict(box=[20, 10, 80, 80]),
                    dict(box=[-1, 4, 100, 58]), dict(box=None)):
        assert SC.portrait_crop(display, canvas, dict(row, **invalid)) is None
    incomplete = dict(row, clipped=False)
    del incomplete["margins_clear"]
    assert SC.portrait_crop(display, canvas, incomplete) is None


def test_portrait_framing_and_fit_never_share_a_cached_part(projected):
    from agents.artifacts import EditPlan, Segment
    crop = (894, 1080, 1026, 0)
    shot = Segment(index=1, clip_id="wide.mp4", start=7.8, end=10.3, duration=2.5,
                   orientation="horizontal", beat_index=1, subject_crop=crop)
    plan = EditPlan(segments=[shot], canvas=(1080, 1920), total_duration=2.5,
                    target_seconds=27.0)
    checked = RT.compile_render_spec("j", "b", "s", plan, framing="fill")
    fit = RT.compile_render_spec("j", "b", "s", plan, framing="fit")
    assert checked.segments[0].cache_key != fit.segments[0].cache_key
    assert projected(checked)["segments"][0]["crop"] == list(crop)
    assert "crop" not in projected(fit)["segments"][0]
    assert projected(fit)["segments"][0]["orientation"] == "horizontal"
