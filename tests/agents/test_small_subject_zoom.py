"""Small LEGO subjects are framed tighter, never cut off."""

from agents.tools import shot_check as S


def test_zoom_steps_follow_how_much_of_the_frame_the_model_fills():
    assert S.small_subject_zoom([40, 40, 60, 62]) == S.DETAIL_ZOOM      # 22%
    assert S.small_subject_zoom([25, 20, 75, 70]) == S.STANDARD_ZOOM    # 50%
    assert S.small_subject_zoom([10, 5, 90, 95]) is None                # fills it
    assert S.small_subject_zoom(None) is None
    assert S.small_subject_zoom([1, 1, 2, 2]) is None                   # untrustworthy


def test_crop_keeps_canvas_shape_and_the_whole_model(monkeypatch):
    monkeypatch.delenv("AT_SUBJECT_ZOOM", raising=False)
    box = [42, 38, 58, 60]
    w, h, x, y = S.small_subject_crop((1920, 1080), (1920, 1080), box)
    assert abs(w / h - 16 / 9) < 0.01
    assert 1920 / w <= S.DETAIL_ZOOM + 0.01 and 1920 / w >= 1.08
    assert x <= 0.42 * 1920 and x + w >= 0.58 * 1920
    assert y <= 0.38 * 1080 and y + h >= 0.60 * 1080
    assert 0 <= x and x + w <= 1920 and 0 <= y and y + h <= 1080


def test_a_model_near_the_edge_is_kept_inside_the_crop():
    box = [2, 30, 20, 55]
    w, h, x, y = S.small_subject_crop((1920, 1080), (1920, 1080), box)
    assert x == 0 and x + w >= 0.20 * 1920


def test_switch_off_and_orientation_mismatch(monkeypatch):
    box = [42, 38, 58, 60]
    assert S.small_subject_crop((1080, 1920), (1920, 1080), box) is None
    monkeypatch.setenv("AT_SUBJECT_ZOOM", "off")
    assert S.small_subject_crop((1920, 1080), (1920, 1080), box) is None
