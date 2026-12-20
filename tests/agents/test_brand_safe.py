"""No toy or media brand names in what the pipeline publishes (20 Dec 2026)."""
from __future__ import annotations

import pytest

from agents.artifacts import Segment
from agents.tools import brand_safe as BS


@pytest.mark.parametrize("raw,clean", [
    ("LEGO WeDo 2.0 Airplane Build: Smarthub, Motor and Yellow Propeller",
     "Brick Airplane Build: Smarthub, Motor and Yellow Propeller"),
    ("Powering up a WeDo 2.0 LEGO car and adding a ramp",
     "Powering up a brick car and adding a ramp"),
    ("Alpha Titans: LEGO and robotics builds.", "Alpha Titans: Brick and robotics builds."),
    ("built entirely from LEGO", "built entirely from bricks"),
    ("A LEGO brick tower", "A brick tower"),
    ("Iron Man mech from LEGO bricks", "Mech from bricks"),
    ("LEGO Technic Gearbox Build", "Brick Gearbox Build"),
    ("SPIKE Prime robot arm", "Robot arm"),
    ("#LEGO #LEGORobotics #Mechanism #LEGOBuild #AlphaTitans #LEGOTechnic",
     "#Bricks #Robotics #Mechanism #BrickBuild #AlphaTitans"),
])
def test_brand_names_are_removed(raw, clean):
    assert BS.scrub(raw) == clean


@pytest.mark.parametrize("text", [
    "Can a car become a plane?", "Gear train with a yellow propeller", "", "Brick by brick",
])
def test_brand_free_text_is_untouched(text):
    assert BS.scrub(text) == text


def test_only_public_fields_change():
    obj = {"title": "LEGO car", "file": "C:/x/LEGO.mp4", "file_sha256": "lego",
           "tags": ["lego", "lego build", "alpha titans", "lego technic"],
           "entries": [{"caption": "#LEGOBuild day", "item": "lego-1"}]}
    out = BS.scrub_obj(obj)
    assert out["title"] == "Brick car"
    assert out["file"] == obj["file"] and out["file_sha256"] == "lego"
    assert out["tags"] == ["brick", "brick build", "alpha titans"]
    assert out["entries"][0] == {"caption": "#BrickBuild day", "item": "lego-1"}


def test_on_screen_captions_are_brand_free():
    seg = Segment(index=1, clip_id="a.mp4", start=0, end=2, duration=2,
                  orientation="horizontal", caption="Fitting the LEGO Technic gear")
    assert seg.caption == "Fitting the brick gear"


def test_extra_terms_and_switch(monkeypatch):
    monkeypatch.setenv("AT_BRAND_TERMS", "Smarthub")
    assert BS.scrub("Smarthub and motor") == "And motor"
    monkeypatch.setenv("AT_BRAND_SAFE", "off")
    assert BS.scrub("LEGO car") == "LEGO car"


def test_growth_pack_has_no_brand_names(tmp_path):
    from agents import growth
    pack = growth.build_pack("job", tmp_path, vertical=False, domain="LEGO robotics builds")
    text = str(pack).lower()
    assert "lego" not in text and "technic" not in text
    assert growth.CHANNEL_LINE in pack["description"]
