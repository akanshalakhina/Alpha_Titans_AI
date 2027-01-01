"""Claude's scores must not all sound alike from one video to the next."""

from __future__ import annotations

import json
import wave
from types import SimpleNamespace

import pytest

from agents.tools import composer as C


def song(**over):
    raw = {"lead": "marimba", "bpm": 112, "parts": [
        {"shot": 1, "energy": 3, "chords": [[48, 52, 55], [53, 57, 60]],
         "melody": [72, 0, 76, 79, 0, 76, 74, 0], "kick": [0, 4], "snare": [2, 6]},
        {"shot": 2, "energy": 5, "chords": [[55, 59, 62]],
         "melody": [79, 0, 83, 86, 0, 83, 81, 0], "kick": [0, 3, 4], "snare": [2, 6]}]}
    raw.update(over)
    return C.validate(raw, 2)


def test_old_scores_without_the_new_fields_still_validate():
    s = song()
    assert (s.pad, s.bass, s.groove) == ("warm", "sub", "straight")


def test_unknown_sound_names_are_rejected():
    with pytest.raises(ValueError):
        song(pad="choir")


def test_the_same_reply_on_consecutive_days_comes_out_different():
    """Claude answering identically five days running must still give five
    different-sounding scores."""
    history, heard = [], []
    for day in range(5):
        s = C.vary(song(), f"day-{day}", history)
        heard.append((s.lead, s.pad, s.bass, s.groove, C.tonic(s)))
        history.append(C.fingerprint(s, f"day-{day}"))
    for a, b in zip(heard, heard[1:]):
        assert a[0] != b[0] and a[1] != b[1] and a[2] != b[2] and a[3] != b[3]
        assert a[4] != b[4], "same key two days running"
    for i in range(len(heard) - 3):
        assert len({h[0] for h in heard[i:i + 4]}) == 4, "a lead came back within 3 days"


def test_a_rerender_keeps_its_sound():
    history = []
    first = C.vary(song(), "job", history)
    history.append(C.fingerprint(first, "job"))
    history.append(C.fingerprint(song(lead="flute"), "other"))
    again = C.vary(song(lead="synth", pad="organ"), "job", history)
    assert (again.lead, again.pad, again.bass, again.groove) == \
        (first.lead, first.pad, first.bass, first.groove)
    assert C.tonic(again) == C.tonic(first)


def test_transpose_keeps_every_pitch_in_range():
    s = C.transpose(song(), 11)
    pitches = [n for p in s.parts for c in p.chords for n in c] + \
        [n for p in s.parts for n in p.melody if n]
    assert all(36 <= n <= 92 for n in pitches)
    assert C.tonic(s) == (C.tonic(song()) + 11) % 12


def test_history_round_trip_and_bad_file(tmp_path):
    path = tmp_path / "h.json"
    path.write_text("nope", encoding="utf-8")
    assert C.load_history(path) == []
    C.remember(song(), "a", path)
    C.remember(song(lead="flute"), "b", path)
    C.remember(song(lead="bells"), "a", path)
    rows = C.load_history(path)
    assert [r["job"] for r in rows] == ["b", "a"] and rows[-1]["lead"] == "bells"


@pytest.mark.parametrize("groove", C.GROOVES)
@pytest.mark.parametrize("bass", C.BASSES)
def test_every_groove_and_bass_arranges_inside_the_cut(groove, bass):
    s = song(groove=groove, bass=bass)
    notes = C.arrange(s, 6.0, [3.0])
    assert notes and all(0 <= at < 6.0 and at + ln <= 6.0 + 1e-9
                         for at, ln, *_ in notes)
    assert any(ch == 2 for _, _, ch, _, _ in notes)


def test_pad_none_plays_no_pad():
    assert not any(ch == 1 for _, _, ch, _, _ in C.arrange(song(pad="none"), 4.0, [2.0]))


def test_grooves_really_differ():
    kicks = {}
    for g in C.GROOVES:
        kicks[g] = tuple(round(at, 3) for at, _, ch, key, _ in
                         C.arrange(song(groove=g), 4.0, [2.0]) if ch == 9 and key == 36)
    swing_lead = [at for at, _, ch, *_ in C.arrange(song(groove="swing"), 4.0, [2.0]) if ch == 0]
    straight_lead = [at for at, _, ch, *_ in C.arrange(song(), 4.0, [2.0]) if ch == 0]
    assert len(set(kicks.values())) >= 3
    assert swing_lead != straight_lead


@pytest.mark.parametrize("lead", C.LEADS)
def test_every_lead_renders_audible_audio(lead, tmp_path):
    s = song(lead=lead, pad="strings", bass="walking", groove="swing")
    out, info = C.render(s, tmp_path, 3.0, [1.5], lambda _l: None)
    with wave.open(str(out)) as w:
        frames = w.readframes(w.getnframes())
    assert info["lead"] == lead and info["groove"] == "swing"
    assert max(abs(int.from_bytes(frames[i:i + 2], "little", signed=True))
               for i in range(0, len(frames), 2000)) > 1000
    assert (tmp_path / "_composition.mid").read_bytes().startswith(b"MThd")


def test_request_tells_claude_the_recent_scores_and_records_this_one(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_SCORE_HISTORY", str(tmp_path / "h.json"))
    C.remember(song(lead="flute", pad="organ", groove="swing"), "yesterday")
    seen = {}

    class LLM:
        def compose_json(self, prompt):
            seen["prompt"] = prompt
            raw = json.loads(json.dumps(song(lead="flute", pad="organ").model_dump()))
            return raw, SimpleNamespace(tokens_in=1, tokens_out=1, usd=0.0)

    segs = [SimpleNamespace(reason="step"), SimpleNamespace(reason="demo")]
    spec = SimpleNamespace(job_id="today", segments=segs)
    music = SimpleNamespace(sonic_direction="x", mood="bright", instrumentation=[],
                            energy_arc="rise", avoid=[])
    span = SimpleNamespace(llm=lambda *a: None)
    got, _ = C.request(LLM(), spec, music, [2.0], lambda _l: None, span)
    assert "flute, pad organ" in seen["prompt"]
    assert "112 BPM, marimba" not in seen["prompt"]
    assert got.lead != "flute" and got.pad != "organ"
    assert [r["job"] for r in C.load_history()] == ["yesterday", "today"]


# ------------------------------------------------- music follows the video

def _spec(captions, durations, job="j"):
    segs = [SimpleNamespace(index=i + 1, reason=f"step {i + 1}", caption=c,
                            beat_index=None, duration=d)
            for i, (c, d) in enumerate(zip(captions, durations))]
    return SimpleNamespace(job_id=job, segments=segs, build_dir="does-not-exist")


def test_roles_mark_the_hook_milestones_and_reveal():
    spec = _spec(["", "", "Arms on", "", ""], [3, 3, 3, 3, 4])
    assert C.shot_roles(spec) == ["hook", "build", "milestone", "build", "reveal"]


def test_tempo_hint_follows_shot_length():
    assert C.suggested_bpm([2.0] * 5) == 120
    assert C.suggested_bpm([1.0] * 5) == 140          # capped
    assert C.suggested_bpm([5.0] * 5) == 84           # floor
    assert C.suggested_bpm([]) == 110


def test_the_reveal_always_gets_its_own_loudest_part():
    raw = song().model_dump()
    raw["parts"] = [raw["parts"][0] | {"energy": 5}]       # one part, already loud
    s = C.validate(raw, 1)
    shaped = C.shape_to_video(s, ["hook", "build", "milestone", "reveal"])
    assert [p.shot for p in shaped.parts] == [1, 4]
    assert shaped.parts[-1].energy == 5 and shaped.parts[0].energy <= 4
    assert shaped.parts[-1].kick == [0, 2, 4, 6]
    # already shaped: unchanged apart from the energy rule
    again = C.shape_to_video(shaped, ["hook", "build", "milestone", "reveal"])
    assert [p.shot for p in again.parts] == [1, 4]


def test_the_prompt_carries_roles_and_the_tempo_hint(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_SCORE_HISTORY", str(tmp_path / "h.json"))
    seen = {}

    class LLM:
        def compose_json(self, prompt):
            seen["prompt"] = prompt
            return song().model_dump(), SimpleNamespace(tokens_in=1, tokens_out=1, usd=0.0)

    music = SimpleNamespace(sonic_direction="x", mood="bright", instrumentation=[],
                            energy_arc="rise", avoid=[])
    spec = _spec(["", "Core joined", ""], [2.0, 2.0, 2.0])
    got, _ = C.request(LLM(), spec, music, [2.0, 4.0], lambda _l: None,
                       SimpleNamespace(llm=lambda *a: None))
    assert '"role": "reveal"' in seen["prompt"] and '"role": "milestone"' in seen["prompt"]
    assert "Tempo near 120" in seen["prompt"]
    assert got.parts[-1].shot == 3 and got.parts[-1].energy == 5


# ---------------------------------------------- one retry on a bad score

def _llm(replies, prompts):
    class LLM:
        def compose_json(self, prompt):
            prompts.append(prompt)
            return replies.pop(0), SimpleNamespace(tokens_in=1, tokens_out=1, usd=0.01)
    return LLM()


def _music():
    return SimpleNamespace(sonic_direction="x", mood="bright", instrumentation=[],
                           energy_arc="rise", avoid=[])


def test_a_score_that_breaks_the_shape_is_asked_for_once_more(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_SCORE_HISTORY", str(tmp_path / "h.json"))
    bad = song().model_dump()
    bad["parts"][0]["melody"] = [72, 0, 76]            # not a full bar
    prompts, spent, lines = [], [], []
    spec = _spec(["", ""], [2.0, 2.0])
    got, _ = C.request(_llm([bad, song().model_dump()], prompts), spec, _music(),
                       [2.0], lines.append, SimpleNamespace(llm=lambda *a: spent.append(a)))
    assert got is not None and len(prompts) == 2 and len(spent) == 2
    assert "previous reply could not be used" in prompts[1]
    assert any("asking once more" in l for l in lines)


def test_two_bad_scores_still_fall_back(monkeypatch, tmp_path):
    monkeypatch.setenv("AT_SCORE_HISTORY", str(tmp_path / "h.json"))
    bad = {"bpm": 500}
    prompts = []
    with pytest.raises(ValueError):
        C.request(_llm([bad, dict(bad)], prompts), _spec(["", ""], [2.0, 2.0]),
                  _music(), [2.0], lambda _l: None, SimpleNamespace(llm=lambda *a: None))
    assert len(prompts) == 2
