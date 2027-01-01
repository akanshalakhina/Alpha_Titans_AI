"""Every master lands at -14 LUFS: two-pass loudnorm plus one checked nudge."""
import shutil
import subprocess

import pytest

import extras

FFMPEG = shutil.which("ffmpeg")
needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg not on PATH")


def test_target_defaults_to_minus_14_and_rejects_nonsense(monkeypatch):
    monkeypatch.delenv("AT_TARGET_LUFS", raising=False)
    assert extras.target_lufs() == -14.0
    monkeypatch.setenv("AT_TARGET_LUFS", "-16")
    assert extras.target_lufs() == -16.0
    for bad in ("loud", "0", "-40"):
        monkeypatch.setenv("AT_TARGET_LUFS", bad)
        assert extras.target_lufs() == -14.0


def test_fix_gain_only_when_off_and_never_for_silence():
    assert extras.loudness_fix_gain(-14.3, -14.0) is None
    assert extras.loudness_fix_gain(-16.6, -14.0) == pytest.approx(2.6)
    assert extras.loudness_fix_gain(-12.9, -14.0) == pytest.approx(-1.1)
    assert extras.loudness_fix_gain(-30.0, -14.0) == extras.LOUD_MAX_GAIN
    assert extras.loudness_fix_gain(-70.0, -14.0) is None
    assert extras.loudness_fix_gain(None, -14.0) is None


def test_critic_judges_against_the_same_target():
    from agents.critic import TARGET_LUFS
    assert TARGET_LUFS == extras.target_lufs() == -14.0


@needs_ffmpeg
@pytest.mark.parametrize("level", ["0.02", "0.5"])
def test_a_quiet_or_loud_short_bed_is_levelled_to_target(tmp_path, level):
    bed = tmp_path / "bed.wav"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=220:duration=6", "-f", "lavfi", "-i",
                    "anoisesrc=d=6:a=0.3", "-filter_complex",
                    f"[0][1]amix=inputs=2,volume={level}", "-ar", "48000", "-ac", "2",
                    str(bed)], check=True)
    af = extras.loudnorm_filter(bed, -14.0)
    assert "measured_I=" in af and "linear=true" in af
    out = tmp_path / "out.wav"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-i", str(bed), "-af", af,
                    "-ar", "48000", str(out)], check=True)
    assert extras.loudness(out) == pytest.approx(-14.0, abs=1.0)


@needs_ffmpeg
def test_a_quiet_bed_is_levelled_and_keeps_its_length(tmp_path):
    bed = tmp_path / "bed.wav"
    subprocess.run([FFMPEG, "-v", "error", "-y", "-f", "lavfi", "-i",
                    "sine=frequency=330:duration=7.2,volume=0.01", "-ar", "48000",
                    "-ac", "2", str(bed)], check=True)
    out = extras.level_bed(bed, tmp_path / "lev.wav", -14.0)
    assert extras.loudness(out) == pytest.approx(-14.0, abs=0.6)
    dur = lambda p: float(subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
         "csv=p=0", str(p)], capture_output=True, text=True).stdout)
    assert dur(out) == pytest.approx(dur(bed), abs=0.03)
