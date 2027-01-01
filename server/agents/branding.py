"""Branding - the channel's intro and end card around a finished video.

    out = brand_video(video, vertical=False)   # -> <video>_branded.mp4

WHAT IT ADDS
------------
    long video   the video, opening cold on its footage, with the channel
                 name coming in as a band over the picture at 2s + 3.0s end
                 card (`AT_COLD_OPEN=off`: the old 2.0s intro card first)
    Short        the video + 1.5s end card (no intro: research on the
                 channels studied says the payoff belongs in the first two
                 seconds, and an intro would spend them on a logo)

Both cards are drawn by ffmpeg from text - the channel name, a tagline and a
call to action on the channel's colours - so there is no asset file to lose
and every video looks the same. `AT_BRAND`, `AT_BRAND_TAGLINE` change the
words; `AT_BRANDING=off` turns it off.

WHY AFTER THE CRITIC, AS A COPY
-------------------------------
The render engine can attach rolls itself (`assets/intro.*`), but the
Critic then measures a file longer than the plan it judges against and
fails the duration and frame-count checks, and a dark card reads as black
frames. So the agents finish and are judged on the cut alone, and branding
is a packaging step on the video that passed: the original file is never
touched, the branded one sits beside it.

The cards carry silence, and the join re-encodes once (video CRF 18, audio
AAC 192k) because the parts must agree on codec, size, rate and layout.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .tools import brand_safe

BRAND = os.environ.get("AT_BRAND") or "ALPHA TITANS"
TAGLINE = os.environ.get("AT_BRAND_TAGLINE") or "Brick and robotics builds"
CTA_LONG = "Subscribe for more builds"
CTA_SHORT = "Follow for more builds"
BG = "0x14181F"          # near-black blue
ACCENT = "0xFFC400"      # brick yellow
INTRO_S = 2.0
OUTRO_LONG_S = 3.0
# A long video opened on two seconds of logo card, and the opening is what
# decides whether anyone stays (13 Dec: "no hooks, boring"). It now opens on
# its own footage - the glimpse and its hook line - and the channel name
# comes in as a band over the picture once the glimpse has played, with the
# music running on underneath instead of stopping for a silent card.
BAND_AT = 2.0            # seconds into the video the band appears
BAND_S = 2.4             # how long it stays
OUTRO_SHORT_S = 1.5
FPS = 30
# same speed setting as the renderer (veryfast: ~2x "fast", same CRF)
PRESET = os.environ.get("AT_PRESET") or "veryfast"
SUFFIX = "_branded"
WATERMARK_SHARE, WATERMARK_ALPHA = 0.13, 0.8

_FONTS = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/dejavu/DejaVuSans-Bold.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Helvetica.ttc",
)


def enabled() -> bool:
    return (os.environ.get("AT_BRANDING") or "on").strip().lower() not in (
        "off", "0", "false", "no", "none")


def cold_open() -> bool:
    """A long video opens on its footage, not on the intro card."""
    return (os.environ.get("AT_COLD_OPEN") or "on").strip().lower() not in (
        "off", "0", "false", "no", "none")


def band_filter(w: int, h: int, start: float, dur: float, fontfile: str,
                title: str = BRAND, sub: str = TAGLINE) -> str:
    """The channel name as a band in the top-left corner of the picture,
    from `start` for `dur` seconds: a dark panel, the yellow bar and two
    lines that slide in and fade. Top-left keeps it clear of the captions
    (bottom centre) and the watermark (top right). Filters for one chain,
    comma-joined."""
    a, b = round(start, 2), round(start + dur, 2)
    on = f"enable='between(t\\,{a}\\,{b})'"
    big = max(14, int(h * 0.06))
    small = max(10, int(big * 0.5))
    bx, by = int(w * 0.03), int(h * 0.06)
    bw = int(w * 0.40)
    bh = int(big * 1.25 + small * 1.6)
    bar = max(4, int(h * 0.01))
    tx = bx + bar + int(big * 0.4)
    f = _esc_path(fontfile)

    def fade(t0):
        return (f"x={tx}-24*max(0\\,1-(t-{t0})/0.35)",
                f"alpha='min(1\\,max(0\\,min((t-{t0})/0.35\\,({b}-t)/0.3)))'")
    tx1, ta1 = fade(a + 0.05)
    tx2, ta2 = fade(a + 0.25)
    return ",".join([
        f"drawbox=x={bx}:y={by}:w={bw}:h={bh}:color={BG}@0.72:t=fill:{on}",
        f"drawbox=x={bx}:y={by}:w={bar}:h={bh}:color={ACCENT}:t=fill:{on}",
        f"drawtext=fontfile={f}:text='{_esc(title)}':fontsize={big}:"
        f"fontcolor=white:{tx1}:y={by + int(big * 0.2)}:{ta1}:{on}",
        f"drawtext=fontfile={f}:text='{_esc(sub)}':fontsize={small}:"
        f"fontcolor={ACCENT}:{tx2}:y={by + int(big * 1.3)}:{ta2}:{on}",
    ])


def font() -> str | None:
    for c in (os.environ.get("AT_FONT"), *_FONTS):
        if c and os.path.exists(c):
            return c
    return None


def _esc_path(p: str) -> str:
    return str(p).replace("\\", "/").replace(":", "\\\\:")


def _esc(text: str) -> str:
    text = brand_safe.scrub(text) or ""      # no toy brand names on screen
    return (text.replace("\\", "").replace(":", " ").replace("'", "")
                .replace("%", ""))


def _run(cmd: list[str], timeout: float = 600) -> tuple[int, str]:
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       encoding="utf-8", errors="replace")
    return p.returncode, (p.stderr or "") + (p.stdout or "")


def probe(path) -> dict:
    rc, out = _run(["ffprobe", "-v", "error", "-show_entries",
                    "stream=codec_type,width,height,sample_rate:"
                    "format=duration", "-of", "json", str(path)], 60)
    if rc != 0:
        raise RuntimeError(f"ffprobe failed on {path}: {out.strip()[-200:]}")
    j = json.loads(out)
    v = next((s for s in j.get("streams", []) if s.get("codec_type") ==
              "video"), {})
    a = next((s for s in j.get("streams", []) if s.get("codec_type") ==
              "audio"), {})
    return {"width": int(v.get("width") or 0),
            "height": int(v.get("height") or 0),
            "sample_rate": int(a.get("sample_rate") or 48000),
            "has_audio": bool(a),
            "duration": float(j.get("format", {}).get("duration") or 0)}


LOGO_FILE = Path(__file__).resolve().parent / "assets" / "alpha_titans_logo.png"


def make_logo(dest=None, size: int = 512) -> Path:
    """The channel mark: a yellow 2x2 brick with 'AT' on its face, drawn in
    code (no licence question, same every time). Written once and reused;
    put a designer's PNG at the same path to replace it."""
    dest = Path(dest or LOGO_FILE)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    from PIL import Image, ImageDraw, ImageFont
    dest.parent.mkdir(parents=True, exist_ok=True)
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    yellow, shade, dark = (255, 196, 0, 255), (214, 160, 0, 255), (20, 24, 31, 255)
    stud_h, r = int(size * 0.12), int(size * 0.11)
    body = (int(size * 0.06), int(size * 0.22), int(size * 0.94), int(size * 0.94))
    for cx in (0.32, 0.68):                       # two studs on top
        x = int(size * cx)
        d.rectangle((x - r, body[1] - stud_h, x + r, body[1] + 4), fill=shade)
        d.ellipse((x - r, body[1] - stud_h - r // 2, x + r,
                   body[1] - stud_h + r // 2), fill=yellow)
    d.rounded_rectangle(body, radius=int(size * 0.06), fill=yellow)
    d.rounded_rectangle((body[0], body[3] - int(size * 0.07), body[2], body[3]),
                        radius=int(size * 0.06), fill=shade)
    fpath = font()
    try:
        f = ImageFont.truetype(fpath, int(size * 0.42)) if fpath else ImageFont.load_default()
    except OSError:
        f = ImageFont.load_default()
    box = d.textbbox((0, 0), "AT", font=f)
    tw, th = box[2] - box[0], box[3] - box[1]
    cx, cy = (body[0] + body[2]) // 2, (body[1] + body[3]) // 2 - int(size * 0.03)
    d.text((cx - tw // 2 - box[0], cy - th // 2 - box[1]), "AT", font=f, fill=dark)
    img.save(dest)
    return dest


def card_filter(w: int, h: int, dur: float, title: str, sub: str,
                fontfile: str, *, fade_in: bool, logo: bool = False) -> str:
    """The drawing for one card: background, logo, a yellow bar and two
    lines that rise and fade in (an animated title). Input 0 is the
    background; with `logo`, input 2 is the logo PNG."""
    big = max(36, int(min(w, h) * (0.11 if w > h else 0.12)))
    small = max(20, int(big * 0.42))
    bar_w, bar_h = int(w * 0.18), max(6, int(h * 0.012))
    f = _esc_path(fontfile)

    def rise(t0):
        return (f"+30*max(0\\,1-(t-{t0})/0.4)",
                f"alpha='min(1\\,max(0\\,(t-{t0})/0.4))'")
    ty, ta = rise(0.15)
    sy, sa = rise(0.45)
    draw = ",".join([
        f"drawbox=x=(iw-{bar_w})/2:y=ih/2-{big}-{bar_h}*3:w={bar_w}:"
        f"h={bar_h}:color={ACCENT}:t=fill",
        f"drawtext=fontfile={f}:text='{_esc(title)}':fontsize={big}:"
        f"fontcolor=white:x=(w-text_w)/2:y=(h-text_h)/2-{big // 3}{ty}:{ta}",
        f"drawtext=fontfile={f}:text='{_esc(sub)}':fontsize={small}:"
        f"fontcolor={ACCENT}:x=(w-text_w)/2:y=(h/2)+{int(big * 0.55)}{sy}:{sa}",
    ])
    end = []
    if fade_in:
        end.append("fade=t=in:st=0:d=0.3")
    end.append(f"fade=t=out:st={max(dur - 0.3, 0):.2f}:d=0.3")
    if not logo:
        return f"[0:v]{draw},{','.join(end)}[v]"
    lh = int(big * 1.5)
    ly = f"H/2-{big}-{bar_h * 3}-{lh}-{int(big * 0.25)}"
    return (f"[0:v]{draw}[bg];"
            f"[2:v]scale=-1:{lh},format=rgba,"
            f"fade=t=in:st=0.05:d=0.35:alpha=1[lg];"
            f"[bg][lg]overlay=(W-w)/2:{ly}:format=auto,{','.join(end)}[v]")


def make_card(dest, w: int, h: int, dur: float, title: str, sub: str,
              sample_rate: int, *, fade_in: bool) -> Path:
    fontfile = font()
    if not fontfile:
        raise RuntimeError("no font found for the brand cards (set AT_FONT)")
    try:
        logo = make_logo()
    except Exception:                                       # noqa: BLE001
        logo = None
    graph = card_filter(w, h, dur, title, sub, fontfile, fade_in=fade_in,
                        logo=logo is not None)
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y",
           "-f", "lavfi", "-i", f"color=c={BG}:s={w}x{h}:r={FPS}:d={dur}",
           "-f", "lavfi", "-i",
           f"anullsrc=channel_layout=stereo:sample_rate={sample_rate}"]
    if logo is not None:
        cmd += ["-loop", "1", "-i", str(logo)]
    cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "1:a",
            "-t", f"{dur}", "-c:v", "libx264", "-crf", "18",
            "-preset", PRESET, "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            str(dest)]
    rc, out = _run(cmd)
    if rc != 0 or not Path(dest).exists():
        raise RuntimeError(f"could not draw the brand card: "
                           f"{out.strip()[-300:]}")
    return Path(dest)


def brand_video(video, *, vertical: bool, dest=None) -> Path:
    """Write `<video>_branded.mp4` beside the video and return its path."""
    video = Path(video)
    dest = Path(dest) if dest else video.with_name(
        video.stem + SUFFIX + video.suffix)
    info = probe(video)
    w, h, sr = info["width"], info["height"], info["sample_rate"]
    if not (w and h):
        raise RuntimeError(f"{video.name} has no video stream")
    work = dest.parent / "_brand"
    work.mkdir(parents=True, exist_ok=True)

    pieces: list[Path] = []
    band = None
    if not vertical and cold_open():
        # the band needs a second on screen to be read; a clip too short
        # for that simply opens without it
        room = min(BAND_S, info["duration"] - BAND_AT - 0.3)
        fontfile = font()
        if room >= 1.0 and fontfile:
            band = band_filter(w, h, BAND_AT, room, fontfile)
    elif not vertical:
        pieces.append(make_card(work / "intro.mp4", w, h, INTRO_S, BRAND,
                                TAGLINE, sr, fade_in=True))
    pieces.append(video)
    pieces.append(make_card(work / "outro.mp4", w, h,
                            OUTRO_SHORT_S if vertical else OUTRO_LONG_S,
                            BRAND, CTA_SHORT if vertical else CTA_LONG, sr,
                            fade_in=False))

    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"]
    for p in pieces:
        cmd += ["-i", str(p)]
    n = len(pieces)
    wm = None
    if os.environ.get("AT_WATERMARK", "on").lower() not in ("off", "0", "no"):
        try:
            wm = make_logo()
            cmd += ["-i", str(wm)]
        except Exception:                                   # noqa: BLE001
            wm = None
    pre = []
    for i, p in enumerate(pieces):
        if p is video and wm is not None:
            # a small logo in the corner of the video itself: the same mark
            # on every upload is what makes a channel recognisable
            # 13% of the short side at 80% opacity: at 9% and 55% it was
            # too small to read (outside review, Dec 2026)
            lw = int(min(w, h) * WATERMARK_SHARE)
            pre.append(f"[{n}:v]scale={lw}:-1,format=rgba,"
                       f"colorchannelmixer=aa={WATERMARK_ALPHA}[wm]")
            pre.append(f"[{i}:v]scale={w}:{h},setsar=1,fps={FPS}[m{i}];"
                       f"[m{i}][wm]overlay=W-w-{lw // 3}:{lw // 3},"
                       f"{band + ',' if band else ''}"
                       f"format=yuv420p[v{i}]")
        elif p is video and band:
            pre.append(f"[{i}:v]scale={w}:{h},setsar=1,fps={FPS},{band},"
                       f"format=yuv420p[v{i}]")
        else:
            pre.append(f"[{i}:v]scale={w}:{h},setsar=1,fps={FPS},"
                       f"format=yuv420p[v{i}]")
        if p is video and not info["has_audio"]:
            pre.append(f"anullsrc=channel_layout=stereo:sample_rate={sr},"
                       f"atrim=0:{info['duration']:.3f}[a{i}]")
        else:
            pre.append(f"[{i}:a]aformat=sample_rates={sr}:"
                       f"channel_layouts=stereo[a{i}]")
    joined = "".join(f"[v{i}][a{i}]" for i in range(n))
    graph = ";".join(pre) + f";{joined}concat=n={n}:v=1:a=1[v][a]"
    cmd += ["-filter_complex", graph, "-map", "[v]", "-map", "[a]",
            "-c:v", "libx264", "-crf", "18", "-preset", PRESET,
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            "-movflags", "+faststart", str(dest)]
    rc, out = _run(cmd, timeout=1800)
    if rc != 0 or not dest.exists():
        raise RuntimeError(f"could not join the brand cards: "
                           f"{out.strip()[-300:]}")
    return dest
