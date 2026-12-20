"""Growth pack - the words that go beside a finished video when it is posted.

    pack = build_pack(job_id, build_dir, vertical=True)
    write_pack(build_dir, pack)        # growth.json + a section in youtube.txt

WHAT IT MAKES
-------------
A description, hashtags, search tags and a pinned-comment question - the
"Growth Strategist" deliverables of the 8-agent plan that the Title agent
deliberately does not produce (it publishes a title and nothing else).

NOTHING IT SAYS IS INVENTED
---------------------------
The same rule as the Title agent: every sentence comes from material about
THIS video - the title that passed, the strategy, the story - and is dropped
when that material says it could not see the footage (`insufficient_signal`)
or when it is a placeholder like "Unknown". Hype words the Title agent bans
are filtered here too. Hashtags are chosen from a fixed list, only when a word
that justifies them is in the material, so a video is never tagged #Technic
because Technic does well elsewhere.

It runs AFTER the pipeline, on stored artifacts, so it can never change the
cut, cost a render or trigger a revision. Deterministic: no model call, no
quota spent, the same artifacts give the same pack.

YouTube's own limits are respected: description <= 5,000 characters, tags
<= 500 characters in total, at most 15 hashtags (we use far fewer: the first
three are the ones shown above the title).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .tools import brand_safe

DESCRIPTION_MAX = 5000
TAGS_MAX_CHARS = 500
HASHTAGS_MAX = 6
PACK_FILE = "growth.json"
SHEET_FILE = "youtube.txt"
SECTION = "GROWTH PACK"

CHANNEL_LINE = "Alpha Titans: brick and robotics builds."
QUESTION = "Would you build this? Tell us in the comments."

# (hashtag, words in the material that justify it). Order = priority.
HASHTAGS: tuple[tuple[str, tuple[str, ...]], ...] = (
    # no toy brand names in public text (see tools/brand_safe.py)
    ("#Bricks", ("lego", "brick", "bricks")),
    ("#Robotics", ("robot", "robots", "robotic", "robotics")),
    ("#MOC", ("moc", "custom", "own design")),
    ("#Mechanism", ("mechanism", "mechanical", "gear", "gears", "gearbox",
                    "motor", "motorized", "motorised")),
    ("#BrickBuild", ("build", "building", "built", "assembly")),
)
ALWAYS = ("#AlphaTitans",)

_PLACEHOLDER = re.compile(r"^\s*(unknown|n/?a|none|tbd|-)\W*\s*$", re.I)
_WORD = re.compile(r"[A-Za-z][A-Za-z'-]+")


# Superlatives a description would state as fact about THIS video; the
# Title agent's HYPE list covers the rest.
SUPERLATIVES = frozenset("""
fastest biggest largest smallest tallest strongest coolest easiest hardest
simplest cheapest ever
""".split())


def _hype() -> frozenset[str]:
    try:
        from .title import HYPE
        return HYPE | SUPERLATIVES
    except Exception:                                  # noqa: BLE001
        return SUPERLATIVES


def _stop() -> frozenset[str]:
    try:
        from .title import FUNCTION_WORDS, SMALL
        return FUNCTION_WORDS | SMALL
    except Exception:                                  # noqa: BLE001
        return frozenset("a an the and or of to in on at for with by from "
                         "is are was be this that it its".split())


def _clean(text) -> str:
    """One usable sentence, or "" for placeholders, hype and empties."""
    if not isinstance(text, str):
        return ""
    t = " ".join(text.split()).strip()
    if not t or _PLACEHOLDER.match(t) or t.lower().startswith("unknown"):
        return ""
    hype = _hype()
    if any(w.lower() in hype for w in _WORD.findall(t)):
        return ""
    if not t.endswith((".", "!", "?")):
        t += "."
    return t[0].upper() + t[1:]


def _material(job_id: str, build_dir: Path) -> dict:
    """The stored Title / ContentStrategy / Story payloads, as plain dicts."""
    out = {"title": None, "strategy": None, "story": None}
    try:
        from .artifacts import ContentStrategy, Story, Title
        from .store import shared_store
        store = shared_store(outputs=Path(build_dir).parent)
        for key, kind, model in (("title", "Title", Title),
                                 ("strategy", "ContentStrategy",
                                  ContentStrategy),
                                 ("story", "Story", Story)):
            art = store.get(job_id, kind, model)
            if art is not None:
                out[key] = art.payload.model_dump(mode="json")
    except Exception:                                  # noqa: BLE001
        pass
    return out


def _sentences(m: dict) -> tuple[list[str], list[str]]:
    """Description sentences and the reasons any material was left out."""
    lines, left_out = [], []
    title = (m.get("title") or {}).get("text") or ""
    story = m.get("story") or {}
    strat = m.get("strategy") or {}

    if story.get("insufficient_signal"):
        left_out.append("story: the Story agent could not see the footage")
    else:
        for k in ("logline", "payoff"):
            s = _clean(story.get(k))
            if s:
                lines.append(s)
    if strat.get("insufficient_signal"):
        left_out.append("strategy: the strategy was written without seeing "
                        "the footage")
    else:
        topic = _clean(strat.get("central_topic"))
        if topic and topic.rstrip(".").lower() != title.lower():
            lines.append(topic)
        for kp in strat.get("key_points") or []:
            if isinstance(kp, dict) and kp.get("support") not in (None,
                                                                  "none"):
                s = _clean(kp.get("point"))
                if s:
                    lines.append(s)
    # de-duplicate, keep order
    seen, uniq = set(), []
    for s in lines:
        if s.lower() not in seen:
            seen.add(s.lower())
            uniq.append(s)
    return uniq[:4], left_out


def _corpus(m: dict, domain: str) -> str:
    bits = [domain or ""]
    t = m.get("title") or {}
    blind = {k for k in ("strategy", "story")
             if (m.get(k) or {}).get("insufficient_signal")}
    for g in t.get("grounded_terms") or []:
        w, _, source = str(g).partition("<-")
        if source.strip() not in blind:
            bits.append(w)
    for key in ("strategy", "story"):
        d = m.get(key) or {}
        if d.get("insufficient_signal"):
            continue
        for k in ("central_topic", "core_angle", "logline", "payoff",
                  "setup", "progression"):
            v = d.get(k)
            if isinstance(v, str):
                bits.append(v)
    return " ".join(bits).lower()


def _hashtags(corpus: str, vertical: bool) -> list[str]:
    words = set(_WORD.findall(corpus))
    tags = ["#Shorts"] if vertical else []
    for tag, why in HASHTAGS:
        if any((w in words) if " " not in w else (w in corpus) for w in why):
            tags.append(tag)
    tags += list(ALWAYS)
    return list(dict.fromkeys(tags))[:HASHTAGS_MAX]


def _tags(m: dict, domain: str) -> list[str]:
    """Search tags: the title's grounded words plus fixed channel tags."""
    stop, hype = _stop(), _hype()
    t = m.get("title") or {}
    blind = {k for k in ("strategy", "story")
             if (m.get(k) or {}).get("insufficient_signal")}
    words = []
    for g in t.get("grounded_terms") or []:
        w, _, source = str(g).partition("<-")
        w = w.strip().lower()
        if source.strip() in blind:
            continue          # grounded only in material that saw nothing
        if w and w not in stop and w not in hype:
            words.append(w)
    base = ["brick build", "alpha titans"]
    corpus = _corpus(m, domain)
    if "robot" in corpus:
        base.append("robotics build")
    out, used = [], 0
    for tag in list(dict.fromkeys(base + words)):
        cost = len(tag) + (1 if out else 0)
        if used + cost > TAGS_MAX_CHARS:
            break
        out.append(tag)
        used += cost
    return out


HOOK_WORDS = 8


def _short(text: str, n: int = HOOK_WORDS) -> str:
    words = _clean(text).rstrip(".").split()
    if not words:
        return ""
    out = " ".join(words[:n])
    return out + ("..." if len(words) > n else "")


def _hooks(m: dict, title: str) -> list[dict]:
    """Different opening lines (first-2-second on-screen text) for testing,
    each built only from what the agents saw: the payoff first, the action
    first, or a question about the build."""
    story = m.get("story") or {}
    strat = m.get("strategy") or {}
    out = []
    if not story.get("insufficient_signal"):
        if story.get("payoff"):
            out.append({"style": "result first", "text": _short(story["payoff"])})
        if story.get("hook"):
            out.append({"style": "action first", "text": _short(story["hook"])})
    if not out and not strat.get("insufficient_signal"):
        h = strat.get("hook") or {}
        if isinstance(h, dict) and h.get("description"):
            out.append({"style": "action first", "text": _short(h["description"])})
    if title:
        out.append({"style": "question", "text": f"Could you build this? {title}"})
    seen, uniq = set(), []
    for h in out:
        if h["text"] and h["text"].lower() not in seen:
            seen.add(h["text"].lower())
            uniq.append(h)
    return uniq[:3]


def build_pack(job_id: str, build_dir, *, vertical: bool,
               domain: str = "") -> dict:
    """The growth pack for one finished job. Never raises on bad material:
    with nothing usable it still returns the channel line, the question and
    the safe hashtags, and says what it left out."""
    build_dir = Path(build_dir)
    m = _material(job_id, build_dir)
    title = ((m.get("title") or {}).get("text") or "").strip()
    sentences, left_out = _sentences(m)
    corpus = _corpus(m, domain)
    hashtags = _hashtags(corpus, vertical)

    body = []
    if sentences:
        body.append(" ".join(sentences))
    body += [CHANNEL_LINE, QUESTION, "", " ".join(hashtags)]
    description = "\n".join(body)[:DESCRIPTION_MAX]
    return brand_safe.scrub_obj({
        "job_id": job_id,
        "format": "short" if vertical else "long",
        "title": title,
        "title_alternatives": list((m.get("title") or {}).get(
            "alternatives") or [])[:3],
        "description": description,
        "hashtags": hashtags,
        "tags": _tags(m, domain),
        "pinned_comment": QUESTION,
        "hook_options": _hooks(m, title),
        "left_out": left_out,
        "grounded": bool(sentences),
    })


def sheet_lines(pack: dict) -> list[str]:
    lines = [SECTION, ""]
    lines += ["Description (paste as is)"]
    lines += ["  " + ln for ln in pack["description"].splitlines()] + [""]
    lines += ["Tags (" + str(sum(len(t) for t in pack["tags"])) +
              " chars, limit 500)", "  " + ", ".join(pack["tags"]), ""]
    lines += ["Pinned comment", "  " + pack["pinned_comment"], ""]
    if pack.get("hook_options"):
        lines += ["Opening hook options (on-screen text, first 2 seconds; "
                  "test one per upload)"]
        lines += [f"  - [{h['style']}] {h['text']}" for h in pack["hook_options"]]
        lines += [""]
    if pack["left_out"]:
        lines += ["Left out (not supported by what the agents saw)"]
        lines += ["  - " + s for s in pack["left_out"]] + [""]
    return lines


def write_pack(build_dir, pack: dict) -> Path:
    """growth.json, plus the pack appended to youtube.txt (created if absent).
    Re-running replaces the earlier section instead of stacking copies."""
    build_dir = Path(build_dir)
    out = build_dir / PACK_FILE
    out.write_text(json.dumps(pack, indent=2), encoding="utf-8")
    sheet = build_dir / SHEET_FILE
    old = sheet.read_text(encoding="utf-8") if sheet.exists() else ""
    if SECTION in old:
        old = old[:old.index(SECTION)].rstrip() + "\n"
    if not old:
        old = "YOUTUBE UPLOAD SHEET\n\nTitle\n  %s\n" % (
            pack["title"] or "(none - write your own)")
    sheet.write_text(old.rstrip() + "\n\n" + "\n".join(sheet_lines(pack))
                     + "\n", encoding="utf-8")
    return out
