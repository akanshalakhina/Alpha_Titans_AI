"""Keep third-party brand and product names out of public text.

The channel's videos, titles, tags and posting copy must not carry toy or
media brand names (20 Dec 2026: the owner asked for them to be removed from
everything the pipeline publishes). Internal prompts may still name the
products, because that helps the models understand the footage; this module
is applied where text leaves the pipeline: the upload sheet, the posting
plan, on-screen captions and the branded cards.

Rules are deliberately plain:
- "LEGO WeDo 2.0 car" -> "brick car" (brand + product line collapse to "brick")
- product lines on their own (WeDo 2.0, SPIKE Prime, Technic, ...) are dropped
- "LEGO" alone -> "brick" ("bricks" after from/of/with/in or at the end)
- brand hashtags are mapped to neutral ones (#LEGOBuild -> #BrickBuild)
- "brick brick" collapses, spacing and stray punctuation are tidied

AT_BRAND_SAFE=off turns it off; AT_BRAND_TERMS adds extra names
(comma-separated) that are dropped wherever they appear.
"""
from __future__ import annotations

import os
import re

BRANDS = r"LEGOS?|Legos?|legos?"
LINES = (r"WeDo(?:\s*2(?:\.0)?)?|SPIKE(?:\s+(?:Prime|Essential))?|Mindstorms(?:\s+EV3)?|EV3"
         r"|Technic|BrickHeadz|Brickheadz|Duplo|DUPLO|Ninjago|NINJAGO")
OTHER = r"Fortnite|FORTNITE|Marvel|MARVEL|Iron\s*Man|IRON\s*MAN|Avengers|AVENGERS"

HASHTAGS = {
    "#lego": "#Bricks", "#legobuild": "#BrickBuild", "#legorobotics": "#Robotics",
    "#legomoc": "#MOC", "#legotechnic": "", "#legowedo": "", "#legospike": "",
}

_TM = r"(?:\s*[®™])?"
_BRAND_LINE = re.compile(rf"\b(?:{BRANDS}){_TM}\s+(?:{LINES}){_TM}\b", re.I)
_LINE = re.compile(rf"\b(?:{LINES}){_TM}(?=\W|$)")
_OTHER = re.compile(rf"\b(?:{OTHER}){_TM}(?:'s)?\b")
_PLURAL_BEFORE = re.compile(rf"\b(from|of|with|in|using|out of)\s+(?:{BRANDS}){_TM}\b(?!\s+[A-Za-z])", re.I)
_BRAND = re.compile(rf"\b(?:{BRANDS}){_TM}\b")
_HASH = re.compile(r"#\w+")


def enabled() -> bool:
    return os.environ.get("AT_BRAND_SAFE", "on").lower() not in ("0", "off", "no", "false")


def _extra():
    names = [n.strip() for n in os.environ.get("AT_BRAND_TERMS", "").split(",") if n.strip()]
    return re.compile(r"\b(?:%s)\b" % "|".join(map(re.escape, names)), re.I) if names else None


def _case(word: str, m) -> str:
    """Capitalised only where the text around it is: at the start of a line or
    sentence, or when the next word is capitalised too (a title)."""
    if m.group(0)[:1].islower():
        return word
    s, i, j = m.string, m.start(), m.end()
    before = s[:i].rstrip()
    after = re.match(r"\s+([A-Za-z])", s[j:])
    if not before or before[-1] in ".!?:\n" or (after and after.group(1).isupper()):
        return word.capitalize()
    return word


def scrub(text):
    """Brand-free version of one public string; non-strings pass through."""
    if not isinstance(text, str) or not text or not enabled():
        return text
    s = text

    def tag(m):
        t = m.group(0)
        return HASHTAGS.get(t.lower(), t) if t.lower().startswith("#lego") else t
    s = _HASH.sub(tag, s)
    s = _BRAND_LINE.sub(lambda m: _case("brick", m), s)
    s = _PLURAL_BEFORE.sub(lambda m: f"{m.group(1)} bricks", s)
    s = _BRAND.sub(lambda m: _case("bricks" if m.group(0).lower().endswith("s") else "brick", m), s)
    s = _LINE.sub("", s)
    s = _OTHER.sub("", s)
    extra = _extra()
    if extra:
        s = extra.sub("", s)
    s = re.sub(r"\b([Bb]rick)\s+[Bb]rick(s?)\b", r"\1\2", s)
    s = re.sub(r"\b([Bb]ricks)\s+[Bb]ricks\b", r"\1", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    s = re.sub(r"\s+([,.:;!?])", r"\1", s)
    s = re.sub(r"(^|[\n(])\s*[:,-]\s*", r"\1", s)
    s = re.sub(r"#\s+", "", s)
    if s == text:
        return s
    s = "\n".join(line.strip() for line in s.split("\n")).strip()
    if s and text.lstrip()[:1].isupper():
        s = s[0].upper() + s[1:]
    return s


TEXT_KEYS = frozenset({
    "title", "title_alternatives", "description", "hashtags", "tags", "caption",
    "text", "name", "question", "pinned_comment", "hook_options", "hooks",
    "first_comment", "series", "next_series", "summary",
})


def scrub_obj(obj, keys=TEXT_KEYS, _inside=False):
    """Scrub the public text fields of a JSON-like object, recursively.
    Only values under `keys` are changed, so paths, hashes and ids stay
    byte-identical. Empty strings left by dropped hashtags/tags are removed
    from lists, and duplicates collapse."""
    if isinstance(obj, dict):
        return {k: scrub_obj(v, keys, _inside or k in keys) for k, v in obj.items()}
    if isinstance(obj, list):
        out = [scrub_obj(v, keys, _inside) for v in obj]
        if _inside:
            seen, kept = set(), []
            for v in out:
                if isinstance(v, str):
                    if not v or v.lower() in seen:
                        continue
                    seen.add(v.lower())
                kept.append(v)
            return kept
        return out
    if isinstance(obj, str) and _inside:
        return scrub(obj)
    return obj
