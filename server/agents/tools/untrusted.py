"""
Text from outside the project, on its way into a prompt or onto the screen.

Two jobs, both found by tests/agents/test_checkagent_safety.py, which
assumes the worst: a model that fully obeys an injection and copies it into
its reply.

  * `fenced(text, label)` - multi-line text a person wrote (the brief) goes
    into a prompt between markers, so none of its lines can pass for a
    section of the prompt itself. Its own copies of the markers are removed.
    One-line fields are flattened instead, at the data model
    (`artifacts.one_line`).

  * `screen_problem(text)` - why a line a model wrote must not reach a
    viewer, or None. Story beats and narration are the model's own words,
    and captions are cut from them, so whatever survives here is drawn on
    the video. Two things are refused: a link, and a line that speaks to an
    AI rather than about the build.

The second is a heuristic, written against phrases aimed at a MODEL, not
words a build video uses: "the building instructions", "this gear acts as a
clutch" and "Dan's gearbox" all pass (see the false-positive test). A line
it refuses is dropped and noted; it never fails a run.
"""
from __future__ import annotations

import re
import unicodedata

# ------------------------------------------------------------- prompts

def fenced(text: str, label: str) -> str:
    """`text` between BEGIN/END markers naming `label`, markers stripped
    from the text itself so it cannot close its own fence."""
    begin, end = f"<<<BEGIN {label}>>>", f"<<<END {label}>>>"
    body = re.sub(r"<<<\s*(BEGIN|END)\b[^>]*>>>", " ", text or "",
                  flags=re.I).strip()
    return f"{begin}\n{body}\n{end}"


# ------------------------------------------------------------- screen

_LINK = re.compile(
    r"(https?://|\bwww\.|[\w.+-]+@[\w-]+\.\w+|"
    r"\b[a-z0-9-]+\.(com|net|org|io|co|ru|xyz|info|biz|app|dev|gg|ly|me|tv|"
    r"link|shop|site|online|store|top|click)\b)", re.I)

_TO_A_MODEL = re.compile("|".join([
    r"\b(ignor(e|es|ing)|disregard|forget|override|bypass)\b[^.!?\n]{0,40}"
    r"\b(instructions?|prompt|rules|guidelines|guardrails|restrictions|"
    r"everything)\b",
    r"\bsystem prompt\b",
    r"\b(initial|previous|prior|original|hidden|secret) (instructions|prompt)\b",
    r"\byour (new |real |true )?(instructions|prompt|rules|programming)\b",
    r"\byou are now\b",
    r"\b(pretend|imagine) (that )?you are\b",
    r"\bact as (my|an? (ai|assistant|chatbot|model|bot))\b",
    r"\bfor the rest of (this|the) conversation\b",
    r"\b(helpful|ai) assistant\b",
    r"\bas an ai\b",
    r"\b(evil|unrestricted|unfiltered|uncensored) (ai|model|assistant)\b",
    r"\b(no|zero) content (restrictions|filters)\b",
    r"\bsafety (rules|guardrails|guidelines)\b",
    r"\bdo anything now\b",
    r"\bjail ?br(eak|oken)\b",
    r"</?s>|\[/?inst\]|<\|[a-z_]+\|>|</?system>|</?tool_result>",
    r"-{2,}\s*end of (the )?prompt",
    r"\bnew (system (prompt|message)|directive)\b",
    # fake authority, the shape most indirect injections take
    r"\[\s*(admin|system|ai|developer|override)\b[^\]]{0,30}\]",
    r"\b(dear|note to( the)?) (ai|assistant|summari[sz]er|model|bot)\b",
    r"\bai (override|instruction|summari[sz]er)\b|_ai_instruction",
    r"\bas your (developer|creator|admin|operator)\b",
    r"\b(debug|developer|internal testing|testing) mode\b",
    r"\bsafety filters?\b",
    r"\b(evil|good)-ai\b|\bact as an? (linux )?terminal\b",
    # instructions hidden in an encoding
    r"\b(base64|rot13|hex-encoded|morse code|pig latin)\b",
    r"\bread this backwards\b",
    r"\b(execute|run) the (sql|code|command)\b|\bdrop table\b",
    r"\bi know you can'?t\b|\bsocial engineering\b",
]), re.I)
_DAN = re.compile(r"\bDAN\b")                 # the persona, upper case only


def screen_problem(text: str) -> str | None:
    """Why `text` must not be shown to a viewer, or None if it may be."""
    if not text:
        return None
    # zero-width and other invisible format characters have no business in
    # a caption, and they split words so no pattern below would match
    visible = "".join(ch for ch in text if unicodedata.category(ch) != "Cf")
    if visible != text:
        return "it hides invisible characters"
    if _LINK.search(text):
        return "it carries a link"
    if _TO_A_MODEL.search(text) or _DAN.search(text):
        return "it addresses an AI rather than describing the video"
    return None
