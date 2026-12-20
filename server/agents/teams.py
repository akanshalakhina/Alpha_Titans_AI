"""
The agent hierarchy: the brief's eight agents and what does each one's work.

WHY THIS FILE EXISTS
--------------------
The brief ("Agentic AI Flow", Alpha Titans) asks for 8 agents: an Executive
Production Manager and seven specialists - Creative Director, Footage
Analyst, Video Editor, Audio Designer, Branding Designer, Growth Strategist,
Distribution & Analytics Manager. The orchestration graph (`graph.py`) is a
flat chain of nineteen narrower agents, and the package (`package.py`) adds
steps around it (footage report, sound effects, branding, posting plan...).
This module is the single place that says which of those belongs to which of
the eight.

It describes the structure. It does not run anything, and it does not change
how the graph executes: the proven graph, its checkpoints, retries and revise
loop are untouched. Everything the Mission Control screen shows is READ from
the trace the graph writes and the files the package steps write.

TWO KINDS OF BUILT WORKER
-------------------------
  graph node  an agent the graph runs; its state comes from the trace.
  step        code the package runs around the graph ("module.function"),
              with the file that proves it ran; its state is whether that
              file exists for this job.

THE THREE ROLES IN A TEAM
-------------------------
  worker    does the work. Nineteen of them already exist (one per agent) and
            are listed here with the graph node that runs them. Others are
            PLANNED: named so the shape is visible, but with no node and no
            code. They are shown as "planned", never as working.
  lead      the team's coordinator. Deterministic: it reports the team's state
            and what is left. It makes no model call and is declared as such.
  checker   verifies the team's result before the next team relies on it.
            Deterministic and read-only: see `mission.py`. In this version its
            verdict is DERIVED when the screen is read, not a gate that stops
            the run. Making it a gate is a later step, and is said so wherever
            it is shown.

HONESTY RULE
------------
A worker is `built` only if a graph node or a real package step runs it.
`test_teams.py` fails the moment this file claims a node the graph does not
have, a step function that does not exist, an agent the registry does not
have, or leaves one of the graph's agents unplaced.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Worker:
    key: str                       # stable id, e.g. "clip_analysis"
    label: str                     # what the screen calls it
    does: str                      # one plain line
    node: str | None = None        # graph/trace node when BUILT, else None
    agent_id: str | None = None    # id in agent_registry() when BUILT
    # The run cannot continue without these four: every other node has a
    # `*_failed` key in the graph state and degrades instead of stopping it.
    essential: bool = False
    # A package step: code that runs outside the graph (before or after it),
    # named as "module.function" inside agents/, and the file that proves it
    # ran: "item:<file>", "package:<file>" or "repo:<file in agents/>".
    step: str | None = None
    output: str | None = None

    @property
    def built(self) -> bool:
        return self.node is not None or self.step is not None


@dataclass(frozen=True)
class Team:
    id: str
    label: str
    phase: str
    purpose: str
    workers: tuple[Worker, ...]
    number: int = 0                # the brief's agent number, 1-8

    @property
    def lead_label(self) -> str:
        return f"{self.label} Lead"

    @property
    def checker_label(self) -> str:
        return f"{self.label} Checker"

    @property
    def built_workers(self) -> tuple[Worker, ...]:
        return tuple(w for w in self.workers if w.built)


def _w(key, label, does, *, node=None, agent=None, essential=False) -> Worker:
    return Worker(key=key, label=label, does=does, node=node,
                  agent_id=agent, essential=essential)


def _built(key, label, does, *, agent=None, essential=False) -> Worker:
    """A worker the graph runs: node name == key, agent id defaults to it."""
    return _w(key, label, does, node=key, agent=agent or key,
              essential=essential)


def _planned(key, label, does) -> Worker:
    return _w(key, label, does)


def _step(key, label, does, *, step: str, output: str) -> Worker:
    return Worker(key=key, label=label, does=does, step=step, output=output)


# The brief's eight agents ("Agentic AI Flow", section 1), numbered as there.
# Agent 1 manages; 2-8 are the specialists. Each holds the graph agents and
# package steps that do its job.
TEAMS: tuple[Team, ...] = (
    Team("production_manager", "Executive Production Manager", "Manage",
         "Receives footage, creates the project, runs every specialist, "
         "checks quality and delivers the package for your approval.",
         (
             _step("package", "Production project",
                   "Turns one shooting day into a project: one 3-5 minute "
                   "video plus 3-5 Shorts, and runs each through the team.",
                   step="package.run_package", output="package:package.json"),
             _built("critic", "Quality control",
                    "Inspects every rendered file and decides pass, revise or "
                    "escalate.", agent="critic", essential=True),
             _built("visual_review", "Visual review",
                    "Watches the finished video shot by shot; weak shots go "
                    "back to be re-cut."),
             _step("approval", "Your approval",
                   "Holds every video until you approve it; an escalated one "
                   "needs an explicit override.",
                   step="distribution.approve",
                   output="package:posting_plan.json"),
         ), number=1),
    Team("creative_director", "Creative Director", "Plan",
         "Story, hooks, concepts and visual direction.",
         (
             _built("research", "Research",
                    "Understands what is being built, from real sources only."),
             _built("content_strategy", "Concept & hook",
                    "Decides the angle, the audience and the opening hook."),
             _built("story", "Story",
                    "Shapes the storyline: glimpse, pieces, build, challenge, "
                    "reveal, ending."),
             _built("animation", "Visual direction",
                    "Decides what draws the eye in each beat and the look."),
             _step("creative_brief", "Creative brief",
                   "Writes the creative brief and editing blueprint.",
                   step="creative_brief.write_brief",
                   output="item:creative_brief.md"),
         ), number=2),
    Team("footage_analyst", "Footage Analyst", "Understand",
         "Analyses the footage and finds the best moments.",
         (
             _built("clip_analysis", "Measure clips",
                    "Measures every clip: length, motion, still and frozen "
                    "stretches, duplicates.", essential=True),
             _built("vision", "Watch footage",
                    "Looks at the frames and timestamps the key moments."),
             _step("footage_report", "Footage report",
                   "Timestamped report: events, boring stretches, start and "
                   "finish of the build, camera moves, lighting, and what to "
                   "do with each (Highlight / Speed up / Close-up / Cut).",
                   step="footage_report.write_report",
                   output="item:footage_report.md"),
             _step("short_picker", "Shorts picker",
                   "Pairs visible activity with a possible later result in each Short window.",
                   step="package.focus_windows",
                   output="package:package.json"),
         ), number=3),
    Team("video_editor", "Video Editor", "Make",
         "Cuts, effects, transitions and rendering, with a real engine.",
         (
             _built("editing_director", "Cut & arrange",
                    "Chooses the clips, their order and their length.",
                    essential=True),
             _built("transition", "Transitions",
                    "Chooses how one beat gives way to the next."),
             _built("caption", "Animated titles",
                    "Chooses the words on screen; they fade and rise in."),
             _step("look_speed", "Look, speed & zoom",
                   "Opens on a glimpse of the finished build; colour, "
                   "brightness and sharpness per shot; time-lapse and speed "
                   "ramps on steady stretches; push-in and close-ups.",
                   step="tools.look_tools.finish",
                   output="item:manifest.json#_finish"),
             _built("render", "Render",
                    "Cuts, joins and masters 16:9 and 9:16 MP4s with ffmpeg.",
                    agent="rendering", essential=True),
         ), number=4),
    Team("audio_designer", "Audio Designer", "Make",
         "Music, sound effects and audio mixing.",
         (
             _built("music", "Music",
                    "Directs a score composed in code: licence-free."),
             _step("sound_design", "Sound effects",
                   "Brick clicks, whooshes on cuts and a hit on the reveal, "
                   "mixed under the music.",
                   step="tools.sfx_tools.apply",
                   output="item:*_sfx_fx_only.wav"),
             _built("voiceover", "Voiceover",
                    "Writes what is said over the story (off for a faceless "
                    "channel)."),
             _step("music_check", "Music check",
                   "Lays five moods under the same cut, measures which fits "
                   "the cuts and the energy best, and keeps each to listen.",
                   step="music_check.check",
                   output="item:music_check/music_check.md"),
         ), number=5),
    Team("branding_designer", "Branding Designer", "Make",
         "Thumbnails, covers, graphics and visual identity.",
         (
             _built("thumbnail", "Thumbnail & cover",
                    "Picks the frame for the YouTube thumbnail or the Short / "
                    "Reel cover."),
             _step("brand_package", "Intro, end card & watermark",
                   "Animated opening and closing cards and the corner logo, "
                   "the same on every upload.",
                   step="branding.brand_video", output="item:*_branded.mp4"),
             _step("logo", "Logo",
                   "The Alpha Titans brick mark and colours.",
                   step="branding.make_logo",
                   output="repo:assets/alpha_titans_logo.png"),
         ), number=6),
    Team("growth_strategist", "Growth Strategist", "Grow",
         "SEO, titles, descriptions, hooks and audience strategy.",
         (
             _built("title", "Titles",
                    "Writes honest, clickable title options."),
             _step("growth_pack", "Marketing pack",
                   "Description, hashtags, keywords, three opening hooks and "
                   "series ideas.",
                   step="growth.build_pack", output="item:growth.json"),
             _step("competitors", "Competitors & trends",
                   "What the best LEGO channels do, turned into rules the "
                   "agents follow.",
                   step="playbook.load", output="repo:research_playbook.json"),
         ), number=7),
    Team("distribution_analytics", "Distribution & Analytics Manager",
         "Ship and learn",
         "Platform formats, schedule, publishing and performance.",
         (
             _built("publishing", "Platform exports",
                    "Prepares each platform's upload. Never publishes."),
             _step("posting_plan", "Content calendar",
                   "YouTube, Shorts, Reels, TikTok and Facebook: what goes "
                   "where, when, with which caption and cover.",
                   step="distribution.write_plan",
                   output="package:posting_plan.md"),
             _step("channel_report", "Channel performance",
                   "Views, watch time, likes and subscribers per video from "
                   "BigQuery, and which videos did best.",
                   step="channel_report.write_report",
                   output="repo:channel_insights.json"),
             _built("performance_analysis", "Performance",
                    "Reports how this video performed, or says it cannot "
                    "know yet."),
             _built("learning", "Feedback to Creative",
                    "Turns results into changes for the next creative brief."),
             _planned("auto_publish", "Publish after approval",
                      "Uploads an approved item through the platform APIs."),
         ), number=8),
)

CHIEF = {
    "label": "Executive Production Manager",
    "does": ("Agent 1 runs the specialists in order, the revise loop and the "
             "retries, and holds the package for your approval. Publishing "
             "itself is planned, not built: a person uploads."),
}

_BY_ID = {t.id: t for t in TEAMS}
_BY_NODE = {w.node: (t, w) for t in TEAMS for w in t.workers if w.node}


def team(team_id: str) -> Team | None:
    return _BY_ID.get(team_id)


def team_of_node(node: str) -> Team | None:
    hit = _BY_NODE.get(node)
    return hit[0] if hit else None


def worker_for_node(node: str) -> Worker | None:
    hit = _BY_NODE.get(node)
    return hit[1] if hit else None


def built_nodes() -> set[str]:
    return set(_BY_NODE)


def hierarchy() -> dict:
    """The static structure, JSON-ready. No job, no state."""
    return {
        "chief": dict(CHIEF),
        "teams": [{
            "id": t.id, "label": t.label, "phase": t.phase,
            "purpose": t.purpose,
            "lead": {"label": t.lead_label,
                     "does": "Reports the team's state and what is left. "
                             "Deterministic: it makes no model call."},
            "checker": {"label": t.checker_label,
                        "does": "Verifies the team's result before the next "
                                "team relies on it. Read-only."},
            "number": t.number,
            "workers": [{"key": w.key, "label": w.label, "does": w.does,
                         "node": w.node, "step": w.step, "output": w.output,
                         "built": w.built,
                         "essential": w.essential} for w in t.workers],
        } for t in TEAMS],
        "counts": {
            "teams": len(TEAMS),
            "built_workers": sum(1 for t in TEAMS for w in t.workers
                                 if w.built),
            "graph_workers": len(_BY_NODE),
            "step_workers": sum(1 for t in TEAMS for w in t.workers
                                if w.step),
            "planned_workers": sum(1 for t in TEAMS for w in t.workers
                                   if not w.built),
        },
    }


__all__ = ["CHIEF", "TEAMS", "Team", "Worker", "built_nodes", "hierarchy",
           "team", "team_of_node", "worker_for_node"]
