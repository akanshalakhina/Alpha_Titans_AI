# Changelog

## 1 January 2027 (later): the last three points of the outside review

- **Every master at -14 LUFS.** The bed is measured first and normalised linearly to that measurement (two-pass `loudnorm`, true peak -1 dBTP), then measured again and nudged once if it is more than 0.5 LU off (at most 6 dB, with a limiter). All of this happens on the audio bed before the single mux, so the finished file is written once and its length matches its frames. One pass had landed at -14.4, -14.9 and -16.6 on the same day. `AT_TARGET_LUFS` overrides; the Critic now judges against -14 +/-1.
- **A pause on each completed step.** A captioned middle shot (a milestone) of 2.5 s or more, not sped up, ends on a 0.8 s hold of its last frame; the footage ends earlier, so the slot, the music and the duration checks are unchanged. `AT_MILESTONE_PAUSE=off` disables it.
- **Numbered, larger step labels.** Milestone captions are numbered ("02  Arms on the torso"), drawn 20% larger and slide in from the left, when the larger numbered line still fits the width; otherwise they stay a plain caption. The hook and the reveal keep the plain style (a first version enlarged and slid every caption, and the Critic then read the moving text as motion in a weak opening). `AT_STEP_NUMBERS=off` disables it.
- **Larger watermark.** The corner logo is 13% of the short side at 80% opacity (was 9% at 55%).

## 1 January 2027: fixes from the first real run on the new code

Staging run of 3 Dec footage on b713dde (1 long + 3 Shorts): 1 h, $5.95 of model spend, nothing approved. The footage had 13 observed steps and none complete, so the holds were right; two things were wasteful.

- **Claude score gets one retry.** A score reply that fails validation is asked for again, told what was wrong (`composer.SCORE_RETRIES = 1`). Before, one Short fell back to the built-in score on the first bad reply.
- **No paid replan of a hopeless long draft.** A long draft under half its target (`select_tools.REPLAN_MIN_SHARE = 0.5`) is held at once instead of replanned; the 3 Dec long was 23 s of 300 s and was replanned anyway.

## 27 December 2026: fixes from the pipeline health report

Driven by `docs/handover/HEALTH_REPORT_2026-12-27.md` (VM runs of 12–16 Dec) and an outside review of a delivered video.

- **Held drafts no longer land in `finished/`.** REVIEW_ONLY cuts go to `review/<yyyy>/<mm>/<dd>/` with `_REVIEW` in the name (26 Oct and 3 Dec had put 5–12 s held clips in `finished/`).
- **Small subjects framed tighter** (`shot_check.small_subject_crop`). A model filling under 45% of the frame gets a 25% tighter frame, under 65% a 15% tighter one; the padded model box always stays in frame; only for a clear, barely covered model; never the reveal. `AT_SUBJECT_ZOOM=off` disables it.
- **Opening is never a still.** The visual hook's model grows 7% over its panel (eased, subpixel), the title slides and fades in over ~0.4 s, the answer line ("BATTLE MECH?") is ~15% larger, and a mechanical clank sounds as the title lands.
- **Variable speed.** Verified shots inside a steady stretch of assembly may now be time-lapsed (at most 2x, 1.5x when cropped); a long cut may use one sped-up shot in four instead of three in total. Before, almost every shot of a story job was "checked" and so never sped up.
- **Reveal push-in restored** on a checked final shot (12% centre push).
- **Music follows the video.** The Claude composer is told each shot's role (hook, build, milestone, reveal) and time-lapses, gets a tempo hint from the shot lengths, and the score is reshaped so the reveal always starts its own, loudest part.
- **Unreadable visual reviews retried on Claude** once, so the critic does not pass a video nobody looked at.
- **Captions warning** fires only for a real count mismatch, not for shots left without words on purpose.
- **Claude first for every planning agent.** Music, animation, transition, voiceover and research now ask Claude first too (Groq stays their fallback). `AT_PREFER_CLAUDE=off` reverts to the old routing.
- **Claude thinks more where it decides the video.** Claude-first calls run at `medium` effort (`AT_PREFERRED_EFFORT`); the plain fallback stays `low`.
- **Research works without a search key.** With only a Claude key, research uses Claude's web search (Sonnet 5.6, at most 2 searches per query, $10 per 1,000 searches). Only URLs the search actually returned are kept.
- **Faster measuring.** Clips are measured in parallel (`AT_MEASURE_JOBS`, default up to 3); results are identical.

## Handover: 19 December 2026 (this branch)

### Editing engine upgrade

- **Build-state tracking** (`tools/build_state.py`). Builds an ordered timeline of construction steps with pickup, contact, release and result times. Plans that repeat a step or go back to an earlier one are rejected.
- **Three candidate plans.** For long videos the system drafts Educational, Transformation and Fast Curiosity plans. Each is checked before render, ranked, and the strongest valid one is kept (`AT_EDIT_CANDIDATES`, default 3).
- **Targeted revision.** Only failing shots are replaced, good shots are kept, and the neighbouring joins are re-checked. Up to 3 revisions, and the loop stops on a plateau (gain of 1.0 or less).
- **Frame-level continuity.** The two frames before and the two frames after each cut are inspected. An unclear join is re-checked at 960 px.
- **Continuity attribution fix.** A "break" is now named by the review instead of always being blamed on the last shot. The payoff shot is never replaced.
- **Evidence and review re-asks.** A reply with invalid shot ids gets one corrective retry instead of an immediate HOLD.
- **Claude is kept on retries.** Previously the `prefer` route was dropped when a call was retried.
- **Creative feedback reuse.** Editorial guidance from earlier reviews is passed into the director prompt and its cache key.
- **Footage quality report.** Each build writes `footage_quality.json` with counts and recommended extra footage. It never invents actions.
- **Cache invalidation.** Cache keys now include the prompt version, the model identity (`answer_identity`) and the render-parts version.
- **Critic** (another contributor, 19 Dec). On a failing long edit, it suggests at most two bounded repair shots and escalates when a review covers fewer shots than the plan. Scores are unchanged.
- **Review calibration harness** (`tools/review_calibration.py`). Compares 144, 270 and 540 px reviews against human labels. Not run yet.
- **Small-subject re-check** (20 Dec). A shot about to be dropped as hidden, whose model is small in the frame, is judged once more on a crop around the model at 480 px tiles. The drop rules are unchanged. `AT_SMALL_SUBJECT_RECHECK=off` disables it.
- **Adjustable footage sampling** (20 Dec). `AT_TEMPORAL_STRIPS`, `AT_TEMPORAL_TOTAL_STRIPS` and `AT_TEMPORAL_SECONDS`; the defaults are unchanged.
- **No brand names in public text** (`tools/brand_safe.py`, 20 Dec). Titles, descriptions, tags, hashtags, posting-plan captions, on-screen captions and brand cards are cleaned of toy and media brand names ("LEGO WeDo 2.0 car" becomes "brick car"; #LEGOBuild becomes #BrickBuild). Prompts may still name products. `AT_BRAND_SAFE=off` disables it; `AT_BRAND_TERMS` adds names.

### Safety and operations

- **Zero-spend guard** (`tools/spend_guard.py`). `AT_ZERO_SPEND=1` blocks every paid model, search, music, BigQuery and VM-start call before it is sent. Local endpoints stay allowed. Covered by 11 tests.
- **Isolated VM staging scripts** (`deploy/vm/staging/run_staging.sh`). Staging uses its own lock and outputs, has no bucket access, and yields to the production cycle.
- **Handover documentation.** Added `README.md` and `docs/handover/*`.

## Earlier releases (from git history)

| Date | Change |
|---|---|
| 16 Dec 2026 | Held cuts ship for review only; per-item retries; faster temporal scan |
| 15 Dec 2026 | Visual hook, temporal footage analysis, creative review |
| 13 Dec 2026 | Claude-written score, story quality and hands-only checks |
| 12 Dec 2026 | Licensed music library from the bucket; quality agents ask Claude first; an escalated job ships its best attempt |
| 11 Dec 2026 | Agent package (long video and Shorts), faster renders, start the VM from the web |
| 7 Dec 2026 | Bucket → cron → Claude Code VM flow; Claude as model fallback |
| 5 Dec 2026 | "Make a new video look like an earlier one" |
