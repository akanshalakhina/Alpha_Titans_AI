# Changelog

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
