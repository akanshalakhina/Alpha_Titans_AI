# Pipeline health report — 27 Dec 2026

Source: the myyukti VM's own logs and job files (`/opt/alpha_titans/logs/p63-*.log`,
`cycle.log`, `app_data/outputs/p63-*/job.json`), read on 27 Dec 2026.

**Important:** the last real runs on the VM were 12–16 Dec 2026, on the code
the VM had then (copy of 37d3c9b plus hand-copied files). The fixes of 20–21
Dec (best attempt ships, small-subject re-check, music variety) were never
exercised on real footage. This report grades the pipeline as it ran then; a
fresh run on current code is needed to grade it as it is now.

## Verdict

**Not production ready.** Shorts mostly work; the long YouTube video does not.

| | Days | Result |
|---|---|---|
| Days processed | 9 | 20260714, 15, 16, 17, 20, 22, 20261026, 1129, 1203 |
| Long video passed the critic | **1 of 9** | only 14 Jul — and that day the vision model was down, so the critic passed it without looking |
| Shorts passed | 12 of 25 built | all passed 14–17 Jul; none passed from 20 Jul on |
| Days with nothing usable | 4 | 22 Jul, 29 Nov failed outright; 26 Oct and 3 Dec delivered only clips held for review |
| Clips sent to `finished/` while held for review | 3 | 26 Oct: a **5 s** long video and an 8.7 s Short; 3 Dec: a 12.1 s Short |

## Problems, most serious first

### 1. Long video fails almost every day (critical)
- 15, 16, 17, 20 Jul: critic ESCALATE, scores 52–64 against a 65 threshold,
  "maximum revisions reached without a passing render".
- 22 Jul, 26 Oct, 29 Nov, 3 Dec: **creative hold before rendering** — "No safe
  sequence with a visible opening, assembly action and answer". The creative
  review rejected the openings: "a static, small, off-center gear box held
  for 2 seconds", "five near-identical frames of a small, distant figure on a
  mostly empty white table", "the bear is already finished in every shot".
- Same root cause as Ayansh's review: **small subject, too much empty table,
  static opening.**

### 2. Held clips are delivered as if finished (high)
On 26 Oct and 3 Dec the cycle uploaded 5–12 second clips marked "needs review,
not approved" to `finished/`. Anyone opening the folder sees broken videos.
Held work should go to a separate `review/` folder, or not be uploaded.

### 3. The long video takes hours (high)
- Shorts: 4–9 minutes each.
- Long video: 30 min to several hours. 16 Jul long: measuring 6 clips (68 min
  of footage, two at 60 fps HEVC) took 20 min before any agent ran; then up to
  3 revisions, each with a full re-render.
- Days where the long video failed were retried a second time by the cycle,
  doubling the time.

### 4. Vision model unreliable (high)
- Gemini returned HTTP 503 for **every** call on 14 Jul and on other days
  (14 refusals logged). With no vision, the footage has "no semantic
  analysis" and the critic passes videos it never looked at (14 Jul long:
  "PASS 100/65 … NOT LOOKED AT").
- 5 visual reviews ended "the vision model's answer could not be read".
- Claude can see images and the key is on the VM; vision should fall back to
  Claude instead of going blind.

### 5. Captions missing on nearly every render (medium)
"captions.json is missing or incomplete — segments will render without
captions" appears in every day's log (5–14 times a day).

### 6. Music was the code synth, and similar every day (medium)
All runs used the built-in engines (stdlib / beatbed), mostly "lofi" or
"bright" at 92–116 BPM in keys 53–64. Claude MIDI was not active then. Fixed
in code on 21 Dec (score variety) but not yet heard on real footage. Music
does not yet follow the video's moments (reveal, milestones).

### 7. Agents with nothing to work with (expected, but worth knowing)
| Agent | State | Why |
|---|---|---|
| research | never ran | `AT_SEARCH_API_KEY` not set |
| performance | never ran | nothing is published; BigQuery blocked from the VM |
| learning | never ran | 0 of 30 samples needed |
| publishing | checks only | no upload provider (by design: the operator publishes) |
| title | weak | 2 of 4 days: "no proposed title could be supported" |

### 8. Housekeeping
- A 0-byte `logs/e2e.lock` from 10 Dec is still on the VM (not ours to remove
  without asking sir).
- Bucket `music/` returns 403 to the VM, so the licensed-track library is
  always empty.
- The laptop's active gcloud account is now another person's; commands must
  pass `--account=akansha.lakhina@mysamriddhi.com`.

## What works
- The cycle itself: finds waiting days, builds, retries, uploads.
- Shorts on good footage (14–17 Jul): PASS 71–100, 24.6 s, 1080×1920,
  -15 LUFS, music synced to cuts (beat error under 0.1 s).
- Footage measurement, shot planning, sound effects, branding, thumbnails.
- Export quality: 1920×1080 / 1080×1920, H.264, AAC 48 kHz.

## Recommended fixes, in order
1. **Framing:** crop in on small subjects (15–25%, never cutting hands or
   pieces) — the main reason long videos are held or fail.
2. **Opening:** never a static hold; push-in plus animated title.
3. **Vision fallback to Claude** when Gemini refuses.
4. **Held clips go to `review/`,** not `finished/`.
5. **Variable speed** by step difficulty, short pause on milestones, stronger
   final reveal.
6. **Music follows the video:** builds through steps, lifts on milestones,
   peaks on the reveal.
7. **Captions** file always written.
8. **Speed:** measure at reduced resolution; stop retrying a day whose
   footage was held for creative reasons.
9. Then **one real run on current code** to re-grade.
