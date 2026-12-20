# Current limitations (19 December 2026)

## Quality not yet measured

1. **The upgraded engine has not been measured on paid models.** Several features have offline tests only:
   - three candidate plans
   - targeted revision
   - frame-level join checks
   - build-state tracking

   Paid runs need the owner's approval, because the API credentials are the owner's.
2. **No video has reached the critic release bar of 80.** The best measured score is 71.8 (REVISE), for Cut C, a manually selected 60-second edit. The excellence target of 90 is a goal and is not enforced in code.
3. **The handover demo video is not autonomous.** It is Cut C plus a 1-second fade into a 3-second branded end card, all made locally with FFmpeg. No new critic score was produced for it.

## Calibration and evaluation

4. **Human calibration of the review resolution (144 / 270 / 540 px) is prepared but not run.** The label file and harness exist (`agents/tools/review_calibration.py`). Running it costs model calls.
5. **The learning loop's gates are rarely met.** Creative feedback is now passed into the next plan, but the learning agent needs published-performance data that does not exist yet.
6. **Some critic dimensions are measurement proxies** (for example motion-based pace), not human judgements.

## Platform and operations

7. **Publishing is manual.** Upload through the platform APIs is planned, not built.
8. **Local open models are limited by laptop hardware.** The laptop has 16 GB RAM and a 2 GB GPU, so only small CPU models run (slowly). They are suitable for integration tests, not for judging quality. A cloud GPU would be a paid resource.
9. **The upgrade is on staging only.** Production on the VM still runs the last committed release. Promotion needs the owner's approval.
10. **The replay test `test_checkagent_replay.py` is excluded.** It replays a recording made with older prompts (see `TESTING.md`).
11. **Footage dependence.** Long videos need enough hands-free moments. Some days cannot fill 60 s without repeating shots, and the system holds them instead.
