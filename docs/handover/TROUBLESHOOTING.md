# Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Hundreds of test errors from `conftest._make_clip` (`FileNotFoundError`) | FFmpeg is not on Python's `PATH` | Add the FFmpeg `bin` folder to `PATH` before running pytest. The WinGet install is not always on the path a subprocess sees. |
| `pytest tests` fails to collect: "import file mismatch … test_api.py" | `tests/backend/test_api.py` and `tests/cloud/test_api.py` share a module name | Run each suite on its own (see README). |
| "No space left on device" on Windows | `%TEMP%` is on a full `C:` drive | `set TMP=E:\...\.tmp\tmp` and `set TEMP=...`, then pass `--basetemp E:/.../pytest`. |
| ffmpeg crashes on `drawtext` with "Fontconfig error" | The Windows FFmpeg build has no fontconfig file | Render text with Pillow to a PNG and overlay it. The pipeline already does this. |
| Every agent reports "no model configured" | No key is set, or `AT_ZERO_SPEND=1` is on | Expected in development. The deterministic fallbacks run. For a paid run, unset the guard **only with the owner's approval**. |
| A trace shows `ZeroSpendBlocked` | The guard refused a paid call | Working as designed. |
| Groq answers 403 "error code: 1010" | A request was sent without a User-Agent | Already handled in `llm_tools._http`. Keep `AT_LLM_USER_AGENT` non-empty. |
| 429 / 503 from Groq or Gemini | Free-tier rate limits | The client retries with back-off inside a time budget, then falls back. |
| SSH through IAP: "destination read failed" | The VM is stopped, booting, or busy with a heavy render | Check that the status is RUNNING, wait, and retry. Do not restart the VM without the owner's approval. |
| A day is never delivered | It failed its retries and is recorded in `logs/bucket_cycle_retry.json` | Read the job log in `logs/<job>.log`. Later days are not blocked. |
| A cut arrives as `REVIEW_COPY` / `not approved` | Creative review held the plan (below 75, or broken continuity) | It can be viewed but never approved as is. Re-shoot or re-edit. |
| The long video comes back shorter than 60 s | Not enough hands-free moments in the footage | See `footage_quality.json` in the build folder for recommended extra footage. |
