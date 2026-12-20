# Deployment, staging and rollback

Placeholders are used for infrastructure names. The real values are in the owner's VM notes and in `deploy/vm/README.md`.

| Placeholder | Meaning |
|---|---|
| `<PROJECT>` | GCP project |
| `<VM>` | Compute Engine instance |
| `<ZONE>` | Zone |
| `<BUCKET>` | Storage bucket |

## VM layout

```
/opt/alpha_titans/
  app/                 production code (committed release)       ← cron runs this
  .venv/               Python environment
  vm.env               secrets and settings (mode 600, never copied off the VM)
  app_data/outputs/    production outputs and _agents/state.db
  clean/YYYYMMDD/      local copy of each day's footage
  logs/                cycle.log, per-job logs, retry records
  rollback/            app-<commit>-<UTC>.tgz archives
  staging/             ISOLATED upgrade area
    app/               upgraded code; DEPLOYED records its git tree id
    app-previous/      copy of production code, for side-by-side runs
    data/outputs/      staging outputs and its own state.db
    logs/
```

cron, owned by the deploy user:

```
@reboot  sleep 120 && /opt/alpha_titans/app/deploy/vm/claude_cycle.sh
*/15 * * * * /opt/alpha_titans/app/deploy/vm/claude_cycle.sh
```

## Rules

- Production code, cron and `vm.env` are changed **only** with the owner's explicit approval.
- One production run at a time. Never leave a `bucket_cycle` lock behind. The VM is shared.
- Staging runs go through `deploy/vm/staging/run_staging.sh`, which:
  - waits while a production cycle is running;
  - takes its own lock (`staging/run.lock`);
  - redirects all work, uploads and outputs to `staging/data`;
  - sets `AT_BUCKET_ROOT=""`, so staging never reads from or delivers to the bucket.
- In development and staging validation, set `AT_ZERO_SPEND=1`. No paid model call can then be made.

## Sync the reviewed code to staging

From the laptop, with the VM running and an IAP tunnel open:

```bash
gcloud compute start-iap-tunnel <VM> 22 --zone=<ZONE> --project=<PROJECT> --local-host-port=localhost:2222
```

Then:

1. **Back up the current staging copy.**
   ```bash
   tar czf /opt/alpha_titans/rollback/staging-app-$(date -u +%Y%m%dT%H%MZ).tgz -C /opt/alpha_titans/staging app
   ```
2. **Ship the source** (`server/`, `pipeline/`, `deploy/`, `tests/`, `requirements*.txt`) as a tar over SSH into `staging/app`.
3. **Verify the hashes.** For every shipped file, compare `sha1sum` on the laptop and on the VM, normalising CRLF first (`tr -d '\r' | sha1sum`). Expect 0 differences.
4. **Check dependencies and smoke-test.** Imports must work, `ffmpeg -version` must run, and:
   ```bash
   cd staging/app/server && AT_ZERO_SPEND=1 /opt/alpha_titans/.venv/bin/python -c "import agents.graph"
   ```
5. **Prove zero-spend works.** With `AT_ZERO_SPEND=1`, a model call must return `ZeroSpendBlocked` and no request may be sent.
6. **Confirm production is untouched.** The contents of `app/` and the crontab must match what they were before the sync.

## Promote staging to production

Do this only after the owner approves. It has not been done.

1. Archive production:
   ```bash
   tar czf rollback/app-<commit>-<UTC>.tgz -C /opt/alpha_titans app
   ```
2. Wait until no `bucket_cycle` process is running.
3. Copy `staging/app` over `app/`, keeping `vm.env` in place.
4. Watch the next cycle in `logs/cycle.log`.

## Rollback

Production:

```bash
cd /opt/alpha_titans && tar xzf rollback/app-<commit>-<UTC>.tgz
```

This restores `app/` exactly. `vm.env`, outputs and the store are not inside the archive and are not touched.

Staging: restore the `staging-app-*.tgz` the same way, or delete `staging/` entirely. Production does not depend on it.
