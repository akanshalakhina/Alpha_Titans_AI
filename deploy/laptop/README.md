# The laptop's daily job (switched off)

> Removed on 11 Dec 2026 at the user's request. The VM is started from the web
> (GCP console, Start on `myyukti`), as sir asked. The script stays here for a
> manual run, for example to refresh the channel numbers from BigQuery.

`daily_vm.sh` runs once a day from Windows Task Scheduler (task
**AlphaTitans daily VM**, 17:00 IST; if the laptop is off or asleep then, it
runs as soon as the laptop wakes up). It:

1. refreshes the channel numbers from BigQuery,
   `server/agents/channel_insights.json`. The VM cannot do this itself:
   BigQuery is not on the VM's internet list, and the VM's account only has
   storage access. `AT_CHANNEL_REFRESH=off` is set in `vm.env` for that reason;
2. starts `myyukti`;
3. copies the fresh numbers to the VM over the IAP tunnel;
4. copies the Claude fallback key (`ANTHROPIC_API_KEY` in `.env`) into the VM's
   `vm.env`. Set or change that key with `set_claude_key.ps1`; it is never
   shown or logged.

The VM's own cron (`*/15 * * * * …/claude_cycle.sh`) then builds every waiting
day from the bucket, and the owner's idle shutdown stops the VM 30 minutes
after the work ends.

The log is in `outputs/_laptop/daily_vm.log`.

## Commands

```powershell
Start-ScheduledTask -TaskName "AlphaTitans daily VM"      # run it now
Disable-ScheduledTask -TaskName "AlphaTitans daily VM"    # pause it
Enable-ScheduledTask -TaskName "AlphaTitans daily VM"     # resume it
```

To refresh the numbers without starting the VM, run it with
`AT_DAILY_NO_START=1`.

## Still needs the owner

Each of these would remove a dependency on the laptop:

- adding `bigquery.googleapis.com` to the VM's internet list;
- giving the VM's account the BigQuery scope and read access to the channel
  dataset;
- an instance schedule in GCP that starts the VM every day.
