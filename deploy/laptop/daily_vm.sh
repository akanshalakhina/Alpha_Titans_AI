#!/usr/bin/env bash
# Alpha Titans - the laptop's daily job (Windows Task Scheduler runs it; see
# deploy/laptop/README.md). It does the two things the VM cannot do itself:
#
# 1. Refresh the channel numbers from BigQuery. The VM cannot reach
#    BigQuery (it is not on the VM's internet list and the VM's account has
#    a storage-only scope), so the laptop reads them and pushes the file.
# 2. Start myyukti. Its own cron (*/15, claude_cycle.sh) then builds every
#    waiting day from the bucket, and the owner's idle shutdown stops the VM
#    30 minutes after the work ends.
#
# Nothing here builds videos or touches the bucket. Log: outputs/_laptop/.
set -uo pipefail

REPO=${AT_REPO:-/e/alpha_titans}
LOG_DIR="$REPO/outputs/_laptop"
mkdir -p "$LOG_DIR"
exec >>"$LOG_DIR/daily_vm.log" 2>&1
echo "=== $(date '+%Y-%m-%d %H:%M:%S %Z') daily start"

export PATH="/c/Users/Akansha/AppData/Local/Google/Cloud SDK/google-cloud-sdk/bin:$PATH"
VM=myyukti; ZONE=asia-south1-c; PROJECT=samriddhi-production; PORT=2222
SSH=(ssh -i "$HOME/.ssh/google_compute_engine" -p "$PORT"
     -o UserKnownHostsFile="$HOME/.ssh/known_hosts_myyukti"
     -o BatchMode=yes -o ConnectTimeout=20 akansha@localhost)
INSIGHTS="$REPO/server/agents/channel_insights.json"
DEST=/opt/alpha_titans/app/server/agents/channel_insights.json

# 1. channel numbers (a failure keeps the last file; it never stops the run)
if (cd "$REPO/server" && PYTHONIOENCODING=utf-8 timeout 300 python -c \
      "from agents import channel_report as c; c.write_report('../outputs/_laptop/reports')"); then
  echo "channel numbers refreshed from BigQuery"
else
  echo "channel refresh failed - the VM keeps its last numbers"
fi

# 2. start the VM (a no-op when it is already running)
if [ "${AT_DAILY_NO_START:-0}" = 1 ]; then
  echo "AT_DAILY_NO_START=1 - not starting the VM"; exit 0
fi
if ! gcloud compute instances start "$VM" --zone="$ZONE" --project="$PROJECT" --quiet; then
  echo "could not start the VM (gcloud login expired? run: gcloud auth login)"
  exit 1
fi

# 3. push the numbers: reuse an open tunnel, else open one just for this.
# No connection check: the VM is still booting, and gcloud's check would
# fail and exit; the listener itself waits fine until sshd is up.
TUN=""
open_tunnel() {
  gcloud compute start-iap-tunnel "$VM" 22 --zone="$ZONE" --project="$PROJECT" \
    --local-host-port="localhost:$PORT" --iap-tunnel-disable-connection-check \
    >/dev/null 2>&1 &
  TUN=$!
}
for _ in $(seq 1 24); do
  "${SSH[@]}" true 2>/dev/null && break
  if [ -z "$TUN" ] || ! kill -0 "$TUN" 2>/dev/null; then
    netstat -ano | grep -q "127.0.0.1:$PORT .*LISTENING" || open_tunnel
  fi
  sleep 15
done
if "${SSH[@]}" "cat > $DEST.new && mv $DEST.new $DEST" < "$INSIGHTS"; then
  echo "channel numbers pushed to the VM"
  # The Claude fallback key (set on the laptop with set_claude_key.ps1):
  # copied into vm.env through a pipe, never on a command line or in a log.
  KEY=$(grep '^ANTHROPIC_API_KEY=' "$REPO/.env" 2>/dev/null | tail -1 \
        | cut -d= -f2- | tr -d '\r"')
  if [ -n "$KEY" ]; then
    printf '%s\n' "$KEY" | "${SSH[@]}" 'f=/opt/alpha_titans/vm.env;
      IFS= read -r k; [ -n "$k" ] || exit 1; umask 077;
      grep -v "^ANTHROPIC_API_KEY=" "$f" > "$f.tmp";
      printf "ANTHROPIC_API_KEY=%s\n" "$k" >> "$f.tmp";
      mv "$f.tmp" "$f"; chmod 600 "$f"' \
      && echo "Claude key copied to the VM" \
      || echo "Claude key NOT copied to the VM"
  fi
  KEY=""
else
  echo "VM started but SSH did not answer - the VM keeps its last numbers"
fi
if [ -n "$TUN" ]; then                       # close only the tunnel we opened
  WINPID=$(cat "/proc/$TUN/winpid" 2>/dev/null)
  [ -n "$WINPID" ] && taskkill //F //T //PID "$WINPID" >/dev/null 2>&1
  kill "$TUN" 2>/dev/null
fi
echo "done - the VM's cron builds any waiting day; idle shutdown stops it after"
