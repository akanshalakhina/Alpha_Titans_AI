#!/usr/bin/env bash
# Alpha Titans on myyukti: new footage in the bucket -> a finished video.
#
# Run by cron as the normal user (no sudo needed):
#   */15 * * * * /opt/alpha_titans/app/deploy/vm/claude_cycle.sh
#
# 1. A cheap check first: if no shooting day is waiting, exit at once.
#    No Claude call, no tokens spent, nothing in the logs.
# 2. Work waiting: Claude Code (headless) runs the pass, reads the logs if
#    it fails, retries once and writes a short report. It may only run the
#    commands listed in --allowedTools.
# 3. No `claude` on the machine (or AT_CYCLE_WITHOUT_CLAUDE=1): the same
#    pass runs directly, so footage is never stuck behind the CLI.
set -uo pipefail

ROOT=${AT_WORK_ROOT:-/opt/alpha_titans}
APP="$ROOT/app"
LOGS="$ROOT/logs"
mkdir -p "$LOGS"

# Keys and settings live outside the repo (see vm.env.example).
if [ -f "$ROOT/vm.env" ]; then set -a; . "$ROOT/vm.env"; set +a; fi
export PATH="$HOME/.local/bin:$HOME/.npm-global/bin:/usr/local/bin:$PATH"
# The agents' Python packages live in a venv (no sudo on the VM).
[ -x "$ROOT/.venv/bin/python3" ] && export PATH="$ROOT/.venv/bin:$PATH"
export AT_WORK_ROOT="$ROOT"
cd "$APP/server" || exit 1

python3 -m cloud.bucket_cycle --pending >/dev/null 2>>"$LOGS/cycle.log"
rc=$?
[ "$rc" -eq 0 ] && exit 0
if [ "$rc" -ne 10 ]; then
  echo "$(date -Is) pending check failed (exit $rc)" >> "$LOGS/cycle.log"
  exit 1
fi

echo "$(date -Is) footage waiting - starting a pass" >> "$LOGS/cycle.log"
if command -v claude >/dev/null 2>&1 && [ "${AT_CYCLE_WITHOUT_CLAUDE:-0}" != 1 ]; then
  claude -p "$(cat "$APP/deploy/vm/cycle_prompt.md")" \
    --allowedTools "Bash(python3 -m cloud.bucket_cycle:*)" \
                   "Bash(python3 -m agents.runner:*)" \
                   "Bash(tail:*)" "Read" \
    --max-turns 30 >> "$LOGS/claude_cycle.log" 2>&1
else
  python3 -m cloud.bucket_cycle >> "$LOGS/cycle.log" 2>&1
fi
