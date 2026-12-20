#!/usr/bin/env bash
# Run ONE staging package job, isolated from production.
#
#   run_staging.sh <job-id> <footage-dir> [package args...]
#   e.g. run_staging.sh pilot-c2p-new /opt/alpha_titans/staging/footage/c2p --no-shorts
#
# Isolation:
#   * code      /opt/alpha_titans/staging/app        (production: /opt/alpha_titans/app)
#   * outputs   /opt/alpha_titans/staging/data/...   (its own _agents/state.db)
#   * lock      /opt/alpha_titans/staging/run.lock   (never the bucket_cycle lock)
#   * no cron, no bucket writes, no publishing; production keys are read only
#   * waits while a production cycle is running, and never starts one
set -euo pipefail

ROOT=/opt/alpha_titans/staging
# The code to run. Default: the staged upgrade. For the "previous pipeline"
# side of a comparison, point it at a read-only copy of the production code
# (staging/app-previous); outputs still go to staging/data.
APP=${STAGING_APP:-$ROOT/app}
JOB=${1:?job id}
SRC=${2:?footage dir}
shift 2

[ -d "$APP/server" ] || { echo "app missing: $APP" >&2; exit 2; }
case "$APP" in "$ROOT"/*) ;; *) echo "APP must live under $ROOT" >&2; exit 2;; esac
[ -d "$SRC" ] || { echo "footage missing: $SRC" >&2; exit 2; }
case "$JOB" in *[!A-Za-z0-9._-]*) echo "bad job id" >&2; exit 2;; esac
mkdir -p "$ROOT/data/outputs" "$ROOT/data/uploads" "$ROOT/logs"

# Production first: never compete with a running cycle for CPU or quota.
while pgrep -f "cloud.bucket_cycle" >/dev/null 2>&1; do
  echo "$(date -u +%FT%TZ) production cycle running; staging waits"
  sleep 60
done

exec 9>"$ROOT/run.lock"
flock -n 9 || { echo "another staging run is active" >&2; exit 3; }

set -a
. /opt/alpha_titans/vm.env              # keys and model settings only
set +a
export AT_WORK_ROOT="$ROOT/data"
export AT_UPLOADS_DIR="$ROOT/data/uploads"
export AT_OUTPUTS_DIR="$ROOT/data/outputs"
export AT_BUCKET_ROOT=""                 # staging never reads or writes the bucket
export AT_MUSIC_DIR=${AT_MUSIC_DIR:-/opt/alpha_titans/music}
export AT_LONG_TARGET=${AT_LONG_TARGET:-60}
export AT_STAGING=1

cd "$APP/server"
LOG="$ROOT/logs/$JOB.log"
echo "$(date -u +%FT%TZ) staging $JOB from $SRC (app $APP $(cat "$APP/DEPLOYED" 2>/dev/null || echo unknown))" | tee -a "$LOG"
/usr/bin/time -v nice -n 10 /opt/alpha_titans/.venv/bin/python -m agents.runner package \
  --src "$SRC" --job-id "$JOB" --run-id "$JOB" "$@" 2>&1 | tee -a "$LOG"
