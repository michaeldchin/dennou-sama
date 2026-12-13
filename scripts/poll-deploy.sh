#!/usr/bin/env bash
# Poll for changes and redeploy only when main has moved (no GitHub Actions).
# Point a cron job at this, e.g. every 2 minutes:
#
#   */2 * * * * /volume1/docker/dennou-ai-bot/scripts/poll-deploy.sh >> /tmp/dennou-deploy.log 2>&1
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

if command -v git >/dev/null 2>&1; then
  git_cmd() { git "$@"; }
else
  git_cmd() { docker run --rm -v "$APP_DIR":/repo -w /repo alpine/git "$@"; }
fi

git_cmd fetch --quiet origin main
if [ "$(git_cmd rev-parse HEAD)" != "$(git_cmd rev-parse origin/main)" ]; then
  echo "==> update detected, deploying"
  exec "$APP_DIR/scripts/deploy.sh"
fi
echo "==> up to date"
