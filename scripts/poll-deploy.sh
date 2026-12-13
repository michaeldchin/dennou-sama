#!/usr/bin/env bash
# Poll for changes and redeploy only when main has moved (no GitHub Actions).
# Point a cron job at this, e.g. every 2 minutes:
#
#   */2 * * * * /volume1/docker/dennou-ai-bot/scripts/poll-deploy.sh >> /tmp/dennou-deploy.log 2>&1
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$APP_DIR"

git fetch --quiet origin main
if [ "$(git rev-parse HEAD)" != "$(git rev-parse origin/main)" ]; then
  echo "==> update detected, deploying"
  exec "$APP_DIR/scripts/deploy.sh"
fi
echo "==> up to date"
