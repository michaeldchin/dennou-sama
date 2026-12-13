#!/usr/bin/env bash
# Pull the latest main and redeploy the bot with docker compose.
#
# Run this on the NAS (or from a self-hosted runner job that shells into the
# persistent checkout on the NAS). It expects the repo to be cloned with its
# own `.env` and `data/` already in place - it never touches secrets.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="${CONTAINER_NAME:-discord-ai-bot}"
cd "$APP_DIR"

echo "==> pulling main"
git pull --ff-only origin main

echo "==> rebuilding"
docker compose pull
docker compose up -d --build --remove-orphans

echo "==> waiting for health"
for _ in $(seq 1 30); do
  status="$(docker inspect --format='{{.State.Health.Status}}' "$CONTAINER" 2>/dev/null || echo starting)"
  if [ "$status" = "healthy" ]; then
    echo "==> deploy healthy"
    exit 0
  fi
  sleep 5
done

echo "!! container did not become healthy; recent logs:" >&2
docker compose logs --tail=100 >&2 || true
exit 1
