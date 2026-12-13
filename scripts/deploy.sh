#!/usr/bin/env bash
# Pull the latest main and redeploy the bot with docker compose.
#
# Run this on the NAS (or from a self-hosted runner job that shells into the
# persistent checkout on the NAS). It expects the repo to be cloned with its
# own `.env` and `data/` already in place - it never touches secrets.
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONTAINER="${CONTAINER_NAME:-dennou-ai-bot}"
cd "$APP_DIR"

# Some NASes (UGOS) have Docker but no git on the host; run git in a throwaway
# container that mounts this repo, so pull still works.
if command -v git >/dev/null 2>&1; then
  git_cmd() { git "$@"; }
else
  git_cmd() { docker run --rm -v "$APP_DIR":/repo -w /repo alpine/git "$@"; }
fi

echo "==> pulling main"
git_cmd pull --ff-only origin main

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
