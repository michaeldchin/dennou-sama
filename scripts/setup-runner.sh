#!/usr/bin/env bash
# One-time setup of a self-hosted GitHub Actions runner on the NAS.
#
# The runner runs as a plain process on the NAS host (not in Docker), so the
# deploy job's `docker compose` targets the same daemon and the persistent
# checkout that already runs the bot - no docker-socket/DinD fiddling.
#
# Usage (on the NAS, over SSH):
#   sudo bash scripts/setup-runner.sh <github-token>
#
# <github-token> is a PAT for registering runners:
#   - fine-grained: "Administration: Read and write" on this repo, or
#   - classic:      "repo" scope.
# It is used only by ./config.sh to register; it is not written to disk.
set -euo pipefail

TOKEN="${1:-}"
REPO_URL="https://github.com/michaeldchin/dennou-sama"
RUNNER_NAME="dennou-nas"
LABELS="nas"
INSTALL_DIR="${RUNNER_DIR:-/opt/dennou-actions-runner}"

if [ -z "$TOKEN" ]; then
  echo "usage: $0 <github-pat>" >&2
  exit 1
fi

ARCH="$(uname -m)"
case "$ARCH" in
  x86_64) RUNNER_ARCH="x64" ;;
  aarch64 | arm64) RUNNER_ARCH="arm64" ;;
  *)
    echo "unsupported architecture: $ARCH" >&2
    exit 1
    ;;
esac

mkdir -p "$INSTALL_DIR"
cd "$INSTALL_DIR"

if [ ! -x ./run.sh ]; then
  VERSION="$(curl -fsSL https://api.github.com/repos/actions/runner/releases/latest \
    | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p')"
  TARBALL="actions-runner-linux-${RUNNER_ARCH}-${VERSION#v}.tar.gz"
  echo "==> downloading $TARBALL"
  curl -fsSL -o runner.tgz \
    "https://github.com/actions/runner/releases/download/${VERSION}/${TARBALL}"
  tar xzf runner.tgz
  rm runner.tgz
fi

if [ -x ./bin/installdependencies.sh ]; then
  echo "==> installing runner dependencies"
  sudo ./bin/installdependencies.sh
fi

echo "==> configuring runner ($RUNNER_NAME, labels: $LABELS)"
./config.sh --unattended --url "$REPO_URL" --token "$TOKEN" \
  --name "$RUNNER_NAME" --labels "$LABELS" --replace

if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
  echo "==> installing systemd service"
  sudo ./svc.sh install
  sudo ./svc.sh start
  echo "==> done: runner 'dennou-nas' is running as a service"
else
  echo "==> no systemd; start it manually and keep it alive, e.g.:"
  echo "    cd $INSTALL_DIR && nohup ./run.sh > runner.log 2>&1 &"
fi
