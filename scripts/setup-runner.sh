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

fetch_stdout() {
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$1"
  elif command -v wget >/dev/null 2>&1; then wget -qO- "$1"
  else echo "error: neither curl nor wget is installed" >&2; return 1; fi
}
download() {
  if command -v curl >/dev/null 2>&1; then curl -fsSL "$1" -o "$2"
  elif command -v wget >/dev/null 2>&1; then wget -q "$1" -O "$2"
  else echo "error: neither curl nor wget is installed" >&2; return 1; fi
}

if [ ! -x ./run.sh ]; then
  VERSION="$(fetch_stdout https://api.github.com/repos/actions/runner/releases/latest \
    | sed -n 's/.*"tag_name": *"\([^"]*\)".*/\1/p')"
  VERSION="${VERSION:-v2.326.1}"
  TARBALL="actions-runner-linux-${RUNNER_ARCH}-${VERSION#v}.tar.gz"
  echo "==> downloading $TARBALL"
  download \
    "https://github.com/actions/runner/releases/download/${VERSION}/${TARBALL}" \
    runner.tgz
  tar xzf runner.tgz
  rm runner.tgz
fi

if [ -x ./bin/installdependencies.sh ]; then
  echo "==> installing runner dependencies (best-effort)"
  # UGOS Pro reports a non-standard ID in /etc/os-release, so the runner's
  # installer cannot detect the distro even though it is Debian 12 based.
  # The self-contained runner's native deps (libssl3, libicu72, libkrb5-3,
  # zlib1g) ship with bookworm, so a detection failure is not fatal here.
  sudo ./bin/installdependencies.sh || \
    echo "!! runner dependency installer could not detect the OS; continuing anyway"
fi

echo "==> configuring runner ($RUNNER_NAME, labels: $LABELS)"
# This script is meant to be run with sudo; the runner otherwise refuses to
# run as root. svc.sh also sets this in the systemd unit when run as root.
export RUNNER_ALLOW_RUNASROOT=1
./config.sh --unattended --url "$REPO_URL" --pat "$TOKEN" \
  --name "$RUNNER_NAME" --labels "$LABELS" --replace

# svc.sh runs the service as the invoking (non-root) user, but the config
# above ran as root. Without this the listener cannot write its _diag logs
# and crash-loops, showing as "offline" on GitHub.
if [ -n "${SUDO_USER:-}" ] && id -u "$SUDO_USER" >/dev/null 2>&1; then
  echo "==> giving ownership to service user $SUDO_USER"
  chown -R "$SUDO_USER":"$(id -gn "$SUDO_USER")" "$INSTALL_DIR"
fi

# The deploy job shells out to the host Docker daemon (deploy.sh runs git in a
# container when the host has no git, and then `docker compose`). The service
# runs as $SUDO_USER, so put that user in the group that owns the socket.
if [ -n "${SUDO_USER:-}" ] && [ -S /var/run/docker.sock ]; then
  docker_group="$(stat -c '%G' /var/run/docker.sock 2>/dev/null || true)"
  if [ -n "$docker_group" ] && getent group "$docker_group" >/dev/null 2>&1; then
    echo "==> adding $SUDO_USER to group $docker_group for Docker access"
    usermod -aG "$docker_group" "$SUDO_USER"
  fi
fi

if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
  echo "==> installing systemd service"
  sudo ./svc.sh install
  sudo ./svc.sh start
  echo "==> done: runner 'dennou-nas' is running as a service"
else
  echo "==> no systemd; start it manually and keep it alive, e.g.:"
  echo "    cd $INSTALL_DIR && nohup ./run.sh > runner.log 2>&1 &"
fi
