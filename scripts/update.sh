#!/usr/bin/env bash
set -euo pipefail

# Wardrobe Scout — Safe Updater
# Backs up local data/configs, fast-forward pulls updates, upgrades deps if changed,
# runs idempotent SQLite migrations, and restarts the LaunchAgent service.

FORCE_DEPS=0

usage() {
  cat <<'EOF'
Usage: ./scripts/update.sh [OPTIONS]

Options:
  --force-deps   Re-run pip install -r requirements.txt even if requirements.txt did not change
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --force-deps)
      FORCE_DEPS=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "==> Step 1/5: Creating safety backup before update"
"$PWD/scripts/backup.sh"

REQ_HASH_BEFORE="$(shasum -a 256 "$PWD/requirements.txt" | awk '{print $1}')"

echo "==> Step 2/5: Pulling updates (git pull --ff-only)"
git pull --ff-only

REQ_HASH_AFTER="$(shasum -a 256 "$PWD/requirements.txt" | awk '{print $1}')"

if [[ ! -x "$PWD/.venv/bin/python" ]]; then
  echo "Error: Virtual environment not found at $PWD/.venv. Run ./scripts/install.sh first." >&2
  exit 1
fi

echo "==> Step 3/5: Checking Python dependencies"
if [[ "$FORCE_DEPS" -eq 1 ]] || [[ "$REQ_HASH_BEFORE" != "$REQ_HASH_AFTER" ]]; then
  echo "==> requirements.txt changed (or --force-deps set); upgrading .venv packages"
  "$PWD/.venv/bin/pip" install -r "$PWD/requirements.txt"
else
  echo "==> requirements.txt unchanged; skipping pip install"
fi

echo "==> Step 4/5: Running safe SQLite schema migrations"
"$PWD/.venv/bin/python" -c "from app.database import init_db; init_db()"

echo "==> Step 5/5: Restarting macOS service"
GUI_DOMAIN="gui/$(id -u)"
APP_PLIST="$HOME/Library/LaunchAgents/com.wardrobescout.app.plist"
if launchctl print "$GUI_DOMAIN/com.wardrobescout.app" >/dev/null 2>&1; then
  launchctl kickstart -k "$GUI_DOMAIN/com.wardrobescout.app"
  echo "==> Restarted com.wardrobescout.app"
elif [[ -f "$APP_PLIST" ]]; then
  launchctl bootstrap "$GUI_DOMAIN" "$APP_PLIST"
  launchctl kickstart -k "$GUI_DOMAIN/com.wardrobescout.app"
  echo "==> Bootstrapped and started com.wardrobescout.app"
else
  echo "Note: $APP_PLIST not found. Run ./scripts/install.sh to install LaunchAgents."
fi
