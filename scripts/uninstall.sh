#!/usr/bin/env bash
set -euo pipefail

# Wardrobe Scout — macOS Uninstaller
# Removes LaunchAgents and ~/Applications/Wardrobe Scout.app while keeping user data/ and config/ safe
# unless --purge-data is explicitly passed.

PURGE_DATA=0
AUTO_YES=0

usage() {
  cat <<'EOF'
Usage: ./scripts/uninstall.sh [OPTIONS]

Options:
  --purge-data   Also delete local data/, runtime config/*.yaml, .env, and .venv/
  -y, --yes      Skip confirmation prompt when --purge-data is used
  -h, --help     Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --purge-data)
      PURGE_DATA=1
      shift
      ;;
    -y|--yes)
      AUTO_YES=1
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

GUI_DOMAIN="gui/$(id -u)"
APP_PLIST="$HOME/Library/LaunchAgents/com.wardrobescout.app.plist"
SCRAPER_PLIST="$HOME/Library/LaunchAgents/com.wardrobescout.scraper.plist"
APP_BUNDLE="$HOME/Applications/Wardrobe Scout.app"

for label_plist in \
  "com.wardrobescout.app:$APP_PLIST" \
  "com.wardrobescout.scraper:$SCRAPER_PLIST"; do
  label="${label_plist%%:*}"
  plist="${label_plist#*:}"
  if launchctl print "$GUI_DOMAIN/$label" >/dev/null 2>&1; then
    launchctl bootout "$GUI_DOMAIN/$label" 2>/dev/null || true
    echo "==> Unloaded $label"
  fi
  if [[ -f "$plist" ]]; then
    launchctl bootout "$GUI_DOMAIN" "$plist" 2>/dev/null || true
    rm -f "$plist"
    echo "==> Removed $plist"
  fi
done

if [[ -d "$APP_BUNDLE" ]]; then
  rm -rf "$APP_BUNDLE"
  echo "==> Removed $APP_BUNDLE"
fi

if [[ "$PURGE_DATA" -eq 1 ]]; then
  if [[ "$AUTO_YES" -eq 0 ]]; then
    echo "WARNING: --purge-data will permanently delete data/, config/{profile,sources,discounts}.yaml, .env, and .venv/."
    printf "Continue? [y/N]: "
    read -r REPLY
    case "$REPLY" in
      [yY]|[yY][eE][sS])
        ;;
      *)
        echo "Data purge cancelled; LaunchAgents and Dock app were still removed."
        exit 0
        ;;
    esac
  fi

  rm -rf "$PWD/data" "$PWD/.venv"
  rm -f "$PWD/.env" "$PWD/config/profile.yaml" "$PWD/config/sources.yaml" "$PWD/config/discounts.yaml"
  echo "==> Purged local data/, runtime configs, .env, and .venv/ (backups/ and *.example.yaml preserved)"
else
  echo "==> Kept data/, config/, backups/, and .env intact on disk."
  echo "    (Pass --purge-data if you want to remove local data and .venv as well.)"
fi
