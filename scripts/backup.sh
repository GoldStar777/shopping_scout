#!/usr/bin/env bash
set -euo pipefail

# Wardrobe Scout — Backup & Restore Utility
# Creates consistent SQLite + image + config backups, or restores from an archive.

RESTORE_PATH=""
AUTO_YES=0

usage() {
  cat <<'EOF'
Usage:
  ./scripts/backup.sh
  ./scripts/backup.sh --restore <path-to-archive.tar.gz> [--yes]

Options:
  --restore <archive>   Restore wardrobe DB, images, configs, and .env from a backup archive
  -y, --yes             Skip confirmation prompt during --restore
  -h, --help            Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --restore)
      if [[ $# -lt 2 ]] || [[ -z "${2:-}" ]]; then
        echo "Error: --restore requires a path to a .tar.gz backup archive." >&2
        exit 1
      fi
      RESTORE_PATH="$2"
      shift 2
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

PYTHON_BIN="python3"
if [[ -x "$PWD/.venv/bin/python" ]]; then
  PYTHON_BIN="$PWD/.venv/bin/python"
fi

if [[ -n "$RESTORE_PATH" ]]; then
  if [[ ! -f "$RESTORE_PATH" ]]; then
    echo "Error: Backup archive not found: $RESTORE_PATH" >&2
    exit 1
  fi

  # Guard against unsafe archive member paths
  if ! "$PYTHON_BIN" - "$RESTORE_PATH" <<'PY'
import sys
import tarfile

with tarfile.open(sys.argv[1], "r:gz") as tf:
    for member in tf.getmembers():
        name = member.name
        if name.startswith("/") or ".." in name.split("/"):
            raise SystemExit(f"Refusing unsafe archive member path: {name}")
PY
  then
    exit 1
  fi

  if [[ "$AUTO_YES" -eq 0 ]]; then
    echo "This will overwrite your local data/, runtime config/*.yaml, and .env (if present in archive)."
    printf "Restore from '%s'? [y/N]: " "$RESTORE_PATH"
    read -r REPLY
    case "$REPLY" in
      [yY]|[yY][eE][sS])
        ;;
      *)
        echo "Restore cancelled."
        exit 0
        ;;
    esac
  fi

  GUI_DOMAIN="gui/$(id -u)"
  APP_PLIST="$HOME/Library/LaunchAgents/com.wardrobescout.app.plist"
  WAS_RUNNING=0
  if [[ "$(uname -s)" == "Darwin" ]] && launchctl print "$GUI_DOMAIN/com.wardrobescout.app" >/dev/null 2>&1; then
    WAS_RUNNING=1
    launchctl bootout "$GUI_DOMAIN/com.wardrobescout.app" 2>/dev/null || true
  fi

  # Remove WAL/SHM sidecars before replacing database files
  rm -f \
    "$PWD/data/wardrobe.db-wal" "$PWD/data/wardrobe.db-shm" \
    "$PWD/data/inspector_cache.sqlite-wal" "$PWD/data/inspector_cache.sqlite-shm"

  mkdir -p "$PWD/data" "$PWD/config"
  tar -xzf "$RESTORE_PATH" -C "$PWD"
  echo "==> Restored archive into $PWD"

  if [[ "$(uname -s)" == "Darwin" ]] && [[ -f "$APP_PLIST" ]]; then
    if [[ "$WAS_RUNNING" -eq 1 ]]; then
      launchctl bootstrap "$GUI_DOMAIN" "$APP_PLIST" 2>/dev/null || true
      launchctl kickstart -k "$GUI_DOMAIN/com.wardrobescout.app" 2>/dev/null || true
      echo "==> Restarted com.wardrobescout.app"
    fi
  fi
  exit 0
fi

# Default: Create backup archive
mkdir -p "$PWD/backups"
STAMP="$(date +%Y%m%d-%H%M%S)"
ARCHIVE_PATH="$PWD/backups/wardrobescout-backup-${STAMP}.tar.gz"
STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

mkdir -p "$STAGE_DIR/data" "$STAGE_DIR/config"

# Safely snapshot SQLite databases using sqlite3.Connection.backup() (WAL-safe)
"$PYTHON_BIN" - "$PWD" "$STAGE_DIR" <<'PY'
import sqlite3
import sys
from pathlib import Path

repo = Path(sys.argv[1])
stage = Path(sys.argv[2])

for rel in ("data/wardrobe.db", "data/inspector_cache.sqlite"):
    src = repo / rel
    if src.is_file():
        dst = stage / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(src)) as src_conn, sqlite3.connect(str(dst)) as dst_conn:
            src_conn.backup(dst_conn)
PY

if [[ -d "$PWD/data/anchor_images" ]]; then
  cp -R "$PWD/data/anchor_images" "$STAGE_DIR/data/anchor_images"
fi
if [[ -d "$PWD/data/wishlist_images" ]]; then
  cp -R "$PWD/data/wishlist_images" "$STAGE_DIR/data/wishlist_images"
fi

# Copy runtime config/*.yaml (exclude *.example.yaml)
shopt -s nullglob
for cfg in "$PWD"/config/*.yaml; do
  base="$(basename "$cfg")"
  if [[ "$base" != *.example.yaml ]]; then
    cp "$cfg" "$STAGE_DIR/config/$base"
  fi
done
shopt -u nullglob

if [[ -f "$PWD/.env" ]]; then
  cp "$PWD/.env" "$STAGE_DIR/.env"
fi

tar -czf "$ARCHIVE_PATH" -C "$STAGE_DIR" .
SIZE_HR="$(du -h "$ARCHIVE_PATH" | awk '{print $1}')"
echo "==> Backup created: $ARCHIVE_PATH ($SIZE_HR)"
