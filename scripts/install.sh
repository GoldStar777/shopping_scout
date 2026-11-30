#!/usr/bin/env bash
set -euo pipefail

# Wardrobe Scout — macOS Installer
# Sets up .venv, installs dependencies, bootstraps local configs & SQLite DB,
# registers launchd background services, and builds ~/Applications/Wardrobe Scout.app.

NO_DAILY_SCRAPE=0
SKIP_PLAYWRIGHT=0

usage() {
  cat <<'EOF'
Usage: ./scripts/install.sh [OPTIONS]

Options:
  --no-daily-scrape   Skip loading the 07:30 AM daily background scraper LaunchAgent
  --skip-playwright   Skip installing Playwright Chromium (useful if offline)
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-daily-scrape)
      NO_DAILY_SCRAPE=1
      shift
      ;;
    --skip-playwright)
      SKIP_PLAYWRIGHT=1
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

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "Error: Wardrobe Scout macOS installer supports macOS (Darwin) only." >&2
  exit 1
fi

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

echo "==> Installing Wardrobe Scout from: $PWD"

# 1. Locate Python 3.11+
PYTHON_BIN=""
CANDIDATES=()
if [[ -x "$PWD/.venv/bin/python" ]]; then
  CANDIDATES+=("$PWD/.venv/bin/python")
fi
CANDIDATES+=(
  "python3.13"
  "python3.12"
  "python3.11"
  "python3"
  "/opt/homebrew/bin/python3.13"
  "/opt/homebrew/bin/python3.12"
  "/opt/homebrew/bin/python3.11"
  "/opt/homebrew/bin/python3"
  "/usr/local/bin/python3"
)

for candidate in "${CANDIDATES[@]}"; do
  if command -v "$candidate" >/dev/null 2>&1 || [[ -x "$candidate" ]]; then
    if "$candidate" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
      PYTHON_BIN="$candidate"
      break
    fi
  fi
done

if [[ -z "$PYTHON_BIN" ]]; then
  echo "Error: Python 3.11+ is required." >&2
  echo "Install it via Homebrew: brew install python@3.12" >&2
  exit 1
fi

PY_VER="$("$PYTHON_BIN" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}")')"
echo "==> Using Python $PY_VER ($PYTHON_BIN)"

# 2. Create .venv if absent & install Python packages
if [[ ! -d "$PWD/.venv" ]]; then
  echo "==> Creating virtual environment at $PWD/.venv"
  "$PYTHON_BIN" -m venv "$PWD/.venv"
fi

VENV_PY="$PWD/.venv/bin/python"
VENV_PIP="$PWD/.venv/bin/pip"

echo "==> Installing Python dependencies from requirements.txt"
"$VENV_PY" -m pip install --upgrade pip >/dev/null
"$VENV_PIP" install -r "$PWD/requirements.txt"

if [[ "$SKIP_PLAYWRIGHT" -eq 0 ]] && [[ -x "$PWD/.venv/bin/playwright" ]]; then
  echo "==> Installing Playwright Chromium for non-Shopify stores"
  if ! "$PWD/.venv/bin/playwright" install chromium; then
    echo "Warning: Playwright Chromium install failed (continuing; Shopify JSON stores still work)." >&2
  fi
fi

# 3. Bootstrap .env, config/*.yaml, and data/ directories without overwriting existing user data
if [[ ! -f "$PWD/.env" ]] && [[ -f "$PWD/.env.example" ]]; then
  cp "$PWD/.env.example" "$PWD/.env"
  echo "==> Created .env from .env.example"
fi

for cfg_name in profile sources discounts; do
  target_cfg="$PWD/config/${cfg_name}.yaml"
  example_cfg="$PWD/config/${cfg_name}.example.yaml"
  if [[ ! -f "$target_cfg" ]] && [[ -f "$example_cfg" ]]; then
    cp "$example_cfg" "$target_cfg"
    echo "==> Bootstrapped config/${cfg_name}.yaml from config/${cfg_name}.example.yaml"
  fi
done

mkdir -p "$PWD/data/anchor_images" "$PWD/data/wishlist_images" "$PWD/backups"

# Read WARDROBE_PORT from .env (default 8420)
PORT="$("$VENV_PY" -c '
import os
from pathlib import Path
from dotenv import dotenv_values
vals = dotenv_values(Path(".env")) if Path(".env").is_file() else {}
raw = (vals.get("WARDROBE_PORT") or os.environ.get("WARDROBE_PORT") or "8420").strip()
try:
    p = int(raw)
    print(p if 1 <= p <= 65535 else 8420)
except ValueError:
    print(8420)
')"

# 4. Initialize SQLite schema cleanly
echo "==> Initializing SQLite database schema"
"$VENV_PY" -c "from app.database import init_db; init_db()"

# 5. Generate & load ~/Library/LaunchAgents/com.wardrobescout.app.plist
LAUNCH_DIR="$HOME/Library/LaunchAgents"
mkdir -p "$LAUNCH_DIR"
APP_PLIST="$LAUNCH_DIR/com.wardrobescout.app.plist"
SCRAPER_PLIST="$LAUNCH_DIR/com.wardrobescout.scraper.plist"
GUI_DOMAIN="gui/$(id -u)"

"$VENV_PY" - "$APP_PLIST" "$PWD" "$PORT" <<'PY'
import plistlib
import sys
from pathlib import Path

plist_path = Path(sys.argv[1])
repo_dir = sys.argv[2]
port = sys.argv[3]

payload = {
    "Label": "com.wardrobescout.app",
    "ProgramArguments": [
        f"{repo_dir}/.venv/bin/uvicorn",
        "app.main:app",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ],
    "WorkingDirectory": repo_dir,
    "EnvironmentVariables": {
        "PYTHONUNBUFFERED": "1",
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
    },
    "RunAtLoad": True,
    "KeepAlive": {"SuccessfulExit": False},
    "StandardOutPath": "/tmp/com.wardrobescout.app.out.log",
    "StandardErrorPath": "/tmp/com.wardrobescout.app.err.log",
}
with plist_path.open("wb") as fh:
    plistlib.dump(payload, fh, sort_keys=False)
PY

plutil -lint "$APP_PLIST" >/dev/null
launchctl bootout "$GUI_DOMAIN/com.wardrobescout.app" 2>/dev/null || true
launchctl bootout "$GUI_DOMAIN" "$APP_PLIST" 2>/dev/null || true
launchctl bootstrap "$GUI_DOMAIN" "$APP_PLIST"
launchctl kickstart -k "$GUI_DOMAIN/com.wardrobescout.app"
echo "==> Loaded LaunchAgent: $APP_PLIST"

# 6. Optionally generate & load ~/Library/LaunchAgents/com.wardrobescout.scraper.plist
if [[ "$NO_DAILY_SCRAPE" -eq 0 ]]; then
  "$VENV_PY" - "$SCRAPER_PLIST" "$PWD" <<'PY'
import plistlib
import sys
from pathlib import Path

plist_path = Path(sys.argv[1])
repo_dir = sys.argv[2]

payload = {
    "Label": "com.wardrobescout.scraper",
    "ProgramArguments": [
        f"{repo_dir}/.venv/bin/python",
        f"{repo_dir}/scripts/daily_scrape.py",
    ],
    "WorkingDirectory": repo_dir,
    "EnvironmentVariables": {
        "PYTHONUNBUFFERED": "1",
        "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin",
    },
    "StartCalendarInterval": {"Hour": 7, "Minute": 30},
    "RunAtLoad": False,
    "StandardOutPath": "/tmp/wardrobescout.scraper.out.log",
    "StandardErrorPath": "/tmp/wardrobescout.scraper.err.log",
}
with plist_path.open("wb") as fh:
    plistlib.dump(payload, fh, sort_keys=False)
PY

  plutil -lint "$SCRAPER_PLIST" >/dev/null
  launchctl bootout "$GUI_DOMAIN/com.wardrobescout.scraper" 2>/dev/null || true
  launchctl bootout "$GUI_DOMAIN" "$SCRAPER_PLIST" 2>/dev/null || true
  launchctl bootstrap "$GUI_DOMAIN" "$SCRAPER_PLIST"
  echo "==> Loaded daily 07:30 scraper LaunchAgent: $SCRAPER_PLIST"
else
  echo "==> Skipped daily scraper LaunchAgent (--no-daily-scrape)"
fi

# 7. Build ~/Applications/Wardrobe Scout.app Dock launcher
USER_APPS_DIR="$HOME/Applications"
APP_BUNDLE="$USER_APPS_DIR/Wardrobe Scout.app"
mkdir -p "$APP_BUNDLE/Contents/MacOS" "$APP_BUNDLE/Contents/Resources"

cat >"$APP_BUNDLE/Contents/MacOS/launch" <<EOF
#!/usr/bin/env bash
set -euo pipefail

PORT="$PORT"
URL="http://127.0.0.1:\${PORT}/deals"
GUI_DOMAIN="gui/\$(id -u)"
PLIST_PATH="\$HOME/Library/LaunchAgents/com.wardrobescout.app.plist"

if ! curl -fsS --max-time 1 "\$URL" >/dev/null 2>&1; then
  launchctl kickstart -k "\${GUI_DOMAIN}/com.wardrobescout.app" >/dev/null 2>&1 \
    || { [[ -f "\$PLIST_PATH" ]] && launchctl bootstrap "\$GUI_DOMAIN" "\$PLIST_PATH" >/dev/null 2>&1; } \
    || true
  for _ in \$(seq 1 20); do
    if curl -fsS --max-time 1 "\$URL" >/dev/null 2>&1; then
      break
    fi
    sleep 0.5
  done
fi

open "\$URL"
EOF
chmod +x "$APP_BUNDLE/Contents/MacOS/launch"

"$VENV_PY" - "$APP_BUNDLE/Contents/Info.plist" <<'PY'
import plistlib
import sys
from pathlib import Path

info_path = Path(sys.argv[1])
payload = {
    "CFBundleName": "Wardrobe Scout",
    "CFBundleDisplayName": "Wardrobe Scout",
    "CFBundleIdentifier": "com.wardrobescout.launcher",
    "CFBundleVersion": "1.0",
    "CFBundleShortVersionString": "1.0",
    "CFBundleExecutable": "launch",
    "CFBundlePackageType": "APPL",
    "CFBundleIconFile": "AppIcon",
    "LSUIElement": True,
}
with info_path.open("wb") as fh:
    plistlib.dump(payload, fh, sort_keys=False)
PY
plutil -lint "$APP_BUNDLE/Contents/Info.plist" >/dev/null

# Best-effort Savile Navy monogram icon (AppIcon.icns)
if command -v iconutil >/dev/null 2>&1; then
  "$VENV_PY" - "$APP_BUNDLE/Contents/Resources/AppIcon.icns" <<'PY' || true
import subprocess
import sys
import tempfile
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

icns_out = Path(sys.argv[1])
with tempfile.TemporaryDirectory() as td:
    iconset = Path(td) / "AppIcon.iconset"
    iconset.mkdir()

    base = Image.new("RGBA", (1024, 1024), (27, 42, 74, 255))
    draw = ImageDraw.Draw(base)
    draw.rounded_rectangle((32, 32, 992, 992), radius=192, fill=(27, 42, 74, 255), outline=(229, 224, 216, 255), width=16)

    font = None
    for font_path in (
        "/System/Library/Fonts/Supplemental/Georgia Bold.ttf",
        "/System/Library/Fonts/Supplemental/Times New Roman Bold.ttf",
        "/System/Library/Fonts/NewYork.ttf",
    ):
        if Path(font_path).is_file():
            try:
                font = ImageFont.truetype(font_path, 410)
                break
            except Exception:
                pass
    if font is None:
        font = ImageFont.load_default()

    bbox = draw.textbbox((0, 0), "WS", font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text(((1024 - tw) / 2 - bbox[0], (1024 - th) / 2 - bbox[1]), "WS", fill=(250, 248, 245, 255), font=font)

    sizes = [
        ("icon_16x16.png", 16),
        ("icon_16x16@2x.png", 32),
        ("icon_32x32.png", 32),
        ("icon_32x32@2x.png", 64),
        ("icon_128x128.png", 128),
        ("icon_128x128@2x.png", 256),
        ("icon_256x256.png", 256),
        ("icon_256x256@2x.png", 512),
        ("icon_512x512.png", 512),
        ("icon_512x512@2x.png", 1024),
    ]
    for name, px in sizes:
        base.resize((px, px), Image.Resampling.LANCZOS).save(iconset / name)

    subprocess.run(["iconutil", "-c", "icns", str(iconset), "-o", str(icns_out)], check=True)
PY
fi

touch "$APP_BUNDLE"

cat <<EOF

Wardrobe Scout is installed and running!
  Web Workbench: http://127.0.0.1:${PORT}
  Dock Launcher: $APP_BUNDLE (drag to your macOS Dock!)

Next optional steps:
  - Add a free Gemini API key to .env (GEMINI_API_KEY=...) for faster cloud photo inspection,
    then restart with: launchctl kickstart -k gui/$(id -u)/com.wardrobescout.app
  - Click "? Guide" in the top bar anytime for a quick tour of the 4 core tabs.
EOF
