# Wardrobe Scout

**A 100% locally hosted menswear shopping, fit deduction, and price-intelligence workbench for macOS.**

Wardrobe Scout scrapes whitelisted UK menswear stores, logs every price snapshot locally to track true 90-day historical lows, embeds photos of clothes you already own with `Marqo-FashionSigLIP`, and scores every listing along two independent axes — **Goodness (`G`)** and **Deal Value (`D`)** — learning your personal Value-for-Money (`VfM`) taste over time.

Built for **Apple Silicon Macs (M1/M2/M3/M4 recommended)** with native Metal (`MPS`) acceleration and optional MLX local vision models, and fully supported on **Intel Macs** (CPU mode).

---

## Key Features

- **Local Visual Taste Matching (`Marqo-FashionSigLIP`):** Embeds your wardrobe photos and scraped product images completely offline (`MPS` on Apple Silicon, `CPU` on Intel) to rank visual compatibility and find cheaper visual dupes.
- **3-Tier Hybrid Vision AI:** Automatically inspects uploaded garment photos or pasted URLs using an optional free-tier **Gemini Flash-Lite** API key (`GEMINI_API_KEY`), falling back seamlessly to an offline local **MLX VLM (`Qwen2.5-VL-3B-Instruct-4bit`)** on Apple Silicon and deterministic `Marqo-FashionSigLIP` classification.
- **Automated UK Menswear Scraping & 90-Day Price Tracking:** Fetches live listings via Shopify `.json` feeds and `Crawl4AI` / Playwright across 16 starter UK stores, deduplicating `PriceHistory` snapshots, marking out-of-stock or delisted items automatically, and stacking student discounts (`UNiDAYS`, `Student Beans`).
- **Fit Deduction & Soft Context Badges:** Learns chest, waist, inseam, thigh-room, and collar tolerances from your owned garments and brand size charts. Never silently deletes items—attaches soft tags like `Breathable / Sweat-Safe`, `Thigh-Friendly Cut`, `Warm / Loungewear Only`, and `At 90-Day Low`.
- **Pass & Teach Feedback Loop:** Dismissing a deal lets you tap a quick reason or write plain English (e.g., *"no brushback fleece"* or *"avoid oversized boxy fits"*), immediately updating learned rules and Rocchio taste vectors.
- **100% Private by Design:** Your measurements, owned garment photos (`data/anchor_images/`), wishlist images, feedback history, SQLite databases (`data/wardrobe.db`), `.env`, and personal `config/*.yaml` stay on your Mac and are gitignored.

---

## Quickstart (macOS — 3 Commands)

Requires macOS and **Python 3.11+** (if needed: `brew install python@3.12`).

```bash
git clone https://github.com/aadi-deshmukh/shopping_scout.git wardrobe-scout
cd wardrobe-scout
./scripts/install.sh
```

What `./scripts/install.sh` does for you:
1. Creates `.venv` and installs `requirements.txt` plus Playwright Chromium for non-Shopify stores.
2. Bootstraps `.env` from `.env.example` and starter YAML configs (`config/profile.yaml`, `config/sources.yaml`, `config/discounts.yaml`) from `config/*.example.yaml` (never overwriting existing files).
3. Initializes the local SQLite database (`data/wardrobe.db`).
4. Installs and starts the background macOS LaunchAgent (`com.wardrobescout.app`) on `http://127.0.0.1:8420`, plus an optional daily `07:30` scraper (`com.wardrobescout.scraper`).
5. Builds **`~/Applications/Wardrobe Scout.app`** so you can launch it from Spotlight or drag it directly into your macOS Dock.

> **Prefer manual scraping only?** Pass `--no-daily-scrape` to skip loading the 07:30 AM background scraper:
> ```bash
> ./scripts/install.sh --no-daily-scrape
> ```

Once complete, open **[http://127.0.0.1:8420](http://127.0.0.1:8420)** in Safari or Chrome (or double-click `~/Applications/Wardrobe Scout.app`).

---

## Optional Free `GEMINI_API_KEY` Setup

Wardrobe Scout works completely offline out of the box. Adding a free Google AI Studio key unlocks faster cloud Vision AI for photo auto-fill and plain-English Pass & Teach parsing (no user body stats or owned-item history are ever sent to external APIs).

1. Create a free API key at [Google AI Studio](https://aistudio.google.com/apikey).
2. Open `.env` in your repository root and paste your key:
   ```dotenv
   GEMINI_API_KEY=your_free_api_key_here
   WARDROBE_PORT=8420
   ```
3. Restart the background web service so it picks up the updated `.env`:
   ```bash
   launchctl kickstart -k gui/$(id -u)/com.wardrobescout.app
   ```

**Apple Silicon Local VLM Warmup (Optional):** To pre-download the offline Tier-3 Vision model (`mlx-community/Qwen2.5-VL-3B-Instruct-4bit`) for fully offline AI inspection:
```bash
.venv/bin/python -m app.ai_inspector --warmup-vlm
```

---

## Everyday Usage Guide

Click the **`? Guide`** button in the top navigation bar at any time for an in-app tour of the 4 core tabs:

1. **My Wardrobe (`/wardrobe`)** — Drag and drop photos of your favourite owned clothes into `data/anchor_images/` via the Smart Auto-Fill uploader, set 1–5 Fit & Love ratings, and jot down fabric or fit notes (e.g., *"great thigh room"*, *"cool breathable merino"*). Wardrobe Scout deduces your personal measurement tolerances automatically.
2. **Daily Deals (`/deals`)** — Browse scraped menswear filtered by `Unicorns`, `Grails`, `Steals`, and `All`, sorted by learned `VfM`. Hover scores for full `G` / `D` breakdowns, inspect `"Why This Matched"` reasons, or click **Save**, **Owned**, **Dupes**, or **Pass** to teach the engine.
3. **My Wishlist (`/wishlist`)** — Paste any retail product URL or upload a photo to track items you are eyeing. View 90-day price history sparklines, set target price drop alerts, find cheaper visual dupes, or click **Bought → Move to Wardrobe** when you buy something.
4. **Brands & Sources (`/sources`)** — Toggle whitelisted UK stores on or off, add brands/sub-ranges with AI affinity detection (`love`, `like`, `dislike`), run single-source scrapes, and inspect or delete active Pass & Teach rules.

Two additional utility tabs live in the top bar:
- **Scout & Dupes (`/scout`)** — Check any one-off retail URL or photo before buying to see its Goodness/Deal score, student discount eligibility, and cheaper alternatives.
- **Profile & Rules (`/profile`)** — View learned `VfM` weights and edit `config/profile.yaml`, `config/sources.yaml`, and `config/discounts.yaml` directly with live Pydantic validation.

---

## Backup, Restore, Update & Uninstall

| Task | Command | Notes |
| :--- | :--- | :--- |
| **Create Backup** | `./scripts/backup.sh` | Saves a WAL-safe `.tar.gz` snapshot under `backups/` (`data/wardrobe.db`, `inspector_cache.sqlite`, `anchor_images/`, `wishlist_images/`, `config/*.yaml`, `.env`). |
| **Restore Backup** | `./scripts/backup.sh --restore backups/<archive>.tar.gz` | Prompts for confirmation, safely clears stale SQLite WAL/SHM sidecars, restores files, and restarts the service. |
| **Update App** | `./scripts/update.sh` | Runs `backup.sh` first, pulls updates (`git pull --ff-only`), upgrades `.venv` packages if `requirements.txt` changed, runs safe DB migrations, and restarts via `launchctl`. |
| **Uninstall (Keep Data)** | `./scripts/uninstall.sh` | Unloads and removes `LaunchAgents` and `~/Applications/Wardrobe Scout.app` while keeping `data/`, `config/`, `backups/`, and `.env` intact. |
| **Full Purge Uninstall** | `./scripts/uninstall.sh --purge-data` | Also deletes `data/`, runtime `config/*.yaml`, `.env`, and `.venv/` after confirmation. |

### Manual `launchctl` Controls

```bash
# Restart the web app
launchctl kickstart -k gui/$(id -u)/com.wardrobescout.app

# Trigger a manual scrape + embed + rescore right now
.venv/bin/python scripts/daily_scrape.py

# Check background logs
tail -n 50 /tmp/com.wardrobescout.app.err.log
```

---

## Project Layout

```text
wardrobe-scout/
├── .env.example                 # Template for optional GEMINI_API_KEY & WARDROBE_PORT
├── config/
│   ├── profile.example.yaml     # Starter menswear measurements, benchmarks & affinities
│   ├── sources.example.yaml     # Starter UK menswear store feeds & cross-gender rules
│   └── discounts.example.yaml   # Starter UNiDAYS / Student Beans discount rules
├── data/                        # Gitignored local storage (wardrobe.db, anchor_images/, wishlist_images/)
├── backups/                     # Gitignored timestamped .tar.gz snapshots
├── app/
│   ├── main.py                  # FastAPI + HTMX routes (default port 8420)
│   ├── config_loader.py         # Pydantic schemas + automatic *.example.yaml bootstrap
│   ├── database.py              # SQLAlchemy models & SQLite migrations
│   ├── fit_engine.py            # Benchmark garment fit deduction & brand size guides
│   ├── ingestor.py              # Shopify JSON + Crawl4AI async scraper & 90-day price history
│   ├── vision_engine.py         # Marqo-FashionSigLIP embeddings & visual dupe search
│   ├── ai_inspector.py          # 3-Tier Vision AI (Gemini Flash-Lite, MLX VLM, FashionSigLIP)
│   ├── scoring_engine.py        # Dual-axis G/D scoring, Rocchio updates & VfM learner
│   ├── static/css/              # Savile Navy editorial design tokens
│   └── templates/               # Jinja2 + HTMX views
└── scripts/
    ├── install.sh               # One-command macOS setup, LaunchAgents & Dock app
    ├── backup.sh                # SQLite-safe backup & --restore utility
    ├── update.sh                # Backup-first git pull + dependency & schema updater
    ├── uninstall.sh             # Clean LaunchAgent & Dock launcher removal
    ├── daily_scrape.py          # Scheduled 07:30 AM scrape + embed + rescore runner
    └── verify_*.py              # Automated verification test suites
```
