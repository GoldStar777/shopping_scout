# Wardrobe Scout

A **100% locally hosted**, open-source personal shopping, fit deduction, and price-intelligence web app built in Python for macOS.

It scrapes your whitelisted retail stores, logs every price observation locally to track true 90-day historical lows, embeds your favourite owned garments locally with `Marqo/marqo-fashionSigLIP`, and scores deals along two independent axes — **Goodness (`G`)** and **Deal Value (`D`)** — learning your personal Value-for-Money (`VfM`) trade-off from every click.

---

## Privacy & Design Principles

- **100% Local Data:** Body measurements, owned wardrobe photos (`data/anchor_images/`), feedback history, and SQLite databases (`data/wardrobe.db`, `data/embedding_cache.sqlite`) never leave your machine. `data/` and `.env` are gitignored.
- **Soft Flagging Over Hard Bans:** Items are never silently hidden based on fabric (e.g., fleece) or price. Contextual badges such as `Warm / Loungewear Only`, `Breathable / Sweat-Safe`, `Thigh-Friendly Cut`, `Check Thigh Room`, and `Off-Season Steal` are attached instead.
- **Zero-Cost Native Stack:** Python 3.11+, FastAPI, Uvicorn, Jinja2 + HTMX + Tailwind CSS (CDN), SQLAlchemy + SQLite, Crawl4AI + Playwright + `httpx`, `open_clip_torch` (`Marqo/marqo-fashionSigLIP`), and `scikit-learn`.

---

## Quick Start

### 1. Clone & Create Virtual Environment (Python 3.11+)

```bash
git clone <your-repo-url> wardrobe-scout
cd wardrobe-scout

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

Install headless Chromium for `Crawl4AI` / `Playwright` (used when scraping non-Shopify storefronts):

```bash
.venv/bin/playwright install chromium
```

### 2. Customize Your YAML Configs (`config/`)

All personal rules live in three Pydantic-validated YAML files:

- **`config/profile.yaml`** — Your body measurements (`height_cm`, `weight_kg`, `waist_inches`, `inseam_inches`, `shoe_size_uk`, `shoe_size_eu`, `build_notes`), your `benchmark_garments` (owned items with size label and fit feedback so `app/fit_engine.py` can deduce chest/thigh/inseam tolerances without a tape measure), and `style_preferences` (palette, preferred collar/silhouette details, `soft_boost_keywords`, `soft_flag_keywords`).
- **`config/sources.yaml`** — Whitelisted store URLs (`shopify`, `shopify_or_crawl`, or `crawl4ai`), `cross_gender_rules` (e.g. permitting women's footwear/outerwear only in EU 42–43 / M–L), and `blocked_domains`.
- **`config/discounts.yaml`** — Active student portals (`UNiDAYS`, `Student Beans`) and brand-specific discount rules (`discount_pct`, `portal`, `applies_to_sale`).

You can edit these files directly or update them anytime in the **Profile & Rules** tab of the web app.

### 3. Add Your Own Anchor Wardrobe Photos (Optional)

Drop real photos (`.png`, `.jpg`, `.webp`) of your favourite owned garments into `data/anchor_images/` — or upload them directly in the **My Wardrobe** tab. Wardrobe Scout embeds them locally with `Marqo/marqo-fashionSigLIP` (using Apple Silicon `mps` when available, otherwise `cpu`) to anchor your taste centroid.

### 4. Run Ingestion, Scoring & Launch the Web App

```bash
# Optional: run initial store scrape + scoring
.venv/bin/python -m app.ingestor

# Start the web workbench on http://127.0.0.1:8420
.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8420
```

Open **[http://127.0.0.1:8420](http://127.0.0.1:8420)** in Safari or Chrome.

---

## Web App Tabs (`http://127.0.0.1:8420`)

1. **Daily Deals** — Filterable feed (`All`, `Unicorns`, `Grails`, `Steals`, `Off-Season`) sorted by personalized `VfM` utility, `Goodness (G)`, `Deal (D)`, or effective price. Shows Sticker vs. Effective Student Price, hoverable G/D score breakdowns, soft context badges, and one-click HTMX actions:
   - ❤️ **Save to Wishlist**
   - 👕 **Mark Owned**
   - 🔍 **Find Cheaper Dupe** (opens a drawer calling `find_visual_dupes`)
   - 👎 **Pass** (`fleece`, `too_slim`, `too_loud`, `overpriced`, `other`)
2. **My Wardrobe** — Shows your `benchmark_garments`, deduced fit tolerances & flags from `app/fit_engine.py`, and an image upload form into `data/anchor_images/` to re-embed and update your taste centroid.
3. **My Wishlist** — Displays saved items with inline SVG price-history sparklines from `PriceHistory`, 90-day historical low comparisons, target price alert inputs, and stock/size availability.
4. **Scout & Dupes** — Paste any product URL or upload a garment photo on demand to inspect Goodness/Deal scores, check domain trust/blocklists, apply eligible student codes, and discover cheaper visual alternatives across whitelisted stores.
5. **Profile & Rules** — Inspect learned Value-for-Money weights (`w_goodness`, `w_deal`, `n_updates`) and edit `config/profile.yaml`, `config/sources.yaml`, and `config/discounts.yaml` with live Pydantic validation.

Use the top-bar **Sync & Rescore** button at any time to re-embed anchors, update your Rocchio taste centroid, and rescore all tracked deals (check **Scrape** beside it to also fetch fresh store listings).

---

## Run Automatically at macOS Login (`launchd`) & Pin to Dock

1. Copy the `launchd` service template and replace `/path/to/wardrobe-scout` with your repo path:

```bash
REPO_DIR="$(pwd)"
sed "s|/path/to/wardrobe-scout|$REPO_DIR|g" \
  scripts/com.wardrobescout.app.plist \
  > ~/Library/LaunchAgents/com.wardrobescout.app.plist
```

2. Validate and load the service:

```bash
plutil -lint ~/Library/LaunchAgents/com.wardrobescout.app.plist
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.wardrobescout.app.plist
```

To restart or stop it later:

```bash
launchctl kickstart -k gui/$(id -u)/com.wardrobescout.app
# Or to unload:
launchctl bootout gui/$(id -u) ~/Library/LaunchAgents/com.wardrobescout.app.plist
```

3. **Pin to macOS Dock as a Browser App:**
   - Open **Safari** → visit `http://127.0.0.1:8420` → **File → Add to Dock…** (or in Chrome: **⋮ → Cast, save, and share → Install page as app…**).

---

## Verification

Run the milestone verification suite to confirm configs, fit deduction, ingestion, vision embeddings, scoring, and all web routes:

```bash
.venv/bin/python scripts/verify_milestone1.py
.venv/bin/python scripts/verify_milestone3.py
.venv/bin/python scripts/verify_milestone4.py
```

---

## Project Structure

```text
wardrobe-scout/
├── AGENT_RULES.md
├── ARCHITECTURE.md
├── TASKS.md
├── requirements.txt
├── config/
│   ├── profile.yaml
│   ├── sources.yaml
│   └── discounts.yaml
├── data/                       # gitignored local storage
│   ├── wardrobe.db
│   ├── embedding_cache.sqlite
│   └── anchor_images/
├── app/
│   ├── main.py                 # FastAPI + HTMX routes (port 8420)
│   ├── config_loader.py        # Pydantic YAML validation
│   ├── database.py             # SQLAlchemy models & SQLite session
│   ├── fit_engine.py           # Benchmark garment fit deduction
│   ├── ingestor.py             # Shopify JSON + Crawl4AI scraper
│   ├── vision_engine.py        # Marqo-FashionSigLIP embeddings & dupe search
│   ├── scoring_engine.py       # Dual-axis G/D scoring, Rocchio & VfM learner
│   └── templates/              # Jinja2 + HTMX + Tailwind CSS views
└── scripts/
    ├── com.wardrobescout.app.plist
    └── verify_milestone*.py
```
