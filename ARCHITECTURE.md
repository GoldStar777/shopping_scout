# Wardrobe Scout — System Architecture

## 1. Overview
A 100% locally hosted, open-source-ready personal shopping & price-intelligence web app built in Python for macOS (`launchd` `.plist` compatible, pinned to Dock as a browser app).

## 2. Tech Stack (Zero-Cost, Native Python)
- **Backend & Server:** Python 3.11+, FastAPI, Uvicorn, SQLAlchemy + SQLite (`data/wardrobe.db`).
- **Frontend UI:** Jinja2 Templates + HTMX + Tailwind CSS (CDN) — 100% Python/HTML, zero Node.js build step.
- **Ingestion:** `Crawl4AI` + `Playwright` (headless Chromium) + `httpx` (for native Shopify `.json` endpoints).
- **Local Vision & Taste Engine:** `Marqo/marqo-fashionSigLIP` via `open_clip` + `torch` (runs offline on Apple Silicon `MPS` or CPU).
- **Text Reasoning (Optional Free Tier):** Google Gemini Flash API (`google-genai`) for parsing unstructured fabric/fit specs, with graceful regex/rule fallback if no API key is set.

## 3. Directory Structure
    wardrobe-scout/
    ├── AGENT_RULES.md
    ├── ARCHITECTURE.md
    ├── TASKS.md
    ├── requirements.txt
    ├── config/
    │   ├── profile.yaml       # User body stats, benchmark owned garments, fit & fabric preferences
    │   ├── sources.yaml       # Whitelisted URLs, cross-gender category rules, blocklists
    │   └── discounts.yaml     # UNiDAYS, Student Beans, and brand-specific promo rules
    ├── data/
    │   ├── wardrobe.db        # Local SQLite database (gitignored)
    │   └── anchor_images/     # User's benchmark wardrobe photos (gitignored)
    ├── app/
    │   ├── main.py            # FastAPI entrypoint & routes
    │   ├── database.py        # SQLAlchemy models & SQLite session setup
    │   ├── config_loader.py   # Pydantic schemas validating YAML configs
    │   ├── fit_engine.py      # Deduces target garment measurements from benchmark owned items
    │   ├── ingestor.py        # Shopify JSON + Crawl4AI async scraper & price-history logger
    │   ├── vision_engine.py   # Marqo-FashionSigLIP image embeddings & cosine similarity/dupe search
    │   ├── scoring_engine.py  # Dual-axis scoring: Goodness (G) vs Deal Value (D) + VfM learner
    │   └── templates/         # Jinja2 + HTMX views (Daily Deals, Wardrobe, Wishlist, Scout, Profile)
    └── scripts/
        └── com.wardrobescout.app.plist  # macOS launchd template for Dock app hosting

## 4. Core Intelligence Logic
1. **Reference-Garment Fit Deduction:** Deduces target chest, back length, thigh room, and inseam from `benchmark_garments` in `profile.yaml`, flagging anomalies for user clarification.
2. **Cross-Gender Filtering:** Allows scraping women's categories ONLY for explicitly permitted types (e.g., `footwear`, `outerwear`) matching unisex size equivalents (e.g., EU 42–43 / UK 8–9).
3. **Dual-Axis Scoring (`0–100` each):**
   - **Goodness (`G`):** Visual similarity to anchor wardrobe + collar/silhouette match + fabric breathability + closet synergy.
   - **Deal (`D`):** Discount vs. RRP + distance to 90-day SQLite historical low + stackable student promo codes (`discounts.yaml`).
   - **Buckets:** `Unicorns` (High G + High D), `Grails` (High G, any D), `Steals` (High D, moderate G).
4. **Adaptive Value-for-Money (VfM) Loop:** Updates user taste embedding (Rocchio update) and learns personal `(G, D)` trade-off weights from `Save`, `Owned`, and `Pass (with reason)` clicks.
