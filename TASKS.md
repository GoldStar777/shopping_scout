# Build Milestones & Checklist

## Milestone 1: Foundation, Configs & Fit Deduction Engine ✅
- [x] Create directory structure, `requirements.txt`, and `.gitignore` (ignoring `data/`, `.venv/`, `.env`).
- [x] Implement Pydantic config loaders in `app/config_loader.py` for `profile.yaml`, `sources.yaml`, and `discounts.yaml`.
- [x] Create SQLite schema in `app/database.py` (`WardrobeItem`, `Product`, `PriceHistory`, `UserFeedback`, `LearnedWeights`).
- [x] Implement `app/fit_engine.py` to deduce garment measurement ranges from `benchmark_garments` and detect conflicts.
- [x] Write and run a verification script confirming YAML loading, DB creation, and fit deduction work cleanly.

## Milestone 2: Ingestion & Price-History Tracker ✅
- [x] Implement `app/ingestor.py` supporting native Shopify `/products.json` feeds and async `Crawl4AI` extraction.
- [x] Enforce cross-gender rules from `sources.yaml` (e.g., Women's footwear/outerwear in EU 42–43 only).
- [x] Log every scraped price into `PriceHistory` to track true 90-day lows.
- [x] Verify ingestion on 3 test sources (Gymshark Outlet, Castore Steal of the Day, and Uniqlo AIRism).

## Milestone 3: Local Vision (`Marqo-FashionSigLIP`) & Dual-Axis Scorer ✅
- [x] Implement `app/vision_engine.py` using `Marqo/marqo-fashionSigLIP` (`open_clip`) to embed anchor wardrobe images and scraped product images.
- [x] Implement `app/scoring_engine.py` calculating independent `Goodness (G)` and `Deal (D)` scores, applying `discounts.yaml` student promos, and attaching soft context badges (breathability, thigh-fit, off-season).
- [x] Implement Rocchio vector updates and logistic regression VfM learning from user feedback.

## Milestone 4: FastAPI + HTMX Web App (5 Tabs) & macOS `.plist` ✅
- [x] Build FastAPI backend + Jinja2/HTMX/Tailwind UI with 5 tabs: `Daily Deals`, `My Wardrobe`, `My Wishlist`, `Scout & Dupes`, and `Profile & Rules`.
- [x] Add interactive feedback buttons (`Save`, `Mark Owned`, `Find Cheaper Dupe`, `Pass + Reason`) and price-history sparklines.
- [x] Generate macOS `launchd` `.plist` template and setup instructions for GitHub open-source release.

## Stage 1: Wardrobe, Wishlist & Brand Affinity Upgrades ✅
- [x] Add `BrandAffinity` schema (`app/config_loader.py`), seed `M&S Autograph`, `M&S GoodMove`, and `Next Self` in `config/profile.yaml`, apply soft `Goodness (G)` boosts/penalties and badges in `app/scoring_engine.py`, and build interactive HTMX Brand & Sub-Range Preferences CRUD in `Profile & Rules`.
- [x] Add `rating` (1–5, default 4) and `user_notes` columns with automatic `ALTER TABLE` startup migration (`app/database.py`), weight visual anchor embeddings by rating (`5→1.5`, `4→1.0`, `3→0.5`, `2→0.15`, `1→0.0`) in `app/vision_engine.py` and `app/scoring_engine.py`, and add interactive star ratings + editable notes on `My Wardrobe` cards.
- [x] Add "Add Item to Wishlist" URL & photo upload flows (`app/ingestor.py`, `app/main.py`, `app/templates/wishlist.html`) saving directly to `Product` + `UserFeedback(action="save")` with `G`/`D` scores and `Find Cheaper Dupe` support.

## Stage 2: AI Garment Inspector, Drag-and-Drop Auto-Fill & Contextual Fabric Learning ✅
- [x] Add `google-genai` to `requirements.txt` and `.venv` (loading `GEMINI_API_KEY` via `python-dotenv` from `.env`) and build `app/ai_inspector.py` (`inspect_garment_image`, `inspect_garment_url`) using `gemini-2.5-flash` structured JSON output, per-field confidence scores (0–100), deterministic offline + FashionSigLIP fallback, and strict `AGENT_RULES.md` privacy isolation.
- [x] Upgrade `My Wardrobe` (`app/templates/wardrobe.html`) and `My Wishlist` (`app/templates/wishlist.html`) with vanilla JS + Tailwind drag-and-drop photo zones, `POST /api/inspect/image` and `POST /api/inspect/url` Smart Auto-Fill endpoints (`app/main.py`), and color-coded confidence % badges for pre-save review.
- [x] Add `WardrobeItem.fabric_summary` with safe startup `ALTER TABLE` migration (`app/database.py`), learn category-scoped sensory-to-fabric affinities from `user_notes` + `fabric_summary`, apply contextual boosts/cautions + badges in `app/scoring_engine.py`, and verify with `scripts/verify_stage2.py`.
