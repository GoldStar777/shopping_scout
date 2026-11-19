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
- [x] Add `google-genai` to `requirements.txt` and `.venv` (loading `GEMINI_API_KEY` via `python-dotenv` with an explicit `.env` path for macOS `launchd`) and build `app/ai_inspector.py` (`inspect_garment_image`, `inspect_garment_url`) using an active Gemini Flash fallback chain (`gemini-3.8-flash` → `gemini-3.5-flash-lite` → `gemini-4-hydrogen`) structured JSON output, per-field confidence scores (0–100), transparent API error notes, deterministic offline + multi-phrase `Marqo-FashionSigLIP` fallback (never guessing `32x30` when no size is present), and strict `AGENT_RULES.md` privacy isolation.
- [x] Upgrade `My Wardrobe` (`app/templates/wardrobe.html`) and `My Wishlist` (`app/templates/wishlist.html`) with vanilla JS + Tailwind drag-and-drop photo zones, `POST /api/inspect/image` and `POST /api/inspect/url` Smart Auto-Fill endpoints (`app/main.py`), color-coded confidence % badges, automatic visual-anchor derivation (`has_image and rating > 1`, removing the redundant toggle/checkbox while keeping `Detach Photo`), and plain-English size parsing + live interpretation helper across letter sizes, trouser `WxL`/`32W 30L`, shirt collar inches, and UK/EU shoes.
- [x] Add `WardrobeItem.fabric_summary` and `WardrobeItem.fit_notes` (`Fit & Construction Notes`) with safe startup `ALTER TABLE` migrations (`app/database.py`), learn category-scoped sensory-to-fabric affinities (`app/scoring_engine.py`) and anatomical/construction fit cues (`app/fit_engine.py`), surface transparent fabric and comfort/room badges, and verify cleanly with `scripts/verify_stage2.py`.

## Stage 2 UX Polish: AI Timeouts, Unified Form Fields & Wardrobe Item Editing ✅
- [x] Fix AI inspection hangs & screenshot filenames (`app/ai_inspector.py`, `app/main.py`): switch Gemini fallback chain to valid model IDs (`gemini-2.5-flash` → `gemini-2.0-flash`) with `HttpOptions(timeout=10_000)`, wrap `POST /api/inspect/image` and `POST /api/inspect/url` in `asyncio.wait_for(..., timeout=15.0)` via `asyncio.to_thread`, immediately run local fallback when `GEMINI_API_KEY` is missing/empty (`"No GEMINI_API_KEY found in .env — used local classifier"`), and sanitize screenshot filenames to `"Uploaded Garment"`.
- [x] Add form lockout overlay during AI inspection (`app/templates/wardrobe.html`, `app/templates/wishlist.html`, `app/templates/partials/ai_autofill_script.html`): disable editable form `<fieldset>` (`pointer-events-none opacity-50`) under a spinner overlay (`"Inspecting garment with AI… please wait"`) until results return or time out.
- [x] Simplify Wardrobe fields & unify note learning (`app/database.py`, `app/config_loader.py`, `app/fit_engine.py`, `app/scoring_engine.py`, `app/templates/wardrobe.html`): replace overlapping fields with Category, 1–5 Fit Rating (`5→ideal`, `4→good`, `3→layering_relaxed`, `2→slightly_tight`, `1→poor`, keeping backward compatibility with legacy strings), and unified `Notes (Fit, Fabric, Styling & Tastes)` alongside a hidden AI `fabric_summary` pill; extract fit, sensory, and styling/usage cues (`overshirt`, `shacket`, `layering`, `loungewear`, `formal`, `sport`) for Goodness (`G`) scoring.
- [x] Add inline editing for all existing Wardrobe items (`POST /api/wardrobe/{item_id}/edit`, `app/templates/partials/wardrobe_items.html`, `app/templates/partials/fit_tolerances.html`): edit Title, Brand, Category, Size, Fit Rating (1–5), Love Rating (1–5), unified Notes, and optional photo replacement with SQLite update, photo re-embedding, `config/profile.yaml` benchmark sync, fit target / note affinity / taste centroid recomputation, OOB fit tolerance refresh, and full verification in `scripts/verify_ux_fixes.py`.
- [x] Implement self-healing Gemini Flash model discovery (`app/ai_inspector.py`): support optional `GEMINI_MODEL` override in `.env`, default primary model to `gemini-3.8-flash` (removing retired `gemini-2.5-flash` / `gemini-2.0-flash`), add `discover_best_flash_model(client)` via `client.models.list()` sorted by highest semantic version (preferring standard Flash over Flash-Lite) with 24h in-memory + `data/.gemini_model_cache.json` cache, and automatically discover + retry once on `404` / `NOT_FOUND` in `_call_gemini(...)` before falling back locally.
- [x] Harden Gemini image inspection against demand spikes & large screenshots (`app/ai_inspector.py`, `app/main.py`, `app/templates/partials/ai_autofill_script.html`): add `_prepare_image_for_gemini(image_bytes)` to convert uploads to RGB, proportionally cap the longest edge at `1024px`, and JPEG-compress (`quality=85, optimize=True`) before API upload while preserving full-resolution files in `data/anchor_images/` and `data/wishlist_images/`; raise `GEMINI_HTTP_TIMEOUT_MS = 12_000` and `INSPECT_ENDPOINT_TIMEOUT_SECONDS = 25.0` (with `28s` UI abort timer); and automatically retry transient `503`/`UNAVAILABLE`/`429`/`RESOURCE_EXHAUSTED`/`ReadTimeout`/`TimeoutException` errors once against `gemini-3.5-flash-lite` (or `discover_best_flash_model(..., prefer_lite=True)` on 404) before falling back locally.
