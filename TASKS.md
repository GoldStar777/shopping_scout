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