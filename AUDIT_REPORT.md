# Wardrobe Scout — Read-Only Pipeline & Scoring Audit Report

Generated from read-only inspection of the codebase and `data/wardrobe.db` (`mode=ro`) via [`scripts/audit_pipeline.py`](scripts/audit_pipeline.py).

---

## 1. Sources & Ingestion Mechanics (`config/sources.yaml`, `app/ingestor.py`)

### 1.1 Configured Sources & Live Database Inventory

All 11 sources in `config/sources.yaml` are `enabled: true` and `blocked_domains` is empty (`[]`).
Critically, the live DB distinguishes between **batch-scraped catalog products** (`IDs 1–82`, scraped once on `2026-11-18`) and **manually saved Wishlist URLs** (`IDs 83–88`, added individually via `POST /api/wishlist/add-url` on `2026-11-21` and mapped by domain to `source_name`):

| Source Name | Tier | Scrape Type (`sources.yaml`) | Default Brand / Gender Hint | Total in DB (Batch / Wishlist) | In-Stock / OOS | Missing Fabric / Empty Sizes / No RRP Disc | Missing Img / Emb / Desc | Primary Bottlenecks & Notes |
|---|---|---|---|---|---|---|---|---|
| **Reiss Sale** | `high_end_high_street` | `crawl4ai` | `Reiss` / `mens` | **1** (0 / 1) | 1 / 0 | 1 / 1 / 1 | 1 / 1 / 1 | 0 batch-scraped items; Reiss uses client-rendered SPA + bot mitigation; Wishlist URL entry (`ID 85`) captured title/price only (`img=None`, `emb=None`, `sizes=[]`). |
| **M&S Autograph** | `high_end_high_street` | `crawl4ai` | `M&S` / `unknown` | **0** (0 / 0) | 0 / 0 | — | — | 0 items. Akamai/bot challenge or JS-gated SPA; URL lacks `men`/`mens`, so `source_default_gender` returns `unknown` (safe if menswear is in title, risky for unisex/ambiguous titles). |
| **M&S Mens Offers** | `high_street` | `crawl4ai` | `M&S` / `mens` | **0** (0 / 0) | 0 / 0 | — | — | 0 items. Same Akamai/SPA bottleneck on `marksandspencer.com`. |
| **Uniqlo AIRism** | `value_staple` | `crawl4ai` | `Uniqlo` / `mens` | **0** (0 / 0) | 0 / 0 | — | — | 0 items. Client-rendered Fast Retailing SPA; category tiles/API hydration often misses 3s `delay_before_return_html` and generic `__NEXT_DATA__`/DOM card selectors. |
| **Abercrombie Essentials** | `high_street` | `crawl4ai` | `Abercrombie & Fitch` / `mens` | **0** (0 / 0) | 0 / 0 | — | — | 0 items. Akamai/bot protection + JS catalog hydration. |
| **Gymshark Mens Outlet** | `sportswear` | `shopify_or_crawl` | `Gymshark` / `mens` | **49** (47 / 2) | 49 / 0 | 44 / 0 / 2 | 0 / 0 / 10 | Headless Shopify (`shopify_json✗ -> crawl4ai_html` via `__NEXT_DATA__` / `sizeInStock`). Captures `sizes_available` (`49/49`) and images (`49/49`), but **44/49 lack `fabric`** because listing JSON omits fibre composition and `detail_fabric_limit=0`. |
| **Castore Steal of the Day** | `sportswear` | `shopify_or_crawl` | `Castore` / `unknown` | **35** (35 / 0) | 34 / 1 | 24 / 1 / 0 | 0 / 0 / 6 | Native Shopify `/collections/steal-of-the-day/products.json` via `httpx`. `ID 69` is `in_stock=False` (`sizes_available=[]`). **24/35 lack `fabric`** when `body_html` omits fibre %/keywords. |
| **Under Armour Mens Outlet** | `sportswear` | `crawl4ai` | `Under Armour` / `mens` | **0** (0 / 0) | 0 / 0 | — | — | 0 items. Cloudflare/PerimeterX/SPA hydration prevents extraction in a single 3s `Crawl4AI` load. |
| **Sports Direct Daily Deals** | `discount_aggregator` | `crawl4ai` | `Sports Direct` / `mens` | **0** (0 / 0) | 0 / 0 | — | — | 0 items. Heavy bot mitigation / JS challenge + pagination. |
| **Central Sports Badminton/Court** | `specialist_sport` | `shopify_or_crawl` | `Central Sports` / `unknown` | **1** (0 / 1) | 1 / 0 | 1 / 1 / 1 | 1 / 1 / 1 | 0 batch-scraped items. URL points to root `https://centralsports.co.uk` (not a product collection); if `/products.json` returns 404, fallback scrapes homepage hero rather than catalog. Single row (`ID 86`) is a Wishlist item with missing `image_url`, `embedding`, `fabric`, `sizes_available`. |
| **boohooMAN Mens** | `budget_trend` | `crawl4ai` | `boohooMAN` / `unknown` | **2** (0 / 2) | 2 / 0 | 0 / 2 / 1 | 0 / 0 / 0 | 0 batch-scraped items. URL points to homepage `https://www.boohooman.com` (not mens sale/listing) + Cloudflare/anti-bot. Both rows (`IDs 83, 84`) are manual Wishlist saves (`sizes=[]`). |

**Configured URLs:**
1. `Reiss Sale`: `https://www.reiss.com/shop/feat-sale/gender-men-size-32-size-32in-size-32inregular-size-34-size-34in-size-34inregular-size-medium-size-uk8eu42-size-uk9eu43-isort-price`
2. `M&S Autograph`: `https://www.marksandspencer.com/l/autograph?filter=Categories%253DSubCategory_32834717%7ESize%253D32%257C34%257C8%25C2%25BD%257C9%257CM%257COne%2520Size&sort=averageRating+desc`
3. `M&S Mens Offers`: `https://www.marksandspencer.com/l/offers/mens?filter=Size%253D32%257C34%257C8%25C2%25BD%257C9%257CM%257COne%2520Size`
4. `Uniqlo AIRism`: `https://www.uniqlo.com/uk/en/men/airism`
5. `Abercrombie Essentials`: `https://www.abercrombie.com/shop/uk/mens-a-and-f-essentials-65294442`
6. `Gymshark Mens Outlet`: `https://uk.gymshark.com/collections/outlet/mens?sortBy=discountHTL&sizeInStock=default+title%2Cm&fit=regular%2Cregular+fit&page=1`
7. `Castore Steal of the Day`: `https://castore.com/collections/steal-of-the-day`
8. `Under Armour Mens Outlet`: `https://www.underarmour.co.uk/en-gb/c/outlet/mens/`
9. `Sports Direct Daily Deals`: `https://www.sportsdirect.com/daily-deals?sort=DISCOUNT_PERCENTAGE&sortDirection=DESC&webgender.en-GB=Mens&cleansize.en-GB=8%2C9%2CM%2C8.5%2COne+Size%2CMens`
10. `Central Sports Badminton/Court`: `https://centralsports.co.uk`
11. `boohooMAN Mens`: `https://www.boohooman.com`

---

### 1.2 Scrape Dispatch, Detail-Page Hydration, Extraction & Deduplication (`app/ingestor.py`)

#### Scrape Dispatch (`Ingestor.scrape_source`)
- **`shopify` / `shopify_or_crawl`**:
  1. Constructs `shopify_feed_url(url, page)` → `<collection>/products.json?limit=250&page=<n>` (or `/products.json` if no `/collections/...` segment).
  2. Tries `httpx.AsyncClient` (`HTTP_TIMEOUT = 25.0s`, custom `User-Agent: WardrobeScout/0.2`).
  3. On `401/403/429/430/503` (`SourceBlocked`), switches `use_browser = True` and fetches the same `.json` URL via headless Chromium (`Crawl4AI` `AsyncWebCrawler`, `wait_s=0.5`, `CacheMode.BYPASS`).
  4. If the store returns `404` or non-JSON HTML (`FeedUnavailable`, e.g. Gymshark headless storefront) or `SourceBlocked` and `type == "shopify_or_crawl"`, falls back to `fetch_html()` (`Crawl4AI` HTML crawl, `wait_s=3.0`, `page_timeout=60000ms`).
- **`crawl4ai`**: Calls `fetch_html()` directly (`Crawl4AI` Chromium, `wait_s=3.0`).
- **Anti-bot handling**: `_check_block()` raises `SourceBlocked` on HTTP `401/403/429`, Crawl4AI error strings matching `anti-bot|blocked|captcha|challenge`, or `<title>` matching `_BLOCK_TITLE_RE` when HTML length `< 20,000` bytes. Per `app/ingestor.py`, **zero evasion is attempted**; blocked sources are marked `status="blocked"` and skipped.

#### Pagination & Volume Caps
- **Shopify JSON**: `SHOPIFY_PAGE_LIMIT = 250`; `Ingestor.__init__` defaults to `max_shopify_pages=2`, `max_products_per_source=300`, **but `POST /api/sync` (`app/main.py:893-898`) hard-caps syncs to `max_shopify_pages=1, max_products_per_source=60`**.
- **Crawl4AI HTML (`fetch_html`)**: Loads **1 page only** — no `?page=` pagination, no "Load More" button clicks, and no infinite-scroll JavaScript execution beyond the initial `3.0s` wait.
- **Detail-page hydration (`_enrich_fabric`)**: `Ingestor.__init__` defaults `detail_fabric_limit=0`, and `/api/sync` does not override it. Therefore, **detail product pages are NEVER crawled during batch ingestion/sync**, leaving `fabric` blank whenever listing cards/feeds omit fabric text. (Only single-URL adds via `ingest_single_product_url` inspect an individual PDP.)

#### HTML / JSON-LD / DOM 3-Tier Extraction (`extract_products_from_html`)
1. **Tier 1 — Embedded JSON blobs (`_iter_json_blobs` + `_find_product_lists`)**: Scans `<script type="application/json">` and `<script id="__NEXT_DATA__">` recursively (depth ≤ 14, lists up to 400 items) for arrays of ≥ 2 product-like dicts (having a title key and a price hint key); picks the **longest** matching list and maps via `_map_generic_item()`.
2. **Tier 2 — Schema.org JSON-LD (`_jsonld_products` + `_map_jsonld`)**: Only runs if Tier 1 returned 0 items. Walks `@graph`, `itemListElement`, `item`, `hasVariant`, `mainEntity` for `@type` in `("Product", "ProductGroup")`.
3. **Tier 3 — Plain HTML Cards (`_html_cards`)**: Only runs if Tiers 1 & 2 returned 0 items. Scans `<a>` tags whose `href` matches `_PRODUCT_HREF_RE` (`/products?/`, `/p/`, `/pd/`, `/item/`, `-p\d{4,}`, `/dp/`, `.html?$`) on the same domain, walks up to 6 parent elements for a `£`/`GBP` price regex (`_PRICE_RE`), taking `min(prices)` as `current_price` and `max(prices)` as `rrp`.
4. **Image Backfill (`_dom_card_images`)**: If any extracted item has `image_url is None`, maps URL path → first `<img>` (`src`, `data-src`, `srcset`) within 6 ancestors.

#### Captured vs. Blank Fields
- **Shopify JSON (`parse_shopify_products`)**:
  - Captured: `title`, `url`, `brand` (`vendor` or `default_brand`), `current_price` (`min` across in-stock variants, or all variants if OOS), `rrp` (`max(compare_at_price)`, floored at `current_price`), `sizes_available` (from `available` variants matching option name `size`), `image_url`, `description` (stripped `body_html`), `in_stock` (`bool(avail)`), `category` (`_CATEGORY_RULES`), `gender` (`detect_gender`).
  - Often blank: `fabric` is regex-extracted from `body_html`/`tags`/`title` (`extract_fabric`); when listing descriptions are marketing blurbs without `%` fibre or material keywords (44/49 Gymshark, 24/35 Castore), `fabric` stays `None`.
- **Generic JSON / JSON-LD / HTML Cards**:
  - Embedded JSON (`_map_generic_item`) captures `sizes_available` only if keys `availableSizes`, `sizes`, `sizeOptions`, `variants`, `skus`, or `sizeInStock` exist in the listing JSON; `in_stock` defaults to `True` unless `inStock` boolean is present.
  - Plain HTML card fallback (`_html_cards`) leaves `sizes_available=[]`, `fabric=None`, `description=None`, `in_stock=True`.

#### Deduplication, URL Normalization & Filtering (`canonical_url`, `RuleEngine`, `save_products`)
- **`canonical_url(u)`**: Normalizes scheme (`https`), lowercase host, strips trailing `/` on path, **drops all query parameters except `_KEEP_QUERY_KEYS = {"color", "colour", "variant", "pid", "id", "style"}`**, and drops fragments. (`products.url` has a `UNIQUE` constraint).
- **Intra-batch dedup**: `extract_products_from_html` keeps first item per canonical URL; `save_products` collapses via `batch.setdefault(p.url, p)`.
- **Pre-save filtering (`RuleEngine.evaluate` + price check)**: Rejects `blocked_domains`, `kids` items, `womens` items unless `category` is in `allowed_womens_categories` (`footwear`, `trainers`, `sneakers`, `jackets`, `outerwear`, `coats`) AND at least one size matches `allowed_womens_sizes` (`UK 8–9`, `EU 42–43`, `M`, `L`), plus items with `current_price is None`.
- **Upsert merge rule (`save_products`)**: Updates `_UPDATABLE` fields except skips `None` or `[]` (exception: `sizes_available == []` *does* overwrite existing sizes so sold-out size lists update).

---

## 2. Update Cadence, Price History & Lifecycle (`app/main.py`, `app/database.py`, `LaunchAgents`)

### 2.1 Execution Triggers & `launchd`
- **No automated scraping schedule exists**:
  - `~/Library/LaunchAgents/com.wardrobescout.app.plist` only runs `.venv/bin/uvicorn app.main:app --host 127.0.0.1 --port 8420` with `RunAtLoad=true` and `KeepAlive` on non-zero exit. There is **no `StartInterval` / `StartCalendarInterval` timer, no background `asyncio` task, and no cron job**.
  - App startup (`lifespan` → `_ensure_initial_state`) only syncs `profile.yaml` benchmarks, embeds anchor images, updates the Rocchio centroid, and scores any unscored `Product` rows (`goodness_score IS NULL OR deal_score IS NULL`). It does **not** scrape.
  - Manual **`Sync & Rescore`** (`POST /api/sync` in `base.html`) has the `Scrape` checkbox **unchecked by default (`scrape=False`)**, so clicking it normally re-scores existing DB products without hitting the network. Scraping only happens when the user explicitly checks `Scrape` before clicking `Sync & Rescore` (or runs `python -m app.ingestor`).

### 2.2 `PriceHistory` Snapshots, Price Drops & Missing/Delisted Items
- **Snapshot recording (`save_products`)**: Every scraped observation (and every Wishlist add via `/api/wishlist/add-url` or `/add-photo` with a price) **unconditionally appends** a new `PriceHistory(product_id, price, rrp, in_stock, scraped_at)` row — even if the price did not change.
- **90-day low vs. median**: `get_90_day_low` / `get_90_day_lows` computes `MIN(PriceHistory.price)` where `scraped_at >= utcnow() - 90 days`. **No 90-day median, mean, or push/notification mechanism exists**; price drop status is only evaluated passively at render/score time (`At 90-Day Low` badge, Wishlist `Alert Triggered` badge when `effective_price <= target_price`, and inline SVG sparklines).
- **What happens when a product disappears from a listing page**: **Nothing.** `ingest_source` only upserts items returned by the current scrape (`save_products`). Products that vanish from a retailer's listing/outlet page (delisted, sold out globally, or pushed past page 1 / item 60) are **never marked `in_stock=False`, never archived, and never flagged stale**.
- **Critical `last_seen` bug (`app/database.py:122-124`)**: `Product.last_seen` is defined with `onupdate=utcnow`. Consequently, **any non-scrape re-scoring (`_rescore_products_for_wardrobe`, `score_all_products`, `score_product(..., persist=True)`) overwrites `Product.last_seen` with the rescore timestamp**, masking when a product was actually last observed on the retailer site. (Live DB proof: `PriceHistory.scraped_at` for Castore items is `2026-11-18 15:57:28`, while `Product.last_seen` shifted to `2026-11-21 01:54:09` during rescoring.)

---

## 3. Scoring, Taste Learning & Bucket Classification (`app/scoring_engine.py`, `app/vision_engine.py`, `app/fit_engine.py`)

### 3.1 Effective Price (`calculate_effective_price`)
- `norm_rrp = max(rrp, sticker)` (or `sticker` if `rrp is None`); `is_on_sale = (norm_rrp > sticker + 1e-6)`.
- Matches `config/discounts.yaml` (`Castore 15%`, `Gymshark 10%`, `Reiss 10%`, `Abercrombie & Fitch 10%`, `Under Armour 15%`, `boohooMAN 10%`) against `product.brand` then `product.source_name` (exact match, then word-boundary/prefix match) if the student portal (`UNiDAYS`, `Student Beans`, or `Direct`) is active and `(not is_on_sale or rule.applies_to_sale)`.
- Note: only **Gymshark** (`applies_to_sale: true`, `Student Beans`) and **boohooMAN** (`applies_to_sale: true`, `Student Beans / Direct`) stack onto already-discounted items. `Castore`, `Reiss`, `Abercrombie & Fitch`, and `Under Armour` have `applies_to_sale: false`, so on sale listings their promo is not applied.
- `effective_price = round(sticker * (1 - student_pct / 100), 2)`.

### 3.2 Goodness (`G`, 0–100)
$$G = \operatorname{round}\!\Big(\operatorname{clip}\!\big(0.35\cdot\text{visual\_sub} + 0.25\cdot\text{style\_sub} + 0.20\cdot\text{fabric\_sub} + 0.20\cdot\text{fit\_sub} + \Delta_{\text{brand}} + \Delta_{\text{fab\_ctx}} + \Delta_{\text{fit\_notes}} + \Delta_{\text{styling}},\, 0,\, 100\big),\, 1\Big)$$

1. **`visual_sub` (`0.35` weight)**:
   - `cos_sim = cosine_similarity(product.embedding, taste_centroid)` (`Marqo/marqo-fashionSigLIP` 768-d L2-normalized image embedding).
   - If embedding or centroid is missing (`cos_sim is None`): **`visual_sub = 50.0`**.
   - Otherwise linear stretch over `[0.15, 0.75]`: $\operatorname{clip}\!\big(\frac{\text{cos\_sim} - 0.15}{0.60}\times 100,\, 0,\, 100\big)$.
2. **`style_sub` (`0.25` weight, `_compute_style_subscore`)**:
   - Base `45.0` on `blob = title + fabric + description + non-generated tags`:
   - `+min(25.0, 12.5 * len(preferred_detail_hits))` (`half-zip`, `quarter-zip`, `funnel neck`, `Harrington collar`, `button placket`, `overshirt`, `straight-leg`, `pleated`).
   - `+min(15.0, 8.0 * core_palette_hits + 6.0 * accent_palette_hits)` (regex word boundary).
   - `+min(18.0, 7.0 * soft_boost_hits)` (`profile.yaml` `soft_boost_keywords`).
   - `-10.0 * soft_flag_hits` (`profile.yaml` `soft_flag_keywords`).
   - Category bonus: `+8.0` for `{knitwear_top, smart_trousers, outerwear, polo, shirt, shirts, chinos}`, `+4.0` for `{tshirt, track_pants, footwear}`, clipped `[0, 100]`.
3. **`fabric_sub` (`0.20` weight, `_compute_fabric_subscore`)**:
   - Base `52.0`:
   - `+min(40.0, 12.0 * len(breathable_hits))` (`merino`, `airism`, `dry-ex`, `interlock`, `ponte`, `4-way stretch`, `mesh`, `woven`, `linen`, `seamless`, etc.; attaches `"Breathable / Sweat-Safe"` if no warm hits).
   - `-min(36.0, 18.0 * len(warm_hits))` (`fleece`, `brushback fleece`, `heavyweight`, `padded`, `down fill`, `puffer`, `acrylic`, etc.; attaches `"Warm / Loungewear Only"`).
   - Fallback `+6.0` + `"Breathable / Sweat-Safe"` for `{tshirt, polo, shorts, base_layer}` with no warm hits and any of `jersey|cotton|light|stretch|tech|train`, clipped `[0, 100]`.
4. **`fit_sub` (`0.20` weight, `_compute_fit_subscore`)**:
   - Base `55.0`.
   - Size alignment against `FitProfile.targets[fit_cat].recommended_sizes` (with `_FIT_CATEGORY_FALLBACK`): **`+20.0` if sizes overlap, `-18.0` if disjoint, `0.0` if `sizes_available` is empty**.
   - Bottoms (`smart_trousers`, `chinos`, `jeans`, `shorts`, `track_pants`, `tracksuit`): `+22.0` (`Thigh-Friendly Cut`) for relaxed/athletic/straight/pleated/4-way stretch; `-22.0` (`Check Thigh Room`) for slim/skinny/compression or estimated thigh midpoint `< hard_min`.
   - Tops/other: `-10.0` for skinny/super slim/compression; `+10.0` for regular fit/relaxed/4-way stretch. Clipped `[0, 100]`.
5. **Post-weight additive adjustments**:
   - **Brand Affinity ($\Delta_{\text{brand}}$)**: from `profile.yaml` (`love: +12.0`, `like: +6.0`, `dislike: -10.0`), preferring `sub_range`-specific rules over brand-wide rules. Currently configured: `M&S Autograph (love +12)`, `M&S GoodMove (like +6)`, `Next Self (like +6)`.
   - **Contextual Fabric Affinity ($\Delta_{\text{fab\_ctx}} \in [-12, +16]$)**: learns `tanh(sum(polarity * rating_scale))` per `(category_context, fabric_trait)` from owned wardrobe notes + `fabric_summary`. Triggers when `|val| >= 0.30`; positive delta is `min(16.0, 12.0 * val + (4.5 if loungewear + soft_plush_fleece else 0))`, negative is `max(-12.0, 10.0 * val)`.
   - **Anatomical Fit Notes ($\Delta_{\text{fit\_notes}} \in [-7.5, +7.5]$)**: learns region-scoped (`upper` / `lower`) zone importance from owned notes (`sleeve_arm`, `shoulder`, `chest`, `thigh`, `waist`, `length`). Triggers if `imp >= 0.30` and product mentions roomy vs. restrictive cues.
   - **Styling & Usage Notes ($\Delta_{\text{styling}} \in [-7, +10]$)**: learns `tanh(...)` across 5 cues (`overshirt_shacket`, `layering`, `loungewear`, `formal_smart`, `sport_active`) from owned notes.

### 3.3 Deal (`D`, 0–100)
$$D = \operatorname{round}\!\Big(\operatorname{clip}\!\big(0.45\cdot\text{rrp\_sub} + 0.25\cdot\text{low\_sub} + 0.15\cdot\text{promo\_sub} + 0.15\cdot\text{fabric\_val\_sub},\, 0,\, 100\big),\, 1\Big)$$

1. **`rrp_sub` (`0.45` weight)**: $\operatorname{clip}\!\big(\frac{\text{total\_discount\_pct}}{60.0}\times 100,\, 0,\, 100\big)$ — reaches `100.0` at ≥ `60%` effective discount off RRP.
2. **`low_sub` (`0.25` weight, vs. 90-day minimum only — no median comparison)**:
   - `best_obs = min(effective_price, sticker_price)`.
   - If `low_90d is None`: `75.0` if on sale else `50.0`.
   - If `best_obs <= low_90d + 1e-6`: **`100.0`** (and attaches `"At 90-Day Low"`). *Note: with 1 `PriceHistory` snapshot, `low_90d == sticker_price`, so every single-observation item automatically receives `low_sub = 100.0`!*
   - Else linear decay to `0` at `+50%` above `low_90d`: $\operatorname{clip}\!\big(100\cdot(1 - \frac{\text{best\_obs} - \text{low\_90d}}{0.50\cdot \text{low\_90d}}),\, 0,\, 100\big)$.
3. **`promo_sub` (`0.15` weight)**: if `student_code_applied`: $\min\!\big(100,\, \operatorname{clip}(\frac{\text{student\_pct}}{15}\times 100,\, 0,\, 100) + (25.0 \text{ if on sale else } 0)\big)$, else `0.0`.
4. **`fabric_val_sub` (`0.15` weight)**: `clip(75 - 30 * (effective_price / cat_ref_price - 0.7), 10, 90)` + `min(25, 10 * premium_fabric_hits)` `- 15` (if `acrylic`) `+ _SOURCE_TIER_BONUS` (`high_end_high_street: 18`, `specialist_sport: 14`, `high_street/sportswear: 10`, `value_staple: 8`, `discount_aggregator: 6`, `budget_trend: 0`, fallback `5`), clipped `[0, 100]`.

### 3.4 Combined Ranking Score (`VfM Utility`), Taste Centroid & Bucket Thresholds
- **Combined Ranking (`predict_vfm_utility`)**:
  $$\text{VfM} = \operatorname{round}\!\Big(\operatorname{clip}\!\big(\hat{w}_G \cdot G + \hat{w}_D \cdot D,\, 0,\, 100\big),\, 1\Big), \quad \hat{w}_G = \frac{w_G}{w_G+w_D},\; \hat{w}_D = \frac{w_D}{w_G+w_D}$$
  Default `sort="vfm"` orders Daily Deals by `(-vfm_utility, -goodness_score, -deal_score)`. (`LearnedWeights.bias` from logistic regression is persisted but unused in ranking.)
- **Wardrobe & Wishlist Taste Centroid**:
  - `WardrobeItem` rating weights (`RATING_WEIGHTS`): **`5★ → 1.5`**, **`4★ → 1.0`**, **`3★ → 0.5`**, **`2★ → 0.15`**, **`1★ → 0.0` (excluded)**.
  - `Wishlist` (`UserFeedback(action="save")`) weight (`WISHLIST_TASTE_WEIGHT`): **`0.85×`**.
  - **Rocchio Update (`update_rocchio_taste_vector`)**:
    $$\vec{c}_{\text{new}} = \operatorname{norm}\!\big(0.65\cdot \vec{c}_{\text{anchor+wishlist}} + 0.45\cdot \operatorname{norm}(\overline{\vec{v}_{\text{pos}}}) - 0.25\cdot \operatorname{norm}(\overline{\vec{v}_{\text{neg}}})\big)$$
    where `pos_vecs` combines `OWNED` (`1.5×`) and `SAVE` (`0.85×`) product embeddings, and `neg_vecs` combines `PASS` embeddings (`0.25×` for `reason="overpriced"`, `1.0×` for `fleece`/`too_slim`/`too_loud`/`other`). *(Note: Wishlist `SAVE` vectors appear in both `c_anchor+wishlist` and `pos_vecs`; Daily Deals UI exposes `Save`, `Owned`, `Find Dupe`, and `Pass + reason` rather than generic `like`/`dislike` buttons.)*
  - **VfM Weight Learner (`fit_vfm_weights`)**: Regularized `LogisticRegression(C=2.0)` over `[G/100, D/100]` using 4 weak synthetic priors + `SAVE` (`y=1, w=1.0`), `OWNED` (`y=1, w=1.5`), `PASS` (`y=0, w=1.0`) + counterfactual positives (`overpriced` → `D+0.35`; style/fit passes → `G+0.35`, `w=0.8`). Coefficients are floored at `0.05` and normalized to sum to `1.0`.
- **Bucket Classification (`classify_bucket`)**:
  - **Unicorn**: `G >= 65.0` **and** `D >= 65.0`
  - **Grail**: `G >= 65.0` (and `D < 65.0`)
  - **Steal**: `D >= 65.0` **and** `45.0 <= G < 65.0`
  - **Standard**: `G < 45.0` or (`45.0 <= G < 65.0` and `D < 65.0`)
  - **Filtered-out items**: **0 items are hidden/filtered out** by scoring or bucketing (even `in_stock=False` and `Standard` items stay visible in `All`).

---

## 4. Live Database Reality Check (`data/wardrobe.db`)

### 4.1 Live Inventory & Learned State Counts
- **Wardrobe Items (`wardrobe_items`)**: **54** total (`3` benchmarks, `54` active visual anchors, `54` images verified on disk, `54` embeddings, `36` `size_guide` JSONs, `49` with notes).
  - By Love Rating: **`5★: 16`**, **`4★: 37`**, **`3★: 1`** (`1★/2★: 0`).
  - By Category: `hoodie_sweatshirt: 13`, `outerwear: 11`, `shirts: 9`, `footwear: 6`, `knitwear_top: 4`, `accessories: 3`, `smart_trousers: 3`, `track_pants: 3`, `jeans: 2`.
- **Wishlist (`user_feedback.action = 'save'`)**: **6** distinct saved products (`0` with `target_price:` alert).
- **Feedback Actions (`user_feedback`)**: **6** total rows — all `save` with `<none>` reason (`0` `owned`, `0` `pass`, `0` `find_dupe`).
- **LearnedWeights (`default`)**: `w_goodness = 0.7074` (`70.7%`), `w_deal = 0.2926` (`29.3%`), `bias = 1.8065`, `n_updates = 6`, `updated_at = 2026-11-21 13:35:50 UTC`, `taste_embedding`: 768-d, L2 norm `1.000000`.
- **PriceHistory (`price_history`)**: **88** rows across **88** products — **100% of products have exactly 1 observation** (`0` with `>1` obs, `0` price drops/rises observed), oldest `2026-11-18T15:57:26Z`, newest `2026-11-21T13:35:50Z`.
- **Products & Buckets (88 total, live re-scored in-memory)**:
  - Overall buckets: **Unicorn: 74 (84.1%)**, **Steal: 7**, **Grail: 4**, **Standard: 3**.
  - By source: `Gymshark Mens Outlet` (49: `43 Unicorn, 4 Steal, 2 Grail`), `Castore Steal of the Day` (35: `30 Unicorn, 3 Steal, 1 Grail, 1 Standard`), `boohooMAN Mens` (2: `1 Unicorn, 1 Grail`), `Reiss Sale` (1: `Standard`), `Central Sports Badminton/Court` (1: `Standard`).
  - **Persisted Score Drift**: **67 / 88** products have stale `products.goodness_score` in SQLite because `add_wishlist_url` updated `taste_embedding` and `w_goodness/w_deal` via `record_feedback` on `2026-11-21` without re-scoring existing catalog rows (meanwhile `/deals` computes fresh scores live with `persist=False`).

### 4.2 Top 10 Currently Ranked Daily Deals (`sort=vfm`, Live In-Memory)

| Rank | ID | Title (Source / Category / Stock) | Sticker → Eff. (RRP) | Disc % (RRP / Total) | G | D | VfM | Bucket | Cos Sim (`visual_sub`) | Key Subscores & Metadata Distortion Notes |
|---:|---:|---|---|---|---:|---:|---:|---|---|---|
| **1** | 62 | **Men's Hooded Lightweight Coat - Black** (`Castore` / `outerwear` / In stock) | £52.00 → £52.00 (£105.00) | 50.5% / 50.5% | **94.5** | **76.6** | **89.3** | Unicorn | `0.7165` (`94.4`) | `style=61, fab=46, fit=85, fab_aff=+12.0, style_notes=+8.0`; `rrp_d=84.1, low=100, promo=0, val=91.8`. Gaps: `fabric` field blank (inferred from desc); 1 PH obs inflates `hist_low=100`. |
| **2** | 69 | **Golf Club Essential Polo - White** (`Castore` / `polo` / **OOS**) | £14.00 → £14.00 (£48.00) | 70.8% / 70.8% | **88.5** | **84.5** | **87.3** | Unicorn | `0.7414` (`98.6`) | `style=73.5, fab=64, fit=55, fab_aff=+11.8`; `rrp_d=100, low=100, promo=0, val=96.7`. **Issues**: Ranked #2 despite **`in_stock=False`** and `sizes=[]` (keeps neutral `fit=55`); `fabric` blank; 1 PH obs inflates `hist_low=100`. |
| **3** | 61 | **Men's Hooded Lightweight Coat - Grey** (`Castore` / `outerwear` / In stock) | £52.00 → £52.00 (£105.00) | 50.5% / 50.5% | **90.4** | **77.9** | **86.7** | Unicorn | `0.7027` (`92.1`) | `style=73.5, fab=64, fit=75, fab_aff=+12.0`; `rrp_d=84.1, low=100, promo=0, val=100`. Note: `fabric='elastane'`, `sizes=['XS'..'2XL']`; 1 PH obs inflates `hist_low=100`. |
| **4** | 67 | **Unisex Softshell Jacket - Navy** (`Castore` / `outerwear` / In stock) | £40.00 → £40.00 (£120.00) | 66.7% / 66.7% | **87.5** | **84.3** | **86.6** | Unicorn | `0.7474` (`99.6`) | `style=61, fab=52, fit=75, fab_aff=+12.0`; `rrp_d=100, low=100, promo=0, val=95.1`. `fabric='softshell'`, `sizes=['S','M','2XL']`; 1 PH obs inflates `hist_low=100`. |
| **5** | 28 | **Versatile Seamless Tank** (`Gymshark` / `tshirt` / In stock) | £22.40 → **£20.16** (£32.00) | 30.0% / **37.0%** (-10% Student Beans) | **88.8** | **80.7** | **86.4** | Unicorn | `0.7008` (`91.8`) | `style=49, fab=88, fit=75, fab_aff=+11.8`; `rrp_d=61.7, low=100, promo=91.7, val=94.4`. Gaps: `fabric` blank; 1 PH obs inflates `hist_low=100`. |
| **6** | 65 | **Men's Puffer Jacket - Black** (`Castore` / `outerwear` / In stock) | £65.00 → £65.00 (£130.00) | 50.0% / 50.0% | **89.6** | **75.7** | **85.5** | Unicorn | `0.7065` (`92.7`) | `style=73.5, fab=16, fit=85, fab_aff=+9.1, style_notes=+9.5`; `rrp_d=83.3, low=100, promo=0, val=88.3`. Warm puffer penalty (`fabric=16`) offset by visual + outerwear/formal learned affinities; 1 PH obs inflates `hist_low=100`. |
| **7** | 41 | **Arrival T-Shirt** (`Gymshark` / `tshirt` / In stock) | £12.60 → **£11.34** (£18.00) | 30.0% / **37.0%** (-10% Student Beans) | **86.9** | **80.6** | **85.1** | Unicorn | `0.7095` (`93.3`) | `style=49, fab=76, fit=75, fab_aff=+11.8`; `rrp_d=61.7, low=100, promo=91.7, val=93.8`. Gaps: `fabric` blank; 1 PH obs inflates `hist_low=100`. |
| **8** | 43 | **Arrival T-Shirt** (`Gymshark` / `tshirt` / In stock) | £12.60 → **£11.34** (£18.00) | 30.0% / **37.0%** (-10% Student Beans) | **85.6** | **80.6** | **84.1** | Unicorn | `0.6880` (`89.7`) | Colourway duplicate of Arrival T-Shirt (`xs,s,m,3xl`). Gaps: `fabric` blank; 1 PH obs inflates `hist_low=100`. |
| **9** | 44 | **Arrival T-Shirt** (`Gymshark` / `tshirt` / In stock) | £12.60 → **£11.34** (£18.00) | 30.0% / **37.0%** (-10% Student Beans) | **85.4** | **80.6** | **84.0** | Unicorn | `0.6832` (`88.9`) | Colourway duplicate of Arrival T-Shirt (`xs,s,m,l`). Gaps: `fabric` blank; 1 PH obs inflates `hist_low=100`. |
| **10** | 24 | **Arrival T-Shirt** (`Gymshark` / `tshirt` / In stock) | £12.60 → **£11.34** (£18.00) | 30.0% / **37.0%** (-10% Student Beans) | **85.1** | **80.6** | **83.8** | Unicorn | `0.6794` (`88.2`) | Colourway duplicate of Arrival T-Shirt (`xs..xxl`). Gaps: `fabric` blank; 1 PH obs inflates `hist_low=100`. |

### 4.3 Key Pipeline Takeaways (Observed Anomalies)
1. **84% Unicorn Saturation (`74 / 88` products)**: Every single product has `1` price observation (inflating `historical_low` to `100.0` → `+25.0` to `D`), and high visual cosine similarities (`~0.68–0.75`) map near `90–100` on the `[0.15, 0.75]` curve while `w_goodness = 0.7074` dominates ranking.
2. **Only 2 of 11 Sources Actively Populate Deals (`Gymshark` & `Castore`)**: 9 sources have 0 batch-scraped items in `data/wardrobe.db`.
3. **Out-of-Stock & Duplicate Colourway Dominance in Top 10**: Rank `#2` (`ID 69`) is out of stock (`sizes=[]`), and ranks `#7–#10` are 4 separate colourways of the identical `Gymshark Arrival T-Shirt` (`IDs 41, 43, 44, 24`) because Shopify colourways share separate URLs.
4. **77% Missing Fabric Metadata (`68 / 88` products)**: Without detail-page hydration (`detail_fabric_limit=0`), fabric quality relies heavily on marketing keywords in titles/descriptions.
