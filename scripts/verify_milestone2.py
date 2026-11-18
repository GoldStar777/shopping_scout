"""Milestone 2 verification: Shopify JSON, Crawl4AI extraction, rules, price history.

Run:  .venv/bin/python scripts/verify_milestone2.py
Exits non-zero on any failure.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import tempfile
import traceback
import warnings
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.config_loader import Source, SourcesConfig, load_sources  # noqa: E402
from app.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    PriceHistory,
    Product,
    init_db,
    utcnow,
)
from app.ingestor import (  # noqa: E402
    RuleEngine,
    ScrapedProduct,
    extract_products_from_html,
    get_90_day_low,
    get_90_day_lows,
    parse_shopify_products,
    run_ingestion,
    save_products,
    shopify_feed_url,
)

results: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        try:
            detail = fn() or ""
            results.append((name, True, detail))
        except Exception as exc:  # noqa: BLE001
            results.append((name, False, f"{exc!r}\n{traceback.format_exc()}"))
        return fn
    return deco


# --------------------------------------------------------------- Shopify JSON
@check("Shopify feed URL builder & JSON parser")
def _():
    assert shopify_feed_url("https://castore.com/collections/steal-of-the-day?sort=best") == (
        "https://castore.com/collections/steal-of-the-day/products.json?limit=250&page=1"
    )
    assert shopify_feed_url("https://centralsports.co.uk", page=2) == (
        "https://centralsports.co.uk/products.json?limit=250&page=2"
    )

    src = Source(
        name="Castore Steal of the Day",
        url="https://castore.com/collections/steal-of-the-day",
        type="shopify_or_crawl",
        tier="sportswear",
    )
    payload = {
        "products": [
            {
                "handle": "mens-apex-quarter-zip",
                "title": "Men's Apex Quarter-Zip Top",
                "vendor": "Castore",
                "product_type": "Half Zip",
                "tags": ["mens", "interlock"],
                "body_html": "<p>Breathable technical fabric: 88% Polyester, 12% Elastane.</p>",
                "options": [{"name": "Size", "position": 1}],
                "variants": [
                    {"option1": "S", "price": "45.00", "compare_at_price": "80.00", "available": False},
                    {"option1": "M", "price": "45.00", "compare_at_price": "80.00", "available": True},
                    {"option1": "L", "price": "45.00", "compare_at_price": "80.00", "available": True},
                ],
                "images": [{"src": "//cdn.castore.com/apex-qzip.jpg"}],
            }
        ]
    }
    items = parse_shopify_products(payload, src)
    assert len(items) == 1
    p = items[0]
    assert p.url == "https://castore.com/products/mens-apex-quarter-zip"
    assert p.brand == "Castore"
    assert p.current_price == 45.0 and p.rrp == 80.0
    assert p.sizes_available == ["M", "L"]  # S is out of stock
    assert p.fabric == "88% Polyester, 12% Elastane"
    assert p.category == "knitwear_top"
    assert p.gender == "mens"
    assert p.image_url == "https://cdn.castore.com/apex-qzip.jpg"
    return f"parsed {p.title!r}, sizes={p.sizes_available}, fabric={p.fabric!r}"


# ----------------------------------------------------------- HTML extraction
@check("Standard retail HTML extraction (__NEXT_DATA__, JSON-LD, HTML cards)")
def _():
    src = Source(
        name="Uniqlo AIRism",
        url="https://www.uniqlo.com/uk/en/men/airism",
        type="crawl4ai",
        tier="value_staple",
    )
    next_payload = {
        "props": {
            "pageProps": {
                "products": [
                    {
                        "title": "AIRism Cotton Crew Neck Oversized T-Shirt",
                        "url": "/uk/en/product/airism-cotton-tee-465185.html",
                        "brand": "Uniqlo",
                        "salePrice": 12.90,
                        "originalPrice": 19.90,
                        "imageUrl": "https://image.uniqlo.com/UQ/ST3/uk/imagesgoods/465185/item.jpg",
                        "availableSizes": [{"size": "M", "inStock": True}, {"size": "XL", "inStock": False}],
                        "material": "53% Cotton, 30% Polyester, 17% Elasterell",
                        "category": "T-Shirts",
                    },
                    {
                        "title": "AIRism Mesh Ultra Seamless Boxers",
                        "url": "/uk/en/product/airism-mesh-boxers-465186.html",
                        "brand": "Uniqlo",
                        "price": 7.90,
                        "listPrice": 9.90,
                        "imageUrl": "/images/boxers.jpg",
                        "sizes": ["M", "L"],
                        "description": "Smooth AIRism quick-dry nylon blend.",
                    },
                ]
            }
        }
    }
    html_next = (
        f'<html><head><script id="__NEXT_DATA__" type="application/json">'
        f"{json.dumps(next_payload)}</script></head><body></body></html>"
    )
    items = extract_products_from_html(html_next, src, str(src.url))
    assert len(items) == 2
    tee = items[0]
    assert tee.title == "AIRism Cotton Crew Neck Oversized T-Shirt"
    assert tee.brand == "Uniqlo"
    assert tee.current_price == 12.90 and tee.rrp == 19.90
    assert tee.sizes_available == ["M"]
    assert "53% Cotton" in (tee.fabric or "")
    assert tee.category == "tshirt"
    assert tee.gender == "mens"
    assert tee.image_url == "https://image.uniqlo.com/UQ/ST3/uk/imagesgoods/465185/item.jpg"

    jsonld = {
        "@context": "https://schema.org",
        "@type": "ItemList",
        "itemListElement": [
            {
                "@type": "Product",
                "name": "Merino Half-Zip Jumper",
                "url": "https://www.reiss.com/p/merino-half-zip",
                "brand": {"name": "Reiss"},
                "image": "https://www.reiss.com/img/merino.jpg",
                "material": "100% Merino Wool",
                "hasVariant": [{"size": "M"}, {"size": "L"}],
                "offers": {"price": "95.00", "highPrice": "158.00", "availability": "https://schema.org/InStock"},
            }
        ],
    }
    html_jsonld = (
        f'<html><head><script type="application/ld+json">{json.dumps(jsonld)}</script></head></html>'
    )
    reiss_src = Source(name="Reiss Sale", url="https://www.reiss.com/shop/feat-sale", type="crawl4ai", tier="high_end_high_street")
    ld_items = extract_products_from_html(html_jsonld, reiss_src, str(reiss_src.url))
    assert len(ld_items) == 1
    assert ld_items[0].brand == "Reiss"
    assert ld_items[0].current_price == 95.0 and ld_items[0].rrp == 158.0
    assert ld_items[0].sizes_available == ["M", "L"]
    assert ld_items[0].fabric == "100% Merino Wool"
    assert ld_items[0].category == "knitwear_top"

    html_cards = """
    <html><body>
      <div class="card">
        <img src="/img/harrington.jpg" alt="Navy Harrington Jacket" />
        <a href="/products/navy-harrington-jacket">Navy Harrington Jacket</a>
        <span>£120.00</span><span>£75.00</span>
      </div>
    </body></html>
    """
    card_items = extract_products_from_html(html_cards, reiss_src, "https://www.reiss.com/sale")
    assert len(card_items) == 1
    assert card_items[0].current_price == 75.0 and card_items[0].rrp == 120.0
    assert card_items[0].category == "outerwear"
    assert card_items[0].image_url == "https://www.reiss.com/img/harrington.jpg"
    return "NEXT_DATA (2), JSON-LD (1), HTML cards (1) extracted accurately"


# --------------------------------------------------- Cross-gender & blocklist
@check("RuleEngine enforces cross_gender_rules and blocked_domains")
def _():
    cfg = load_sources()
    cfg_with_block = SourcesConfig(
        whitelisted_sources=cfg.whitelisted_sources,
        cross_gender_rules=cfg.cross_gender_rules,
        blocked_domains=["blocked-shop.example"],
    )
    rules = RuleEngine(cfg_with_block)

    mens = ScrapedProduct(
        title="Men's Tee", url="https://castore.com/products/mens-tee",
        source_name="Test", current_price=20.0, category="tshirt", gender="mens", sizes_available=["M"],
    )
    unisex = ScrapedProduct(
        title="Unisex Cap", url="https://castore.com/products/cap",
        source_name="Test", current_price=15.0, category="accessories", gender="unisex",
    )
    womens_disallowed_cat = ScrapedProduct(
        title="Women's Cropped Tee", url="https://castore.com/products/w-tee",
        source_name="Test", current_price=18.0, category="tshirt", gender="womens", sizes_available=["M"],
    )
    womens_small_shoe = ScrapedProduct(
        title="Women's Court Trainer", url="https://centralsports.co.uk/products/w-shoe-small",
        source_name="Test", current_price=65.0, category="footwear", gender="womens",
        sizes_available=["UK 5", "EU 38"],
    )
    womens_ok_shoe = ScrapedProduct(
        title="Women's Court Trainer", url="https://centralsports.co.uk/products/w-shoe-ok",
        source_name="Test", current_price=65.0, category="footwear", gender="womens",
        sizes_available=["UK 6", "UK 8.5", "EU 42.5"],
    )
    womens_ok_coat = ScrapedProduct(
        title="Women's Wool Overcoat", url="https://www.reiss.com/p/w-coat",
        source_name="Test", current_price=140.0, category="outerwear", gender="womens",
        sizes_available=["S", "M"],
    )
    kids = ScrapedProduct(
        title="Junior Track Jacket", url="https://castore.com/products/jr-jacket",
        source_name="Test", current_price=25.0, category="outerwear", gender="kids",
    )
    blocked = ScrapedProduct(
        title="Blocked Item", url="https://sub.blocked-shop.example/products/x",
        source_name="Test", current_price=10.0, category="tshirt", gender="mens",
    )

    assert rules.evaluate(mens) is None
    assert rules.evaluate(unisex) is None
    assert rules.evaluate(womens_disallowed_cat) == "womens_category_not_allowed"
    assert rules.evaluate(womens_small_shoe) == "womens_size_not_allowed"
    assert rules.evaluate(womens_ok_shoe) is None
    assert "cross_gender:womens" in womens_ok_shoe.tags
    assert "cross_gender_fits:UK 8.5|EU 42.5" in womens_ok_shoe.tags
    assert rules.evaluate(womens_ok_coat) is None
    assert "cross_gender_fits:M" in womens_ok_coat.tags
    assert rules.evaluate(kids) == "kids_item"
    assert rules.evaluate(blocked) == "blocked_domain"
    return "mens/unisex OK; women's footwear(UK8.5/EU42.5) & outerwear(M) OK; disallowed/kids/blocked rejected"


# ------------------------------------------------- Upsert & 90-day low queries
@check("SQLite upsert, PriceHistory append, and 90-day historical low query")
def _():
    with tempfile.TemporaryDirectory() as td:
        engine = init_db(Path(td) / "m2_test.db")
        url = "https://castore.com/products/test-half-zip"
        with Session(engine) as s:
            c, u, r = save_products(s, [ScrapedProduct(
                title="Test Half-Zip", url=url, source_name="Castore Steal of the Day",
                brand="Castore", current_price=55.0, rrp=85.0, sizes_available=["M"],
                category="knitwear_top", gender="mens",
            )])
            s.commit()
            assert (c, u, r) == (1, 0, 1)

            c2, u2, r2 = save_products(s, [ScrapedProduct(
                title="Test Half-Zip", url=url, source_name="Castore Steal of the Day",
                brand="Castore", current_price=40.0, rrp=85.0, sizes_available=["M", "L"],
                category="knitwear_top", gender="mens",
            )])
            s.commit()
            assert (c2, u2, r2) == (0, 1, 1)

            prod = s.execute(select(Product).where(Product.url == url)).scalar_one()
            assert prod.current_price == 40.0
            assert prod.sizes_available == ["M", "L"]

            # Add an observation older than 90 days that should NOT count toward 90-day low.
            s.add(PriceHistory(
                product_id=prod.id,
                price=20.0,
                rrp=85.0,
                in_stock=True,
                scraped_at=utcnow() - timedelta(days=120),
            ))
            s.commit()

            total_prods = s.scalar(select(func.count()).select_from(Product))
            total_hist = s.scalar(select(func.count()).select_from(PriceHistory))
            assert total_prods == 1 and total_hist == 3
            assert get_90_day_low(s, prod.id) == 40.0
            assert get_90_day_lows(s) == {prod.id: 40.0}
        engine.dispose()
    return "upsert avoided duplicate product, logged 3 PriceHistory rows, 90-day low=£40.00 (ignoring 120d row)"


# ------------------------------------------------ Live ingestion on 3 starters
@check("Live ingestion of 3 starter sources into data/wardrobe.db")
def _():
    engine = init_db(DEFAULT_DB_PATH)
    engine.dispose()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ingest_results = asyncio.run(
            run_ingestion(
                ["Gymshark Outlet", "Castore Steal of the Day", "Uniqlo AIRism"],
                max_shopify_pages=1,
                max_products_per_source=50,
            )
        )

    assert len(ingest_results) == 3, f"expected 3 results, got {len(ingest_results)}"
    by_name = {r.source_name: r for r in ingest_results}
    gym = by_name["Gymshark Mens Outlet"]
    cas = by_name["Castore Steal of the Day"]
    uni = by_name["Uniqlo AIRism"]

    assert gym.status == "ok" and gym.saved > 0 and gym.price_rows == gym.saved, gym
    assert cas.status == "ok" and cas.saved > 0 and cas.price_rows == cas.saved, cas
    assert uni.status in ("ok", "blocked"), uni
    if uni.status == "ok":
        assert uni.saved > 0 and uni.price_rows == uni.saved, uni

    rules = RuleEngine(load_sources())
    db_engine = init_db(DEFAULT_DB_PATH)
    with Session(db_engine) as s:
        total_products = s.scalar(select(func.count()).select_from(Product))
        total_history = s.scalar(select(func.count()).select_from(PriceHistory))
        assert total_products > 0
        assert total_history >= total_products

        prods = s.scalars(select(Product)).all()
        for prod in prods:
            assert prod.gender != "kids", f"kids product slipped into DB: {prod}"
            if prod.gender == "womens":
                assert (prod.category or "").lower() in rules.allowed_cats, prod

        lows = get_90_day_lows(s)
        assert len(lows) == total_products
        assert all(v > 0 for v in lows.values())
        sample_id = prods[0].id
        assert get_90_day_low(s, sample_id) == lows[sample_id]
    db_engine.dispose()

    relevant_warnings = [
        f"{w.category.__name__}: {w.message}"
        for w in caught
        if "app." in (w.filename or "") or "sqlalchemy" in (w.filename or "").lower()
    ]
    assert not relevant_warnings, f"unexpected warnings: {relevant_warnings}"

    return (
        f"Gymshark={gym.saved} ({gym.method}), "
        f"Castore={cas.saved} ({cas.method}, rejected={cas.rejected}), "
        f"Uniqlo={uni.status}"
        + (f" ({uni.saved})" if uni.status == "ok" else f" [{uni.message}]")
        + f" | DB totals: {total_products} products, {total_history} price_history rows"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    print("Milestone 2 verification")
    print("========================")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if ok and detail else ""))
        if not ok:
            print(detail)
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
