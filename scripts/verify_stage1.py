"""Stage 1 verification: Brand/sub-range affinity, 1-5 ratings, user notes, and manual wishlist additions.

Run:  .venv/bin/python scripts/verify_stage1.py
Exits non-zero on any failure.
"""

from __future__ import annotations

import logging
import re
import shutil
import sqlite3
import sys
import tempfile
import threading
import traceback
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402
from pydantic import ValidationError  # noqa: E402
from sqlalchemy import create_engine, inspect, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.config_loader import (  # noqa: E402
    CONFIG_DIR,
    BrandAffinity,
    ProfileConfig,
    Source,
    load_all_configs,
)
from app.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    FeedbackAction,
    LearnedWeights,
    Product,
    UserFeedback,
    WardrobeItem,
    init_db,
)
from app.ingestor import _extract_single_product_from_html, get_90_day_price_stats_map  # noqa: E402
from app.main import app  # noqa: E402
from app.scoring_engine import (  # noqa: E402
    load_contextual_fabric_affinities,
    load_fit_note_preferences,
    load_styling_usage_preferences,
    score_product,
    update_rocchio_taste_vector,
)
from app.vision_engine import (  # noqa: E402
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    RATING_WEIGHTS,
    bytes_to_embedding,
    cosine_similarity,
    embed_anchor_images,
    get_positive_taste_centroid,
    get_vision_engine,
    l2_normalize,
    rating_to_weight,
)

CHECKS: list[tuple[str, object]] = []
results: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


def _png_bytes(bg: tuple[int, int, int], accent: tuple[int, int, int]) -> bytes:
    img = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 32, 216, 224), fill=bg, outline=accent, width=6)
    draw.rectangle((64, 108, 192, 138), fill=accent)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _copy_workspace_to_temp(td_path: Path) -> dict[str, Path]:
    td_path.mkdir(parents=True, exist_ok=True)
    db_path = td_path / "wardrobe.db"
    cache_path = td_path / "embedding_cache.sqlite"
    anchor_dir = td_path / "anchor_images"
    wishlist_dir = td_path / "wishlist_images"
    config_dir = td_path / "config"

    src_db = sqlite3.connect(str(DEFAULT_DB_PATH))
    dst_db = sqlite3.connect(str(db_path))
    try:
        src_db.backup(dst_db)
    finally:
        dst_db.close()
        src_db.close()

    if DEFAULT_CACHE_PATH.is_file():
        src_c = sqlite3.connect(str(DEFAULT_CACHE_PATH))
        dst_c = sqlite3.connect(str(cache_path))
        try:
            src_c.backup(dst_c)
        finally:
            dst_c.close()
            src_c.close()

    anchor_dir.mkdir(parents=True, exist_ok=True)
    for p in DEFAULT_ANCHOR_DIR.iterdir():
        if p.is_file() and p.name != ".gitkeep":
            shutil.copyfile(p, anchor_dir / p.name)
    wishlist_dir.mkdir(parents=True, exist_ok=True)
    shutil.copytree(CONFIG_DIR, config_dir)

    return {
        "db_path": db_path,
        "cache_path": cache_path,
        "anchor_dir": anchor_dir,
        "wishlist_dir": wishlist_dir,
        "config_dir": config_dir,
    }


class _ScopedAppWorkspace:
    def __init__(self, paths: dict[str, Path]):
        self.paths = paths
        self.prev: dict[str, object] = {}

    def __enter__(self):
        for key in ("db_path", "cache_path", "anchor_dir", "wishlist_dir", "config_dir", "engine"):
            self.prev[key] = getattr(app.state, key, None)
        app.state.db_path = self.paths["db_path"]
        app.state.cache_path = self.paths["cache_path"]
        app.state.anchor_dir = self.paths["anchor_dir"]
        app.state.wishlist_dir = self.paths["wishlist_dir"]
        app.state.config_dir = self.paths["config_dir"]
        app.state.engine = None
        return self.paths

    def __exit__(self, *exc):
        if getattr(app.state, "engine", None) is not None:
            app.state.engine.dispose()
        for key, val in self.prev.items():
            setattr(app.state, key, val)


# ------------------------------------------------------------------ Check 1
@check("Brand & sub-range affinity config schema & seeded profile.yaml rules")
def _():
    cfg = load_all_configs()
    affinities = cfg.profile.brand_affinities
    assert len(affinities) >= 3, f"expected >=3 seeded affinities, got {len(affinities)}"

    by_key = {(a.brand.lower(), (a.sub_range or "").lower()): a for a in affinities}
    assert ("m&s", "autograph") in by_key and by_key[("m&s", "autograph")].sentiment in {"love", "like"}
    assert ("m&s", "goodmove") in by_key and by_key[("m&s", "goodmove")].sentiment == "like"
    assert ("next", "self") in by_key and by_key[("next", "self")].sentiment == "like"

    blank_rule = BrandAffinity(brand="Reiss", sub_range="   ", sentiment="like", notes="  ")
    assert blank_rule.sub_range is None and blank_rule.notes is None

    # Reject duplicate (brand, sub_range) pair
    dup_data = cfg.profile.model_dump()
    dup_data["brand_affinities"].append({"brand": "m&s", "sub_range": "autograph", "sentiment": "dislike"})
    try:
        ProfileConfig.model_validate(dup_data)
        raise AssertionError("Expected duplicate (brand, sub_range) to fail validation")
    except ValidationError:
        pass

    return f"{len(affinities)} seeded rules verified; duplicate & whitespace validation OK"


# ------------------------------------------------------------------ Check 2
@check("Brand & sub-range scoring (+12/+6/-10), precedence, badges & non-self-matching")
def _():
    cfg = load_all_configs()
    prof_data = cfg.profile.model_dump()
    for entry in prof_data["brand_affinities"]:
        if entry.get("brand", "").lower() == "m&s" and (entry.get("sub_range") or "").lower() == "autograph":
            entry["sentiment"] = "love"
            entry["boost"] = 12.0
    prof_data["brand_affinities"].extend(
        [
            {"brand": "M&S", "sentiment": "dislike", "notes": "Avoid generic M&S baseline"},
            {"brand": "boohooMAN", "sentiment": "dislike", "notes": "Fast fashion"},
        ]
    )
    prof = ProfileConfig.model_validate(prof_data)

    # Neutral baseline product (same specs, no affinity match)
    base_prod = Product(
        url="https://example.com/products/merino-quarter-zip",
        source_name="Example",
        brand="OtherBrand",
        title="Merino Quarter-Zip Knit",
        category="knitwear_top",
        fabric="100% Merino Wool",
        current_price=60.0,
        rrp=100.0,
        sizes_available=["M"],
    )
    s_base = score_product(base_prod, profile=prof, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)

    # 1) M&S Autograph -> +12 (beats generic M&S dislike by sub-range specificity)
    ms_auto = Product(
        url="https://www.marksandspencer.com/autograph/merino-quarter-zip",
        source_name="M&S Autograph",
        brand="Marks & Spencer",
        title="Autograph Merino Quarter-Zip Knit",
        category="knitwear_top",
        fabric="100% Merino Wool",
        current_price=60.0,
        rrp=100.0,
        sizes_available=["M"],
    )
    s_auto = score_product(ms_auto, profile=prof, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    assert s_auto.subscores["brand_affinity"] == 12.0
    assert abs((s_auto.goodness_score - s_base.goodness_score) - 12.0) < 0.2
    assert "Loved Range: M&S Autograph" in s_auto.badges

    # 2) M&S GoodMove matched via URL + tags ("Good Move") -> +6
    ms_gm = Product(
        url="https://www.marksandspencer.com/l/good-move/merino-quarter-zip",
        source_name="M&S Mens Offers",
        brand="M&S",
        title="Merino Quarter-Zip Knit",
        category="knitwear_top",
        fabric="100% Merino Wool",
        current_price=60.0,
        rrp=100.0,
        sizes_available=["M"],
        tags=["GoodMove"],
    )
    s_gm = score_product(ms_gm, profile=prof, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=True)
    assert s_gm.subscores["brand_affinity"] == 6.0
    assert "Liked Range: M&S GoodMove" in s_gm.badges
    assert "GoodMove" in (ms_gm.tags or [])

    # 3) Next Self matched case-insensitively across title/tags -> +6; non-matching "inextricable myself" -> 0
    next_self = Product(
        url="https://www.next.co.uk/style/self-merino",
        source_name="Next",
        brand="next",
        title="SELF. Merino Quarter-Zip Knit",
        category="knitwear_top",
        fabric="100% Merino Wool",
        current_price=60.0,
        rrp=100.0,
        sizes_available=["M"],
    )
    s_next = score_product(next_self, profile=prof, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    assert s_next.subscores["brand_affinity"] == 6.0
    assert "Liked Range: Next Self" in s_next.badges

    false_pos = Product(
        url="https://example.com/inextricable-myself-knit",
        source_name="Example",
        brand="Inextricable",
        title="Myself Merino Quarter-Zip Knit",
        category="knitwear_top",
        fabric="100% Merino Wool",
        current_price=60.0,
        rrp=100.0,
        sizes_available=["M"],
    )
    s_fp = score_product(false_pos, profile=prof, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    assert s_fp.subscores["brand_affinity"] == 0.0

    # 4) Disliked Brand (-10 G, soft badge, never deleted)
    boo = Product(
        url="https://www.boohooman.com/merino-quarter-zip",
        source_name="boohooMAN Mens",
        brand="boohooMAN",
        title="Merino Quarter-Zip Knit",
        category="knitwear_top",
        fabric="100% Merino Wool",
        current_price=60.0,
        rrp=100.0,
        sizes_available=["M"],
    )
    s_boo = score_product(boo, profile=prof, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=True)
    assert s_boo.subscores["brand_affinity"] == -10.0
    assert abs((s_base.goodness_score - s_boo.goodness_score) - 10.0) < 0.2
    assert "Disliked Brand: boohooMAN" in s_boo.badges

    # 5) Removing a rule drops old persisted generated badge cleanly without self-matching
    prof_no_aff = ProfileConfig.model_validate({**cfg.profile.model_dump(), "brand_affinities": []})
    s_cleared = score_product(boo, profile=prof_no_aff, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=True)
    assert s_cleared.subscores["brand_affinity"] == 0.0
    assert "Disliked Brand: boohooMAN" not in (boo.tags or [])

    return "Affinity deltas (+12/+6/-10), sub-range precedence, boundary matching & tag cleanup OK"


# ------------------------------------------------------------------ Check 3
@check("Profile & Rules Brand & Sub-Range HTMX CRUD + OOB YAML sync")
def _():
    with tempfile.TemporaryDirectory() as td:
        paths = _copy_workspace_to_temp(Path(td))
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                page = client.get("/profile")
                assert page.status_code == 200
                assert "Brand &amp; Sub-Range Preferences" in page.text
                assert "Autograph" in page.text and "GoodMove" in page.text

                prof_before = load_all_configs(paths["config_dir"]).profile
                existing_keys = {
                    (a.brand.lower(), (a.sub_range or "").lower())
                    for a in prof_before.brand_affinities
                }
                add_brand = "boohooMAN" if ("boohooman", "") not in existing_keys else "TestFastFashion"
                updated_brand = next(
                    b
                    for b in ("Reiss", "Wax London", "Percival", "TestTailor")
                    if (b.lower(), "") not in existing_keys and b.lower() != add_brand.lower()
                )
                new_idx = len(prof_before.brand_affinities)

                # Add new brand-level dislike rule
                r_add = client.post(
                    "/api/config/brand-affinities/add",
                    data={
                        "brand": add_brand,
                        "sub_range": "",
                        "sentiment": "dislike",
                        "notes": "Synthetic fabrics",
                    },
                )
                assert r_add.status_code == 200
                assert add_brand in r_add.text
                assert 'hx-swap-oob="true"' in r_add.text

                # Duplicate rule rejected with 422
                r_dup = client.post(
                    "/api/config/brand-affinities/add",
                    data={"brand": add_brand, "sub_range": "", "sentiment": "like"},
                )
                assert r_dup.status_code == 422

                # Update the newly added rule (new_idx)
                r_upd = client.post(
                    f"/api/config/brand-affinities/{new_idx}/update",
                    data={
                        "brand": updated_brand,
                        "sub_range": "",
                        "sentiment": "love",
                        "notes": "Smart tailoring",
                    },
                )
                assert r_upd.status_code == 200
                assert updated_brand in r_upd.text
                prof_after = load_all_configs(paths["config_dir"]).profile
                assert any(a.brand == updated_brand and a.sentiment == "love" for a in prof_after.brand_affinities)

                # Delete rule at new_idx
                r_del = client.post(f"/api/config/brand-affinities/{new_idx}/delete")
                assert r_del.status_code == 200
                prof_final = load_all_configs(paths["config_dir"]).profile
                assert not any(a.brand == updated_brand for a in prof_final.brand_affinities)

    return "Profile Brand & Sub-Range HTMX add/duplicate-422/update/delete + OOB YAML verified"


# ------------------------------------------------------------------ Check 4
@check("Automatic ALTER TABLE migration for rating & user_notes on legacy DB")
def _():
    with tempfile.TemporaryDirectory() as td:
        legacy_db = Path(td) / "legacy.db"
        eng_raw = create_engine(f"sqlite:///{legacy_db}", future=True)
        with eng_raw.begin() as conn:
            conn.exec_driver_sql(
                """
                CREATE TABLE wardrobe_items (
                    id INTEGER PRIMARY KEY,
                    name VARCHAR(255) NOT NULL,
                    brand VARCHAR(120),
                    category VARCHAR(50) NOT NULL,
                    size_label VARCHAR(50),
                    fit_feedback VARCHAR(50),
                    colour VARCHAR(50),
                    is_benchmark BOOLEAN NOT NULL DEFAULT 0,
                    image_path VARCHAR(500),
                    embedding BLOB,
                    measurements JSON,
                    notes TEXT,
                    product_id INTEGER,
                    created_at DATETIME
                )
                """
            )
            conn.exec_driver_sql(
                "INSERT INTO wardrobe_items (name, category, is_benchmark) VALUES ('Legacy Knit', 'knitwear_top', 1)"
            )
        eng_raw.dispose()

        eng = init_db(legacy_db)
        cols = {c["name"] for c in inspect(eng).get_columns("wardrobe_items")}
        assert {"use_as_visual_anchor", "rating", "user_notes"} <= cols, cols
        with Session(eng) as s:
            wi = s.scalars(select(WardrobeItem)).one()
            assert wi.rating == 4
            assert wi.user_notes is None
            assert wi.use_as_visual_anchor is True
        eng.dispose()

    return "Legacy SQLite schema automatically migrated with rating=4 default & user_notes"


# ------------------------------------------------------------------ Check 5
@check("Rating-weighted taste centroids (5..1) & Wardrobe star/notes HTMX endpoints")
def _():
    assert rating_to_weight(5) == 1.5
    assert rating_to_weight(4) == 1.0
    assert rating_to_weight(3) == 0.5
    assert rating_to_weight(2) == 0.15
    assert rating_to_weight(1) == 0.0
    assert set(RATING_WEIGHTS) == {1, 2, 3, 4, 5}

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        db_path = td_path / "weighted.db"
        anchor_dir = td_path / "anchors"
        cache_path = td_path / "cache.sqlite"
        config_dir = td_path / "config"
        anchor_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(CONFIG_DIR, config_dir)

        eng = init_db(db_path)
        vis = get_vision_engine()

        # Two visually distinct PNGs corresponding to 2 benchmark names in profile.yaml
        bms = load_all_configs(config_dir).profile.benchmark_garments
        assert len(bms) >= 2
        bm0_name, bm1_name = bms[0].name, bms[1].name
        bm0_slug = re.sub(r"[^a-z0-9]+", "_", bm0_name.lower()).strip("_")
        bm1_slug = re.sub(r"[^a-z0-9]+", "_", bm1_name.lower()).strip("_")
        img_navy = anchor_dir / f"anchor_01_{bm0_slug}.png"
        img_white = anchor_dir / f"anchor_02_{bm1_slug}.png"
        img_navy.write_bytes(_png_bytes((22, 40, 78), (242, 240, 234)))
        img_white.write_bytes(_png_bytes((240, 242, 246), (200, 40, 40)))

        with Session(eng) as s:
            anchors = embed_anchor_images(s, anchor_dir=anchor_dir, cache_path=cache_path, engine=vis)
            assert len(anchors) == 2

            wi_navy = s.execute(
                select(WardrobeItem).where(WardrobeItem.name == bm0_name)
            ).scalar_one()
            wi_shoes = s.execute(
                select(WardrobeItem).where(WardrobeItem.name == bm1_name)
            ).scalar_one()
            v_navy = l2_normalize(bytes_to_embedding(wi_navy.embedding))
            v_shoes = l2_normalize(bytes_to_embedding(wi_shoes.embedding))

            # Rate navy=5 (1.5) and shoes=2 (0.15)
            wi_navy.rating = 5
            wi_shoes.rating = 2
            s.flush()

            centroid_5_2 = get_positive_taste_centroid(
                s, recompute=True, anchor_dir=anchor_dir, cache_path=cache_path, engine=vis
            )
            expected_5_2 = l2_normalize(1.5 * v_navy + 0.15 * v_shoes)
            assert cosine_similarity(centroid_5_2, expected_5_2) > 0.9999

            # Verify update_rocchio_taste_vector also preserves weights
            rocchio_5_2 = update_rocchio_taste_vector(
                s, anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis
            )
            assert rocchio_5_2 is not None
            assert cosine_similarity(rocchio_5_2, expected_5_2) > 0.9999

            # Rate shoes=1 (0.0) -> centroid must equal pure v_navy
            wi_shoes.rating = 1
            s.flush()
            centroid_5_1 = get_positive_taste_centroid(
                s, recompute=True, anchor_dir=anchor_dir, cache_path=cache_path, engine=vis
            )
            assert cosine_similarity(centroid_5_1, v_navy) > 0.9999
            rocchio_5_1 = update_rocchio_taste_vector(
                s, anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis
            )
            assert cosine_similarity(rocchio_5_1, v_navy) > 0.9999

            # Rate shoes=3 (0.5) and navy=4 (1.0)
            wi_navy.rating = 4
            wi_shoes.rating = 3
            s.flush()
            centroid_4_3 = get_positive_taste_centroid(
                s, recompute=True, anchor_dir=anchor_dir, cache_path=cache_path, engine=vis
            )
            expected_4_3 = l2_normalize(1.0 * v_navy + 0.5 * v_shoes)
            assert cosine_similarity(centroid_4_3, expected_4_3) > 0.9999
        eng.dispose()

        # Test Wardrobe UI routes (/api/wardrobe/upload w/ rating, /rating, /notes)
        paths = _copy_workspace_to_temp(td_path / "ws")
        with _ScopedAppWorkspace(paths):
            with TestClient(app) as client:
                w_page = client.get("/wardrobe")
                assert w_page.status_code == 200
                assert "Love Rating (1–5 Taste Weight)" in w_page.text

                add_resp = client.post(
                    "/api/wardrobe/upload",
                    data={
                        "name": "Autograph Cashmere Knit",
                        "brand": "M&S",
                        "category": "knitwear_top",
                        "size_label": "M",
                        "fit_feedback": "ideal",
                        "rating": "5",
                        "notes": "Super soft collar",
                    },
                    files={"file": ("autograph_knit.png", _png_bytes((32, 52, 86), (220, 220, 210)), "image/png")},
                )
                assert add_resp.status_code == 200
                assert "5/5 · 1.5×" in add_resp.text
                assert "Super soft collar" in add_resp.text

                with Session(app.state.engine) as s:
                    new_wi = s.execute(
                        select(WardrobeItem).where(WardrobeItem.name == "Autograph Cashmere Knit")
                    ).scalar_one()
                    new_id = new_wi.id
                    assert new_wi.rating == 5
                    assert new_wi.user_notes == "Super soft collar"
                    lw_before = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    vec_before = bytes_to_embedding(lw_before.taste_embedding)

                r_rate = client.post(f"/api/wardrobe/{new_id}/rating", data={"rating": "1"})
                assert r_rate.status_code == 200
                assert "1/5 · Excluded (0×)" in r_rate.text

                with Session(app.state.engine) as s:
                    lw_after = s.execute(
                        select(LearnedWeights).where(LearnedWeights.name == "default")
                    ).scalar_one()
                    vec_after = bytes_to_embedding(lw_after.taste_embedding)
                    assert cosine_similarity(vec_before, vec_after) < 0.99999

                r_notes = client.post(
                    f"/api/wardrobe/{new_id}/notes",
                    data={"user_notes": "Keep for winter layering"},
                )
                assert r_notes.status_code == 200
                assert "Keep for winter layering" in r_notes.text

    return "Weighted centroids (1.5/1.0/0.5/0.15/0.0) & Wardrobe star/notes HTMX updates verified"


# ------------------------------------------------------------------ Check 6
@check("Manual Wishlist additions via URL (local HTML/JSON-LD) and Photo + Find Cheaper Dupe")
def _():
    # 1) Direct unit check of _extract_single_product_from_html on JSON-LD omitting product.url
    jsonld_html = """
    <html><head>
      <script type="application/ld+json">
      {"@context":"https://schema.org","@type":"Product","name":"Autograph Merino Polo",
       "brand":{"@type":"Brand","name":"M&S"},"material":"100% Merino Wool",
       "offers":{"@type":"Offer","price":"55.00","availability":"https://schema.org/InStock"}}
      </script>
    </head><body></body></html>
    """
    src = Source(name="M&S Autograph", url="https://www.marksandspencer.com/l/autograph", type="crawl4ai", tier="high_end_high_street")
    parsed_sp = _extract_single_product_from_html(jsonld_html, src, "https://www.marksandspencer.com/p/autograph-polo")
    assert parsed_sp is not None
    assert parsed_sp.title == "Autograph Merino Polo"
    assert parsed_sp.current_price == 55.0
    assert parsed_sp.fabric == "100% Merino Wool"

    # 2) End-to-end local HTTP server for /api/wishlist/add-url + /api/wishlist/add-photo
    img_bytes = _png_bytes((24, 42, 78), (242, 240, 234))

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            if self.path.endswith(".png"):
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(img_bytes)))
                self.end_headers()
                self.wfile.write(img_bytes)
                return
            html_doc = f"""
            <html><head>
              <title>Autograph Striped Merino Half-Zip | M&amp;S</title>
              <meta property="og:title" content="Autograph Striped Merino Half-Zip" />
              <meta property="og:image" content="http://127.0.0.1:{server.server_port}/item.png" />
              <meta property="product:price:amount" content="65.00" />
              <meta property="product:brand" content="M&amp;S" />
            </head><body><p>100% Merino Wool knitted half-zip jumper.</p></body></html>
            """.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_doc)))
            self.end_headers()
            self.wfile.write(html_doc)

        def log_message(self, format, *args):  # noqa: A002
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        with tempfile.TemporaryDirectory() as td:
            paths = _copy_workspace_to_temp(Path(td))
            with _ScopedAppWorkspace(paths):
                with TestClient(app) as client:
                    w_resp = client.get("/wishlist")
                    assert w_resp.status_code == 200
                    assert "Add Item to Wishlist" in w_resp.text

                    with Session(app.state.engine) as s:
                        wi_count_before = len(s.scalars(select(WardrobeItem)).all())

                    # A) Manual URL addition (empty price/target_price strings must not trigger 422!)
                    url_resp = client.post(
                        "/api/wishlist/add-url",
                        data={
                            "url": f"http://127.0.0.1:{server.server_port}/marksandspencer/autograph-halfzip",
                            "title": "",
                            "brand": "M&S",
                            "price": "",
                            "target_price": "",
                            "category": "",
                            "notes": "Spotted in store",
                        },
                    )
                    assert url_resp.status_code == 200, url_resp.text
                    assert "Autograph Striped Merino Half-Zip" in url_resp.text
                    assert (
                        "Loved Range: M&amp;S Autograph" in url_resp.text
                        or "Liked Range: M&amp;S Autograph" in url_resp.text
                    )
                    assert "£65.00" in url_resp.text
                    assert 'id="wishlist-count-badge"' in url_resp.text

                    # Bad URL returns 400 cleanly
                    assert client.post("/api/wishlist/add-url", data={"url": "not-a-url"}).status_code == 400

                    # B) Manual Photo addition -> stored in wishlist_dir (NOT anchor_dir), scored, dupes work
                    photo_resp = client.post(
                        "/api/wishlist/add-photo",
                        data={
                            "title": "Next Self Structured Overshirt",
                            "brand": "Next",
                            "price": "58.00",
                            "target_price": "45.00",
                            "category": "shirt",
                            "notes": "Saw in window display",
                            "url": "",
                        },
                        files={"file": ("overshirt.png", img_bytes, "image/png")},
                    )
                    assert photo_resp.status_code == 200, photo_resp.text
                    assert "Next Self Structured Overshirt" in photo_resp.text
                    assert "Liked Range: Next Self" in photo_resp.text
                    assert "£58.00" in photo_resp.text

                    saved_files = list(paths["wishlist_dir"].glob("wish_*.png"))
                    assert len(saved_files) == 1, saved_files

                    # Image serving & traversal safety
                    img_get = client.get(f"/wishlist-images/{saved_files[0].name}")
                    assert img_get.status_code == 200
                    assert img_get.headers["content-type"].startswith("image/")
                    assert client.get("/wishlist-images/../../config/profile.yaml").status_code == 404

                    with Session(app.state.engine) as s:
                        wi_count_after = len(s.scalars(select(WardrobeItem)).all())
                        assert wi_count_after == wi_count_before, "Wishlist photo must not leak into WardrobeItem"

                        photo_prod = s.execute(
                            select(Product).where(Product.title == "Next Self Structured Overshirt")
                        ).scalar_one()
                        assert photo_prod.goodness_score is not None and photo_prod.deal_score is not None
                        assert photo_prod.embedding is not None
                        save_fb = s.execute(
                            select(UserFeedback).where(
                                UserFeedback.product_id == photo_prod.id,
                                UserFeedback.action == FeedbackAction.SAVE,
                            )
                        ).scalar_one_or_none()
                        assert save_fb is not None and save_fb.reason == "target_price:45.00"
                        photo_prod_id = photo_prod.id

                        # Verify persisted Product scores across catalog stay synced with live scores after wishlist changes
                        cfg_live = load_all_configs(paths["config_dir"])
                        lw_live = s.execute(
                            select(LearnedWeights).where(LearnedWeights.name == "default")
                        ).scalar_one()
                        stats_live = get_90_day_price_stats_map(s)
                        fab_live = load_contextual_fabric_affinities(s)
                        fit_live = load_fit_note_preferences(s)
                        sty_live = load_styling_usage_preferences(s)
                        centroid_live = bytes_to_embedding(lw_live.taste_embedding)
                        for cat_prod in s.scalars(select(Product).order_by(Product.id)).all()[:10]:
                            st = stats_live.get(cat_prod.id)
                            fresh = score_product(
                                cat_prod,
                                session=s,
                                profile=cfg_live.profile,
                                discounts_cfg=cfg_live.discounts,
                                sources_cfg=cfg_live.sources,
                                taste_centroid=centroid_live,
                                low_90d=st[0] if st is not None else None,
                                high_90d=st[1] if st is not None else None,
                                price_obs_count=st[2] if st is not None else 0,
                                weights=lw_live,
                                fabric_affinities=fab_live,
                                fit_note_prefs=fit_live,
                                styling_prefs=sty_live,
                                persist=False,
                            )
                            assert cat_prod.goodness_score == fresh.goodness_score, (
                                cat_prod.id,
                                cat_prod.goodness_score,
                                fresh.goodness_score,
                            )
                            assert cat_prod.deal_score == fresh.deal_score, (
                                cat_prod.id,
                                cat_prod.deal_score,
                                fresh.deal_score,
                            )

                    # Find Cheaper Dupe works on the manually added photo item
                    dupes_resp = client.get(f"/api/dupes/{photo_prod_id}")
                    assert dupes_resp.status_code == 200
                    assert "Marqo-FashionSigLIP Visual Dupes" in dupes_resp.text
    finally:
        server.shutdown()
        server.server_close()

    return "Manual Wishlist URL & Photo ingestion, affinity badges, image serving & Find Cheaper Dupe OK"


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for name, fn in CHECKS:
            try:
                detail = fn() or ""
                results.append((name, True, detail))
            except Exception as exc:  # noqa: BLE001
                results.append((name, False, f"{exc!r}\n{traceback.format_exc()}"))

    relevant_warnings = [
        f"{w.category.__name__} ({Path(w.filename).name}:{w.lineno}): {w.message}"
        for w in caught
    ]
    results.append(
        (
            "Zero warnings emitted during verification",
            len(relevant_warnings) == 0,
            "0 warnings" if not relevant_warnings else "\n  " + "\n  ".join(relevant_warnings),
        )
    )

    print("Stage 1 verification")
    print("====================")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if ok and detail else ""))
        if not ok:
            print(detail)
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
