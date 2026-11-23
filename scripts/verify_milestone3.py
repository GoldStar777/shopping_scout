"""Milestone 3 verification: Marqo-FashionSigLIP vision, dual-axis scorer, VfM loop.

Run:  .venv/bin/python scripts/verify_milestone3.py
Exits non-zero on any failure.
"""

from __future__ import annotations

import logging
import shutil
import sqlite3
import sys
import tempfile
import traceback
import warnings
from datetime import timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402
from sqlalchemy import func, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from app.config_loader import ProfileConfig, load_all_configs, load_profile  # noqa: E402
from app.database import (  # noqa: E402
    DEFAULT_DB_PATH,
    FeedbackAction,
    LearnedWeights,
    PriceHistory,
    Product,
    UserFeedback,
    WardrobeItem,
    init_db,
    utcnow,
)
from app.scoring_engine import (  # noqa: E402
    calculate_effective_price,
    classify_bucket,
    predict_vfm_utility,
    record_feedback,
    score_all_products,
    score_product,
)
from app.vision_engine import (  # noqa: E402
    DEFAULT_ANCHOR_DIR,
    DEFAULT_CACHE_PATH,
    EMBEDDING_DIM,
    EmbeddingCache,
    _slugify,
    bytes_to_embedding,
    compute_visual_similarity,
    cosine_similarity,
    embed_anchor_images,
    embed_image_url,
    ensure_anchor_images,
    find_visual_dupes,
    get_positive_taste_centroid,
    get_vision_engine,
)

CHECKS: list[tuple[str, object]] = []
results: list[tuple[str, bool, str]] = []


def check(name: str):
    def deco(fn):
        CHECKS.append((name, fn))
        return fn

    return deco


def _make_synthetic_garment(path: Path, bg: tuple[int, int, int], stripe: tuple[int, int, int]) -> Path:
    img = Image.new("RGB", (256, 256), bg)
    draw = ImageDraw.Draw(img)
    draw.rectangle((48, 32, 208, 224), fill=bg, outline=stripe, width=4)
    draw.rectangle((56, 110, 200, 134), fill=stripe)
    img.save(path, format="PNG")
    return path


def _draw_garment_placeholder(path: Path, name: str, category: str) -> None:
    """Test-only helper to create synthetic garment anchor PNGs in temporary directories."""
    img = Image.new("RGB", (384, 384), (244, 245, 247))
    draw = ImageDraw.Draw(img)
    low = name.lower()

    if "navy" in low or "crew" in low or "stadium" in low:
        primary = (26, 43, 76)
    elif "adidas" in low or "black" in low:
        primary = (30, 32, 36)
    elif "trouser" in low or "uniqlo" in low:
        primary = (56, 60, 68)
    elif "asics" in low or category == "footwear":
        primary = (232, 236, 242)
    else:
        primary = (44, 54, 72)

    accent = (242, 240, 234) if primary != (232, 236, 242) else (24, 58, 114)

    if category in {"knitwear_top", "tshirt", "shirt", "outerwear"}:
        draw.polygon(
            [(116, 86), (268, 86), (328, 146), (294, 182), (262, 152), (262, 316), (122, 316), (122, 152), (90, 182), (56, 146)],
            fill=primary,
        )
        draw.rectangle((164, 74, 220, 102), fill=primary)
        if "half-zip" in low or "zip" in low:
            draw.line([(192, 82), (192, 146)], fill=(210, 214, 220), width=4)
        if "striped" in low:
            for y in (160, 194, 228):
                draw.rectangle((122, y, 262, y + 10), fill=accent)
    elif category in {"smart_trousers", "chinos", "jeans", "track_pants"}:
        draw.rectangle((124, 72, 260, 96), fill=primary)
        draw.polygon([(124, 96), (190, 96), (182, 326), (118, 326)], fill=primary)
        draw.polygon([(194, 96), (260, 96), (266, 326), (202, 326)], fill=primary)
        if "stadium" in low or "adidas" in low:
            draw.line([(123, 98), (118, 324)], fill=(215, 218, 224), width=4)
            draw.line([(261, 98), (266, 324)], fill=(215, 218, 224), width=4)
    elif category == "footwear":
        draw.polygon([(70, 236), (140, 166), (208, 174), (288, 212), (316, 236), (70, 236)], fill=primary)
        draw.rectangle((68, 236, 318, 258), fill=(250, 250, 252), outline=(190, 196, 206), width=2)
        draw.line([(132, 198), (222, 226)], fill=accent, width=6)
        draw.line([(146, 186), (236, 214)], fill=(198, 162, 64), width=4)
    else:
        draw.rectangle((100, 90, 284, 294), fill=primary)

    img.save(path, format="PNG")


def _seed_test_anchor_images(
    anchor_dir: Path,
    profile: ProfileConfig | None = None,
) -> list[Path]:
    """Seed synthetic anchor PNGs strictly for isolated test verification."""
    anchor_dir.mkdir(parents=True, exist_ok=True)
    prof = profile or load_profile()
    created: list[Path] = []
    for idx, bm in enumerate(prof.benchmark_garments, start=1):
        if not getattr(bm, "visual_anchor", True):
            continue
        fname = f"anchor_{idx:02d}_{_slugify(bm.name)}.png"
        out_path = anchor_dir / fname
        _draw_garment_placeholder(out_path, bm.name, bm.category)
        created.append(out_path)
    return created


# ------------------------------------------------------------------ Check 1
@check("Vision engine device, synthetic embeddings, SQLite cache & URL fallback")
def _():
    vis = get_vision_engine()
    assert vis.device in ("mps", "cuda", "cpu"), vis.device

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        cache_path = td_path / "cache.sqlite"
        img1 = _make_synthetic_garment(td_path / "navy_stripe.png", (24, 42, 78), (242, 240, 234))
        img2 = _make_synthetic_garment(td_path / "red_bright.png", (215, 36, 36), (255, 230, 40))

        calls_before = vis.encode_calls
        v1 = embed_image_url(str(img1), cache_path=cache_path)
        assert v1 is not None and v1.shape == (EMBEDDING_DIM,), None if v1 is None else v1.shape
        assert abs(float((v1 ** 2).sum() ** 0.5) - 1.0) < 1e-4
        calls_after_first = vis.encode_calls
        assert calls_after_first == calls_before + 1

        # Second call on the exact same image must hit EmbeddingCache with 0 model calls
        v1_cached = embed_image_url(str(img1), cache_path=cache_path)
        assert v1_cached is not None
        assert vis.encode_calls == calls_after_first, "Expected SQLite cache hit without re-encoding"
        assert cosine_similarity(v1, v1_cached) > 0.9999

        v2 = embed_image_url(str(img2), cache_path=cache_path)
        assert v2 is not None and v2.shape == (EMBEDDING_DIM,)
        assert cosine_similarity(v1, v2) < 0.99

        # Graceful fallback on missing file / unreachable URL / invalid bytes
        assert embed_image_url(None, cache_path=cache_path) is None
        assert embed_image_url(str(td_path / "does_not_exist.png"), cache_path=cache_path) is None
        assert embed_image_url("http://127.0.0.1:9/nonexistent.jpg", cache_path=cache_path, timeout=0.5) is None
        bad_file = td_path / "corrupt.jpg"
        bad_file.write_bytes(b"not-an-image")
        assert embed_image_url(str(bad_file), cache_path=cache_path) is None

        cache_entries = EmbeddingCache(cache_path).count()
        assert cache_entries == 2, cache_entries

    return f"device={vis.device}, dim={EMBEDDING_DIM}, cache hits verified, graceful fallback OK"


# ------------------------------------------------------------------ Check 2
@check("Anchor images embedding, taste centroid & find_visual_dupes")
def _():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        db_path = td_path / "dupes.db"
        anchor_dir = td_path / "anchors"
        cache_path = td_path / "cache.sqlite"

        engine = init_db(db_path)
        vis = get_vision_engine()

        with Session(engine) as s:
            # Ensure ensure_anchor_images() never auto-generates fake PNGs in an empty folder
            assert ensure_anchor_images(anchor_dir) == []
            assert list(anchor_dir.iterdir()) == []

            seeded = _seed_test_anchor_images(anchor_dir)
            assert len(seeded) == 3, f"expected 3 visual anchor test images, got {len(seeded)}"

            prof_data = load_profile().model_dump()
            if not any(
                g["name"] == "Adidas Woven Mesh-Lined Tracksuit Bottoms"
                for g in prof_data["benchmark_garments"]
            ):
                prof_data["benchmark_garments"].append(
                    {
                        "name": "Adidas Woven Mesh-Lined Tracksuit Bottoms",
                        "category": "track_pants",
                        "size_label": "M",
                        "fit_feedback": "ideal",
                        "visual_anchor": False,
                    }
                )
            test_profile = ProfileConfig.model_validate(prof_data)

            anchors = embed_anchor_images(
                s, anchor_dir=anchor_dir, profile=test_profile, cache_path=cache_path, engine=vis
            )
            assert len(anchors) == 3, f"expected 3 visual benchmark anchors, got {len(anchors)}"

            adidas_row = s.execute(
                select(WardrobeItem).where(WardrobeItem.name == "Adidas Woven Mesh-Lined Tracksuit Bottoms")
            ).scalar_one_or_none()
            assert adidas_row is not None
            assert adidas_row.is_benchmark is True
            assert adidas_row.image_path is None
            assert adidas_row.use_as_visual_anchor is False

            # Second run must reuse EmbeddingCache without re-encoding
            calls_before = vis.encode_calls
            anchors_2 = embed_anchor_images(
                s, anchor_dir=anchor_dir, profile=test_profile, cache_path=cache_path, engine=vis
            )
            assert len(anchors_2) == 3
            assert vis.encode_calls == calls_before, "Anchor embeddings were unnecessarily re-encoded"

            centroid = get_positive_taste_centroid(
                s, anchor_dir=anchor_dir, cache_path=cache_path, profile=test_profile, engine=vis
            )
            assert centroid.shape == (EMBEDDING_DIM,)
            assert abs(float((centroid ** 2).sum() ** 0.5) - 1.0) < 1e-4

            # Build local synthetic product images for deterministic dupe ranking
            target_img = _make_synthetic_garment(td_path / "target_halfzip.png", (24, 42, 78), (242, 240, 234))
            close_dupe_img = _make_synthetic_garment(td_path / "close_dupe.png", (26, 44, 80), (238, 238, 232))
            far_item_img = _make_synthetic_garment(td_path / "far_item.png", (220, 40, 40), (255, 220, 0))

            target_p = Product(
                url="https://www.reiss.com/p/navy-striped-halfzip",
                source_name="Reiss Sale",
                brand="Reiss",
                title="Navy Striped Merino Half-Zip",
                category="knitwear_top",
                gender="mens",
                image_url=target_img.as_uri(),
                current_price=120.0,
                rrp=160.0,
                in_stock=True,
            )
            dupe_cheap = Product(
                url="https://castore.com/products/navy-stripe-halfzip",
                source_name="Castore Steal of the Day",
                brand="Castore",
                title="Navy Quarter-Zip Top",
                category="knitwear_top",
                gender="mens",
                image_url=close_dupe_img.as_uri(),
                current_price=40.0,  # full price -> 15% UNiDAYS = £34.00
                rrp=40.0,
                in_stock=True,
            )
            far_cheap = Product(
                url="https://uk.gymshark.com/products/red-tee",
                source_name="Gymshark Mens Outlet",
                brand="Gymshark",
                title="Bright Red Graphic Tee",
                category="tshirt",
                gender="mens",
                image_url=far_item_img.as_uri(),
                current_price=15.0,
                rrp=25.0,
                in_stock=True,
            )
            too_expensive = Product(
                url="https://www.reiss.com/p/expensive-dupe",
                source_name="Reiss Sale",
                brand="Reiss",
                title="Cashmere Striped Half-Zip",
                category="knitwear_top",
                gender="mens",
                image_url=close_dupe_img.as_uri(),
                current_price=180.0,
                rrp=180.0,
                in_stock=True,
            )
            blocked_store = Product(
                url="https://unknown-nonwhitelist.example/p/fake",
                source_name="Unknown Shop",
                brand="Unknown",
                title="Non-Whitelisted Dupe",
                category="knitwear_top",
                gender="mens",
                image_url=close_dupe_img.as_uri(),
                current_price=20.0,
                rrp=40.0,
                in_stock=True,
            )
            s.add_all([target_p, dupe_cheap, far_cheap, too_expensive, blocked_store])
            s.commit()

            dupes = find_visual_dupes(
                target_p.id, max_price=60.0, top_k=5, session=s, cache_path=cache_path, vision_engine=vis
            )
            assert len(dupes) == 2, f"expected 2 whitelisted candidates <= £60, got {len(dupes)}"
            assert dupes[0].product_id == dupe_cheap.id
            assert dupes[0].effective_price == 34.0  # 15% student code applied on full-price Castore
            assert dupes[0].similarity > dupes[1].similarity
            assert all(d.product_id not in (too_expensive.id, blocked_store.id) for d in dupes)
            assert compute_visual_similarity(target_p, centroid) is not None
        engine.dispose()

    return "No fake placeholders generated; 3 anchor images embedded & cached; find_visual_dupes ranked #1"


# ------------------------------------------------------------------ Check 3
@check("Effective price & student promo math (discounts.yaml)")
def _():
    cfg = load_all_configs()

    # Gymshark: 10% Student Beans, applies_to_sale=true
    gym_sale = calculate_effective_price(
        sticker_price=17.50, rrp=25.00, brand="Gymshark", source_name="Gymshark Mens Outlet", discounts_cfg=cfg.discounts
    )
    assert gym_sale.is_on_sale is True
    assert gym_sale.student_code_applied is True
    assert gym_sale.student_discount_pct == 10.0
    assert gym_sale.effective_price == 15.75
    assert gym_sale.sticker_price == 17.50

    # Castore: 15% UNiDAYS / Student Beans, applies_to_sale=false
    cas_sale = calculate_effective_price(
        sticker_price=30.00, rrp=49.00, brand="Castore", source_name="Castore Steal of the Day", discounts_cfg=cfg.discounts
    )
    assert cas_sale.is_on_sale is True
    assert cas_sale.student_code_applied is False
    assert cas_sale.effective_price == 30.00

    # Castore full-price (or brand variant via source_name) -> 15% applies
    cas_full = calculate_effective_price(
        sticker_price=50.00, rrp=50.00, brand="Castore HAAS", source_name="Castore Steal of the Day", discounts_cfg=cfg.discounts
    )
    assert cas_full.is_on_sale is False
    assert cas_full.student_code_applied is True
    assert cas_full.effective_price == 42.50

    # Unlisted brand -> sticker price unchanged
    uniqlo = calculate_effective_price(
        sticker_price=19.90, rrp=19.90, brand="Uniqlo", source_name="Uniqlo AIRism", discounts_cfg=cfg.discounts
    )
    assert uniqlo.student_code_applied is False
    assert uniqlo.effective_price == 19.90

    # Verify soft context badges on synthetic items (never hard-deleted)
    fleece_item = Product(
        url="https://castore.com/products/heavy-fleece-hoodie",
        source_name="Castore Steal of the Day",
        brand="Castore",
        title="Heavy Brushback Fleece Hoodie",
        category="sweatshirt_hoodie",
        fabric="80% Cotton, 20% Polyester Heavy Fleece",
        current_price=20.0,
        rrp=60.0,
        sizes_available=["M"],
    )
    scored_fleece = score_product(fleece_item, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    assert "Warm / Loungewear Only" in scored_fleece.badges
    assert "Off-Season Steal" in scored_fleece.badges

    slim_trouser = Product(
        url="https://www.reiss.com/p/slim-trousers",
        source_name="Reiss Sale",
        brand="Reiss",
        title="Slim Fit Wool Trousers",
        category="smart_trousers",
        fabric="100% Merino Wool",
        current_price=75.0,
        rrp=150.0,
        sizes_available=["32x30"],
    )
    scored_slim = score_product(slim_trouser, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    assert "Check Thigh Room" in scored_slim.badges
    assert "Breathable / Sweat-Safe" in scored_slim.badges

    wide_trouser = Product(
        url="https://www.reiss.com/p/pleated-trousers",
        source_name="Reiss Sale",
        brand="Reiss",
        title="Pleated Straight-Leg Merino Trousers",
        category="smart_trousers",
        fabric="100% Merino Wool",
        current_price=95.0,
        rrp=95.0,
        sizes_available=["32x30"],
    )
    scored_wide = score_product(wide_trouser, profile=cfg.profile, discounts_cfg=cfg.discounts, sources_cfg=cfg.sources, persist=False)
    assert "Thigh-Friendly Cut" in scored_wide.badges
    assert "Student Code Applied" in scored_wide.badges
    assert "Preferred Collar / Detail" in scored_wide.badges

    return "Gymshark sale (£17.50->£15.75), Castore sale (£30.00 unchanged) & full (£50->£42.50), badges OK"


# ------------------------------------------------------------------ Check 4
@check("Score all products in data/wardrobe.db (0 deletions, buckets & badges)")
def _():
    engine = init_db(DEFAULT_DB_PATH)
    vis = get_vision_engine()

    with Session(engine) as s:
        before_count = s.scalar(select(func.count()).select_from(Product))
        assert before_count >= 82, f"expected >=82 products in wardrobe.db, found {before_count}"

        scored = score_all_products(
            s,
            embed_missing=True,
            anchor_dir=DEFAULT_ANCHOR_DIR,
            cache_path=DEFAULT_CACHE_PATH,
            vision_engine=vis,
        )
        s.commit()

        after_count = s.scalar(select(func.count()).select_from(Product))
        assert after_count == before_count, f"items were deleted! {before_count} -> {after_count}"
        assert len(scored) == before_count

        bucket_counts: dict[str, int] = {"Unicorn": 0, "Grail": 0, "Steal": 0, "Standard": 0}
        badge_counts: dict[str, int] = {}
        embedded = 0
        student_applied_count = 0

        for sp in scored:
            assert 0.0 <= sp.goodness_score <= 100.0
            assert 0.0 <= sp.deal_score <= 100.0
            assert sp.bucket == classify_bucket(sp.goodness_score, sp.deal_score)
            bucket_counts[sp.bucket] += 1
            for b in sp.badges:
                badge_counts[b] = badge_counts.get(b, 0) + 1
            if sp.visual_similarity is not None:
                embedded += 1
            if sp.price_breakdown.student_code_applied:
                student_applied_count += 1

        # Verify persisted fields in SQLite
        db_prods = s.scalars(select(Product)).all()
        assert all(p.goodness_score is not None and p.deal_score is not None for p in db_prods)
        assert embedded > 0, "Expected product images to be embedded"
        assert student_applied_count > 0, "Expected Gymshark sale items to get Student Code Applied"

    engine.dispose()
    return (
        f"scored {len(scored)} products ({embedded} embedded, {student_applied_count} w/ student code), "
        f"buckets={bucket_counts}, badges={badge_counts}"
    )


# ------------------------------------------------------------------ Check 5
@check("Adaptive feedback & VfM loop (Rocchio + LogisticRegression in LearnedWeights)")
def _():
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        tmp_db = td_path / "feedback_test.db"
        anchor_dir = td_path / "anchors"
        cache_path = td_path / "cache.sqlite"
        src_conn = sqlite3.connect(str(DEFAULT_DB_PATH))
        dst_conn = sqlite3.connect(str(tmp_db))
        try:
            src_conn.backup(dst_conn)
        finally:
            dst_conn.close()
            src_conn.close()

        engine = init_db(tmp_db)
        vis = get_vision_engine()

        with Session(engine) as s:
            # Copy default anchor images into temp anchor dir so test stays isolated
            anchor_dir.mkdir(parents=True, exist_ok=True)
            for p in DEFAULT_ANCHOR_DIR.iterdir():
                if p.is_file() and p.name != ".gitkeep":
                    shutil.copyfile(p, anchor_dir / p.name)

            lw0 = s.execute(select(LearnedWeights).where(LearnedWeights.name == "default")).scalar_one()
            initial_updates = lw0.n_updates
            initial_fb_count = s.scalar(select(func.count()).select_from(UserFeedback)) or 0
            centroid_0 = get_positive_taste_centroid(s, anchor_dir=anchor_dir, cache_path=cache_path, engine=vis)

            # Pick 5 real products from the copied DB (with embeddings) to test Save, Owned, Pass(overpriced/fleece/too_slim/too_loud)
            prods = s.scalars(
                select(Product).where(Product.embedding.is_not(None)).order_by(Product.id)
            ).all()
            assert len(prods) >= 5
            p_save, p_owned, p_overpriced, p_fleece, p_slim = prods[:5]

            # 1) Pass(overpriced) on a good-but-low-deal item -> pushes w_deal up
            p_overpriced.goodness_score = 78.0
            p_overpriced.deal_score = 22.0
            lw1 = record_feedback(
                s, p_overpriced.id, FeedbackAction.PASS, reason="overpriced",
                anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis,
            )
            w_deal_after_overpriced = lw1.w_deal

            # 2) Save & Owned on high-G items; Pass(fleece), Pass(too_slim), Pass(too_loud) on low-G items
            p_save.goodness_score = 84.0
            p_save.deal_score = 62.0
            record_feedback(
                s, p_save.id, FeedbackAction.SAVE,
                anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis,
            )

            p_owned.goodness_score = 88.0
            p_owned.deal_score = 55.0
            record_feedback(
                s, p_owned.id, FeedbackAction.OWNED,
                anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis,
            )

            p_fleece.goodness_score = 32.0
            p_fleece.deal_score = 82.0
            record_feedback(
                s, p_fleece.id, FeedbackAction.PASS, reason="fleece",
                anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis,
            )

            p_slim.goodness_score = 36.0
            p_slim.deal_score = 75.0
            record_feedback(
                s, p_slim.id, FeedbackAction.PASS, reason="too_slim",
                anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis,
            )

            p_slim.goodness_score = 30.0
            p_slim.deal_score = 78.0
            lw_final = record_feedback(
                s, p_slim.id, FeedbackAction.PASS, reason="too_loud",
                anchor_dir=anchor_dir, cache_path=cache_path, vision_engine=vis,
            )
            s.commit()

            assert lw_final.n_updates == initial_updates + 6
            assert abs((lw_final.w_goodness + lw_final.w_deal) - 1.0) < 1e-3
            assert lw_final.w_goodness > 0.0 and lw_final.w_deal > 0.0
            assert lw_final.taste_embedding is not None

            centroid_1 = bytes_to_embedding(lw_final.taste_embedding)
            assert centroid_1 is not None
            shift = 1.0 - cosine_similarity(centroid_0, centroid_1)
            assert shift > 1e-5, f"Expected Rocchio taste vector shift, got {shift}"

            # Owned item should be added to wardrobe_items linked by product_id
            owned_wi = s.execute(
                select(WardrobeItem).where(WardrobeItem.product_id == p_owned.id)
            ).scalar_one_or_none()
            assert owned_wi is not None

            fb_count = s.scalar(select(func.count()).select_from(UserFeedback))
            assert fb_count == initial_fb_count + 6

            util_high = predict_vfm_utility(85.0, 80.0, lw_final)
            util_low = predict_vfm_utility(30.0, 25.0, lw_final)
            assert util_high > util_low

        engine.dispose()

    return (
        f"n_updates={lw_final.n_updates}, w_deal_after_overpriced={w_deal_after_overpriced:.3f}, "
        f"final=(w_g={lw_final.w_goodness:.3f}, w_d={lw_final.w_deal:.3f}, bias={lw_final.bias:.3f}), "
        f"rocchio_shift={shift:.5f}"
    )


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

    print("Milestone 3 verification")
    print("========================")
    for name, ok, detail in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  — {detail}" if ok and detail else ""))
        if not ok:
            print(detail)
    failed = sum(not ok for _, ok, _ in results)
    print(f"\n{len(results) - failed}/{len(results)} checks passed")
    sys.exit(1 if failed else 0)
